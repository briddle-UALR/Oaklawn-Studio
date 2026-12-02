"""Import Oaklawn horse-racing results from local files: saved results HTML or licensed CSV.

No web fetching. The live oaklawn.com fetch was retired 2026-10-27 because robots.txt
disallows /equibase/results; it is in the cleanup quarantine. Equibase scraping is unsupported.
"""
from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, Tag

BASE = "https://oaklawn.com"
RESULT_PATH = "/equibase/results/"
RACE_RE = re.compile(r"^Race\s+(\d+)\s*$", re.IGNORECASE)
HORSE_NUM_RE = re.compile(r"^(?:Results\s+)?(\d{1,2}[A-Za-z]?)\s*[-:]?\s*(.*)$", re.I)
ALSO_RAN_RE = re.compile(r"^(\d{1,2}[A-Za-z]?)\s*[-\u2013]\s*(\S.*)$")
# A payout label cell ("Win", "Place $4.20"), not a horse or jockey that merely starts with those words.
PAYOUT_LABEL_RE = re.compile(r"(?:win|place|show)(?:\s*\$?\s*\d[\d,]*(?:\.\d+)?)?", re.IGNORECASE)
DB_DEFAULT = "data/horse_results.sqlite"


@dataclass
class Result:
    source: str
    race_date: str
    track: str
    race_number: int
    horse: str
    program_number: str | None
    post_position: str | None
    finish_position: int | None
    won: int
    jockey: str | None
    trainer: str | None
    distance_furlongs: float | None
    surface: str | None
    race_class: str | None
    scratched: int
    source_url: str


def clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def distance_to_furlongs(value: str) -> float | None:
    """Examples: '6 Furlongs', '1 Mile', '1 1/16 Miles', '5 1/2 Furlongs'."""
    v = clean(value).lower()
    match = re.search(r"(?P<n>\d+)(?:\s+(?P<top>\d+)/(?P<bottom>\d+))?\s+(?P<unit>miles?|furlongs?)", v)
    if not match:
        return None
    n = float(match.group('n'))
    if match.group('top'):
        n += int(match.group('top')) / int(match.group('bottom'))
    if match.group('unit').startswith('mile'):
        n *= 8
    return round(n, 4)


def _race_nodes(heading: Tag):
    """Visit nodes until the next race heading, regardless of wrapper layout."""
    for n in heading.next_elements:
        if isinstance(n, Tag) and n.name in {'h2', 'h3', 'h4'} and RACE_RE.match(clean(n.get_text(' ', strip=True))):
            break
        if isinstance(n, Tag):
            yield n


def _selected_text(node: Tag) -> str:
    return clean(node.get_text(' ', strip=True))


def _first_named_part(cell: Tag) -> tuple[str | None, str | None, str | None]:
    """Extract (post, horse, jockey); never guess horse/jockey boundary."""
    pieces = [clean(x) for x in cell.stripped_strings if clean(x) and clean(x).lower() != 'results']
    entire = _selected_text(cell)
    m = HORSE_NUM_RE.match(entire)
    if not m:
        return None, None, None
    post = m.group(1)
    # Explicit tagged names take priority over textual guesses.
    name_el = cell.select_one('[class*=horse-name], [class*=horseName], [data-horse], a[href*=horse]')
    jockey_el = cell.select_one('[class*=jockey-name], [class*=jockeyName], a[href*=jockey]')
    if name_el:
        name = _selected_text(name_el)
        jockey = _selected_text(jockey_el) if jockey_el else None
        return post, name or None, jockey
    # Split cells containing separate text nodes: number, horse, jockey.
    no_prefix = [x for x in pieces if x.lower() != 'results']
    if no_prefix and re.fullmatch(r'\d{1,2}[A-Za-z]?', no_prefix[0]):
        no_prefix = no_prefix[1:]
    elif no_prefix:
        first = HORSE_NUM_RE.match(no_prefix[0])
        if first:
            no_prefix[0] = clean(first.group(2))
    no_prefix = [x for x in no_prefix if x]
    if len(no_prefix) >= 2:
        return post, no_prefix[0], no_prefix[1]
    # If a markup change merges horse/jockey, do not invent a horse name.
    return post, None, None


def _top_placements(table: Tag):
    """Read order of the results table. Only return unambiguous names."""
    placements: list[tuple[str | None, str, str | None]] = []
    for tr in table.find_all('tr'):
        tds = tr.find_all('td', recursive=False)
        if not tds:
            continue
        # Some table layouts have a separate number / name / jockey cell.
        candidate = tds[0]
        post, horse, jockey = _first_named_part(candidate)
        if not horse and len(tds) >= 3:
            # First cell is number; second horse; third jockey, no payout labels.
            first = _selected_text(tds[0])
            if re.fullmatch(r'\d{1,2}[A-Za-z]?', first):
                candidate_name = _selected_text(tds[1])
                if candidate_name and not PAYOUT_LABEL_RE.fullmatch(candidate_name):
                    post, horse = first, candidate_name
                    third = _selected_text(tds[2])
                    jockey = third if third and not PAYOUT_LABEL_RE.fullmatch(third) else None
        if horse:
            placements.append((post, horse, jockey))
    return placements[:3]


def parse_oaklawn_html(html: bytes | str, day: str, source_url: str) -> list[Result]:
    soup = BeautifulSoup(html, 'html.parser')
    heading_list = [h for h in soup.find_all(['h2', 'h3', 'h4']) if RACE_RE.match(_selected_text(h))]
    output: list[Result] = []
    for heading in heading_list:
        number = int(RACE_RE.match(_selected_text(heading)).group(1))
        nodes = list(_race_nodes(heading))
        race_class = next((_selected_text(n) for n in nodes if n.name == 'h4' and _selected_text(n)), None)
        fields: dict[str, str] = {}
        for node in nodes:
            if node.name not in ('li', 'p', 'span', 'div'):
                continue
            t = _selected_text(node)
            if len(t) > 95:
                continue
            for field in ['Distance', 'Surface']:
                if t.lower().startswith(field.lower() + ':'):
                    fields.setdefault(field, clean(t.split(':', 1)[1]))
        distance = distance_to_furlongs(fields.get('Distance', ''))
        surface = fields.get('Surface') or None
        trainer = None
        # Winner's connection only; do not attach same trainer to all entrants.
        for node in nodes:
            if node.name in ('li', 'p', 'span'):
                t = _selected_text(node)
                if 5 <= len(t) <= 100 and re.match(r'^Trainer\s+', t, re.I):
                    trainer = re.sub(r'^Trainer\s+', '', t, flags=re.I)
                    break
        table = next((n for n in nodes if n.name == 'table' and 'results' in _selected_text(n).lower() and 'show' in _selected_text(n).lower()), None)
        top3 = _top_placements(table) if table else []
        rows: list[Result] = []
        for finish, (post, horse, jockey) in enumerate(top3, 1):
            rows.append(Result('oaklawn', day, 'OP', number, horse, post, None, finish, int(finish == 1),
                               jockey, trainer if finish == 1 else None, distance, surface,
                               race_class, 0, source_url))
        # "Also Rans" list usually lacks verified individual finishing positions.
        # We do not infer the exact finishing order or invent jockeys/trainers.
        section = ''
        seen = {r.horse.casefold() for r in rows}
        for node in nodes:
            if node.name in ('h4', 'h5'):
                title = _selected_text(node).casefold()
                if 'also rans' in title:
                    section = 'also'
                elif 'scratch' in title:
                    section = 'scratches'
                elif 'winn' in title or 'connections' in title:
                    section = ''
            if section != 'also' or node.name != 'li':
                continue
            item = _selected_text(node)
            m = ALSO_RAN_RE.match(item)
            if m and m.group(2).casefold() not in seen:
                rows.append(Result('oaklawn', day, 'OP', number, m.group(2), m.group(1), None, None, 0,
                                   None, None, distance, surface, race_class, 0, source_url))
                seen.add(m.group(2).casefold())
        # Race is imported only with a verifiable winner and at least two horses.
        if sum(x.won for x in rows) == 1 and len(rows) >= 2:
            output.extend(rows)
        else:
            print(f"WARNING: skipped race {number} on {day}: couldn't verify winner or competitors", file=sys.stderr)
    return output


SCHEMA = '''
CREATE TABLE IF NOT EXISTS imported_horse_results (
    source TEXT NOT NULL,
    race_date TEXT NOT NULL,
    track TEXT NOT NULL,
    race_number INTEGER NOT NULL,
    horse TEXT NOT NULL,
    program_number TEXT,
    post_position TEXT,
    finish_position INTEGER,
    won INTEGER NOT NULL CHECK(won IN (0,1)),
    jockey TEXT,
    trainer TEXT,
    distance_furlongs REAL,
    surface TEXT,
    race_class TEXT,
    scratched INTEGER NOT NULL DEFAULT 0,
    source_url TEXT NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(source, race_date, track, race_number, horse)
);
CREATE INDEX IF NOT EXISTS idx_imported_horse_by_race
ON imported_horse_results (track, race_date, race_number);
'''


def _assert_writable(target, action: str) -> None:
    """Phase 2D protected-write guard (covers this command line, not only the Studio routes)."""
    tools = str(Path(__file__).resolve().parents[1] / 'tools')
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import protected_write_guard_v1 as pwg
    pwg.assert_writable(target, action=action)


def save_results(items: list[Result], db_path: str) -> int:
    _assert_writable(db_path, 'Saving legacy results')
    if not items:
        return 0
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(asdict(items[0]).keys())
    values = ', '.join('?' for _ in columns)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(SCHEMA)
        sql = (f"INSERT INTO imported_horse_results ({', '.join(columns)}) VALUES ({values}) "
               "ON CONFLICT(source,race_date,track,race_number,horse) DO UPDATE SET "
               + ', '.join(f"{c}=excluded.{c}" for c in columns if c not in ('source','race_date','track','race_number','horse')))
        conn.executemany(sql, [[getattr(i, c) for c in columns] for i in items])
    return len(items)


def export_results(db_path: str, csv_path: str) -> int:
    out = Path(csv_path)
    _assert_writable(out, 'Exporting legacy results')
    if not Path(db_path).is_file():
        raise ValueError(f'{db_path} does not exist. Import data first.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        cols = [r[1] for r in conn.execute('PRAGMA table_info(imported_horse_results)')]
        if not cols:
            raise ValueError('No imported_horse_results table exists. Import data first.')
        cols = [c for c in cols if c != 'imported_at']
        query = f"SELECT {', '.join(cols)} FROM imported_horse_results ORDER BY race_date, track, race_number, finish_position"
        rows = conn.execute(query)
        with out.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            count = 0
            for row in rows:
                writer.writerow([row[c] for c in cols])
                count += 1
    return count


def import_licensed_csv(path: str, db_path: str) -> int:
    """Import provider-authorized CSVs, including licensed Equibase exports.

    Required: race_date, track, race_number, horse and won or finish_position.
    Records for every race in CSV must contain exactly one winner.
    """
    _assert_writable(db_path, 'Importing a licensed results CSV')
    results: list[Result] = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'race_date', 'track', 'race_number', 'horse'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f'CSV needs columns {sorted(required)}')
        if 'won' not in reader.fieldnames and 'finish_position' not in reader.fieldnames:
            raise ValueError('CSV must contain won or finish_position')
        for row in reader:
            day = date.fromisoformat(row['race_date'].strip()).isoformat()
            finish = int(row['finish_position']) if row.get('finish_position') else None
            won = int(row['won']) if row.get('won') not in (None, '') else int(finish == 1)
            track = clean(row['track']).upper()
            results.append(Result('licensed_csv', day, track, int(row['race_number']), clean(row['horse']),
                                  row.get('program_number') or None, row.get('post_position') or None, finish, won, row.get('jockey') or None,
                                  row.get('trainer') or None, float(row['distance_furlongs']) if row.get('distance_furlongs') else None,
                                  row.get('surface') or None, row.get('race_class') or None,
                                  int(row.get('scratched') or 0), str(Path(path).resolve())))
    grouped = {}
    for r in results:
        grouped.setdefault((r.race_date, r.track, r.race_number), []).append(r)
    invalid = [k for k, group in grouped.items() if sum(r.won for r in group) != 1 or len(group) < 2]
    if invalid:
        raise ValueError(f'CSV contains incomplete/invalid race groups: {invalid[:5]}')
    return save_results(results, db_path)


def diagnostics(db_path: str) -> dict:
    """Read-only statistics: never creates or changes the database (Phase 2D)."""
    empty = {'horses': 0, 'races': 0, 'invalid_races': 0, 'database': str(db_path)}
    if not Path(db_path).is_file():
        return empty
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='imported_horse_results'").fetchone():
            return empty
        horses = conn.execute('SELECT COUNT(*) FROM imported_horse_results').fetchone()[0]
        races = conn.execute('SELECT COUNT(*) FROM (SELECT 1 FROM imported_horse_results GROUP BY source,track,race_date,race_number)').fetchone()[0]
        invalid = conn.execute('''SELECT COUNT(*) FROM (
            SELECT track,race_date,race_number FROM imported_horse_results
            GROUP BY source,track,race_date,race_number HAVING SUM(won)!=1 OR COUNT(*)<2)''').fetchone()[0]
        return {'horses': horses, 'races': races, 'invalid_races': invalid, 'database': str(db_path)}


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description='Offline importer for OaklawnTabNet horse racing results (no web fetching)')
    parser.add_argument('--date', help='YYYY-MM-DD race date of the saved page (used with --local-html)')
    parser.add_argument('--local-html', metavar='FILE', help='Parse a locally saved Oaklawn results page (requires --date)')
    parser.add_argument('--db', default=DB_DEFAULT, help='SQLite database location')
    parser.add_argument('--export', help='Export saved results to a CSV path')
    parser.add_argument('--import-licensed-csv', metavar='CSV', help='Import provider-authorized results CSV')
    parser.add_argument('--stats', action='store_true', help='Print database statistics')
    args = parser.parse_args(argv)
    try:
        if bool(args.local_html) != bool(args.date):
            parser.error('--local-html and --date must be used together')
        if args.local_html:
            date.fromisoformat(args.date)
            html = Path(args.local_html).read_bytes()
            source_url = BASE + RESULT_PATH + args.date
            rows = parse_oaklawn_html(html, args.date, source_url)
            n = save_results(rows, args.db)
            print(f'Saved {n} runners for {args.date}')
        if args.import_licensed_csv:
            n = import_licensed_csv(args.import_licensed_csv, args.db)
            print(f'Imported {n} licensed CSV result rows')
        if args.export:
            n = export_results(args.db, args.export)
            print(f'Exported {n} rows to {args.export}')
        if args.stats or not any([args.local_html, args.import_licensed_csv, args.export]):
            print('Database diagnostics:', diagnostics(args.db))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(status=2, message=f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
