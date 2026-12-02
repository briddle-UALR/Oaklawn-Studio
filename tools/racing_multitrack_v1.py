#!/usr/bin/env python3
"""Multi-track results archive: track registry, local racing dates, horse identity, imports.

Additive tables in data/oaklawn_public.sqlite3:
  tracks              code, name, IANA time zone, aliases
  results_sources     every imported file: sha256, stored copy, declared source and permission
  results_races       one row per race from authorized local files (race_key TRACK:YYYY-MM-DD:N)
  results_entries     one row per horse entry in those races
  horses              resolved horse identities (registration id, or name + foaling year + sex)
  horse_entry_links   entry -> horse links for imported entries, with method and evidence

Identity rule: horses are never merged on name alone. An entry links to a horse only by
registration id, or by registered name + country + foaling year + sex all agreeing. Anything
weaker is stored as CANDIDATE or UNRESOLVED with horse_id NULL and evidence for review.

Imports accept only locally supplied files in manifest/import_templates/results_import_template.csv
format (plus optional identity/race columns). Nothing here makes a network request. Races
already imported from another file are never overwritten: identical
content is skipped, different content is reported as a conflict and not imported.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'data' / 'racing_results_v1' / 'sources'

# Equibase track codes. Time zone is the track's own (Ellis Park is in Central-time Kentucky).
TRACKS = {
    'OP': ('Oaklawn Park', 'America/Chicago'),
    'CD': ('Churchill Downs', 'America/New_York'),
    'KEE': ('Keeneland', 'America/New_York'),
    'FG': ('Fair Grounds', 'America/Chicago'),
    'RP': ('Remington Park', 'America/Chicago'),
    'ELP': ('Ellis Park', 'America/Chicago'),
    'TP': ('Turfway Park', 'America/New_York'),
    'KD': ('Kentucky Downs', 'America/Chicago'),
    'LS': ('Lone Star Park', 'America/Chicago'),
    'HOU': ('Sam Houston', 'America/Chicago'),
    'LAD': ('Louisiana Downs', 'America/Chicago'),
    'DED': ('Delta Downs', 'America/Chicago'),
    'EVD': ('Evangeline Downs', 'America/Chicago'),
    'PRM': ('Prairie Meadows', 'America/Chicago'),
    'CBY': ('Canterbury Park', 'America/Chicago'),
    'HAW': ('Hawthorne', 'America/Chicago'),
    'IND': ('Horseshoe Indianapolis', 'America/New_York'),
    'GP': ('Gulfstream Park', 'America/New_York'),
    'TAM': ('Tampa Bay Downs', 'America/New_York'),
    'AQU': ('Aqueduct', 'America/New_York'),
    'BEL': ('Belmont Park', 'America/New_York'),
    'SAR': ('Saratoga', 'America/New_York'),
    'LRL': ('Laurel Park', 'America/New_York'),
    'PIM': ('Pimlico', 'America/New_York'),
    'SA': ('Santa Anita', 'America/Los_Angeles'),
    'DMR': ('Del Mar', 'America/Los_Angeles'),
}

TABLES_SQL = '''
CREATE TABLE IF NOT EXISTS tracks (
    track_code TEXT PRIMARY KEY, name TEXT NOT NULL, timezone TEXT NOT NULL, aliases_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results_sources (
    source_sha256 TEXT PRIMARY KEY, original_filename TEXT NOT NULL, stored_path TEXT NOT NULL,
    source_name TEXT NOT NULL, permission_note TEXT NOT NULL, imported_utc TEXT NOT NULL,
    races INTEGER NOT NULL, entries INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS results_races (
    race_key TEXT PRIMARY KEY, track_code TEXT NOT NULL REFERENCES tracks(track_code),
    race_date TEXT NOT NULL, race_number INTEGER NOT NULL, post_time_local TEXT,
    distance_furlongs REAL, surface TEXT, source_sha256 TEXT NOT NULL REFERENCES results_sources(source_sha256),
    source_url TEXT, UNIQUE (track_code, race_date, race_number));
CREATE TABLE IF NOT EXISTS horses (
    horse_id INTEGER PRIMARY KEY AUTOINCREMENT, registered_name TEXT NOT NULL, name_key TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT '', foaling_year INTEGER, sex TEXT, registration_id TEXT UNIQUE,
    created_utc TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS horses_name_lookup ON horses (name_key, country, foaling_year, sex);
CREATE TABLE IF NOT EXISTS results_entries (
    race_key TEXT NOT NULL REFERENCES results_races(race_key), entry_key TEXT NOT NULL, horse TEXT NOT NULL,
    horse_id INTEGER REFERENCES horses(horse_id), runner_status TEXT NOT NULL CHECK (runner_status IN ('STARTER','NON_RUNNER')),
    finish_position INTEGER, dead_heat INTEGER, program_number TEXT, post_position TEXT, jockey TEXT, trainer TEXT,
    odds_raw TEXT, country TEXT, foaling_year INTEGER, sex TEXT, registration_id TEXT, original_row_json TEXT NOT NULL,
    PRIMARY KEY (race_key, entry_key),
    CHECK ((runner_status='STARTER' AND finish_position IS NOT NULL) OR (runner_status='NON_RUNNER' AND finish_position IS NULL)));
CREATE TABLE IF NOT EXISTS horse_entry_links (
    source_table TEXT NOT NULL, race_key TEXT NOT NULL, entry_key TEXT NOT NULL,
    horse_id INTEGER REFERENCES horses(horse_id), status TEXT NOT NULL CHECK (status IN ('LINKED','CANDIDATE','UNRESOLVED')),
    method TEXT NOT NULL, evidence_json TEXT NOT NULL, created_utc TEXT NOT NULL,
    PRIMARY KEY (source_table, race_key, entry_key));
'''
RESULT_FIELDS = ('race_date', 'track', 'race_number', 'horse', 'runner_status', 'finish_position',
                 'source_name', 'permission_note')
SEXES = {'C': 'C', 'COLT': 'C', 'F': 'F', 'FILLY': 'F', 'G': 'G', 'GELDING': 'G', 'H': 'H', 'HORSE': 'H',
         'M': 'M', 'MARE': 'M', 'R': 'R', 'RIDGLING': 'R'}


class ImportRefused(ValueError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ---------------------------------------------------------------- tracks and dates

def _alias(text) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text or '').casefold())


ALIASES = {}
for _code, (_name, _tz) in TRACKS.items():
    for _a in (_code, _name):
        ALIASES[_alias(_a)] = _code


def add_track(code: str, name: str, timezone: str = '') -> str:
    """Register a track a licensed dataset names by its own code (e.g. Equibase's 126 codes).
    Existing codes and aliases are never changed. timezone '' means not known; such tracks
    have no known time zone."""
    code = str(code).strip().upper()
    if not re.fullmatch(r'[A-Z0-9]{1,4}', code):
        raise ValueError(f'invalid track code {code!r}')
    if code not in TRACKS:
        TRACKS[code] = (str(name).strip() or code, timezone)
        for a in (code, TRACKS[code][0]):
            ALIASES.setdefault(_alias(a), code)
    return code


def normalize_track(value) -> str:
    """'Churchill Downs', 'Churchill-Downs', 'cd' -> 'CD'. Unknown -> ValueError (never guessed)."""
    code = ALIASES.get(_alias(value))
    if not code:
        raise ValueError(f'Unknown track {value!r}; add it to racing_multitrack_v1.TRACKS first')
    return code


def track_zone(code: str) -> ZoneInfo:
    tz = TRACKS[normalize_track(code)][1]
    if not tz:
        raise ValueError(f'time zone of track {code!r} is not known')
    return ZoneInfo(tz)




def race_key(track: str, race_date: str, race_number) -> str:
    return f'{normalize_track(track)}:{date.fromisoformat(race_date).isoformat()}:{int(race_number)}'


def ensure_schema(conn) -> None:
    for statement in TABLES_SQL.split(';'):
        if statement.strip():
            conn.execute(statement)
    for code, (name, tz) in TRACKS.items():
        conn.execute('INSERT OR IGNORE INTO tracks (track_code, name, timezone, aliases_json) VALUES (?,?,?,?)',
                     (code, name, tz, json.dumps(sorted({code, name}))))


# ---------------------------------------------------------------- horse identity

COUNTRY_RE = re.compile(r'\s*\(([A-Z]{2,3})\)\s*$')


def split_country(name: str) -> tuple[str, str]:
    """'Hello Dolly (IRE)' -> ('Hello Dolly', 'IRE'). US-bred names carry no suffix."""
    m = COUNTRY_RE.search(str(name or ''))
    return (str(name)[:m.start()].strip(), m.group(1)) if m else (str(name or '').strip(), '')


def name_key(name: str) -> str:
    base, _ = split_country(name)
    return re.sub(r'\s+', ' ', re.sub(r"[^a-z0-9 ]+", '', base.casefold().replace('-', ' '))).strip()


def _sex(value) -> str:
    return SEXES.get(str(value or '').strip().upper(), '')


def resolve_horse(conn, name: str, *, country: str = '', foaling_year=None, sex: str = '',
                  registration_id: str = '') -> tuple[int | None, str, str, dict]:
    """(horse_id, status, method, evidence). Creates a horse only from a reliable identity."""
    base, suffix = split_country(name)
    country = (country or suffix or '').upper()
    key, sex = name_key(base), _sex(sex)
    year = int(foaling_year) if str(foaling_year or '').strip().isdigit() else None
    reg = str(registration_id or '').strip()
    evidence = {'name_key': key, 'country': country, 'foaling_year': year, 'sex': sex, 'registration_id': reg}
    if reg:
        row = conn.execute('SELECT horse_id, name_key, foaling_year, sex FROM horses WHERE registration_id=?', (reg,)).fetchone()
        if row:
            if row[1] != key or (year and row[2] and row[2] != year):
                return None, 'UNRESOLVED', 'REGISTRATION_ID_DISAGREES', dict(evidence, existing_horse_id=row[0])
            if sex and row[3] and row[3] != sex:
                # Sex is recorded as of each race and legitimately changes (gelded C->G, age C->H, F->M);
                # same registration id, name and foaling year is the same horse. Kept as evidence.
                evidence = dict(evidence, sex_changed_from=row[3])
            return row[0], 'LINKED', 'REGISTRATION_ID', evidence
    if year and sex:
        rows = conn.execute('SELECT horse_id, registration_id FROM horses WHERE name_key=? AND country=? AND foaling_year=? AND sex=?',
                            (key, country, year, sex)).fetchall()
        if len(rows) > 1:
            return None, 'UNRESOLVED', 'AMBIGUOUS_NAME_YEAR_SEX', dict(evidence, candidates=[r[0] for r in rows])
        if rows and (not reg or not rows[0][1]):
            if reg:
                conn.execute('UPDATE horses SET registration_id=? WHERE horse_id=?', (reg, rows[0][0]))
            return rows[0][0], 'LINKED', 'NAME_COUNTRY_YEAR_SEX', evidence
        if rows:   # same name/year/sex but a different registration id: two horses, never merged
            return None, 'UNRESOLVED', 'REGISTRATION_ID_DISAGREES', dict(evidence, existing_horse_id=rows[0][0])
    if reg or (year and sex):
        cur = conn.execute('INSERT INTO horses (registered_name, name_key, country, foaling_year, sex, registration_id, created_utc) '
                           'VALUES (?,?,?,?,?,?,?)', (base, key, country, year, sex or None, reg or None, now()))
        return cur.lastrowid, 'LINKED', 'NEW_' + ('REGISTRATION_ID' if reg else 'NAME_COUNTRY_YEAR_SEX'), evidence
    # Name (and maybe year) only: list possible matches for a person to review; never merge.
    sql, args = 'SELECT horse_id FROM horses WHERE name_key=? AND country=?', [key, country]
    if year:
        sql, args = sql + ' AND foaling_year=?', args + [year]
    candidates = [r[0] for r in conn.execute(sql, args)]
    if candidates:
        return None, 'CANDIDATE', 'NAME_ONLY_NEEDS_REVIEW', dict(evidence, candidates=candidates)
    return None, 'UNRESOLVED', 'INSUFFICIENT_IDENTIFIERS', evidence


def link_entry(conn, source_table: str, rkey: str, entry_key: str, resolved) -> None:
    horse_id, status, method, evidence = resolved
    conn.execute('INSERT OR IGNORE INTO horse_entry_links VALUES (?,?,?,?,?,?,?,?)',
                 (source_table, rkey, entry_key, horse_id, status, method, json.dumps(evidence), now()))




# ---------------------------------------------------------------- authorized local imports

def _rows(data: bytes) -> tuple[list[str], list[dict]]:
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    return list(reader.fieldnames or []), list(reader)


def validate_results(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows by race_key after strict checks; raises ImportRefused with the first problem."""
    races = defaultdict(list)
    for i, r in enumerate(rows, 2):
        r = {k: (v or '').strip() for k, v in r.items() if k}
        if any(not r.get(f) for f in ('race_date', 'track', 'race_number', 'horse', 'runner_status', 'source_name', 'permission_note')):
            raise ImportRefused(f'line {i}: missing required value (date, track, race, horse, status, source_name, permission_note)')
        try:
            key = race_key(r['track'], r['race_date'], r['race_number'])
        except ValueError as exc:
            raise ImportRefused(f'line {i}: {exc}')
        status = {'STARTER': 'STARTER', 'NON_RUNNER': 'NON_RUNNER', 'SCRATCHED': 'NON_RUNNER', 'SCR': 'NON_RUNNER'}.get(r['runner_status'].upper())
        if not status:
            raise ImportRefused(f'line {i}: runner_status must be STARTER or NON_RUNNER/SCRATCHED')
        if status == 'STARTER' and not r.get('finish_position', '').isdigit():
            raise ImportRefused(f'line {i}: starter without a finishing position')
        if status == 'NON_RUNNER' and r.get('finish_position'):
            raise ImportRefused(f'line {i}: non-runner with a finishing position')
        races[key].append(dict(r, runner_status=status))
    for key, items in races.items():
        names = [name_key(r['horse']) + '|' + split_country(r['horse'])[1] for r in items]
        if len(set(names)) != len(names):
            raise ImportRefused(f'{key}: the same horse is listed twice')
        places = sorted(int(r['finish_position']) for r in items if r['runner_status'] == 'STARTER')
        winners = [r for r in items if r['runner_status'] == 'STARTER' and int(r['finish_position']) == 1]
        dead_heat_win = len(winners) > 1 and all(r.get('dead_heat') == '1' for r in winners)
        if len(places) < 2 or not (len(winners) == 1 or dead_heat_win) or any(p != 1 + sum(q < p for q in places) for p in places):
            raise ImportRefused(f'{key}: needs 2+ starters, one winner (or a declared dead heat) and places 1..N (ties only as dead heats)')
        counts = Counter(places)
        for r in items:
            if r['runner_status'] == 'STARTER':
                tied = counts[int(r['finish_position'])] > 1
                if r.get('dead_heat') not in (None, '') and (r['dead_heat'] == '1') != tied:
                    raise ImportRefused(f'{key}: dead_heat flag disagrees with finishing positions for {r["horse"]}')
    return dict(races)


def _entry_signature(r: dict) -> tuple:
    starter = r['runner_status'] == 'STARTER'
    return (name_key(r['horse']) + '|' + split_country(r['horse'])[1], r['runner_status'],
            int(r['finish_position']) if starter else None)


def import_results(conn, data: bytes, filename: str, *, store: Path = STORE, root: Path = ROOT) -> dict:
    """Import one authorized results CSV. Caller commits (and backs up the DB first)."""
    header, rows = _rows(data)
    missing = [f for f in RESULT_FIELDS if f not in header]
    if missing:
        raise ImportRefused(f'missing columns {missing}; use manifest/import_templates/results_import_template.csv')
    if not rows:
        raise ImportRefused('file has no rows')
    races = validate_results(rows)
    ensure_schema(conn)
    sha = hashlib.sha256(data).hexdigest()
    report = {'source_sha256': sha, 'new_races': [], 'duplicates': [], 'conflicts': []}
    for key, items in races.items():
        stored = conn.execute('SELECT source_sha256 FROM results_races WHERE race_key=?', (key,)).fetchone()
        if stored:
            have = Counter(conn.execute("SELECT entry_key, runner_status, finish_position FROM results_entries WHERE race_key=?", (key,)).fetchall())
            if have == Counter(_entry_signature(r) for r in items):
                report['duplicates'].append(key)
            else:
                report['conflicts'].append(f'{key}: stored from another file with different results; not overwritten')
            continue
        report['new_races'].append(key)
    if not report['new_races']:
        return report
    store.mkdir(parents=True, exist_ok=True)
    dest = store / f'{sha[:16]}_{re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[-80:]}'
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
        raise ImportRefused(f'{dest.name} exists with different content')
    if not dest.exists():
        dest.write_bytes(data)
    try:
        stored_path = dest.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        stored_path = str(dest)
    first = races[report['new_races'][0]][0]
    new_entries = sum(len(races[k]) for k in report['new_races'])
    conn.execute('INSERT OR IGNORE INTO results_sources VALUES (?,?,?,?,?,?,?,?)',
                 (sha, Path(filename).name, stored_path, first['source_name'], first['permission_note'], now(),
                  len(report['new_races']), new_entries))
    for key in report['new_races']:
        items = races[key]
        track, rdate, number = key.split(':')
        r0 = items[0]
        dist = r0.get('distance_furlongs') or None
        conn.execute('INSERT INTO results_races VALUES (?,?,?,?,?,?,?,?,?)',
                     (key, track, rdate, int(number), r0.get('post_time_local') or None,
                      float(dist) if dist else None, r0.get('surface') or None, sha, r0.get('source_url') or None))
        for r in items:
            starter = r['runner_status'] == 'STARTER'
            ekey = _entry_signature(r)[0]
            res = resolve_horse(conn, r['horse'], country=r.get('country', ''), foaling_year=r.get('foaling_year'),
                                sex=r.get('sex', ''), registration_id=r.get('registration_id', ''))
            conn.execute('INSERT INTO results_entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                         (key, ekey, r['horse'], res[0], r['runner_status'],
                          int(r['finish_position']) if starter else None,
                          (1 if r.get('dead_heat') == '1' else 0) if starter else None,
                          r.get('program_number'), r.get('post_position'), r.get('jockey'), r.get('trainer'),
                          r.get('odds'), res[3]['country'], res[3]['foaling_year'], res[3]['sex'] or None,
                          res[3]['registration_id'] or None, json.dumps(r, sort_keys=True)))
            link_entry(conn, 'results_entries', key, ekey, res)
    return report


def history_key(horse_id, source_table: str, rkey: str, entry_key: str) -> str:
    """Grouping key for cross-track horse history: a resolved horse, or the single entry
    itself (so unresolved entries never share history by name)."""
    return f'H{horse_id}' if horse_id else f'E:{source_table}:{rkey}:{entry_key}'


def init_database(db: Path, backups: Path = ROOT / 'backups' / 'multitrack') -> dict:
    """Back up, then add the multi-track and verification tables.
    Additive only: existing tables and rows are not changed."""
    import racing_verification_v1 as rv
    from contextlib import closing
    import protected_write_guard_v1 as _pwg      # Phase 2D: refused before the backup or any open
    _pwg.assert_writable(db, action='Multi-track initialization')
    backups.mkdir(parents=True, exist_ok=True)
    dest = backups / f'{db.stem}_before_multitrack_init_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.sqlite3'
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=rw', uri=True, timeout=30)) as conn:
        with closing(sqlite3.connect(dest)) as b:
            conn.backup(b)
            if b.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('backup failed integrity_check')
        before = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for (t,) in
                  conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        conn.execute('BEGIN IMMEDIATE')
        try:
            ensure_schema(conn)
            rv.ensure_schema(conn)
            for t, n in before.items():
                if conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] != n and t not in ('tracks', 'horse_entry_links', 'horses'):
                    raise RuntimeError(f'{t} row count changed; rolled back')
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or conn.execute('PRAGMA foreign_key_check').fetchall():
                raise RuntimeError('integrity or foreign key check failed; rolled back')
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return {'backup': str(dest)}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Add multi-track + verification tables (backup first).')
    ap.add_argument('--db', required=True)
    ap.add_argument('--init', action='store_true', required=True)
    a = ap.parse_args()
    db = Path(a.db)
    print(json.dumps(init_database(db if db.is_absolute() else ROOT / db), indent=2))
