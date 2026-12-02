#!/usr/bin/env python3
"""Independent verification of archived results against manually supplied official charts.

A person uploads a chart they obtained themselves (Equibase GPS chart PDF, its staging CSV,
a results CSV in manifest/import_templates/results_import_template.csv format, or the same
rows as JSON). Each chart race is compared with the stored result (results_races from tools/racing_multitrack_v1.py) on horse names, finishing positions,
scratches and dead heats. The race key carries the track and local racing date.

Statuses (race_verification.status; a race with no row is UNVERIFIED):
  UNVERIFIED                no usable chart yet (a chart covering only part of the field
                            is recorded as INCOMPLETE and leaves the race UNVERIFIED)
  MATCHED_PENDING_APPROVAL  a full chart agrees on every compared field
  APPROVED                  a named reviewer explicitly approved a matched race for training
  CONFLICT                  some chart disagrees (an approved race that later conflicts loses approval)
  REJECTED                  a reviewer rejected the archived result

Tables written (all additive, in the same SQLite file): verification_sources,
verification_chart_rows, verification_comparisons, race_verification, verification_events.
Original results are read-only. Uploaded files are kept byte-for-byte.
Approval requires an independent chart and an explicit decision by a named reviewer.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import racing_multitrack_v1 as mt

STORE = ROOT / 'data' / 'oaklawn_public' / 'verification_v1' / 'sources'
STATUSES = ('UNVERIFIED', 'MATCHED_PENDING_APPROVAL', 'APPROVED', 'CONFLICT', 'REJECTED')
SOURCE_TYPES = {
    'EQUIBASE_CHART': 'Equibase chart saved manually',
    'TRACK_OFFICIAL': 'Track official results / steward chart',
    'LICENSED_PROVIDER': 'Licensed data provider export',
    'OTHER_OFFICIAL': 'Other official source (describe in notes)',
}
TABLES_SQL = '''
CREATE TABLE IF NOT EXISTS verification_sources (
    source_sha256 TEXT PRIMARY KEY, original_filename TEXT NOT NULL, stored_path TEXT NOT NULL,
    format TEXT NOT NULL, source_type TEXT NOT NULL, description TEXT NOT NULL, uploaded_by TEXT NOT NULL,
    uploaded_utc TEXT NOT NULL, races INTEGER NOT NULL, rows INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS verification_chart_rows (
    source_sha256 TEXT NOT NULL REFERENCES verification_sources(source_sha256), race_key TEXT NOT NULL,
    entry_key TEXT NOT NULL, horse TEXT NOT NULL, runner_status TEXT NOT NULL, finish_position INTEGER,
    dead_heat INTEGER, program_number TEXT, original_row_json TEXT NOT NULL,
    PRIMARY KEY (source_sha256, race_key, entry_key));
CREATE TABLE IF NOT EXISTS verification_comparisons (
    comparison_id INTEGER PRIMARY KEY AUTOINCREMENT, race_key TEXT NOT NULL,
    source_sha256 TEXT NOT NULL REFERENCES verification_sources(source_sha256),
    outcome TEXT NOT NULL CHECK (outcome IN ('MATCH','CONFLICT','INCOMPLETE','NOT_IN_ARCHIVE')),
    differences_json TEXT NOT NULL, compared_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS race_verification (
    race_key TEXT PRIMARY KEY, status TEXT NOT NULL CHECK (status IN
        ('UNVERIFIED','MATCHED_PENDING_APPROVAL','APPROVED','CONFLICT','REJECTED')),
    updated_utc TEXT NOT NULL, approved_by TEXT, approved_utc TEXT, approval_sources_json TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS verification_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, race_key TEXT, event TEXT NOT NULL,
    from_status TEXT, to_status TEXT, source_sha256 TEXT, actor TEXT NOT NULL, note TEXT, created_utc TEXT NOT NULL);
'''


class ChartRefused(ValueError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def ensure_schema(conn) -> None:
    for statement in TABLES_SQL.split(';'):
        if statement.strip():
            conn.execute(statement)


def has_table(conn, name: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone())


def entry_key(horse: str) -> str:
    """Name used to pair the same runner in two sources: country suffix, case, punctuation dropped."""
    return mt.name_key(horse)


# ---------------------------------------------------------------- reading charts

def _norm_rows(rows: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(rows, 1):
        r = {str(k).strip(): ('' if v is None else str(v).strip()) for k, v in r.items() if k}
        if not all(r.get(f) for f in ('race_date', 'track', 'race_number', 'horse', 'runner_status')):
            raise ChartRefused(f'row {i}: needs race_date, track, race_number, horse and runner_status')
        try:
            key = mt.race_key(r['track'], r['race_date'], r['race_number'])
        except ValueError as exc:
            raise ChartRefused(f'row {i}: {exc}')
        status = {'STARTER': 'STARTER', 'NON_RUNNER': 'NON_RUNNER', 'SCRATCHED': 'NON_RUNNER', 'SCR': 'NON_RUNNER'}.get(r['runner_status'].upper())
        if not status:
            raise ChartRefused(f'row {i}: runner_status must be STARTER or NON_RUNNER/SCRATCHED')
        pos = r.get('finish_position', '')
        if status == 'STARTER' and not pos.isdigit():
            raise ChartRefused(f'row {i}: starter {r["horse"]} has no finishing position')
        if status == 'NON_RUNNER' and pos:
            raise ChartRefused(f'row {i}: scratched {r["horse"]} has a finishing position')
        dh = r.get('dead_heat', '')
        out.append({'race_key': key, 'entry_key': entry_key(r['horse']), 'horse': r['horse'], 'runner_status': status,
                    'finish_position': int(pos) if status == 'STARTER' else None,
                    'dead_heat': (int(dh == '1') if dh in ('0', '1') else None) if status == 'STARTER' else None,
                    'program_number': r.get('program_number', ''), 'raw': r})
    seen = Counter((r['race_key'], r['entry_key']) for r in out)
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        raise ChartRefused(f'{dupes[0][0]}: horse {dupes[0][1]!r} listed twice')
    return out


def read_chart(data: bytes, filename: str, root: Path = ROOT) -> tuple[str, list[dict]]:
    """(format, normalized rows). PDFs go through the Equibase GPS chart parser."""
    ext = Path(filename).suffix.lower()
    if ext == '.pdf' or data[:5] == b'%PDF-':
        from equibase_gps_chart_v1 import parse_chart, ChartParseError
        try:
            return 'EQUIBASE_GPS_PDF', _norm_rows(parse_chart(data))
        except ChartParseError as exc:
            raise ChartRefused(str(exc)) from exc
    if ext == '.json':
        try:
            obj = json.loads(data.decode('utf-8-sig'))
        except (UnicodeError, ValueError) as exc:
            raise ChartRefused(f'unreadable JSON: {exc}')
        rows = obj.get('rows') if isinstance(obj, dict) else obj
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            raise ChartRefused('JSON must be a list of row objects (or {"rows": [...]})')
        return 'RESULTS_JSON', _norm_rows(rows)
    if ext in ('.csv', '.txt'):
        try:
            reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
            rows = list(reader)
        except (UnicodeError, csv.Error) as exc:
            raise ChartRefused(f'unreadable CSV: {exc}')
        if not rows:
            raise ChartRefused('CSV has no rows')
        fmt = 'EQUIBASE_CHART_CSV' if 'horse_final_time' in (reader.fieldnames or []) else 'RESULTS_TEMPLATE_CSV'
        return fmt, _norm_rows(rows)
    raise ChartRefused('Supported formats: Equibase chart PDF, results CSV, chart staging CSV, JSON')


# ---------------------------------------------------------------- comparing

def archived_rows(conn, key: str) -> list[dict] | None:
    """The stored result for a race key, from the multi-track tables."""
    if has_table(conn, 'results_races') and conn.execute('SELECT 1 FROM results_races WHERE race_key=?', (key,)).fetchone():
        rows = conn.execute('SELECT horse, runner_status, finish_position, dead_heat FROM results_entries WHERE race_key=?', (key,))
    else:
        return None
    return [{'entry_key': entry_key(h), 'horse': h, 'runner_status': s, 'finish_position': p, 'dead_heat': d}
            for h, s, p, d in rows.fetchall()]


def archived_source_hashes(conn, key: str) -> set[str]:
    """SHA-256 of every document the archived result for this race was built from."""
    out = set()
    if has_table(conn, 'results_races'):
        out |= {r[0] for r in conn.execute('SELECT source_sha256 FROM results_races WHERE race_key=?', (key,))}
        for (raw,) in conn.execute('SELECT original_row_json FROM results_entries WHERE race_key=?', (key,)):
            original = json.loads(raw).get('source_sha256')
            if original:
                out.add(original)
    return out


def compare_race(archive: list[dict], chart: list[dict]) -> tuple[str, list[dict]]:
    """('MATCH'|'CONFLICT'|'INCOMPLETE', differences)."""
    a = {r['entry_key']: r for r in archive}
    c = {r['entry_key']: r for r in chart}
    diffs = []

    def add(kind, key, archive_value, chart_value):
        horse = (a.get(key) or c.get(key))['horse']
        diffs.append({'type': kind, 'horse': horse, 'archive': archive_value, 'chart': chart_value})

    chart_places = Counter(r['finish_position'] for r in chart if r['runner_status'] == 'STARTER')
    for key in sorted(set(a) | set(c)):
        x, y = a.get(key), c.get(key)
        if y is None:
            add('MISSING_FROM_CHART', key, x['runner_status'], None)
        elif x is None:
            add('NOT_IN_ARCHIVE', key, None, y['runner_status'])
        elif x['runner_status'] != y['runner_status']:
            add('SCRATCH_MISMATCH', key, x['runner_status'], y['runner_status'])
        elif x['runner_status'] == 'STARTER':
            if x['finish_position'] != y['finish_position']:
                add('FINISH_MISMATCH', key, x['finish_position'], y['finish_position'])
            # A chart without a dead_heat column still shows ties as equal positions.
            chart_dh = y['dead_heat'] if y['dead_heat'] is not None else int(chart_places[y['finish_position']] > 1)
            if int(x['dead_heat'] or 0) != chart_dh:
                add('DEAD_HEAT_MISMATCH', key, int(x['dead_heat'] or 0), chart_dh)
    if not diffs:
        return 'MATCH', diffs
    # Top-N excerpt: the chart lists only the leading finishers and agrees on all of them.
    starters_c = sorted(r['finish_position'] for r in chart if r['runner_status'] == 'STARTER')
    only_missing = all(d['type'] == 'MISSING_FROM_CHART' for d in diffs)
    if only_missing and starters_c == list(range(1, len(starters_c) + 1)) and \
            all(a[k]['runner_status'] == 'NON_RUNNER' or a[k]['finish_position'] > len(starters_c)
                for k in a if k not in c):
        return 'INCOMPLETE', diffs
    return 'CONFLICT', diffs


# ---------------------------------------------------------------- status bookkeeping

def current_status(conn, key: str) -> str:
    row = conn.execute('SELECT status FROM race_verification WHERE race_key=?', (key,)).fetchone()
    return row[0] if row else 'UNVERIFIED'


def _event(conn, key, event, before, after, sha, actor, note=''):
    conn.execute('INSERT INTO verification_events (race_key, event, from_status, to_status, source_sha256, actor, note, created_utc) '
                 'VALUES (?,?,?,?,?,?,?,?)', (key, event, before, after, sha, actor, note, now()))


def _set_status(conn, key, status, *, approved_by=None, approved_utc=None, sources=None, note=None):
    conn.execute('''INSERT INTO race_verification (race_key, status, updated_utc, approved_by, approved_utc, approval_sources_json, note)
                    VALUES (?,?,?,?,?,?,?) ON CONFLICT(race_key) DO UPDATE SET status=excluded.status,
                    updated_utc=excluded.updated_utc, approved_by=excluded.approved_by, approved_utc=excluded.approved_utc,
                    approval_sources_json=excluded.approval_sources_json, note=excluded.note''',
                 (key, status, now(), approved_by, approved_utc, json.dumps(sources) if sources is not None else None, note))


def latest_outcomes(conn, key: str) -> dict[str, str]:
    """Latest comparison outcome per chart source for one race."""
    rows = conn.execute('''SELECT source_sha256, outcome FROM verification_comparisons WHERE comparison_id IN
                           (SELECT MAX(comparison_id) FROM verification_comparisons WHERE race_key=? GROUP BY source_sha256)''', (key,))
    return dict(rows.fetchall())


def derive_status(before: str, outcomes: dict[str, str]) -> str:
    """Status after a comparison. Approval and rejection are decisions a person made: a new
    matching chart never removes them, but any conflicting chart moves the race to CONFLICT."""
    values = set(outcomes.values())
    if before == 'REJECTED':
        return 'REJECTED'
    if 'CONFLICT' in values:
        return 'CONFLICT'
    if before == 'APPROVED':
        return 'APPROVED'
    if 'MATCH' in values:
        return 'MATCHED_PENDING_APPROVAL'
    return 'UNVERIFIED'


def submit_chart(conn, data: bytes, filename: str, *, source_type: str, description: str, uploaded_by: str,
                 root: Path | None = None, store: Path | None = None) -> dict:
    """Store a chart, compare every race in it, update statuses. Caller commits."""
    root, store = root or ROOT, store or STORE
    if source_type not in SOURCE_TYPES:
        raise ChartRefused('choose a source type')
    if not description.strip() or not uploaded_by.strip():
        raise ChartRefused('describe where the chart came from and give your name')
    sha = hashlib.sha256(data).hexdigest()
    fmt, rows = read_chart(data, filename, root)
    # The document an archived result was built from cannot also be its verification.
    chart_ids = {sha} | {r['raw'].get('source_sha256') for r in rows if r['raw'].get('source_sha256')}
    for key in sorted({r['race_key'] for r in rows}):
        same = chart_ids & archived_source_hashes(conn, key)
        if same:
            raise ChartRefused(f'{key} was archived from this same document ({sorted(same)[0][:16]}…); '
                               'it needs a chart from a different source')
    ensure_schema(conn)
    known = conn.execute('SELECT 1 FROM verification_sources WHERE source_sha256=?', (sha,)).fetchone()
    if not known:
        import protected_write_guard_v1 as _pwg  # Phase 2D: never store a chart inside protected data
        _pwg.assert_writable(store, action='Storing an uploaded chart')
        store.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(filename).name)[-80:]
        dest = store / f'{sha[:16]}_{safe}'
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise ChartRefused(f'{dest.name} exists with different content')
        if not dest.exists():
            dest.write_bytes(data)
        try:
            stored = dest.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            stored = str(dest)
        by_race = {r['race_key'] for r in rows}
        conn.execute('INSERT INTO verification_sources VALUES (?,?,?,?,?,?,?,?,?,?)',
                     (sha, Path(filename).name, stored, fmt, source_type, description.strip(), uploaded_by.strip(),
                      now(), len(by_race), len(rows)))
        for r in rows:
            conn.execute('INSERT INTO verification_chart_rows VALUES (?,?,?,?,?,?,?,?,?)',
                         (sha, r['race_key'], r['entry_key'], r['horse'], r['runner_status'], r['finish_position'],
                          r['dead_heat'], r['program_number'], json.dumps(r['raw'], sort_keys=True)))
        _event(conn, None, 'CHART_UPLOADED', None, None, sha, uploaded_by.strip(), f'{fmt}: {Path(filename).name}')
    report = {'source_sha256': sha, 'format': fmt, 'duplicate_upload': bool(known), 'races': []}
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['race_key']].append(r)
    for key in sorted(grouped):
        archive = archived_rows(conn, key)
        if archive is None:
            outcome, diffs = 'NOT_IN_ARCHIVE', [{'type': 'RACE_NOT_IN_ARCHIVE'}]
        else:
            outcome, diffs = compare_race(archive, grouped[key])
        conn.execute('INSERT INTO verification_comparisons (race_key, source_sha256, outcome, differences_json, compared_utc) '
                     'VALUES (?,?,?,?,?)', (key, sha, outcome, json.dumps(diffs), now()))
        before = current_status(conn, key)
        after = before if archive is None else derive_status(before, latest_outcomes(conn, key))
        if after != before or (archive is not None and not conn.execute('SELECT 1 FROM race_verification WHERE race_key=?', (key,)).fetchone()):
            row = conn.execute('SELECT approved_by, approved_utc, approval_sources_json FROM race_verification WHERE race_key=?', (key,)).fetchone()
            keep = after == 'APPROVED'
            _set_status(conn, key, after, approved_by=row[0] if keep and row else None,
                        approved_utc=row[1] if keep and row else None,
                        sources=json.loads(row[2]) if keep and row and row[2] else None)
        _event(conn, key, f'COMPARED_{outcome}', before, after, sha, uploaded_by.strip(),
               f'{len(diffs)} difference(s)' if diffs and outcome != 'NOT_IN_ARCHIVE' else '')
        report['races'].append({'race_key': key, 'outcome': outcome, 'status': after, 'differences': diffs})
    return report


def approve(conn, key: str, reviewer: str, note: str = '', *, confirmed: bool = False) -> None:
    """Explicit, named approval of a matched race for training. Caller commits."""
    if not confirmed:
        raise ChartRefused('approval must be confirmed explicitly')
    if not reviewer.strip():
        raise ChartRefused('reviewer name is required')
    ensure_schema(conn)
    if archived_rows(conn, key) is None:
        raise ChartRefused(f'{key} is not in the archive')
    before = current_status(conn, key)
    if before != 'MATCHED_PENDING_APPROVAL':
        raise ChartRefused(f'{key} is {before}; only MATCHED_PENDING_APPROVAL races can be approved')
    sources = sorted(s for s, o in latest_outcomes(conn, key).items() if o == 'MATCH')
    _set_status(conn, key, 'APPROVED', approved_by=reviewer.strip(), approved_utc=now(), sources=sources, note=note.strip() or None)
    _event(conn, key, 'APPROVED', before, 'APPROVED', ','.join(sources), reviewer.strip(), note.strip())


def reject(conn, key: str, reviewer: str, note: str) -> None:
    if not reviewer.strip() or not note.strip():
        raise ChartRefused('reviewer name and a reason are required to reject')
    ensure_schema(conn)
    before = current_status(conn, key)
    if archived_rows(conn, key) is None:
        raise ChartRefused(f'{key} is not in the archive')
    if before == 'REJECTED':
        raise ChartRefused(f'{key} is already rejected')
    _set_status(conn, key, 'REJECTED', note=note.strip())
    _event(conn, key, 'REJECTED', before, 'REJECTED', None, reviewer.strip(), note.strip())


def reopen(conn, key: str, reviewer: str, note: str) -> None:
    """Undo a rejection or approval: status is re-derived from the stored comparisons."""
    if not reviewer.strip() or not note.strip():
        raise ChartRefused('reviewer name and a reason are required to reopen')
    ensure_schema(conn)
    if archived_rows(conn, key) is None:
        raise ChartRefused(f'{key} is not in the archive')
    before = current_status(conn, key)
    if before not in ('REJECTED', 'APPROVED'):
        raise ChartRefused(f'{key} is {before}; only REJECTED or APPROVED races can be reopened')
    after = derive_status('UNVERIFIED', latest_outcomes(conn, key))
    _set_status(conn, key, after, note=note.strip())
    _event(conn, key, 'REOPENED', before, after, None, reviewer.strip(), note.strip())


# ---------------------------------------------------------------- reading state

def archive_race_keys(conn) -> list[tuple[str, str, int, str]]:
    """(race_key, race_date, race_number, origin) for every archived race."""
    out = []
    if has_table(conn, 'results_races'):
        out += [(k, d, n, 'IMPORT') for k, d, n in conn.execute('SELECT race_key, race_date, race_number FROM results_races')]
    return sorted(out, key=lambda x: (x[1], x[0].split(':')[0], x[2]))


def statuses(conn) -> dict[str, str]:
    have = dict(conn.execute('SELECT race_key, status FROM race_verification').fetchall()) if has_table(conn, 'race_verification') else {}
    return {k: have.get(k, 'UNVERIFIED') for k, *_ in archive_race_keys(conn)}


def approved_race_keys(conn) -> set[str]:
    return {k for k, s in statuses(conn).items() if s == 'APPROVED'}


def summary(conn, events: int = 100) -> dict:
    st = statuses(conn)
    counts = Counter(st.values())
    ready = has_table(conn, 'verification_sources')
    latest = {}
    if ready:
        for key, sha, outcome, diffs, when in conn.execute(
                'SELECT race_key, source_sha256, outcome, differences_json, compared_utc FROM verification_comparisons ORDER BY comparison_id'):
            latest[key] = {'source_sha256': sha, 'outcome': outcome, 'differences': json.loads(diffs), 'compared_utc': when}
    races = [{'race_key': k, 'race_date': d, 'race_number': n, 'origin': o, 'status': st[k], 'latest': latest.get(k)}
             for k, d, n, o in archive_race_keys(conn)]
    not_in_archive = sorted(k for k, v in latest.items() if v['outcome'] == 'NOT_IN_ARCHIVE' and k not in st)
    return {
        'counts': {s: counts.get(s, 0) for s in STATUSES}, 'total': len(st), 'races': races,
        'not_in_archive': not_in_archive,
        'sources': [dict(zip(('source_sha256', 'original_filename', 'format', 'source_type', 'description',
                              'uploaded_by', 'uploaded_utc', 'races', 'rows'), r))
                    for r in conn.execute('SELECT source_sha256, original_filename, format, source_type, description, uploaded_by, '
                                          'uploaded_utc, races, rows FROM verification_sources ORDER BY uploaded_utc DESC')] if ready else [],
        'events': [dict(zip(('race_key', 'event', 'from_status', 'to_status', 'source_sha256', 'actor', 'note', 'created_utc'), r))
                   for r in conn.execute('SELECT race_key, event, from_status, to_status, source_sha256, actor, note, created_utc '
                                         'FROM verification_events ORDER BY event_id DESC LIMIT ?', (events,))] if ready else [],
    }
