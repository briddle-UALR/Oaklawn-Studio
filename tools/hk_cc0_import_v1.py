#!/usr/bin/env python3
"""Rebuild the Hong Kong CC0 source database from the public Kaggle "hkracing" files (TASK
OAKLAWN-ACADEMIC-REPRODUCIBILITY-RELEASE-GAPS-V1).

Why: tools/academic_dataset_v1.py reads data/external_free/hong_kong_racing_cc0.sqlite3, which is not in Git. This tool
lets anyone who obtains the same CC0 files (https://www.kaggle.com/datasets/gdaley/hkracing: races.csv and runs.csv, or
the downloaded ZIP) rebuild an equivalent database:

    python tools/hk_cc0_import_v1.py --zip archive.zip --out D:\\work\\hk_cc0.sqlite3
    python tools/hk_cc0_import_v1.py --races races.csv --runs runs.csv --out D:\\work\\hk_cc0.sqlite3
    python tools/academic_dataset_v1.py --hk-db D:\\work\\hk_cc0.sqlite3 --check

What it checks (it refuses rather than guesses):
  - each file's SHA-256 equals the release recorded in this project's provenance table (another version is refused);
  - the header equals the recorded column list exactly, and every row has that many fields;
  - no duplicate race_id, no duplicate (race_id, horse_no) or (race_id, horse_id), and every run belongs to a race.
How it stores them (the same as the original import, verified against it): every column as TEXT, empty fields as NULL,
plus the provenance and data_notes tables. The original's unused view `hk_pre_race_features` is not recreated.

It never downloads anything, never overwrites a file, and refuses the project folder, OneDrive and protected paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sqlite3
import sys
import uuid
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

SOURCE_URL = 'https://www.kaggle.com/datasets/gdaley/hkracing'
LICENSE = 'CC0-1.0 (as published by dataset owner)'
# The release recorded in data/external_free/hong_kong_racing_cc0.sqlite3 (table provenance) and its exact headers.
FILES = {
    'races.csv': {'sha256': '0b97ef70acbe5f09a2d4ed3808824675d539546b26901b7c2c7ae2fa6de8b054', 'table': 'hk_races',
                  'columns': ['race_id', 'date', 'venue', 'race_no', 'config', 'surface', 'distance', 'going', 'horse_ratings',
                              'prize', 'race_class', 'sec_time1', 'sec_time2', 'sec_time3', 'sec_time4', 'sec_time5', 'sec_time6',
                              'sec_time7', 'time1', 'time2', 'time3', 'time4', 'time5', 'time6', 'time7', 'place_combination1',
                              'place_combination2', 'place_combination3', 'place_combination4', 'place_dividend1', 'place_dividend2',
                              'place_dividend3', 'place_dividend4', 'win_combination1', 'win_dividend1', 'win_combination2',
                              'win_dividend2']},
    'runs.csv': {'sha256': '12bc844ae8a41246adb4d6a765cb2af2b893a277b3bf37464620b2f886e2d590', 'table': 'hk_runs',
                 'columns': ['race_id', 'horse_no', 'horse_id', 'result', 'won', 'lengths_behind', 'horse_age', 'horse_country',
                             'horse_type', 'horse_rating', 'horse_gear', 'declared_weight', 'actual_weight', 'draw', 'position_sec1',
                             'position_sec2', 'position_sec3', 'position_sec4', 'position_sec5', 'position_sec6', 'behind_sec1',
                             'behind_sec2', 'behind_sec3', 'behind_sec4', 'behind_sec5', 'behind_sec6', 'time1', 'time2', 'time3',
                             'time4', 'time5', 'time6', 'finish_time', 'win_odds', 'place_odds', 'trainer_id', 'jockey_id']},
}
NOTES = ['Hong Kong racing only; NOT Oaklawn / North American races',
         'Dataset owner lists CC0 license; real source dates are obscured',
         'Use only for pipeline/model experimentation, not direct Oaklawn model activation',
         'Views avoid in-race speed, split times and final outcomes as predictors; odds only known near race time',
         'Historical research requires race-grouped evaluation and prevention of outcome leakage',
         'Raw source columns preserved as TEXT without fabricating missing values']
INDEXES = ['CREATE INDEX idx_hk_races_id ON hk_races (race_id)', 'CREATE INDEX idx_hk_runs_horse ON hk_runs (horse_id)',
           'CREATE INDEX idx_hk_runs_race ON hk_runs (race_id)']


class ImportRefused(ValueError):
    """The input is not the recorded CC0 release, is malformed, or the destination is unsafe. Nothing was written."""


def read_inputs(*, races: Path | None = None, runs: Path | None = None, zip_path: Path | None = None) -> dict[str, bytes]:
    """The raw bytes of races.csv and runs.csv, from two files or from the Kaggle ZIP (members matched by file name)."""
    if zip_path:
        with zipfile.ZipFile(zip_path) as zf:
            members = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
            missing = [n for n in FILES if n not in members]
            if missing:
                raise ImportRefused(f'the ZIP has no {", ".join(missing)}')
            return {n: zf.read(members[n]) for n in FILES}
    if not (races and runs):
        raise ImportRefused('give --zip, or both --races and --runs')
    return {'races.csv': Path(races).read_bytes(), 'runs.csv': Path(runs).read_bytes()}


def parse(name: str, data: bytes) -> list[list[str | None]]:
    """Check one file against the recorded release and return its rows (empty fields as None)."""
    spec = FILES[name]
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec['sha256']:
        raise ImportRefused(f'{name}: SHA-256 {digest[:12]}... is not the recorded CC0 release ({spec["sha256"][:12]}...); '
                            'another version would need its own review')
    reader = csv.reader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    header = next(reader, None)
    if header != spec['columns']:
        raise ImportRefused(f'{name}: the header does not match the recorded columns')
    rows = []
    for n, row in enumerate(reader, 2):
        if len(row) != len(header):
            raise ImportRefused(f'{name}: line {n} has {len(row)} fields, expected {len(header)}')
        rows.append([v if v != '' else None for v in row])
    return rows


def check_relations(races: list[list], runs: list[list]) -> None:
    race_ids = [r[0] for r in races]
    if None in race_ids or len(set(race_ids)) != len(race_ids):
        raise ImportRefused('races.csv: missing or duplicate race_id')
    known = set(race_ids)
    seen_no, seen_horse = set(), set()
    for r in runs:
        race_id, horse_no, horse_id = r[0], r[1], r[2]
        if race_id not in known:
            raise ImportRefused(f'runs.csv: run for unknown race_id {race_id!r}')
        if (race_id, horse_no) in seen_no or (horse_id is not None and (race_id, horse_id) in seen_horse):
            raise ImportRefused(f'runs.csv: duplicate runner in race {race_id!r}')
        seen_no.add((race_id, horse_no))
        seen_horse.add((race_id, horse_id))


def check_destination(out: Path) -> Path:
    import academic_dataset_v1 as ad            # the same location rules as the dataset builder
    import protected_write_guard_v1 as pwg
    out = Path(out)
    if out.suffix.lower() not in ('.sqlite3', '.sqlite', '.db'):
        raise ImportRefused('the output must be a .sqlite3 file')
    try:
        ad.check_output_location(out.parent)
    except ad.DatasetRefused as exc:
        raise ImportRefused(str(exc)) from exc
    pwg.assert_writable(out, action='Writing a rebuilt Hong Kong CC0 database')
    if out.exists():
        raise ImportRefused(f'{out} already exists; an existing database is never overwritten')
    return out.resolve()


def build(out: Path, data: dict[str, bytes]) -> dict:
    """Validate everything first, then write a complete database to a temporary file and rename it into place."""
    out = check_destination(out)
    rows = {n: parse(n, data[n]) for n in FILES}
    check_relations(rows['races.csv'], rows['runs.csv'])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.{out.name}.{uuid.uuid4().hex[:8]}.part')
    try:
        with closing(sqlite3.connect(tmp)) as conn:
            for name, spec in FILES.items():
                cols = ', '.join(f'"{c}" TEXT' for c in spec['columns'])
                conn.execute(f'CREATE TABLE "{spec["table"]}" ({cols})')
                conn.executemany(f'INSERT INTO "{spec["table"]}" VALUES ({", ".join("?" * len(spec["columns"]))})', rows[name])
            for sql in INDEXES:
                conn.execute(sql)
            conn.execute('CREATE TABLE provenance (filename TEXT PRIMARY KEY, sha256 TEXT NOT NULL, source_url TEXT, license TEXT, imported_utc TEXT)')
            now = datetime.now(timezone.utc).isoformat()
            conn.executemany('INSERT INTO provenance VALUES (?,?,?,?,?)',
                             [(n, FILES[n]['sha256'], SOURCE_URL, LICENSE, now) for n in FILES])
            conn.execute('CREATE TABLE data_notes (note TEXT)')
            conn.executemany('INSERT INTO data_notes VALUES (?)', [(n,) for n in NOTES])
            conn.commit()
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ImportRefused('the new database failed its integrity check')
            counts = {s['table']: conn.execute(f'SELECT COUNT(*) FROM "{s["table"]}"').fetchone()[0] for s in FILES.values()}
        if os.path.exists(out):
            raise ImportRefused(f'{out} appeared during the import; not overwritten')
        os.rename(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()                                 # only our own unfinished temporary file
    return {'database': str(out), 'counts': counts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', help='the Kaggle hkracing ZIP')
    ap.add_argument('--races', help='races.csv')
    ap.add_argument('--runs', help='runs.csv')
    ap.add_argument('--out', required=True, help='new .sqlite3 file outside the project and OneDrive')
    a = ap.parse_args(argv)
    data = read_inputs(races=a.races and Path(a.races), runs=a.runs and Path(a.runs), zip_path=a.zip and Path(a.zip))
    result = build(Path(a.out), data)
    print(f"WROTE {result['database']}: {result['counts']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
