#!/usr/bin/env python3
"""Model-ready, leakage-safe race dataset for the academic AI MVP (TASK OAKLAWN-ACADEMIC-MVP-DATASET-V1).

Builds one row per valid starter with exact race and entrant identifiers, pre-race features, a separate label file,
chronological whole-date splits and a provenance manifest. It writes NOTHING unless asked, and then only to a new
folder outside the project, outside OneDrive and outside protected data (default
%LOCALAPPDATA%\\OaklawnTabNet\\academic_mvp\\datasets); an existing dataset folder is never overwritten.

Source data (read-only: SQLite `mode=ro&immutable=1` + `PRAGMA query_only`):
  hk_cc0         data/external_free/hong_kong_racing_cc0.sqlite3, the Kaggle "hkracing" dataset published as CC0-1.0
                 (its provenance table). Real races, Hong Kong only (not Oaklawn); the source obscures the real dates
                 but keeps their order. Stable source IDs for horses, jockeys and trainers.
  equibase_2023  REFUSED by this CC0-only builder (see tools/multisource_dataset_v1.py for the separate academic path):
                 training and derived-dataset rights are not established
                 (docs/licences/equibase_2023/ACADEMIC_USE_BASIS.md section 4; TODO DEC-09).

Leakage rules (tests/test_academic_dataset_v1.py):
  - Features use only pre-race card values and results from racing dates STRICTLY BEFORE the race. Statistics are
    updated after every race of a date has been featured, so same-day results never count, even from earlier races.
  - The target race's finish, winner flag, margins, times and odds never enter the feature file; finish and winner are
    in the separate label file, final odds only as an evaluation reference there.
  - Horses, jockeys and trainers are keyed by source IDs, never by names. A runner without a stable ID gets unknown
    horse history (NaN, history_known = 0), never zero starts and never a name match.
  - Splits are whole dates, chronological: no race and no date is in two splits.
Columns follow models/history_features.MODEL_FEATURES where the meaning is the same, so model_lab-style code can use
them; source-specific card features are added after them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

BUILDER = 'academic_dataset_v1'
HK_DB = ROOT / 'data' / 'external_free' / 'hong_kong_racing_cc0.sqlite3'
DEFAULT_OUT = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'academic_mvp' / 'datasets'
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)            # train / validation / test, by whole racing dates
METRES_PER_FURLONG = 201.168
REFUSED_SOURCES = {'equibase_2023': 'training and derived-dataset rights are not established '
                                    '(docs/licences/equibase_2023/ACADEMIC_USE_BASIS.md section 4; TODO DEC-09)'}

ID_COLUMNS = ['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number', 'horse_key',
              'jockey_key', 'trainer_key', 'split']
# name -> definition; every value is known before the race (card) or computed from earlier dates only (history)
FEATURES = {
    'post_position': 'card: starting stall (draw)',
    'distance_furlongs': 'card: race distance in furlongs (metres / 201.168)',
    'days_since_last': "history: days since the horse's previous start in the data; NaN if none or identity unknown",
    'past_starts': 'history: starts on earlier dates in the data window; NaN if identity unknown',
    'past_wins': 'history: wins on earlier dates; NaN if identity unknown',
    'career_win_pct': 'history: past_wins / past_starts; NaN if no earlier start',
    'last_finish': 'history: finish position of the previous start; NaN if none',
    'avg_finish_last_3': 'history: mean finish of the last three earlier starts; NaN if none',
    'surface_starts': "history: earlier starts on today's surface; NaN if identity unknown",
    'surface_win_pct': "history: win rate on today's surface; NaN if no such start",
    'jockey_starts': "history: the jockey's rides on earlier dates (by jockey ID); NaN if the ID is missing",
    'jockey_win_pct': "history: the jockey's win rate on earlier dates; NaN if no ride",
    'trainer_starts': "history: the trainer's runners on earlier dates (by trainer ID); NaN if the ID is missing",
    'trainer_win_pct': "history: the trainer's win rate on earlier dates; NaN if no runner",
    'is_dirt': 'card: 1 if the surface is dirt',
    'is_turf': 'card: 1 if the surface is turf',
    'is_synthetic': 'card: 1 if the surface is synthetic / all-weather',
    'history_known': '1 if the horse has a stable source ID (its history can be linked), else 0',
    'horse_age': 'card: age in years',
    'horse_rating': 'card: official handicap rating before the race',
    'declared_weight': "card: the horse's declared body weight (lb)",
    'actual_weight': 'card: weight carried (lb)',
    'race_class': 'card: race class code',
    'race_prize': 'card: advertised prize money',
    'field_size': 'card: number of runners that went to post',
    'venue_happy_valley': 'card: 1 if run at Happy Valley, 0 at Sha Tin',
}
FEATURE_COLUMNS = list(FEATURES)
LABEL_COLUMNS = ['entry_id', 'race_id', 'finish_position', 'won', 'lengths_behind', 'market_final_odds']
LABELS = {'finish_position': 'official finishing position (label)', 'won': '1 if finish_position == 1 (label)',
          'lengths_behind': 'margin behind the winner (post-race; evaluation only, never a feature)',
          'market_final_odds': 'final win odds (known only at the off; evaluation reference only, never a feature)'}
POST_RACE_SOURCE_COLUMNS = ('result', 'won', 'lengths_behind', 'finish_time', 'win_odds', 'place_odds',
                            'position_sec', 'behind_sec', 'time', 'sec_time', 'dividend', 'combination')


class DatasetRefused(ValueError):
    """The request would use a source without established rights, or write somewhere unsafe."""


# ------------------------------------------------------------------ reading (read-only)
def _ro(path: Path) -> sqlite3.Connection:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
    conn.execute('PRAGMA query_only = ON')
    return conn


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_hk_cc0(db_path: Path = HK_DB) -> tuple[pd.DataFrame, dict]:
    """Canonical entrant rows from the HK CC0 database, plus its provenance. Only declared columns are read."""
    with closing(_ro(db_path)) as conn:
        provenance = [dict(zip(('filename', 'sha256', 'source_url', 'license'), r))
                      for r in conn.execute('SELECT filename, sha256, source_url, license FROM provenance ORDER BY filename')]
        frame = pd.read_sql_query('''
            SELECT r.race_id, x.date AS race_date, x.venue AS track, x.race_no AS race_number, x.surface, x.distance,
                   x.race_class, x.prize, r.horse_no AS program_number, r.horse_id, r.jockey_id, r.trainer_id, r.draw,
                   r.horse_age, r.horse_rating, r.declared_weight, r.actual_weight,
                   r.result AS finish_position, r.lengths_behind, r.win_odds
            FROM hk_runs r JOIN hk_races x ON x.race_id = r.race_id''', conn)
    if not all('CC0' in p['license'] for p in provenance):
        raise DatasetRefused('the HK database provenance does not state CC0 for every source file')
    out = pd.DataFrame({
        'race_id': 'HK:' + frame['race_id'].astype(str),
        'race_date': frame['race_date'].astype(str),
        'track': frame['track'].astype(str),
        'race_number': pd.to_numeric(frame['race_number'], errors='coerce'),
        'surface': frame['surface'].astype(str).map({'0': 'Turf', '1': 'Synthetic'}).fillna(''),
        'distance_m': pd.to_numeric(frame['distance'], errors='coerce'),
        'race_class': pd.to_numeric(frame['race_class'], errors='coerce'),
        'race_prize': pd.to_numeric(frame['prize'], errors='coerce'),
        'program_number': frame['program_number'].astype(str),
        'horse_id': frame['horse_id'].fillna('').astype(str).str.strip(),
        'jockey_id': frame['jockey_id'].fillna('').astype(str).str.strip(),
        'trainer_id': frame['trainer_id'].fillna('').astype(str).str.strip(),
        'post_position': pd.to_numeric(frame['draw'], errors='coerce'),
        'horse_age': pd.to_numeric(frame['horse_age'], errors='coerce'),
        'horse_rating': pd.to_numeric(frame['horse_rating'], errors='coerce'),
        'declared_weight': pd.to_numeric(frame['declared_weight'], errors='coerce'),
        'actual_weight': pd.to_numeric(frame['actual_weight'], errors='coerce'),
        'finish_position': pd.to_numeric(frame['finish_position'], errors='coerce'),
        'lengths_behind': pd.to_numeric(frame['lengths_behind'], errors='coerce'),
        'market_final_odds': pd.to_numeric(frame['win_odds'], errors='coerce'),
    })
    out['source'] = 'HK_CC0'
    db = Path(db_path).resolve()
    shown = db.relative_to(ROOT.resolve()).as_posix() if ROOT.resolve() in db.parents else str(db)   # where it was read from
    return out, {'source': 'hk_cc0', 'database': shown,
                 'database_sha256': file_sha256(db_path), 'source_files': provenance,
                 'caveats': ['Hong Kong racing only, not Oaklawn or North American races',
                             'the source obscures real dates; their order is kept',
                             'the source holds finishers only: no scratched or non-running entries exist in it']}


def load_source(name: str, hk_db: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """hk_db: a database rebuilt from the public CSVs with tools/hk_cc0_import_v1.py (default: the project's copy)."""
    if name in REFUSED_SOURCES:
        raise DatasetRefused(f'source {name!r} refused: {REFUSED_SOURCES[name]}')
    if name == 'hk_cc0':
        return load_hk_cc0(Path(hk_db) if hk_db else HK_DB)
    raise DatasetRefused(f'unknown source {name!r}')


# ------------------------------------------------------------------ validation
def validate(entrants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(valid starters, exclusions). A runner without a whole-number finish is a scratch / non-runner and is excluded
    from the rows (counted). A race is excluded if it has a duplicate entry, fewer than 2 starters, or not exactly one
    winner (dead heats for the win are excluded, not split)."""
    df = entrants.copy()
    df['entry_id'] = df['race_id'] + ':' + df['program_number'].astype(str)
    excluded = []
    fin = df['finish_position']
    no_finish = fin.isna() | (fin < 1) | (fin != fin.round())
    for r in df[no_finish].itertuples():
        excluded.append({'race_id': r.race_id, 'entry_id': r.entry_id, 'level': 'ENTRY', 'reason': 'SCRATCH_OR_NO_FINISH'})
    df = df[~no_finish].copy()
    df['finish_position'] = df['finish_position'].astype(int)
    bad = {}
    for race_id, race in df.groupby('race_id', sort=False):
        ids = race.loc[race['horse_id'] != '', 'horse_id']
        if ids.duplicated().any() or race['program_number'].duplicated().any():
            bad[race_id] = 'DUPLICATE_ENTRY'
        elif race['race_date'].nunique() != 1 or not race['race_date'].iloc[0]:
            bad[race_id] = 'INCONSISTENT_RACE_DATE'
        elif len(race) < 2:
            bad[race_id] = 'FEWER_THAN_TWO_STARTERS'
        elif int((race['finish_position'] == 1).sum()) != 1:
            bad[race_id] = 'DEAD_HEAT_OR_NO_WINNER'
    for race_id, reason in sorted(bad.items()):
        excluded.append({'race_id': race_id, 'entry_id': '', 'level': 'RACE', 'reason': reason})
    df = df[~df['race_id'].isin(bad)].copy()
    return df, pd.DataFrame(excluded, columns=['race_id', 'entry_id', 'level', 'reason'])


# ------------------------------------------------------------------ features (point in time)
def _rate(s):
    return s['wins'] / s['starts'] if s and s['starts'] else np.nan


def build_features(starters: pd.DataFrame) -> pd.DataFrame:
    """One feature row per starter. Accumulators hold only earlier dates: each date is featured in full first, then
    its results are added. Keys are source IDs; a missing ID never matches anything."""
    df = starters.sort_values(['race_date', 'race_id', 'program_number'], kind='mergesort').reset_index(drop=True)
    field = df.groupby('race_id')['entry_id'].transform('count')
    horses, jockeys, trainers = {}, {}, {}
    rows = []
    for date, day in df.groupby('race_date', sort=True):
        day_ts = pd.Timestamp(date)
        records = day.to_dict('records')
        for i, r in zip(day.index, records):
            known = bool(r['horse_id'])
            h = horses.get(r['horse_id']) if known else None
            surf = r['surface']
            hs = h['surface'].get(surf) if h and surf else None
            j = jockeys.get(r['jockey_id']) if r['jockey_id'] else None
            t = trainers.get(r['trainer_id']) if r['trainer_id'] else None
            feat = {
                'post_position': float(r['post_position']) if pd.notna(r['post_position']) else np.nan,
                'distance_furlongs': float(r['distance_m']) / METRES_PER_FURLONG if pd.notna(r['distance_m']) else np.nan,
                'days_since_last': float((day_ts - h['last_date']).days) if h else np.nan,
                'past_starts': float(h['starts']) if h else 0.0,
                'past_wins': float(h['wins']) if h else 0.0,
                'career_win_pct': _rate(h),
                'last_finish': float(h['finishes'][-1]) if h else np.nan,
                'avg_finish_last_3': float(np.mean(h['finishes'][-3:])) if h else np.nan,
                'surface_starts': float(hs['starts']) if hs else 0.0,
                'surface_win_pct': _rate(hs),
                'jockey_starts': float(j['starts']) if j else (0.0 if r['jockey_id'] else np.nan),
                'jockey_win_pct': _rate(j),
                'trainer_starts': float(t['starts']) if t else (0.0 if r['trainer_id'] else np.nan),
                'trainer_win_pct': _rate(t),
                'is_dirt': float(surf == 'Dirt'), 'is_turf': float(surf == 'Turf'), 'is_synthetic': float(surf == 'Synthetic'),
                'history_known': float(known),
                'horse_age': r['horse_age'], 'horse_rating': r['horse_rating'], 'declared_weight': r['declared_weight'],
                'actual_weight': r['actual_weight'], 'race_class': r['race_class'], 'race_prize': r['race_prize'],
                'field_size': float(field[i]), 'venue_happy_valley': float(r['track'] == 'HV'),
            }
            if not known:     # identity unknown: horse history unknown, never zero starts
                for k in ('days_since_last', 'past_starts', 'past_wins', 'career_win_pct', 'last_finish',
                          'avg_finish_last_3', 'surface_starts', 'surface_win_pct'):
                    feat[k] = np.nan
            rows.append({'entry_id': r['entry_id'], 'race_id': r['race_id'], 'race_date': date, 'track': r['track'],
                         'race_number': int(r['race_number']), 'program_number': r['program_number'],
                         'horse_key': f"{r['source']}:H:{r['horse_id']}" if known else '',
                         'jockey_key': f"{r['source']}:J:{r['jockey_id']}" if r['jockey_id'] else '',
                         'trainer_key': f"{r['source']}:T:{r['trainer_id']}" if r['trainer_id'] else '', **feat})
        for r in records:                                  # only now: this date's results become history
            won = int(r['finish_position'] == 1)
            if r['horse_id']:
                h = horses.setdefault(r['horse_id'], {'starts': 0, 'wins': 0, 'finishes': [], 'last_date': None, 'surface': {}})
                h['starts'] += 1; h['wins'] += won; h['finishes'].append(int(r['finish_position'])); h['last_date'] = day_ts
                s = h['surface'].setdefault(r['surface'], {'starts': 0, 'wins': 0}) if r['surface'] else None
                if s is not None:
                    s['starts'] += 1; s['wins'] += won
            for key, store in ((r['jockey_id'], jockeys), (r['trainer_id'], trainers)):
                if key:
                    p = store.setdefault(key, {'starts': 0, 'wins': 0})
                    p['starts'] += 1; p['wins'] += won
    return pd.DataFrame(rows)


def assign_splits(dates, fractions=SPLIT_FRACTIONS) -> dict:
    """Whole-date chronological boundaries: {'train': (first, last), 'validation': ..., 'test': ...}."""
    days = sorted(set(dates))
    if len(days) < 3:
        raise ValueError('at least three racing dates are needed for train/validation/test')
    n = len(days)
    a = min(max(1, int(round(n * fractions[0]))), n - 2)                    # every split keeps at least one date
    b = min(max(a + 1, int(round(n * (fractions[0] + fractions[1])))), n - 1)
    parts = {'train': days[:a], 'validation': days[a:b], 'test': days[b:]}
    return {k: (v[0], v[-1], len(v)) for k, v in parts.items()}


def build(entrants: pd.DataFrame, provenance: dict) -> dict:
    """The whole dataset in memory: features, labels, exclusions and a manifest (no file is written)."""
    starters, excluded = validate(entrants)
    features = build_features(starters)
    bounds = assign_splits(features['race_date'])
    split_of = {}
    for name, (first, last, _n) in bounds.items():
        for d in features['race_date'].unique():
            if first <= d <= last:
                split_of[d] = name
    features.insert(ID_COLUMNS.index('split'), 'split', features['race_date'].map(split_of))
    features = features[ID_COLUMNS + FEATURE_COLUMNS]
    labels = starters.set_index('entry_id').loc[features['entry_id']].reset_index()
    labels['won'] = (labels['finish_position'] == 1).astype(int)
    labels = labels[LABEL_COLUMNS]
    coverage = {c: round(float(features[c].notna().mean()), 4) for c in FEATURE_COLUMNS}
    counts = {
        'source_entrants': int(len(entrants)), 'source_races': int(entrants['race_id'].nunique()),
        'rows': int(len(features)), 'races': int(features['race_id'].nunique()), 'dates': int(features['race_date'].nunique()),
        'excluded_entries': int((excluded['level'] == 'ENTRY').sum()) if len(excluded) else 0,
        'excluded_races_by_reason': excluded[excluded['level'] == 'RACE']['reason'].value_counts().sort_index().to_dict() if len(excluded) else {},
        'per_split': {k: {'rows': int((features['split'] == k).sum()),
                          'races': int(features.loc[features['split'] == k, 'race_id'].nunique()),
                          'dates': int(features.loc[features['split'] == k, 'race_date'].nunique())} for k in bounds},
        'rows_with_no_earlier_start': int((features['past_starts'] == 0).sum()),
    }
    manifest = {'builder': BUILDER, 'source': provenance, 'feature_definitions': FEATURES, 'label_definitions': LABELS,
                'id_columns': ID_COLUMNS, 'feature_columns': FEATURE_COLUMNS, 'label_columns': LABEL_COLUMNS,
                'race_group_key': 'race_id', 'split_rule': f'whole dates, chronological, fractions {SPLIT_FRACTIONS}',
                'split_boundaries': {k: {'first_date': v[0], 'last_date': v[1], 'dates': v[2]} for k, v in bounds.items()},
                'counts': counts, 'feature_coverage_non_missing': coverage,
                'leakage_rules': ['history from strictly earlier dates only; same-day results never count',
                                  'no target-race outcome, margin, time or odds in features',
                                  'source IDs only; names never link records', 'whole-date splits']}
    return {'features': features, 'labels': labels, 'excluded': excluded, 'manifest': manifest}


# ------------------------------------------------------------------ writing (new folder only, never overwrite)
def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    frame.to_csv(buf, index=False, float_format='%.10g', lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
    return buf.getvalue().encode('utf-8')


def check_output_location(directory: Path) -> Path:
    """Refuse the project, OneDrive and anything the protected-write guard refuses."""
    import protected_write_guard_v1 as pwg
    resolved = Path(directory).resolve(strict=False)
    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise DatasetRefused('derived datasets are never written inside the project')
    if any(p.casefold() == 'onedrive' or p.casefold().startswith('onedrive -') for p in resolved.parts):
        raise DatasetRefused('derived datasets are never written to a OneDrive folder (licensed or private data)')
    pwg.assert_writable(resolved / 'features.csv', action='Writing an academic dataset')
    return resolved


def write(result: dict, out_root: Path = DEFAULT_OUT) -> Path:
    """Write into <out_root>/<source>_<builder>_<content sha12>/; the folder must not exist yet."""
    out_root = check_output_location(out_root)
    files = {'features.csv': _csv_bytes(result['features']), 'labels.csv': _csv_bytes(result['labels']),
             'excluded.csv': _csv_bytes(result['excluded'])}
    manifest = dict(result['manifest'], files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    content = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()[:12]
    target = out_root / f"{manifest['source']['source']}_{BUILDER}_{content}"
    if target.exists():
        raise DatasetRefused(f'{target} already exists; an existing dataset is never overwritten')
    files['manifest.json'] = (json.dumps(manifest, indent=1, sort_keys=True, default=str) + '\n').encode('utf-8')
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f'.{target.name}.part'
    tmp.mkdir()
    for name, data in files.items():
        (tmp / name).write_bytes(data)
    os.rename(tmp, target)                         # complete folder appears at once; never replaces one
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default='hk_cc0', help='hk_cc0 (equibase_2023 is refused)')
    ap.add_argument('--out', default=str(DEFAULT_OUT), help='parent folder for the new dataset folder')
    ap.add_argument('--check', action='store_true', help='build in memory and print the counts; write nothing')
    ap.add_argument('--hk-db', help='a Hong Kong CC0 database rebuilt with tools/hk_cc0_import_v1.py (default: the project copy)')
    a = ap.parse_args(argv)
    entrants, provenance = load_source(a.source, a.hk_db)
    result = build(entrants, provenance)
    print(json.dumps({k: result['manifest'][k] for k in ('counts', 'split_boundaries')}, indent=1))
    if a.check:
        print('CHECK ONLY: nothing written')
        return 0
    print(f'WROTE {write(result, Path(a.out))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
