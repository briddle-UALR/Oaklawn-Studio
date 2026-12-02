#!/usr/bin/env python3
"""V2.0 data audit of the frozen multi-source academic dataset (Equibase rows only).

Read-only: the dataset folder is verified against its manifest and never written. The audit writes AGGREGATES ONLY
(counts, rates and quantiles, no runner rows) as audit.json in a new folder outside the project.

What it measures, per original feature:
  - missing share overall and per split, and missing share by history status;
  - zero share (to separate genuine zeros from "no data" encoded as 0);
  - quantiles on the TRAIN split only;
  - pairwise |Pearson r| >= 0.90 on the TRAIN split only (redundancy);
  - rule-based consistency checks (e.g. wins <= starts, post <= field size).
Labels are never read. Validation and test rows contribute only to missing-value counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import academic_dataset_v1 as ad  # noqa: E402  hashing and the output-location check

EQUIBASE_SOURCE = 'equibase_2023'
REDUNDANCY_THRESHOLD = 0.90


def load_frozen(folder: Path, verify: bool = True) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if verify:
        digest = ad.file_sha256(folder / 'features.csv')
        if digest != manifest['files']['features.csv']:
            raise ValueError('features.csv does not match its manifest')
    features = pd.read_csv(folder / 'features.csv', dtype={'program_number': str, 'entry_id': str, 'horse_key': str,
                                                         'jockey_key': str, 'trainer_key': str}, low_memory=False)
    return features, manifest


def history_status(frame: pd.DataFrame) -> pd.Series:
    """unverified | first_time_starter | starts_but_no_lines | lines_known"""
    status = pd.Series('lines_known', index=frame.index)
    status[(frame['recent_lines_known'].fillna(0) == 0)] = 'starts_but_no_lines'
    status[frame['first_time_starter'] == 1] = 'first_time_starter'
    status[frame['identity_verified'] == 0] = 'unverified'
    return status


CONSISTENCY_RULES = {
    'past_wins_gt_past_starts': lambda f: f['past_wins'] > f['past_starts'],
    'surface_starts_gt_past_starts': lambda f: f['surface_starts'] > f['past_starts'],
    'post_gt_field_size': lambda f: f['post_position'] > f['field_size'],
    'starters_gt_field_size': lambda f: f.groupby('race_id')['entry_id'].transform('size') > f['field_size'],
    'days_since_last_negative': lambda f: f['days_since_last'] < 0,
    'days_since_last_work_negative': lambda f: f['days_since_last_work'] < 0,
    'distance_outside_2_to_20f': lambda f: (f['distance_furlongs'] < 2) | (f['distance_furlongs'] > 20),
    'weight_outside_100_to_140lb': lambda f: (f['actual_weight'] < 100) | (f['actual_weight'] > 140),
    'age_outside_2_to_15': lambda f: (f['horse_age'] < 2) | (f['horse_age'] > 15),
    'surface_flags_not_one_hot': lambda f: (f[['is_dirt', 'is_turf', 'is_synthetic']].sum(axis=1) != 1),
    'first_timer_with_lines': lambda f: (f['first_time_starter'] == 1) & (f['recent_lines_known'] > 0),
    'lines_known_without_starts': lambda f: (f['past_starts'] == 0) & (f['recent_lines_known'] > 0),
    'race_type_flags_overlap': lambda f: (f[['is_stakes', 'is_allowance']].sum(axis=1) > 1)
                                         | ((f['is_claiming'] == 1) & (f['is_allowance'] == 1)),
    'race_type_unclassified': lambda f: f[['is_claiming', 'is_maiden', 'is_stakes', 'is_allowance']].sum(axis=1) == 0,
    'female_and_intact_male': lambda f: (f['is_female'] == 1) & (f['is_intact_male'] == 1),
    'ml_known_but_missing': lambda f: (f['ml_known'] == 1) & f['morning_line_implied'].isna(),
    'race_ml_sum_outside_0.9_to_1.6': lambda f: (lambda s: (s < 0.9) | (s > 1.6))(
        f.groupby('race_id')['morning_line_implied'].transform('sum')),
    'last_finish_gt_40': lambda f: f['last_finish'] > 40,
    'speed_best_lt_avg': lambda f: f['best_speed_last_5'] < f['avg_speed_last_3'] - 1e-9,
    'claim_price_on_non_claiming': lambda f: f['log_claim_price'].notna() & (f['is_claiming'] == 0),
    'claiming_without_claim_price': lambda f: f['log_claim_price'].isna() & (f['is_claiming'] == 1),
    'person_stats_on_or_after_race': lambda f: f['person_stats_as_of'] >= f['race_date'],
    'card_known_on_or_after_race': lambda f: f['card_known_as_of'] >= f['race_date'],
}


def audit(features: pd.DataFrame, manifest: dict) -> dict:
    cols = manifest['feature_sets']['equibase_full']
    eq = features[features['source'] == EQUIBASE_SOURCE].copy()
    verified = eq[eq['identity_verified'] == 1]
    train = eq[eq['split'] == 'train']
    status = history_status(eq)
    out = {'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'dataset': manifest.get('build_id'),
           'rows': int(len(eq)), 'races': int(eq['race_id'].nunique()), 'tracks': int(eq['track'].nunique()),
           'history_status_counts': status.value_counts().to_dict(), 'features': {}, 'consistency': {}, 'redundancy': []}
    for c in cols:
        s = eq[c]
        t = train[c].dropna()
        out['features'][c] = {
            'missing_share': round(float(s.isna().mean()), 6),
            'missing_share_verified': round(float(verified[c].isna().mean()), 6),
            'missing_by_split': {k: round(float(v), 6) for k, v in s.isna().groupby(eq['split']).mean().items()},
            'missing_by_history_status': {k: round(float(v), 4) for k, v in s.isna().groupby(status).mean().items()},
            'zero_share': round(float((s == 0).mean()), 6),
            'n_unique_train': int(t.nunique()),
            'train_quantiles': {q: round(float(t.quantile(q)), 4) for q in (0.0, 0.01, 0.5, 0.99, 1.0)} if len(t) else {},
            'train_mean': round(float(t.mean()), 4) if len(t) else None}
    for name, rule in CONSISTENCY_RULES.items():
        try:
            hit = rule(eq).fillna(False)
        except KeyError as exc:
            out['consistency'][name] = {'error': str(exc)}
            continue
        out['consistency'][name] = {'rows': int(hit.sum()), 'share': round(float(hit.mean()), 6)}
    corr = train[cols].corr().abs()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if np.isfinite(r) and r >= REDUNDANCY_THRESHOLD:
                out['redundancy'].append({'a': a, 'b': b, 'abs_r_train': round(float(r), 4)})
    # Zero vs missing: which "count" features are 0 for rows that have no source data at all.
    no_lines = eq['recent_lines_known'].fillna(0) == 0
    out['zero_vs_missing'] = {
        'works_last_30d_zero_with_no_work_record': int(((eq['works_last_30d'] == 0) & eq['days_since_last_work'].isna()).sum()),
        'works_last_30d_zero_with_work_record': int(((eq['works_last_30d'] == 0) & eq['days_since_last_work'].notna()).sum()),
        'distance_starts_nan_when_no_lines': int((no_lines & eq['distance_starts'].isna()).sum()),
        'jockey_starts_zero': int((eq['jockey_starts'] == 0).sum()),
        'jockey_starts_nan': int(eq['jockey_starts'].isna().sum()),
        'trainer_starts_zero': int((eq['trainer_starts'] == 0).sum()),
        'trainer_starts_nan': int(eq['trainer_starts'].isna().sum()),
        'apprentice_allowance_zero': int((eq['apprentice_allowance'] == 0).sum()),
        'apprentice_allowance_nan': int(eq['apprentice_allowance'].isna().sum()),
        'class_rating_today_nan': int(eq['class_rating_today'].isna().sum()),
        'surface_flags_all_zero': int((eq[['is_dirt', 'is_turf', 'is_synthetic']].sum(axis=1) == 0).sum()),
    }
    out['surface_share'] = {k: round(float(eq[k].mean()), 4) for k in ('is_dirt', 'is_turf', 'is_synthetic')}
    out['jockey_trainer_left_censoring'] = {
        'jan_rows_jockey_starts_lt_20': round(float((eq.loc[eq['race_date'] < '2023-02-01', 'jockey_starts'] < 20).mean()), 4),
        'dec_rows_jockey_starts_lt_20': round(float((eq.loc[eq['race_date'] >= '2023-12-01', 'jockey_starts'] < 20).mean()), 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    out_root = ad.check_output_location(a.out)
    features, manifest = load_frozen(a.dataset)
    report = audit(features, manifest)
    target = out_root / f'v2_audit_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
    target.mkdir(parents=True)
    (target / 'audit.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(f'DONE {target}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
