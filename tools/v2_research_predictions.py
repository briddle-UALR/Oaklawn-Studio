#!/usr/bin/env python3
"""Precompute the research-prediction view for Studio from the FROZEN V2 artifacts (V2.10). Inference only: no model is trained.

Scope: the September-October 2023 development-validation races only (models trained on January-August). The November-December
test split is never touched here: the development loader drops it, and this tool refuses any row outside September-October.

Writes (outside the project and OneDrive) <out>/<frozen folder name>/ with
  predictions.csv  per runner: probabilities of every model, ranks and the top factors (exact decompositions only:
                   CatBoost SHAP values and logistic coefficient x standardised value, each relative to the race field)
  card.csv         the runner and race information Studio shows (grouped in web/v2_research.py)
  manifest.json    the frozen folder, its FROZEN.json hash, the dataset, row counts and file hashes
Saved development predictions are used for the two comparison models that have no frozen artifact: V1 (reproduced exactly
by the V2 pipeline) and TabNet (academic comparison). Every probability column sums to 1 within each race.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'tools', ROOT / 'web'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import academic_dataset_v1 as ad    # noqa: E402  output-location check
import v2_experiments as ex         # noqa: E402
import v2_final_evaluation as fe    # noqa: E402
import v2_model_lab as lab          # noqa: E402
import v2_research as view          # noqa: E402  the column groups Studio shows

PERIOD = ('2023-09-01', '2023-10-31')
TOP_FACTORS = 3


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def centred(contrib: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Contributions relative to the race field: a softmax only depends on differences between runners."""
    sums = np.add.reduceat(contrib, starts, axis=0)
    counts = np.diff(np.r_[starts, len(contrib)])[:, None]
    return contrib - (sums / counts)[codes]


def top_factors(contrib: np.ndarray, cols: list[str]) -> tuple[list[str], list[str]]:
    up, down = [], []
    for row in contrib:
        order = np.argsort(row)
        up.append(';'.join(cols[i] for i in order[::-1][:TOP_FACTORS] if row[i] > 1e-6))
        down.append(';'.join(cols[i] for i in order[:TOP_FACTORS] if row[i] < -1e-6))
    return up, down


def catboost_contributions(model: lab.CatBoostModel, frame: pd.DataFrame) -> np.ndarray | None:
    try:
        shap = model.model.get_feature_importance(model._pool(frame, model.cols), type='ShapValues')
        return np.asarray(shap)[:, :-1]
    except Exception:  # noqa: BLE001  explanations are optional; never invented
        return None


def logistic_contributions(model: lab.BinaryLogistic, frame: pd.DataFrame) -> np.ndarray:
    z = model.prep.transform(frame[model.cols].to_numpy(float))
    k = len(model.cols)
    return z[:, :k] * model.model.coef_[0][:k]       # missing-value indicator terms are not attributed


def build(dataset: Path, frozen_dir: Path, run: Path, runners_csv: Path, out_root: Path) -> Path:
    frozen = fe.verify_frozen(frozen_dir)
    frame, manifest = lab.load_dataset(dataset)                      # development rows only; test rows never loaded
    valid = lab.period(frame, *PERIOD)
    if valid['race_date'].min() < PERIOD[0] or valid['race_date'].max() > PERIOD[1]:
        raise lab.LabRefused('rows outside September-October')
    ref = lab.fold_frames(frame, 'final')['valid']
    if not (ref['entry_id'].values == valid['entry_id'].values).all():
        raise lab.LabRefused('row order differs from the saved development predictions')
    codes, starts = lab.race_index(valid)
    out = valid[['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number']].copy()
    for name, label in (('primary', 'primary'), ('secondary_no_market', 'no_odds'), ('academic_logistic_full', 'logistic')):
        model = pickle.loads((frozen_dir / f'{name}.pkl').read_bytes())
        p = model.predict(valid)
        lab.check_probabilities(p, codes, starts)
        out[f'p_{label}'] = p
        contrib = catboost_contributions(model, valid) if isinstance(model, lab.CatBoostModel) else logistic_contributions(model, valid)
        if contrib is not None:
            out[f'{label}_up'], out[f'{label}_down'] = top_factors(centred(contrib, codes, starts), list(model.cols))
    ml = pickle.loads((frozen_dir / 'morning_line_baseline.pkl').read_bytes())
    out['p_morning_line'] = ml.predict(valid)
    for label, key in (('v1', 'final/lr_v1_original_49'), ('tabnet', 'final/tabnet_v1arch_optimized')):
        p = np.load(ex.prediction_path(run, 'v27', key))
        lab.check_probabilities(p, codes, starts)
        out[f'p_{label}'] = p
    for col in [c for c in out.columns if c.startswith('p_')]:
        out[col.replace('p_', 'rank_')] = out.groupby('race_id', sort=False)[col].rank(ascending=False, method='first').astype(int)
    names = pd.read_csv(runners_csv, dtype=str, keep_default_na=False).set_index('entry_id')['runner_name']
    card_cols = [c for c in view.card_columns() if c in valid.columns]
    card = valid[['entry_id', 'race_id'] + [c for c in card_cols if c not in ('entry_id', 'race_id')]].copy()
    card['runner_name'] = card['entry_id'].map(names).fillna('')
    outcomes = valid[['entry_id', 'won']].copy()
    target = ad.check_output_location(out_root) / frozen_dir.name
    if target.exists():
        raise lab.LabRefused(f'{target} exists; research views are never overwritten')
    target.mkdir(parents=True)
    files = {'predictions.csv': out, 'card.csv': card, 'outcomes.csv': outcomes}
    for fname, df in files.items():
        (target / fname).write_bytes(df.to_csv(index=False, lineterminator='\n', float_format='%.6g').encode('utf-8'))
    man = {'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'frozen_dir': frozen_dir.name,
           'frozen_json_sha256': sha(frozen_dir / 'FROZEN.json'), 'dataset': dataset.name, 'period': PERIOD,
           'races': int(valid['race_id'].nunique()), 'runners': int(len(valid)),
           'models': {'primary': frozen['models']['primary']['config'], 'no_odds': frozen['models']['secondary_no_market']['config'],
                      'logistic': 'enhanced', 'v1': 'saved development predictions (exact V1 reproduction)',
                      'tabnet': 'saved development predictions (academic comparison)', 'morning_line': 'frozen baseline'},
           'files': {k: sha(target / k) for k in files},
           'status': 'ACADEMIC RESEARCH VIEW; Equibase-derived; local only; not for wagering'}
    (target / 'manifest.json').write_bytes(json.dumps(man, indent=1).encode('utf-8'))
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--frozen', required=True, type=Path)
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--runners', required=True, type=Path, help='V1 dataset runners.csv (display names)')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    print(f'DONE {build(a.dataset, a.frozen, a.run, a.runners, a.out)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
