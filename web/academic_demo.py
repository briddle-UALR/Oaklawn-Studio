"""AI Prediction Demo backend for Oaklawn Studio (academic MVP-04; TASK OAKLAWN-ACADEMIC-MVP-STUDIO-DEMO-V1).

Read-only. It loads only two FIXED academic artifacts outside the project (no path ever comes from a request):
  dataset     %LOCALAPPDATA%\\OaklawnTabNet\\academic_mvp\\datasets\\hk_cc0_academic_dataset_v1_e35645bf54e8
  experiment  %LOCALAPPDATA%\\OaklawnTabNet\\academic_mvp\\experiments\\hk_cc0_mvp_20261031T004701Z_84ed17
Every file is checked against its recorded SHA-256 before use (dataset manifest; the experiment's frozen
selection.json for the model). The inactive logistic-regression model is used for inference on VALIDATION races only;
nothing is trained, activated, rescored or written. Outcomes (labels.csv) are read only for "Reveal actual result",
after the prediction has been computed, and only for that race. No racing database is opened.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

ACADEMIC = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'academic_mvp'
DEFAULT_DATASET_DIR = ACADEMIC / 'datasets' / 'hk_cc0_academic_dataset_v1_e35645bf54e8'
DEFAULT_EXPERIMENT_DIR = ACADEMIC / 'experiments' / 'hk_cc0_mvp_20261031T004701Z_84ed17'
ENV_DATASET, ENV_EXPERIMENT = 'OAKLAWN_DEMO_DATASET_DIR', 'OAKLAWN_DEMO_EXPERIMENT_DIR'


def artifact_dirs(environ=os.environ) -> tuple[Path, Path, str, str | None]:
    """(dataset dir, experiment dir, 'default' or 'configured', error). A machine owner may point the demo at artifacts
    rebuilt on another computer by setting BOTH environment variables before starting Studio. They are read once at
    startup, never from a web request, and the folders get the same hash and provenance checks as the defaults."""
    ds, exp = (environ.get(ENV_DATASET) or '').strip(), (environ.get(ENV_EXPERIMENT) or '').strip()
    if not ds and not exp:
        return DEFAULT_DATASET_DIR, DEFAULT_EXPERIMENT_DIR, 'default', None
    if not (ds and exp):
        return DEFAULT_DATASET_DIR, DEFAULT_EXPERIMENT_DIR, 'configured', f'set both {ENV_DATASET} and {ENV_EXPERIMENT}, or neither'
    return Path(ds), Path(exp), 'configured', None


DATASET_DIR, EXPERIMENT_DIR, ARTIFACT_SOURCE, CONFIG_ERROR = artifact_dirs()
DEMO_SPLIT = 'validation'          # interactive races; the held-out test split is shown only as saved results
FEATURE_LABELS = {
    'post_position': 'Starting stall', 'distance_furlongs': 'Distance (furlongs)', 'days_since_last': 'Days since last run',
    'past_starts': 'Earlier starts', 'past_wins': 'Earlier wins', 'career_win_pct': 'Career win rate',
    'last_finish': 'Last finish position', 'avg_finish_last_3': 'Average finish, last 3 runs',
    'surface_starts': 'Starts on this surface', 'surface_win_pct': 'Win rate on this surface',
    'jockey_starts': 'Jockey: earlier rides', 'jockey_win_pct': 'Jockey win rate', 'trainer_starts': 'Trainer: earlier runners',
    'trainer_win_pct': 'Trainer win rate', 'is_dirt': 'Dirt surface', 'is_turf': 'Turf surface', 'is_synthetic': 'All-weather surface',
    'history_known': 'Horse identity known', 'horse_age': 'Age', 'horse_rating': 'Official rating', 'declared_weight': 'Body weight (lb)',
    'actual_weight': 'Weight carried (lb)', 'race_class': 'Race class', 'race_prize': 'Prize money', 'field_size': 'Field size',
    'venue_happy_valley': 'Happy Valley venue'}
PERCENT_FEATURES = {'career_win_pct', 'surface_win_pct', 'jockey_win_pct', 'trainer_win_pct'}


class DemoUnavailable(RuntimeError):
    """The academic artifacts are missing, changed or incompatible; the page explains instead of guessing."""


_lock = threading.Lock()
_cache: dict = {}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    if not path.is_file():
        raise DemoUnavailable(f'missing {path.name} in {path.parent}')
    return json.loads(path.read_text(encoding='utf-8'))


def _signature() -> tuple:
    files = [DATASET_DIR / 'manifest.json', DATASET_DIR / 'features.csv', EXPERIMENT_DIR / 'selection.json',
             EXPERIMENT_DIR / 'config.json', EXPERIMENT_DIR / 'models' / 'logistic.joblib']
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), None, None) for p in files)


def _load() -> dict:
    """Verify and load the fixed artifacts (features only; never labels)."""
    if CONFIG_ERROR:
        raise DemoUnavailable(CONFIG_ERROR)
    if not DATASET_DIR.is_dir() or not EXPERIMENT_DIR.is_dir():
        raise DemoUnavailable('the academic dataset or experiment folder is missing. Download the CC0 Kaggle '
                              '"hkracing" files, then run tools/hk_cc0_import_v1.py, tools/academic_dataset_v1.py '
                              'and tools/academic_training_experiment_v1.py, and set both OAKLAWN_DEMO_DATASET_DIR '
                              'and OAKLAWN_DEMO_EXPERIMENT_DIR to the new folders before starting Studio '
                              '(README: Reproduce the academic results).')
    manifest = _json(DATASET_DIR / 'manifest.json')
    if not all('CC0' in str(f.get('license', '')) for f in manifest['source']['source_files']):
        raise DemoUnavailable('the dataset is not CC0; the demo only shows the CC0 academic dataset')
    if _sha(DATASET_DIR / 'features.csv') != manifest['files']['features.csv']:
        raise DemoUnavailable('features.csv does not match the dataset manifest (changed or corrupted)')
    selection = _json(EXPERIMENT_DIR / 'selection.json')
    config = _json(EXPERIMENT_DIR / 'config.json')
    if config.get('dataset_manifest_files') != manifest['files'] or config.get('feature_columns') != manifest['feature_columns']:
        raise DemoUnavailable('the experiment was not trained on this dataset (manifest or feature list differs)')
    parts = str(selection.get('final_model', '')).split('/')
    name, method = (parts + ['', ''])[:2]
    if len(parts) != 2 or name != 'logistic' or method not in ('share', 'softmax'):
        raise DemoUnavailable(f"unexpected frozen model {selection.get('final_model')!r}; the demo shows the logistic model")
    art = selection.get('artifacts', {}).get('logistic', {})
    model_path = EXPERIMENT_DIR / 'models' / 'logistic.joblib'
    if art.get('path') != 'models/logistic.joblib' or not model_path.is_file() or _sha(model_path) != art.get('sha256'):
        raise DemoUnavailable('the saved logistic model is missing or does not match its frozen SHA-256')
    import joblib                                   # only after the artifact hash matched
    model = joblib.load(model_path)
    cols = list(config['feature_columns'])
    if getattr(model, 'n_features_in_', len(cols)) != len(cols):
        raise DemoUnavailable('the saved model expects a different number of features')
    features = pd.read_csv(DATASET_DIR / 'features.csv', dtype={'program_number': str, 'entry_id': str})
    demo = features[features['split'] == DEMO_SPLIT].copy()
    demo['_prog'] = pd.to_numeric(demo['program_number'], errors='coerce')
    demo = demo.sort_values(['race_date', 'race_id', '_prog', 'entry_id'], kind='mergesort').drop(columns='_prog')
    return {'manifest': manifest, 'selection': selection, 'config': config, 'model': model, 'cols': cols,
            'method': method, 'temperature': float(selection.get('temperature') or 1.0), 'demo': demo.reset_index(drop=True)}


def state() -> dict:
    """Verified artifacts, cached until any of the files changes."""
    sig = _signature()
    with _lock:
        if _cache.get('sig') != sig:
            _cache.clear()
            _cache.update(sig=sig, state=_load())
        return _cache['state']


def races(st: dict) -> list[dict]:
    g = st['demo'].groupby('race_id', sort=False)
    first = g.first()
    out = [{'race_id': rid, 'race_date': first.at[rid, 'race_date'], 'track': first.at[rid, 'track'],
            'race_number': int(first.at[rid, 'race_number']), 'runners': int(n)} for rid, n in g.size().items()]
    return out


def race_card(st: dict, race_id: str) -> pd.DataFrame:
    """The pre-race rows of one validation race (features only). Unknown race IDs are refused."""
    rows = st['demo'][st['demo']['race_id'] == race_id]
    if rows.empty:
        raise KeyError(race_id)
    return rows


def _fmt(col: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'unknown'
    if col in PERCENT_FEATURES:
        return f'{100 * float(value):.0f}%'
    if col == 'distance_furlongs':
        return f'{float(value):.1f}'
    if col == 'race_prize':
        return f'{float(value):,.0f}'
    v = float(value)
    return f'{v:.0f}' if v.is_integer() else f'{v:.1f}'


def predict(st: dict, race_id: str) -> list[dict]:
    """Run the saved model on one race's pre-race features and return runners ranked by race win probability."""
    from academic_training_experiment_v1 import race_probabilities      # the experiment's own race normalisation
    rows = race_card(st, race_id)
    x = rows[st['cols']].to_numpy(float)
    raw = st['model'].predict_proba(x)[:, 1]
    probs = race_probabilities(rows, raw, st['method'], st['temperature'])
    pre = st['model'][:-1]                                               # the fitted imputer + scaler
    z = pre.transform(x)
    coef = st['model'].named_steps['classifier'].coef_[0]
    contrib = z * coef
    out = []
    for i, r in enumerate(rows.itertuples(index=False)):
        order = np.argsort(-contrib[i])
        ups = [(st['cols'][j], contrib[i, j]) for j in order[:2] if contrib[i, j] > 0]
        down = [(st['cols'][j], contrib[i, j]) for j in order[::-1][:1] if contrib[i, j] < 0]
        out.append({'entry_id': r.entry_id, 'program_number': r.program_number, 'horse_key': r.horse_key,
                    'probability': float(probs[i]), 'raw_score': float(raw[i]),
                    'reasons_up': [f'{FEATURE_LABELS.get(c, c)} ({_fmt(c, getattr(r, c))})' for c, _ in ups],
                    'reasons_down': [f'{FEATURE_LABELS.get(c, c)} ({_fmt(c, getattr(r, c))})' for c, _ in down]})
    out.sort(key=lambda d: (-d['probability'], d['entry_id']))
    for k, d in enumerate(out, 1):
        d['rank'] = k
    return out


def reveal(race_id: str, prediction: list[dict]) -> list[dict]:
    """Attach the actual finish to an already computed prediction (it is not changed). Reads labels only now,
    only after checking labels.csv against the manifest, and only this race's rows."""
    manifest = _json(DATASET_DIR / 'manifest.json')
    path = DATASET_DIR / 'labels.csv'
    if _sha(path) != manifest['files']['labels.csv']:
        raise DemoUnavailable('labels.csv does not match the dataset manifest')
    labels = pd.read_csv(path, dtype={'entry_id': str})
    labels = labels[labels['race_id'] == race_id].set_index('entry_id')
    return [dict(d, finish_position=int(labels.at[d['entry_id'], 'finish_position']),
                 won=int(labels.at[d['entry_id'], 'won'])) for d in prediction]


def performance(st: dict) -> dict:
    """Held-out TEST and validation figures exactly as saved by the frozen experiment (nothing recomputed)."""
    test = _json(EXPERIMENT_DIR / 'test_metrics.json')
    val = _json(EXPERIMENT_DIR / 'validation_metrics.json')
    final = test['final_model']
    tabnet_keys = [k for k in val['candidates'] if k.startswith('tabnet/')]
    tabnet = min(tabnet_keys, key=lambda k: val['candidates'][k]['summary']['race_log_loss']) if tabnet_keys else None

    def row(key):
        s, ci = test['results'][key]['summary'], test['results'][key]['ci']
        return {'key': key, 'accuracy': s['top_pick_accuracy'], 'accuracy_ci': ci['top_pick_correct'],
                'log_loss': s['race_log_loss'], 'log_loss_ci': ci['log_loss'], 'brier': s['race_brier_score']}
    return {'final': row(final), 'tabnet': row(tabnet) if tabnet else None,
            'random_accuracy': test['results']['uniform']['random_expected_top_pick'],
            'uniform_log_loss': test['results']['uniform']['summary']['race_log_loss'],
            'test_races': test['test_races'], 'test_runners': test['test_runners'],
            'validation_races': st['config']['splits']['validation']['races'],
            'train_races': st['config']['splits']['train']['races'],
            'logistic_c': st['selection'].get('logistic_C'), 'tabnet_best_epoch': val.get('tabnet_best_epoch'),
            'improvement': test['final_minus_uniform_log_loss'],
            'artifacts': {'dataset': DATASET_DIR.name, 'experiment': EXPERIMENT_DIR.name, 'source': ARTIFACT_SOURCE}}


def model_insights(st: dict, top: int = 6) -> list[dict]:
    """The largest standardised coefficients of the saved model, in plain words."""
    coef = st['model'].named_steps['classifier'].coef_[0]
    order = np.argsort(-np.abs(coef))[:top]
    return [{'feature': FEATURE_LABELS.get(st['cols'][j], st['cols'][j]), 'weight': float(coef[j]),
             'direction': 'raises' if coef[j] > 0 else 'lowers'} for j in order]


def held_out_example() -> dict | None:
    """One race from the SAVED held-out test predictions (precomputed by the experiment; read, not rescored): the
    first race of the most common field size, the same rule as the experiment's SUMMARY.md."""
    path = EXPERIMENT_DIR / 'test_predictions.csv'
    if not path.is_file():
        return None
    pred = pd.read_csv(path, dtype={'program_number': str})
    sizes = pred.groupby('race_id').size()
    race = sorted(sizes[sizes == int(sizes.mode().min())].index)[0]
    rows = pred[pred['race_id'] == race].sort_values('rank')
    return {'race_id': race, 'race_date': rows['race_date'].iloc[0], 'track': rows['track'].iloc[0],
            'runners': rows[['rank', 'program_number', 'horse_key', 'probability', 'finish_position']].to_dict('records')}
