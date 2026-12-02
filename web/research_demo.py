"""Multi-source research views for the AI Prediction Demo: held-out Equibase predictions and the full-history model's status.

Read-only. Paths are fixed, or set by the machine owner in two environment variables before Studio starts; none comes from a
web request. Every prediction shown here was saved by the frozen experiment on races its model never trained on; nothing is
recomputed. The all-data model is never run on a historical race, because it trained on all of them: its page reports its
status and offers no prediction or accuracy figure. Outcomes are returned only by reveal().

Equibase data and models are local to this machine and are not in the repository, so a fresh checkout shows an explanation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'academic_multisource_experiments'
DEFAULT_DATASET_DIR = ROOT / 'datasets' / 'multisource_academic_dataset_v1_77b13f9bd637'
DEFAULT_EXPERIMENT_DIR = ROOT / 'experiments' / 'multisource_20261031T064111Z_433582'
ENV_DATASET, ENV_EXPERIMENT = 'OAKLAWN_RESEARCH_DATASET_DIR', 'OAKLAWN_RESEARCH_EXPERIMENT_DIR'
DATASET_DIR = Path(os.environ.get(ENV_DATASET) or DEFAULT_DATASET_DIR)
EXPERIMENT_DIR = Path(os.environ.get(ENV_EXPERIMENT) or DEFAULT_EXPERIMENT_DIR)
DEFAULT_TRACK = 'OP'
OUTCOME_COLUMNS = ('won', 'finish_position')
CARD_COLUMNS = ['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number', 'horse_key', 'post_position', 'distance_furlongs',
                'morning_line_implied', 'horse_age', 'actual_weight', 'past_starts', 'past_wins', 'last_finish', 'last_speed', 'days_since_last',
                'jockey_win_pct', 'trainer_win_pct', 'is_dirt', 'is_turf', 'is_synthetic']
FEATURE_LABELS = {
    'post_position': 'Post position', 'distance_furlongs': 'Distance (furlongs)', 'field_size': 'Field size on the card', 'horse_age': 'Age',
    'actual_weight': 'Weight carried (lb)', 'days_since_last': 'Days since last start', 'past_starts': 'Lifetime starts', 'past_wins': 'Lifetime wins',
    'career_win_pct': 'Career win rate', 'last_finish': 'Last finish', 'avg_finish_last_3': 'Average finish, last 3', 'surface_starts': 'Starts on this surface',
    'surface_win_pct': 'Win rate on this surface', 'jockey_starts': 'Jockey: earlier rides', 'jockey_win_pct': 'Jockey win rate', 'trainer_starts': 'Trainer: earlier runners',
    'trainer_win_pct': 'Trainer win rate', 'is_dirt': 'Dirt race', 'is_turf': 'Turf race', 'is_synthetic': 'All-weather race', 'history_known': 'Verified identity',
    'source_is_equibase': 'North American race', 'morning_line_implied': 'Morning-line chance', 'ml_known': 'Morning line printed', 'class_rating_today': 'Class rating on the card',
    'apprentice_allowance': 'Apprentice allowance', 'log_purse': 'Purse', 'log_claim_price': 'Claim price', 'is_claiming': 'Claiming race', 'is_maiden': 'Maiden race',
    'is_stakes': 'Stakes race', 'is_allowance': 'Allowance race', 'is_female': 'Filly or mare', 'is_intact_male': 'Colt or horse', 'blinkers': 'Blinkers code', 'lasix': 'Lasix',
    'first_time_starter': 'First-time starter', 'recent_lines_known': 'Past-performance lines', 'last_speed': 'Last speed figure', 'avg_speed_last_3': 'Average speed figure, last 3',
    'best_speed_last_5': 'Best speed figure, last 5', 'last_class_rating': 'Last class rating', 'last_finish_fraction': 'Last finish relative to field', 'distance_starts': 'Starts at similar distance',
    'distance_win_pct': 'Win rate at similar distance', 'track_starts': 'Starts at this track', 'track_win_pct': 'Win rate at this track', 'works_last_30d': 'Workouts, last 30 days',
    'days_since_last_work': 'Days since last workout', 'last_work_rank_pct': 'Last workout rank'}
TRACK_NAMES = {'OP': 'Oaklawn Park'}
FAMILY_LABELS = {'equibase_full': 'Equibase only, all features', 'equibase_common': 'Equibase only, shared features', 'combined_common': 'Equibase + Hong Kong, shared features'}
ALGORITHM_LABELS = {'logistic': 'Logistic regression', 'tabnet': 'TabNet'}


class DemoUnavailable(RuntimeError):
    """The research artifacts are missing, changed or inconsistent; the page explains instead of guessing."""


_lock = threading.Lock()
_cache: dict = {}
MISSING_HELP = ('The multi-source research files are not on this machine. Equibase data and models are kept local and are not in the repository; '
                'see "Reproduce the model results" in the README. The Hong Kong demonstration is separate.')


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    if not path.is_file():
        raise DemoUnavailable(f'missing {path.name}. {MISSING_HELP}')
    return json.loads(path.read_text(encoding='utf-8'))


def model_label(key: str) -> str:
    family, _, algorithm = key.partition('/')
    return f"{ALGORITHM_LABELS.get(algorithm, algorithm)} · {FAMILY_LABELS.get(family, family)}"


def _load() -> dict:
    if not DATASET_DIR.is_dir() or not EXPERIMENT_DIR.is_dir():
        raise DemoUnavailable(MISSING_HELP)
    manifest = _json(DATASET_DIR / 'manifest.json')
    selection = _json(EXPERIMENT_DIR / 'selection.json')
    metrics = _json(EXPERIMENT_DIR / 'test_metrics.json')
    if selection.get('dataset_files') != manifest.get('files'):
        raise DemoUnavailable('the experiment was not trained on this dataset (the file hashes differ)')
    for name in ('features.csv', 'runners.csv'):
        if _sha(DATASET_DIR / name) != manifest['files'][name]:
            raise DemoUnavailable(f'{name} does not match the dataset manifest (changed or corrupted)')
    if metrics.get('primary_model') != selection.get('primary_model'):
        raise DemoUnavailable('the saved test results do not belong to the frozen model')
    path = EXPERIMENT_DIR / 'test_predictions.csv'
    if not path.is_file():
        raise DemoUnavailable(f'missing test_predictions.csv. {MISSING_HELP}')
    saved = pd.read_csv(path, dtype={'program_number': str, 'entry_id': str}, keep_default_na=False)
    saved['probability'] = saved['probability'].astype(float)
    primary = metrics['models'][metrics['primary_model']]['equibase_2023']
    top = saved[saved['rank'] == 1]
    if int(top['won'].sum()) != primary['correct_top_picks'] or top['race_id'].nunique() != primary['races'] or len(saved) != primary['runners']:
        raise DemoUnavailable('the saved predictions do not reproduce the saved test results')
    sums = saved.groupby('race_id')['probability'].sum()
    if not ((sums - 1).abs() < 1e-3).all():
        raise DemoUnavailable('saved race probabilities do not add up to 100%')
    features = pd.read_csv(DATASET_DIR / 'features.csv', usecols=CARD_COLUMNS, dtype={'program_number': str, 'entry_id': str}, low_memory=False)
    races = set(saved['race_id'])
    card = features[features['race_id'].isin(races)]
    names = pd.read_csv(DATASET_DIR / 'runners.csv', dtype=str, keep_default_na=False).set_index('entry_id')['runner_name']
    card = card.assign(runner_name=card['entry_id'].map(names).fillna(''))
    outcomes = saved[['race_id', 'entry_id', *OUTCOME_COLUMNS]].copy()
    return {'manifest': manifest, 'selection': selection, 'metrics': metrics, 'outcomes': outcomes,
            'predictions': saved.drop(columns=list(OUTCOME_COLUMNS)), 'card': card}


def _signature() -> tuple:
    files = [DATASET_DIR / 'manifest.json', DATASET_DIR / 'features.csv', EXPERIMENT_DIR / 'selection.json', EXPERIMENT_DIR / 'test_metrics.json', EXPERIMENT_DIR / 'test_predictions.csv']
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), None, None) for p in files)


def state() -> dict:
    sig = _signature()
    with _lock:
        if _cache.get('sig') != sig:
            _cache.clear()
            _cache.update(sig=sig, state=_load())
        return _cache['state']


def tracks(st: dict) -> list[dict]:
    counts = st['predictions'].groupby('track')['race_id'].nunique().to_dict()
    order = sorted(counts, key=lambda t: (t != DEFAULT_TRACK, -counts[t], t))
    return [{'code': t, 'name': TRACK_NAMES.get(t, t), 'races': int(counts[t])} for t in order]


def races(st: dict, track: str) -> list[dict]:
    rows = st['predictions'][st['predictions']['track'] == track]
    first = rows.groupby('race_id', sort=False).agg(race_date=('race_date', 'first'), race_number=('race_number', 'first'), runners=('race_id', 'size')).reset_index()
    first = first.sort_values(['race_date', 'race_number'])
    return [{'race_id': r.race_id, 'race_date': r.race_date, 'race_number': int(r.race_number), 'runners': int(r.runners)} for r in first.itertuples(index=False)]


def race_card(st: dict, race_id: str) -> list[dict]:
    rows = st['card'][st['card']['race_id'] == race_id]
    if rows.empty:
        raise KeyError(race_id)
    rows = rows.assign(_order=pd.to_numeric(rows['post_position'], errors='coerce')).sort_values('_order', kind='mergesort').drop(columns='_order')
    return rows.to_dict('records')


def _reasons(text: str) -> list[str]:
    return [FEATURE_LABELS.get(c, c) for c in str(text or '').split(';') if c]


def prediction(st: dict, race_id: str) -> list[dict]:
    """The frozen model's saved ranking for one race. Contains no outcome."""
    rows = st['predictions'][st['predictions']['race_id'] == race_id].sort_values('rank')
    if rows.empty:
        raise KeyError(race_id)
    names = dict(zip(st['card']['entry_id'], st['card']['runner_name']))
    return [{'entry_id': r.entry_id, 'rank': int(r.rank), 'program_number': r.program_number, 'horse_key': r.horse_key, 'runner_name': names.get(r.entry_id, ''),
             'probability': float(r.probability), 'reasons_up': _reasons(r.reasons_up), 'reasons_down': _reasons(r.reasons_down)} for r in rows.itertuples(index=False)]


def reveal(st: dict, race_id: str, predicted: list[dict]) -> list[dict]:
    """Attach the official chart result to a prediction already shown. The prediction itself does not change."""
    rows = st['outcomes'][st['outcomes']['race_id'] == race_id].set_index('entry_id')
    return [dict(d, won=int(rows.at[d['entry_id'], 'won']), finish_position=int(rows.at[d['entry_id'], 'finish_position'])) for d in predicted]


def _metric(row: dict) -> dict:
    return {'races': row['races'], 'runners': row['runners'], 'correct': row['correct_top_picks'], 'accuracy': row['top_pick_accuracy'], 'accuracy_ci': row['ci']['top_pick_correct'],
            'log_loss': row['race_log_loss'], 'log_loss_ci': row['ci']['log_loss'], 'brier': row['race_brier_score'], 'random': row['random_expected_top_pick']}


def performance(st: dict) -> dict:
    """Saved test figures, unchanged."""
    m, selection = st['metrics'], st['selection']
    primary = m['primary_model']
    rows = [dict(_metric(v['equibase_2023']), key=k, label=model_label(k), primary=k == primary) for k, v in m['models'].items()]
    rows.sort(key=lambda r: r['log_loss'])
    base = m['baselines']['equibase_2023']
    family = primary.split('/')[0]
    logistic, tabnet = m['models'][f'{family}/logistic']['equibase_2023'], m['models'][f'{family}/tabnet']['equibase_2023']
    oak = m.get('oaklawn')
    combined = m['models'].get('combined_common/logistic', {}).get('hk_cc0')
    hk_only = m['baselines']['hk_cc0'].get('existing_hk_only_model_saved_result')
    splits = st['manifest']['splits']
    return {'primary': next(r for r in rows if r['primary']), 'primary_label': model_label(primary), 'rows': rows, 'morning_line': _metric(base['morning_line']), 'uniform': _metric(base['uniform']),
            'oaklawn': None if not oak else {'dates': oak['dates'], 'primary': _metric(oak['models'][primary]), 'morning_line': _metric(oak['morning_line']), 'uniform': _metric(oak['uniform'])},
            'tracks': [dict(_metric(t), track=t['track'], name=TRACK_NAMES.get(t['track'], t['track']), morning_line_accuracy=t['morning_line_top_pick']) for t in m['per_track_primary']],
            'tabnet_beats_logistic': tabnet['race_log_loss'] < logistic['race_log_loss'], 'logistic': _metric(logistic), 'tabnet': _metric(tabnet),
            'differences': m['paired_log_loss_differences'], 'splits': splits, 'combined_on_hk': _metric(combined) if combined else None,
            'hk_only': hk_only, 'hk_uniform': _metric(m['baselines']['hk_cc0']['uniform']), 'experiment': EXPERIMENT_DIR.name, 'dataset': DATASET_DIR.name,
            'frozen_utc': selection['frozen_utc'], 'scored_utc': m['scored_utc'], 'training_cutoff': splits['equibase_2023']['train']['last_date']}


def leading_factors(st: dict, top: int = 8) -> list[dict]:
    """How often each feature was among the saved top reasons for a top pick, across the test races."""
    picks = st['predictions'][st['predictions']['rank'] == 1]
    counts = Counter(c for text in picks['reasons_up'] for c in str(text or '').split(';') if c)
    return [{'feature': FEATURE_LABELS.get(c, c), 'share': n / max(len(picks), 1)} for c, n in counts.most_common(top)]


def future_status() -> dict:
    """The full-history model: verified on disk and described, never run on a historical race and never given a score."""
    if not EXPERIMENT_DIR.is_dir():
        raise DemoUnavailable(MISSING_HELP)
    meta = _json(EXPERIMENT_DIR / 'final_model' / 'final_model_meta.json')
    art = meta['artifact']
    if _sha(EXPERIMENT_DIR / art['path']) != art['sha256']:
        raise DemoUnavailable('the full-history model does not match its recorded SHA-256')
    if meta.get('reported_performance') is not None:
        raise DemoUnavailable('the full-history model must not carry a performance figure')
    return dict(meta, label=model_label(f"{meta['family']}/{meta['algorithm']}"), feature_labels=[FEATURE_LABELS.get(c, c) for c in meta['feature_columns']])


def surface_label(row: dict) -> str:
    return 'turf' if row.get('is_turf') == 1 else 'all-weather' if row.get('is_synthetic') == 1 else 'dirt'


def isnan(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))
