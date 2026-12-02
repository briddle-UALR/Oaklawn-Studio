"""V2 research results for Studio (V2.10): the completed model comparison, the frozen V2 models' saved predictions on
historical validation races, and the feature-contract audit that decides whether a new race can be predicted.

Read-only. Nothing here trains, scores the November-December test split, or runs a model: the per-runner predictions were
precomputed once by tools/v2_research_predictions.py from the frozen artifacts, for September-October 2023 races only.
Paths are fixed or set by the machine owner in environment variables before Studio starts; none comes from a request.
Every file is checked against its recorded SHA-256; if anything is missing or changed, the page explains instead of guessing.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pandas as pd

BASE = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'v2_development'
ENV_FROZEN, ENV_VIEW = 'OAKLAWN_V2_FROZEN_DIR', 'OAKLAWN_V2_VIEW_DIR'
MISSING_HELP = ('The V2 research files are not on this machine. Equibase data, derived datasets and models stay local and are '
                'not in the repository; see docs/V2_FINAL_EVALUATION.md.')
PROB_TOLERANCE = 1e-3                     # CSV values carry 6 significant figures


class ResearchUnavailable(RuntimeError):
    """Research artifacts are missing, changed or inconsistent."""


# ------------------------------------------------------------------------------------------------ presentation
MODELS = {   # key -> (label, short description, uses market information)
    'primary': ('V2 CatBoost race softmax', 'Selected research model · 207 features', True),
    'no_odds': ('V2 CatBoost, no odds', 'No morning line or past odds · 100 features', False),
    'logistic': ('V2 logistic regression', 'Same 207 features · simpler model', True),
    'v1': ('V1 logistic regression', 'Original 49 features', True),
    'tabnet': ('TabNet (academic)', 'V1 architecture · 60 features', True),
    'morning_line': ('Morning line', 'Printed odds only, calibrated', True)}
EXPLAINED = {'primary', 'no_odds', 'logistic'}
RACE_COLUMNS = ['distance_furlongs', 'is_turf', 'is_synthetic', 'log_purse', 'field_size',
                'cat_maiden_claiming', 'cat_maiden_special', 'cat_claiming', 'cat_starter', 'cat_allowance', 'cat_stakes', 'cat_other']
ESSENTIAL = ['post_position', 'morning_line_implied', 'horse_age', 'actual_weight']
GROUPS = [
    ('Horse performance', ['past_starts', 'past_wins', 'career_win_smoothed', 'last_finish', 'days_since_last']),
    ('Recent form', ['nf_avg3', 'top3_rate_last5', 'beaten_lengths_avg3', 'last_finish_fraction']),
    ('Speed and consistency', ['last_speed', 'avg_speed_last_3', 'best_speed_last_5', 'speed_trend', 'speed_std5']),
    ('Jockey and trainer', ['jockey_all_win_smoothed', 'jockey_90d_win_smoothed', 'trainer_all_win_smoothed', 'trainer_90d_win_smoothed',
                            'jh_starts', 'trainer_change']),
    ('Workouts', ['works_last_30d', 'days_since_last_work', 'work_rank_pct_avg3', 'bullet_last3']),
    ('Relative to the field', ['cf_speed_rank_pct', 'cf_speed_vs_field', 'cf_class_today_vs_field', 'cf_jockey_vs_field',
                               'cf_form_vs_field', 'cf_post_norm', 'cf_field_early_speed_others'])]
WARNINGS = {'hist_unverified': 'Identity unverified: no history used', 'hist_first_time_starter': 'First-time starter',
            'speed_missing': 'No speed figure in recent races', 'work_record_missing': 'No published workouts',
            'ml_missing': 'No morning line', 'jockey_unknown': 'Jockey record unknown', 'trainer_unknown': 'Trainer record unknown'}
LABELS = {
    'post_position': 'Post', 'morning_line_implied': 'Morning line', 'horse_age': 'Age', 'actual_weight': 'Weight (lb)',
    'past_starts': 'Lifetime starts', 'past_wins': 'Lifetime wins', 'career_win_smoothed': 'Career win rate (adjusted)',
    'last_finish': 'Last finish', 'days_since_last': 'Days since last race', 'nf_avg3': 'Finish position, last 3 (0 = won)',
    'top3_rate_last5': 'Top-3 rate, last 5', 'beaten_lengths_avg3': 'Lengths beaten, last 3', 'last_finish_fraction': 'Last finish / field',
    'last_speed': 'Last speed figure', 'avg_speed_last_3': 'Speed figure, average of 3', 'best_speed_last_5': 'Best speed figure, last 5',
    'speed_trend': 'Speed trend', 'speed_std5': 'Speed consistency (spread)', 'jockey_all_win_smoothed': 'Jockey win rate',
    'jockey_90d_win_smoothed': 'Jockey win rate, 90 days', 'trainer_all_win_smoothed': 'Trainer win rate',
    'trainer_90d_win_smoothed': 'Trainer win rate, 90 days', 'jh_starts': 'Starts with this jockey', 'trainer_change': 'New trainer',
    'works_last_30d': 'Workouts, 30 days', 'days_since_last_work': 'Days since last workout', 'work_rank_pct_avg3': 'Workout rank, last 3 (0 = fastest)',
    'bullet_last3': 'Bullet workout, last 3', 'cf_speed_rank_pct': 'Speed rank in field (0 = best)', 'cf_speed_vs_field': 'Speed vs field average',
    'cf_class_today_vs_field': 'Class rating vs field', 'cf_jockey_vs_field': 'Jockey vs field', 'cf_form_vs_field': 'Recent form vs field',
    'cf_post_norm': 'Post (0 = rail, 1 = widest)', 'cf_field_early_speed_others': 'Other early-speed horses',
    'cf_ml_rank_pct': 'Morning-line rank in field', 'cf_ml_vs_best_rival': 'Morning line vs favourite', 'cf_ml_share': 'Morning-line share',
    'cf_last_class_vs_field': 'Last class rating vs field', 'cf_trainer_vs_field': 'Trainer vs field', 'cf_weight_vs_field': 'Weight vs field',
    'speed_best_minus_last': 'Below best speed figure', 'odds_implied_last': 'Odds in last race', 'odds_implied_avg3': 'Odds, last 3 races',
    'log_days_since_last': 'Days since last race', 'surface_win_pct': 'Win rate on this surface', 'early_pos_avg5': 'Early position, last 5'}
PCT = {'morning_line_implied', 'career_win_smoothed', 'top3_rate_last5', 'jockey_all_win_smoothed', 'jockey_90d_win_smoothed',
       'trainer_all_win_smoothed', 'trainer_90d_win_smoothed'}


def card_columns() -> list[str]:
    cols = RACE_COLUMNS + ESSENTIAL + [c for _, g in GROUPS for c in g] + list(WARNINGS)
    return list(dict.fromkeys(cols))


LABELS.update({
    'avg_finish_last_3': 'Average finish, last 3', 'beaten_lengths_last': 'Lengths beaten last time', 'career_win_pct': 'Career win rate',
    'claim_change_log': 'Claim price vs last race', 'claimed_last': 'Claimed last time', 'claiming_move': 'Move into or out of claiming',
    'class_rating_avg3': 'Class rating, last 3', 'class_rating_today_missing': 'No class rating on the card', 'class_rating_today_v2': 'Class rating on the card',
    'class_rating_trend': 'Class rating trend', 'dist_cat_starts': 'Starts at sprint/route', 'dist_cat_win_smoothed': 'Win rate at sprint/route',
    'distance_change_last': 'Distance change vs last race', 'distance_furlongs': 'Distance', 'distance_starts': 'Starts at this distance',
    'distance_win_pct': 'Win rate at this distance', 'distance_win_smoothed': 'Win rate at this distance (adjusted)', 'early_behind_avg5': 'Lengths behind early, last 5',
    'early_pos_last': 'Early position last time', 'field_size': 'Field size', 'gap_prev_start': 'Gap between last two races', 'gate_work_share5': 'Gate workouts, last 5',
    'is_route': 'Route race', 'jh_win_smoothed': 'Win rate with this jockey', 'last_class_rating': 'Last class rating', 'last_work_furlongs': 'Last workout distance',
    'last_work_rank_pct': 'Last workout rank', 'last_work_sec_per_f': 'Last workout pace (s per furlong)', 'late_gain_avg5': 'Ground made up late, last 5',
    'led_early_share5': 'Led early, last 5', 'log_claim_price': 'Claim price', 'log_purse': 'Purse', 'maiden_to_winners': 'First race out of maidens',
    'nf_avg5': 'Finish position, last 5 (0 = won)', 'nf_last': 'Finish position last time (0 = won)', 'nf_std5': 'Consistency of finishes',
    'purse_change_log': 'Purse vs last race', 'recent_lines_known': 'Past races on record', 'speed_best_minus_avg': 'Best vs average speed figure',
    'speed_change_last': 'Speed figure change', 'speed_figs_last5': 'Speed figures on record, last 5', 'speed_missing': 'No speed figure',
    'speed_slope3': 'Speed figure trend, last 3', 'starts_last_90d': 'Races, last 90 days', 'starts_last_180d': 'Races, last 180 days',
    'starts_last_365d': 'Races, last year', 'style_early': 'Early-speed running style', 'surface_lines_nf_avg': 'Finishes on this surface',
    'surface_lines_starts': 'Races on this surface', 'surface_starts': 'Starts on this surface', 'surface_switch': 'Surface switch',
    'surface_win_smoothed': 'Win rate on this surface (adjusted)', 'th_starts': 'Starts for this trainer', 'th_win_smoothed': 'Win rate for this trainer',
    'track_starts': 'Starts at this track', 'track_win_pct': 'Win rate at this track', 'track_win_smoothed': 'Win rate at this track (adjusted)',
    'trainer_unknown': 'Trainer record unknown', 'wet_starts': 'Starts on wet tracks', 'wet_win_smoothed': 'Win rate on wet tracks',
    'wins_last5': 'Wins, last 5', 'work_best_rank_pct5': 'Best workout rank, last 5', 'worked_since_last_start': 'Worked since last race',
    'works_last_60d': 'Workouts, 60 days', 'works_since_last_start': 'Workouts since last race', 'jockey_starts': 'Jockey: earlier rides',
    'jockey_win_pct': 'Jockey win rate', 'trainer_starts': 'Trainer: earlier runners', 'trainer_win_pct': 'Trainer win rate',
    'cf_field_size': 'Horses on the card', 'cf_known_speed_share': 'Field with speed figures', 'cf_lone_early_speed': 'Only early-speed horse',
    'cf_post_bias_ae_smoothed': 'Post position record at this track', 'cf_post_bias_starts': 'Post position sample size', 'cf_post_rail': 'Rail post',
    'cf_post_rank': 'Post order on the card'})
_CF_BASE = {'speed': 'Speed figure', 'best_speed': 'Best speed figure', 'last_class': 'Last class rating', 'class_today': 'Class rating',
            'weight': 'Weight', 'form': 'Recent finishes', 'career_win': 'Career win rate', 'jockey_90d': 'Jockey 90-day win rate',
            'jockey': 'Jockey win rate', 'trainer': 'Trainer win rate', 'ml': 'Morning line', 'early_pos': 'Early position'}
_CF_SUFFIX = {'rank_pct': 'rank in field', 'vs_field': 'vs field average', 'vs_best_rival': 'vs best rival'}
_PERSON_METRIC = {'starts': ('earlier rides', 'earlier runners'), 'win_smoothed': ('win rate',) * 2, 'ae_smoothed': ('wins vs expected',) * 2,
                  'top3_rate': ('top-3 rate',) * 2}
_WINDOW = {'30d': ', 30 days', '60d': ', 60 days', '90d': ', 90 days', 'all': '', 'track': ' at this track'}


def label(col: str) -> str:
    if col in LABELS:
        return LABELS[col]
    if col.startswith('cf_'):
        for suffix, words in _CF_SUFFIX.items():
            base = col[3:-len(suffix) - 1] if col.endswith('_' + suffix) else None
            if base in _CF_BASE:
                return f'{_CF_BASE[base]} {words}'
    for i, role in enumerate(('jockey', 'trainer')):
        for window, wtext in _WINDOW.items():
            for metric, names in _PERSON_METRIC.items():
                if col == f'{role}_{window}_{metric}':
                    return f'{role.capitalize()} {names[i]}{wtext}'
    return col.replace('_', ' ').capitalize()


def fmt(col: str, value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return '—'
    if col in PCT:
        return f'{value * 100:.0f}%' if col != 'morning_line_implied' else odds(value)
    if col in ('trainer_change', 'bullet_last3'):
        return 'Yes' if value >= 0.5 else 'No'
    if float(value).is_integer():
        return f'{int(value)}'
    return f'{value:.2f}'


def odds(implied: float) -> str:
    """An implied chance as fractional odds, as printed on a card (approximate)."""
    if not implied or implied != implied or implied <= 0:
        return '—'
    return f'{(1 - implied) / implied:.1f}-1'.replace('.0-1', '-1')


# ------------------------------------------------------------------------------------------------------- loading
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    if not path.is_file():
        raise ResearchUnavailable(f'missing {path.name}. {MISSING_HELP}')
    return json.loads(path.read_text(encoding='utf-8'))


def frozen_dir() -> Path:
    if os.environ.get(ENV_FROZEN):
        return Path(os.environ[ENV_FROZEN])
    found = sorted((BASE / 'models').glob('v2_final_*')) if (BASE / 'models').is_dir() else []
    if not found:
        raise ResearchUnavailable(MISSING_HELP)
    return found[-1]


_lock = threading.Lock()
_cache: dict = {}


def _load_summary() -> dict:
    """Frozen selection, test results and the development results of the same run (aggregates only)."""
    fdir = frozen_dir()
    frozen = _json(fdir / 'FROZEN.json')
    for name, digest in frozen.get('files', {}).items():
        if not (fdir / name).is_file() or _sha(fdir / name) != digest:
            raise ResearchUnavailable(f'{name} is missing or changed since the models were frozen')
    run = BASE / 'experiments' / frozen['experiment_run']
    return {'dir': fdir, 'frozen': frozen, 'test': _json(fdir / 'test_results.json'), 'v26': _json(run / 'v26_results.json'),
            'v27': _json(run / 'v27_results.json'), 'v28': _json(run / 'v28_results.json')}


def _load_view(fdir: Path, frozen_sha: str) -> dict:
    vdir = Path(os.environ.get(ENV_VIEW) or BASE / 'research_views' / fdir.name)
    manifest = _json(vdir / 'manifest.json')
    if manifest.get('frozen_json_sha256') != frozen_sha:
        raise ResearchUnavailable('the saved research predictions do not belong to these frozen models')
    for name, digest in manifest['files'].items():
        if not (vdir / name).is_file() or _sha(vdir / name) != digest:
            raise ResearchUnavailable(f'{name} is missing or changed since it was saved')
    preds = pd.read_csv(vdir / 'predictions.csv', dtype={'program_number': str, 'entry_id': str}, keep_default_na=False,
                        na_values=[''])
    sums = preds.groupby('race_id')[[f'p_{k}' for k in MODELS]].sum()
    if not ((sums - 1).abs() < PROB_TOLERANCE).all().all():
        raise ResearchUnavailable('saved race probabilities do not add up to 100%')
    if preds['race_date'].max() > '2023-10-31':
        raise ResearchUnavailable('the saved predictions include test-period races, which Studio never shows')
    card = pd.read_csv(vdir / 'card.csv', dtype={'entry_id': str}, keep_default_na=False, na_values=['']).set_index('entry_id')
    outcomes = pd.read_csv(vdir / 'outcomes.csv', dtype={'entry_id': str}).set_index('entry_id')['won']
    return {'manifest': manifest, 'predictions': preds, 'card': card, 'outcomes': outcomes}


def _signature() -> tuple:
    try:
        fdir = frozen_dir()
    except ResearchUnavailable:
        return ('missing',)
    vdir = Path(os.environ.get(ENV_VIEW) or BASE / 'research_views' / fdir.name)
    files = [fdir / 'FROZEN.json', fdir / 'test_results.json', vdir / 'manifest.json', vdir / 'predictions.csv']
    return tuple((str(p), p.stat().st_mtime_ns) if p.is_file() else (str(p), None) for p in files)


def summary() -> dict:
    with _lock:
        sig = ('summary',) + _signature()
        if _cache.get('summary_sig') != sig:
            _cache['summary'] = _load_summary()
            _cache['summary_sig'] = sig
        return _cache['summary']


def view() -> dict:
    s = summary()
    with _lock:
        sig = ('view',) + _signature()
        if _cache.get('view_sig') != sig:
            _cache['view'] = _load_view(s['dir'], _sha(s['dir'] / 'FROZEN.json'))
            _cache['view_sig'] = sig
        return _cache['view']


# ---------------------------------------------------------------------------------------------------- model lab
def comparison(s: dict) -> list[dict]:
    """One row per model: development validation (Sep-Oct) and the single test round (Nov-Dec) kept apart."""
    f, test = s['frozen'], s['test']['models']
    v26 = s['v26']['final']
    rows = [('primary', s['v28'].get('final/catboost_querysoftmax_' + f['models']['primary']['config']), 'primary', f['models']['primary']),
            ('no_odds', s['v28'].get('final/catboost_querysoftmax_' + f['models']['secondary_no_market']['config']), 'secondary_no_market',
             f['models']['secondary_no_market']),
            ('logistic', s['v27'].get('final/lr_enhanced'), 'academic_logistic_full', f['models']['academic_logistic_full']),
            ('v1', s['v27'].get('final/lr_v1_original_49'), 'V1 logistic (saved)', None),
            ('tabnet', s['v27'].get('final/tabnet_v1arch_optimized'), None, None),
            ('morning_line', v26.get('morning_line_calibrated'), 'Calibrated morning line', None)]
    out = []
    for key, dev, test_key, frozen_model in rows:
        name, desc, market = MODELS[key]
        dev = dev or {}
        out.append({'key': key, 'name': name, 'description': desc, 'market': market, 'selected': key == 'primary',
                    'features': dev.get('features') or (len(frozen_model['features']) if frozen_model else None),
                    'train_seconds': (frozen_model or {}).get('train_seconds', dev.get('train_seconds')),
                    'device': (frozen_model or {}).get('device', 'GPU' if 'catboost' in str(dev.get('model', '')) else 'CPU'),
                    'version': f['created_utc'][:10] + ' freeze' if frozen_model else ('V1 (2026-10-31)' if key == 'v1' else 'V2 development run'),
                    'dev': dev, 'test': test.get(test_key) if test_key else None})
    return out


def lab_summary() -> dict:
    s = summary()
    return {'rows': comparison(s), 'test_meta': {k: s['test'][k] for k in ('races', 'runners', 'dates', 'disclosure', 'evaluated_utc')},
            'paired': s['test']['paired'], 'oaklawn': s['test']['oaklawn'], 'selection': s['frozen']['selection'],
            'frozen_dir': s['dir'].name, 'created': s['frozen']['created_utc']}


# -------------------------------------------------------------------------------------------- research races
def tracks(v: dict) -> list[dict]:
    g = v['predictions'].groupby('track')['race_id'].nunique().sort_values(ascending=False)
    return [{'code': t, 'races': int(n)} for t, n in g.items()]


def races(v: dict, track: str) -> list[dict]:
    p = v['predictions']
    first = p[p['track'] == track].drop_duplicates('race_id').sort_values(['race_date', 'race_number'])
    return [{'race_id': r.race_id, 'label': f'{r.race_date} · race {int(r.race_number)}'} for r in first.itertuples()]


def race_info(v: dict, race_id: str) -> dict:
    p = v['predictions']
    rows = p[p['race_id'] == race_id]
    first = v['card'].loc[rows['entry_id'].iloc[0]]
    cats = {c: first.get(c) for c in RACE_COLUMNS if c.startswith('cat_')}
    category = next((c[4:].replace('_', ' ') for c, val in cats.items() if val == 1), 'other')
    surface = 'Turf' if first.get('is_turf') == 1 else 'All-weather' if first.get('is_synthetic') == 1 else 'Dirt'
    purse = first.get('log_purse')
    return {'race_id': race_id, 'date': rows['race_date'].iloc[0], 'track': rows['track'].iloc[0], 'number': int(rows['race_number'].iloc[0]),
            'distance': fmt('distance_furlongs', first.get('distance_furlongs')) + ' furlongs', 'surface': surface,
            'category': category.capitalize(), 'purse': f'${pow(2.718281828459045, purse) - 1:,.0f}' if purse == purse and purse else '—',
            'field_size': fmt('field_size', first.get('field_size')), 'starters': int(len(rows))}


def prediction(v: dict, race_id: str, model: str, compare: str | None) -> list[dict]:
    """Saved predictions for one race, sorted by the chosen model; outcomes are NOT included (see reveal)."""
    if model not in MODELS or (compare and compare not in MODELS):
        raise ValueError('unknown model')
    p = v['predictions'][v['predictions']['race_id'] == race_id].sort_values(f'rank_{model}')
    out = []
    for r in p.to_dict('records'):
        c = v['card'].loc[r['entry_id']]
        row = {'entry_id': r['entry_id'], 'program': r['program_number'], 'name': c.get('runner_name') or '—',
               'rank': int(r[f'rank_{model}']), 'prob': float(r[f'p_{model}']),
               'essential': [(label(k), fmt(k, c.get(k))) for k in ESSENTIAL],
               'groups': [(g, [(label(k), fmt(k, c.get(k))) for k in cols]) for g, cols in GROUPS],
               'warnings': [text for k, text in WARNINGS.items() if c.get(k) == 1],
               'up': [label(x) for x in str(r.get(f'{model}_up') or '').split(';') if x] if model in EXPLAINED else None,
               'down': [label(x) for x in str(r.get(f'{model}_down') or '').split(';') if x] if model in EXPLAINED else None}
        if compare:
            row['compare_rank'], row['compare_prob'] = int(r[f'rank_{compare}']), float(r[f'p_{compare}'])
        out.append(row)
    return out


def reveal(v: dict, rows: list[dict]) -> list[dict]:
    for r in rows:
        r['won'] = bool(v['outcomes'].get(r['entry_id'], 0) == 1)
    return rows


# ------------------------------------------------------------------------------------------- data quality
CHECK_TITLES = {
    'no_post_race_inputs': 'No race results or final odds among the inputs', 'core_size_20_to_30': 'Compact feature set has 20-30 features',
    'primary_configs_card_time_only': 'Main feature sets use only race-card information',
    'card_entries_reproduce_starter_values': 'Card entries reproduce each starter\'s values', 'original_49_preserved': 'Original 49 V1 features unchanged',
    'all_config_columns_exist': 'Every listed feature exists', 'unverified_rows_have_no_horse_history': 'Unverified horses get no history',
    'surface_matches_v1': 'Surface matches the V1 dataset', 'ml_share_sums_to_one': 'Morning-line shares add up per race',
    'rank_pct_in_unit_interval': 'Field rankings are within range'}


def dataset_quality() -> dict:
    """Aggregate checks of the research dataset behind the frozen models (no runner rows)."""
    s = summary()
    ddir = BASE / 'datasets' / s['frozen']['dataset']
    manifest, report = _json(ddir / 'manifest.json'), _json(ddir / 'quality_report.json')
    if _sha(ddir / 'manifest.json') != s['frozen'].get('dataset_manifest_sha256'):
        raise ResearchUnavailable('the research dataset is not the one the models were frozen on')
    prereq = manifest.get('prerequisites', {})
    membership = manifest.get('starter_membership_audit', {})
    return {'dataset': ddir.name, 'result': report['result'],
            'checks': [(CHECK_TITLES.get(k, k.replace('_', ' ')), v['status']) for k, v in report['checks'].items()],
            'rows': prereq.get('rows'), 'races': prereq.get('races'), 'card_known_not_before_race': prereq.get('card_known_not_before_race'),
            'late_scratch_races': membership.get('races_where_starters_differ_from_card_field'),
            'also_eligible': membership.get('starters_entered_also_eligible'), 'configs': {k: len(v) for k, v in manifest['feature_configs'].items()}}


# ------------------------------------------------------------------------------------------ feature contract
def readiness() -> dict:
    """Audit feature names from metadata without reading predictions or loading models."""
    import racing_document_v1 as rd
    try:
        fdir = frozen_dir()
        frozen = _json(fdir / 'FROZEN.json')
        models = {}
        for frozen_key, model_key in (('primary', 'primary'), ('secondary_no_market', 'no_odds'),
                                      ('academic_logistic_full', 'logistic')):
            name = f'{frozen_key}_features.json'
            path = fdir / name
            contents = path.read_bytes()
            if hashlib.sha256(contents).hexdigest() != frozen['files'][name]:
                raise ResearchUnavailable(f'{name} changed since the models were frozen')
            columns = json.loads(contents)
            if (not isinstance(columns, list) or not columns or not all(isinstance(c, str) and c for c in columns)
                    or columns != frozen['models'][frozen_key]['features']):
                raise ResearchUnavailable(f'{name} is inconsistent with the frozen model manifest')
            models[MODELS[model_key][0]] = columns
    except (ResearchUnavailable, OSError, ValueError, KeyError, TypeError) as exc:
        return {'error': str(exc), 'models': []}
    return {'error': None, 'models': rd.model_audit(models)}
