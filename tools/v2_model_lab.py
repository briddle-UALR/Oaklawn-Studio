#!/usr/bin/env python3
"""V2 model lab (V2.6-V2.8): feature selection, model comparison and race-aware training on the V2 Equibase dataset.

ACADEMIC EXPERIMENT ONLY. No model is activated, nothing is written inside the project or to OneDrive, and the
November-December 2023 test split is never loaded: its rows AND labels are dropped when the dataset is read, and every
period function refuses dates after DEVELOPMENT_END.

Chronological protocol (all within January-October 2023):
  fold F1     train Jan-Apr  -> validate May-Jun     (inner: Jan-Feb -> Mar-Apr)
  fold F2     train Jan-Jun  -> validate Jul-Aug     (inner: Jan-Apr -> May-Jun)
  fold final  train Jan-Aug  -> validate Sep-Oct     (inner: Jan-Jun -> Jul-Aug)
Every choice (features, C, epochs, iterations, calibration temperature) is made on the INNER split of a fold's training
period; the fold's validation months are only scored. Imputation, scaling and clipping statistics come from training rows only.

Prediction time and field: card time for features (card-field race-relative values, no chart information about the target
race). Probabilities are normalised over the runners that actually started, which is V1's documented retrospective
post-time scoring protocol; the separate `retro_post_time` configurations add starter-derived features and are reported as
retrospective only.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import multisource_dataset_v1 as ms        # noqa: E402  forbidden post-race columns
import v2_feature_builder as vb            # noqa: E402  configuration rules

SEED = 42
DEVELOPMENT_END = '2023-10-31'
FOLDS = {'F1': {'train': ('2023-01-01', '2023-04-30'), 'valid': ('2023-05-01', '2023-06-30'), 'inner_split': '2023-03-01'},
         'F2': {'train': ('2023-01-01', '2023-06-30'), 'valid': ('2023-07-01', '2023-08-31'), 'inner_split': '2023-05-01'},
         'final': {'train': ('2023-01-01', '2023-08-31'), 'valid': ('2023-09-01', '2023-10-31'), 'inner_split': '2023-07-01'}}
MARKET_EXACT = {'morning_line_implied', 'ml_known', 'ml_missing', 'ml_share', 'odds_implied_last', 'odds_implied_avg3', 'favorite_last'}
MARKET_PREFIXES = ('cf_ml_', 'rr_ml_')
# Original columns superseded by a corrected V2 column. original_49 keeps them; optimized configurations use the replacement.
SUPERSEDED = {'class_rating_today': 'class_rating_today_v2',       # tenths scale -> speed-figure scale (identical information)
              'is_claiming': 'cat_*', 'is_maiden': 'cat_*', 'is_stakes': 'cat_*', 'is_allowance': 'cat_*'}  # overlapping flags
GROUPS = ('morning_line', 'horse_performance', 'speed_consistency', 'race_class', 'jockey', 'trainer', 'workouts',
          'track_surface', 'race_relative', 'missing_indicators')
BOOTSTRAP = 2000
EPS = 1e-15


class LabRefused(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- authorization
# Owner authorization, V2 batch 2 (2026-12-01): a separate, inactive academic experiment on the Equibase 2023 V2 dataset.
# Every fit goes through require_v2_authorization(); authorize_v2() admits only an intact, quality-passed V2 dataset.
_AUTHORIZED: dict = {'dataset': None}


def v2_authorization_problems(dataset: Path) -> list[str]:
    """[] only for an intact academic V2 dataset outside the project and OneDrive, written by the reviewed builder, whose
    quality report passed and whose primary configurations hold no forbidden, chart-sourced or starter-derived column."""
    try:
        folder = Path(dataset).resolve()
        if folder == ROOT.resolve() or ROOT.resolve() in folder.parents:
            return ['the dataset must be outside the project']
        if any(p.casefold() == 'onedrive' or p.casefold().startswith('onedrive -') for p in folder.parts):
            return ['the dataset must be outside OneDrive']
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        problems = [f'{name} differs from the dataset manifest' for name, digest in manifest['files'].items()
                    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest]
        if manifest.get('builder') != vb.BUILDER:
            problems.append('the dataset was not written by the reviewed V2 builder')
        if 'ACADEMIC' not in str(manifest.get('status', '')):
            problems.append('the dataset is not marked as academic experiment data')
        if json.loads((folder / 'quality_report.json').read_text(encoding='utf-8')).get('result') != 'PASS':
            problems.append('the dataset quality report did not pass')
        cfg = manifest.get('feature_configs', {})
        primary = set(cfg.get('core', [])) | set(cfg.get('enhanced', [])) | set(cfg.get('original_49', []))
        bad = sorted(c for c in primary if c in ms.FORBIDDEN_FEATURES or c.startswith(vb.POST_TIME_PREFIX) or vb.is_starter_derived(c))
        if bad:
            problems.append(f'primary configurations contain disallowed columns: {bad}')
        return problems
    except Exception as exc:  # noqa: BLE001  any error refuses training
        return [f'authorization check failed: {exc}']


def authorize_v2(dataset: Path) -> None:
    problems = v2_authorization_problems(dataset)
    if problems:
        _AUTHORIZED['dataset'] = None
        raise LabRefused('V2 training refused: ' + '; '.join(problems))
    _AUTHORIZED['dataset'] = str(Path(dataset).resolve())


def require_v2_authorization() -> None:
    if not _AUTHORIZED['dataset']:
        raise LabRefused('V2 training is not authorized: call authorize_v2(<dataset>) first')


def _fit_estimator(estimator, *args, **kwargs):
    """The single place where an underlying estimator (scikit-learn, CatBoost, TabNet, preprocessing) is fitted."""
    require_v2_authorization()
    return estimator.fit(*args, **kwargs)


def fit_model(model, frame, cols, *args):
    """The single entry point that trains a V2 model wrapper."""
    require_v2_authorization()
    return model.fit(frame, cols, *args)


# ----------------------------------------------------------------------------------------------------------- data
def load_dataset(folder: Path, verify: bool = True) -> tuple[pd.DataFrame, dict]:
    """Development rows only (January-October). Test rows and their labels are dropped on read."""
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if verify:
        for name in ('features.csv', 'labels.csv'):
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest['files'][name]:
                raise LabRefused(f'{name} does not match the V2 manifest')
    features = pd.read_csv(folder / 'features.csv', dtype={'entry_id': str, 'program_number': str, 'horse_key': str,
                                                         'jockey_key': str, 'trainer_key': str}, low_memory=False)
    labels = pd.read_csv(folder / 'labels.csv', dtype={'entry_id': str})
    keep = (features['split'] != 'test') & (features['race_date'] <= DEVELOPMENT_END)
    features, labels = features[keep.values], labels[keep.values]
    if not (features['entry_id'].values == labels['entry_id'].values).all():
        raise LabRefused('feature and label rows do not align')
    frame = features.assign(won=labels['won'].to_numpy())
    frame['_prog'] = pd.to_numeric(frame['program_number'], errors='coerce')
    frame = frame.sort_values(['race_date', 'race_id', '_prog', 'entry_id'], kind='mergesort').drop(columns='_prog')
    check_races(frame)
    return frame.reset_index(drop=True), manifest


def check_races(frame: pd.DataFrame) -> None:
    """Exactly one winner per race, consistent race identifiers, contiguous runner groups, no test-period rows."""
    if (frame['race_date'] > DEVELOPMENT_END).any() or (frame.get('split', pd.Series(dtype=str)) == 'test').any():
        raise LabRefused('test-period rows present')
    winners = frame.groupby('race_id')['won'].sum()
    if not (winners == 1).all():
        raise LabRefused(f'{int((winners != 1).sum())} races without exactly one winner')
    if frame.groupby('race_id')['race_date'].nunique().max() != 1:
        raise LabRefused('a race id spans dates')
    starts = frame['race_id'].ne(frame['race_id'].shift()).cumsum()
    if starts.max() != frame['race_id'].nunique():
        raise LabRefused('runner groups are not contiguous')
    if not frame['entry_id'].str.split('#').str[0].eq(frame['race_id']).all():
        raise LabRefused('entry ids do not match their race')


def period(frame: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    if last > DEVELOPMENT_END:
        raise LabRefused(f'{last} is in the closed test period')
    return frame[(frame['race_date'] >= first) & (frame['race_date'] <= last)].reset_index(drop=True)


def fold_frames(frame: pd.DataFrame, fold: str) -> dict:
    spec = FOLDS[fold]
    train = period(frame, *spec['train'])
    return {'train': train, 'valid': period(frame, *spec['valid']),
            'inner_train': train[train['race_date'] < spec['inner_split']].reset_index(drop=True),
            'inner_valid': train[train['race_date'] >= spec['inner_split']].reset_index(drop=True)}


# ------------------------------------------------------------------------------------------------- configurations
def is_market(col: str) -> bool:
    return col in MARKET_EXACT or col.startswith(MARKET_PREFIXES)


def strip_market(cols: list[str]) -> list[str]:
    return [c for c in cols if not is_market(c)]


def group_of(col: str) -> str:
    if is_market(col):
        return 'morning_line'
    if (col.startswith(('hist_',)) or col.endswith(('_missing', '_unknown')) or col in ('history_known', 'surface_unknown')):
        return 'missing_indicators'
    if col.startswith(('cf_', 'rr_')) and 'post_bias' not in col:
        return 'race_relative'
    if col.startswith(('jockey_', 'jh_', 'oaklawn_jockey')) or col in ('same_jockey_last', 'apprentice_allowance'):
        return 'jockey'
    if col.startswith(('trainer_', 'th_', 'oaklawn_trainer')) or col in ('first_start_for_trainer', 'claimed_last'):
        return 'trainer'
    if 'work' in col or col == 'bullet_last3':
        return 'workouts'
    if col.startswith(('speed_', 'class_rating_today')) or col in ('last_speed', 'avg_speed_last_3', 'best_speed_last_5', 'nf_std5',
                                                                   'beaten_lengths_last', 'beaten_lengths_avg3'):
        return 'speed_consistency'
    if (col.startswith(('cat_', 'is_claiming', 'is_maiden', 'is_stakes', 'is_allowance', 'class_rating_'))
            or col in ('log_purse', 'log_claim_price', 'is_graded_stakes', 'female_only_race', 'purse_change_log', 'claim_change_log',
                       'maiden_to_winners', 'claiming_move', 'last_class_rating')):
        return 'race_class'
    if (col.startswith(('surface_', 'distance_', 'track_', 'dist_cat_', 'wet_', 'is_dirt', 'is_turf', 'is_synthetic', 'cf_post_bias',
                        'post_bias', 'oaklawn'))
            or col in ('field_size', 'post_position', 'is_route', 'is_jump_race', 'is_oaklawn', 'surface_switch', 'distance_furlongs')):
        return 'track_surface'
    return 'horse_performance'


def candidate_pool(manifest: dict, retro: bool = False) -> list[str]:
    """All selectable features: enhanced (card-time) without superseded originals; retro adds starter-derived features."""
    cfg = manifest['feature_configs']
    cols = cfg['retro_post_time_enhanced'] if retro else cfg['enhanced']
    return [c for c in cols if c not in SUPERSEDED]


def check_config(cols: list[str], *, retro: bool = False, market: bool = True) -> None:
    bad = sorted(set(cols) & ms.FORBIDDEN_FEATURES)
    bad += [c for c in cols if c.startswith(vb.POST_TIME_PREFIX)]
    if not retro:
        bad += [c for c in cols if vb.is_starter_derived(c)]
    if not market:
        bad += [c for c in cols if is_market(c)]
    if bad:
        raise LabRefused(f'configuration contains disallowed columns: {bad}')


# ----------------------------------------------------------------------------------------------- preprocessing
@dataclass
class Prep:
    """Training-only median imputation, optional clipping to training quantiles, optional missing indicators, standardisation."""
    clip: bool = False
    indicators: bool = False
    stats: dict = field(default_factory=dict)

    def fit(self, x: np.ndarray) -> 'Prep':
        x = np.asarray(x, float)
        med = np.nanmedian(np.where(np.isnan(x).all(axis=0), 0.0, x), axis=0) if len(x) else np.zeros(x.shape[1])
        med = np.where(np.isnan(med), 0.0, med)
        lo, hi = (np.nanquantile(x, 0.005, axis=0), np.nanquantile(x, 0.995, axis=0)) if self.clip else (None, None)
        self.stats = {'median': med, 'lo': lo, 'hi': hi, 'ind': np.isnan(x).any(axis=0) if self.indicators else None}
        z = self._impute(x)
        self.stats['mean'], sd = z.mean(axis=0), z.std(axis=0)
        self.stats['sd'] = np.where(sd > 1e-12, sd, 1.0)
        return self

    def _impute(self, x):
        z = np.where(np.isnan(x), self.stats['median'], x)
        if self.clip:
            z = np.clip(z, np.where(np.isnan(self.stats['lo']), -np.inf, self.stats['lo']),
                        np.where(np.isnan(self.stats['hi']), np.inf, self.stats['hi']))
        if self.indicators:
            z = np.hstack([z, np.isnan(x[:, self.stats['ind']]).astype(float)])
        return z

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (self._impute(np.asarray(x, float)) - self.stats['mean']) / self.stats['sd']


# --------------------------------------------------------------------------------------- probabilities & metrics
def race_index(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    codes = frame['race_id'].ne(frame['race_id'].shift()).cumsum().to_numpy() - 1
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    return codes, starts


def race_softmax(scores: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, float)
    m = np.maximum.reduceat(s, starts)[codes]
    e = np.exp(s - m)
    return e / np.add.reduceat(e, starts)[codes]


def race_share(p: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return p / np.add.reduceat(p, starts)[codes]


def check_probabilities(p: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> None:
    if not np.isfinite(p).all() or (p < 0).any():
        raise LabRefused('probabilities must be finite and non-negative')
    if not np.allclose(np.add.reduceat(p, starts), 1.0, atol=1e-9):
        raise LabRefused('probabilities do not sum to 1 within every race')


def temperature(p: np.ndarray, t: float, codes, starts) -> np.ndarray:
    """p^(1/t) renormalised within the race (t > 1 flattens, t < 1 sharpens)."""
    return race_softmax(np.log(np.clip(p, EPS, 1)) / t, codes, starts)


def fit_temperature(p: np.ndarray, won: np.ndarray, codes, starts) -> float:
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda t: -np.log(np.clip(temperature(p, t, codes, starts)[won == 1], EPS, 1)).mean(),
                          bounds=(0.3, 3.0), method='bounded', options={'xatol': 1e-4})
    return float(res.x)


def per_race(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """One row per race: log loss, Brier, top pick correct (first-listed runner wins ties, as in V1), winner in top three."""
    codes, starts = race_index(frame)
    check_probabilities(p, codes, starts)
    won = frame['won'].to_numpy()
    n = len(starts)
    p_win = p[won == 1]
    brier = np.add.reduceat((p - won) ** 2, starts)
    # rank within race: number of runners with a strictly higher p, plus earlier-listed runners with an equal p
    order = np.lexsort((np.arange(len(p)), -p, codes))
    rank = np.empty(len(p), int)
    rank[order] = np.arange(len(p)) - starts[codes[order]]
    winner_rank = rank[won == 1]
    return pd.DataFrame({'race_id': frame['race_id'].to_numpy()[starts], 'log_loss': -np.log(np.clip(p_win, EPS, 1)),
                         'brier': brier, 'top_pick_correct': (winner_rank == 0).astype(float),
                         'top2_correct': (winner_rank < 2).astype(float),
                         'top3_correct': (winner_rank < 3).astype(float), 'field': np.diff(np.r_[starts, len(p)])}).reset_index(drop=True)


def metrics(frame: pd.DataFrame, p: np.ndarray, ci: bool = False) -> dict:
    d = per_race(frame, p)
    out = {'races': int(len(d)), 'runners': int(len(frame)), 'race_log_loss': float(d['log_loss'].mean()),
           'top_pick_accuracy': float(d['top_pick_correct'].mean()), 'top2_coverage': float(d['top2_correct'].mean()),
           'top3_coverage': float(d['top3_correct'].mean()),
           'race_brier': float(d['brier'].mean()), 'random_top_pick': float((1 / d['field']).mean()),
           'ece': expected_calibration_error(frame['won'].to_numpy(), p)}
    if ci:
        out['ci'] = bootstrap_ci(d)
    return out


def bootstrap_ci(d: pd.DataFrame, cols=('log_loss', 'top_pick_correct', 'top3_correct', 'brier'), seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    v = d[list(cols)].to_numpy(float)
    idx = rng.integers(0, len(v), size=(BOOTSTRAP, len(v)))
    means = v[idx].mean(axis=1)
    return {c: [float(np.percentile(means[:, i], 2.5)), float(np.percentile(means[:, i], 97.5))] for i, c in enumerate(cols)}


def paired_difference(frame: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, seed=SEED) -> dict:
    """Mean per-race log-loss difference a - b with a 95% bootstrap interval over races (negative: a is better)."""
    da, db = per_race(frame, p_a), per_race(frame, p_b)
    diff = (da['log_loss'] - db['log_loss']).to_numpy()
    top = (da['top_pick_correct'] - db['top_pick_correct']).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(BOOTSTRAP, len(diff)))
    m, t = diff[idx].mean(axis=1), top[idx].mean(axis=1)
    return {'log_loss_diff': float(diff.mean()), 'log_loss_ci': [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            'top_pick_diff': float(top.mean()), 'top_pick_ci': [float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))]}


def expected_calibration_error(won: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - won[m].mean())
    return float(err)


def calibration_table(won: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    return [{'bin': b + 1, 'runners': int((which == b).sum()), 'mean_predicted': round(float(p[which == b].mean()), 4),
             'observed': round(float(won[which == b].mean()), 4)} for b in range(bins) if (which == b).any()]


def segments(frame: pd.DataFrame, p: np.ndarray) -> dict:
    d = per_race(frame, p)
    first = frame.groupby('race_id', sort=False).first().loc[d['race_id']]
    seg = {'track': first['track'].to_numpy(),
           'distance': np.where(first['distance_furlongs'].to_numpy() >= vb.ROUTE_FURLONGS, 'route', 'sprint'),
           'surface': np.select([first['is_turf'] == 1, first['is_synthetic'] == 1], ['turf', 'synthetic'], 'dirt'),
           'category': first[[f'cat_{c}' for c in vb.CATEGORIES]].to_numpy().argmax(axis=1)}
    seg['category'] = np.array(vb.CATEGORIES)[seg['category']]
    out = {}
    for name, values in seg.items():
        g = d.assign(k=values).groupby('k').agg(races=('log_loss', 'size'), log_loss=('log_loss', 'mean'),
                                                top_pick=('top_pick_correct', 'mean'), top3=('top3_correct', 'mean'))
        if name == 'track':
            g = g[(g['races'] >= 100) | (g.index == 'OP')].sort_values('races', ascending=False).head(12)
        out[name] = {k: {c: (int(v[c]) if c == 'races' else round(float(v[c]), 4)) for c in g.columns} for k, v in g.iterrows()}
    return out


# ---------------------------------------------------------------------------------------------------------- models
def peak_memory_mb() -> float | None:
    """Peak working set of this process (Windows), for resource reporting."""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong), ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p          # 64-bit handle: without this the call silently fails
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return round(c.PeakWorkingSetSize / 2 ** 20, 1) or None
    except Exception:  # noqa: BLE001  non-Windows or no psapi
        return None


class MorningLine:
    """Calibrated morning-line baseline: p proportional to ml^alpha within the race, alpha fitted on training races."""
    name = 'morning_line'

    def fit(self, frame: pd.DataFrame, cols=None):
        require_v2_authorization()
        self.fill = float(frame['morning_line_implied'].min())
        codes, starts = race_index(frame)
        x = np.log(frame['morning_line_implied'].fillna(self.fill).to_numpy(float))[:, None]
        self.cl = ConditionalLogit(l2=0.0).fit_matrix(x, frame['won'].to_numpy(), codes, starts)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        codes, starts = race_index(frame)
        x = np.log(frame['morning_line_implied'].fillna(self.fill).to_numpy(float))[:, None]
        return race_softmax(x @ self.cl.w, codes, starts)


class ConditionalLogit:
    """Race-level multinomial (conditional) logit: p_i = exp(x_i w) / sum_race exp(x_j w). L2-penalised, L-BFGS."""
    name = 'conditional_logit'

    def __init__(self, l2: float = 1e-3, clip: bool = True, indicators: bool = True):
        self.l2, self.prep = l2, Prep(clip=clip, indicators=indicators)

    def fit_matrix(self, x, won, codes, starts):
        require_v2_authorization()
        from scipy.optimize import minimize
        n_races = len(starts)
        y = np.asarray(won, float)

        def loss(w):
            s = x @ w
            p = race_softmax(s, codes, starts)
            m = np.maximum.reduceat(s, starts)
            lse = m + np.log(np.add.reduceat(np.exp(s - m[codes]), starts))
            value = (lse.sum() - s[y == 1].sum()) / n_races + 0.5 * self.l2 * (w @ w)
            grad = x.T @ (p - y) / n_races + self.l2 * w
            return value, grad
        res = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 2000, 'gtol': 1e-7})
        self.w, self.converged = res.x, bool(res.success)
        return self

    def fit(self, frame: pd.DataFrame, cols: list[str]):
        require_v2_authorization()
        self.cols = cols
        x = _fit_estimator(self.prep, frame[cols].to_numpy(float)).transform(frame[cols].to_numpy(float))
        codes, starts = race_index(frame)
        return self.fit_matrix(x, frame['won'].to_numpy(), codes, starts)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        codes, starts = race_index(frame)
        return race_softmax(self.prep.transform(frame[self.cols].to_numpy(float)) @ self.w, codes, starts)


class BinaryLogistic:
    """Per-runner logistic regression normalised within the race ('share', V1's choice). The V1 baseline uses
    median imputation + standardisation and C = 1.0; the improved representation adds clipping and missing indicators."""
    name = 'logistic'

    def __init__(self, c: float = 1.0, clip: bool = False, indicators: bool = False):
        self.c, self.prep = c, Prep(clip=clip, indicators=indicators)

    def fit(self, frame: pd.DataFrame, cols: list[str]):
        require_v2_authorization()
        from sklearn.linear_model import LogisticRegression
        self.cols = cols
        x = _fit_estimator(self.prep, frame[cols].to_numpy(float)).transform(frame[cols].to_numpy(float))
        self.model = _fit_estimator(LogisticRegression(C=self.c, max_iter=2000, random_state=SEED), x, frame['won'].to_numpy())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        codes, starts = race_index(frame)
        raw = self.model.predict_proba(self.prep.transform(frame[self.cols].to_numpy(float)))[:, 1]
        return race_share(raw, codes, starts)


class CatBoostModel:
    """CatBoost with native NaN handling (Min), L2 regularisation and early stopping on an inner validation period.
    loss 'Logloss' (per runner, share-normalised) or 'QuerySoftMax' (grouped by race: a race-level softmax objective).
    Identity columns (horse, jockey, trainer ids) are never passed; `cat_cols` may name low-cardinality categoricals."""
    name = 'catboost'

    def __init__(self, loss: str = 'Logloss', depth: int = 6, lr: float = 0.05, l2: float = 5.0, iterations: int = 3000,
                 cat_cols: tuple = (), threads: int = 6, seed: int = SEED, gpu: bool = False):
        self.params = dict(loss_function=loss, depth=depth, learning_rate=lr, l2_leaf_reg=l2, iterations=iterations,
                           random_seed=seed, thread_count=threads, nan_mode='Min', verbose=False, allow_writing_files=False)
        if gpu:
            self.params.update(task_type='GPU', devices='0')
        self.device = 'GPU' if gpu else 'CPU'
        self.cat_cols, self.loss = list(cat_cols), loss

    def _pool(self, frame, cols):
        from catboost import Pool
        x = frame[cols].copy()
        for c in self.cat_cols:
            x[c] = x[c].astype(str)
        kw = {'group_id': race_index(frame)[0]} if self.loss == 'QuerySoftMax' else {}
        return Pool(x, label=frame['won'].to_numpy(), cat_features=[cols.index(c) for c in self.cat_cols] or None, **kw)

    def fit(self, frame: pd.DataFrame, cols: list[str], inner_train: pd.DataFrame | None = None, inner_valid: pd.DataFrame | None = None):
        require_v2_authorization()
        from catboost import CatBoost
        self.cols = list(cols) + [c for c in self.cat_cols if c not in cols]
        params = dict(self.params)
        if inner_train is not None:
            probe = CatBoost(dict(params, od_type='Iter', od_wait=150, use_best_model=True))
            _fit_estimator(probe, self._pool(inner_train, self.cols), eval_set=self._pool(inner_valid, self.cols))
            self.best_iteration = int(probe.get_best_iteration()) + 1
            params['iterations'] = max(50, int(round(self.best_iteration * len(frame) / max(len(inner_train), 1))))
        self.model = _fit_estimator(CatBoost(params), self._pool(frame, self.cols))
        self.iterations = params['iterations']
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        codes, starts = race_index(frame)
        raw = self.model.predict(self._pool(frame, self.cols), prediction_type='RawFormulaVal')
        if self.loss == 'QuerySoftMax':
            return race_softmax(raw, codes, starts)
        return race_share(1 / (1 + np.exp(-raw)), codes, starts)


class TabNetModel:
    """TabNet (V1 architecture by default). Epochs are chosen by early stopping on the inner validation period, then the
    model is refitted on the full training period for that many epochs. Imputation statistics come from training rows only."""
    name = 'tabnet'

    def __init__(self, n_d=16, n_a=16, n_steps=4, gamma=1.5, lambda_sparse=1e-3, lr=0.02, max_epochs=40, patience=6,
                 batch_size=4096, virtual_batch_size=512, seed=SEED, threads=12):
        self.arch = dict(n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma, lambda_sparse=lambda_sparse)
        self.train_cfg = dict(lr=lr, max_epochs=max_epochs, patience=patience, batch_size=batch_size,
                              virtual_batch_size=virtual_batch_size)
        self.seed, self.threads, self.prep = seed, threads, Prep()

    def _model(self):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(self.threads)
        return TabNetClassifier(**self.arch, seed=self.seed, verbose=0, optimizer_params={'lr': self.train_cfg['lr']})

    def fit(self, frame, cols, inner_train=None, inner_valid=None):
        require_v2_authorization()
        self.cols = cols
        c = self.train_cfg
        if inner_train is not None:
            prep = _fit_estimator(Prep(), inner_train[cols].to_numpy(float))
            probe = self._model()
            _fit_estimator(probe, prep.transform(inner_train[cols].to_numpy(float)).astype(np.float32), inner_train['won'].to_numpy(),
                      eval_set=[(prep.transform(inner_valid[cols].to_numpy(float)).astype(np.float32), inner_valid['won'].to_numpy())],
                      eval_metric=['logloss'], max_epochs=c['max_epochs'], patience=c['patience'], batch_size=c['batch_size'],
                      virtual_batch_size=c['virtual_batch_size'])
            self.best_epoch = int(probe.best_epoch) + 1
        else:
            self.best_epoch = c['max_epochs']
        x = _fit_estimator(self.prep, frame[cols].to_numpy(float)).transform(frame[cols].to_numpy(float)).astype(np.float32)
        self.model = self._model()
        _fit_estimator(self.model, x, frame['won'].to_numpy(), max_epochs=self.best_epoch, patience=0, batch_size=c['batch_size'],
                       virtual_batch_size=c['virtual_batch_size'])
        return self

    def predict(self, frame):
        codes, starts = race_index(frame)
        raw = self.model.predict_proba(self.prep.transform(frame[self.cols].to_numpy(float)).astype(np.float32))[:, 1]
        return race_share(raw, codes, starts)


def timed_fit_predict(model, train, cols, valid, inner=None) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    if inner is not None and isinstance(model, (CatBoostModel, TabNetModel)):
        fit_model(model, train, cols, inner['inner_train'], inner['inner_valid'])
    else:
        fit_model(model, train, cols)
    t1 = time.perf_counter()
    p = model.predict(valid)
    t2 = time.perf_counter()
    codes, starts = race_index(valid)
    check_probabilities(p, codes, starts)
    return p, {'train_seconds': round(t1 - t0, 2), 'inference_seconds': round(t2 - t1, 3),
               'inference_ms_per_race': round(1000 * (t2 - t1) / len(starts), 4), 'peak_memory_mb': peak_memory_mb()}


# ------------------------------------------------------------------------------------------------ feature selection
def filter_features(train: pd.DataFrame, cols: list[str], *, max_missing=0.98, max_mode_share=0.998, max_abs_r=0.95) -> dict:
    """Training-only filters: near-constant, almost always missing, and redundant pairs (|r| >= max_abs_r; the column
    that comes later in `cols` is dropped, so callers order corrected V2 columns before the originals they supersede)."""
    dropped = {}
    keep = []
    for c in cols:
        s = train[c]
        if s.isna().mean() > max_missing:
            dropped[c] = 'missing'
            continue
        top = s.value_counts(dropna=False, normalize=True)
        if len(top) == 0 or top.iloc[0] > max_mode_share:
            dropped[c] = 'near_constant'
            continue
        keep.append(c)
    corr = train[keep].corr().abs().to_numpy()
    final = []
    for i, c in enumerate(keep):
        partner = next((keep[j] for j in [keep.index(f) for f in final] if corr[i, j] >= max_abs_r), None)
        if partner:
            dropped[c] = f'redundant_with:{partner}'
        else:
            final.append(c)
    return {'kept': final, 'dropped': dropped}


def permutation_importance(model, frame: pd.DataFrame, cols: list[str], repeats: int = 2, seed: int = SEED,
                           groups: dict | None = None) -> dict:
    """Increase in race log loss when a column (or a group of columns) is shuffled across rows of `frame`."""
    rng = np.random.default_rng(seed)
    base = metrics(frame, model.predict(frame))['race_log_loss']
    units = groups or {c: [c] for c in cols}
    out = {}
    for name, members in units.items():
        deltas = []
        for _ in range(repeats):
            shuffled = frame.copy()
            perm = rng.permutation(len(frame))
            for c in members:
                shuffled[c] = frame[c].to_numpy()[perm]
            deltas.append(metrics(shuffled, model.predict(shuffled))['race_log_loss'] - base)
        out[name] = float(np.mean(deltas))
    return out


def select_features(train: pd.DataFrame, pool: list[str], inner_split: str, targets: dict, model_factory) -> dict:
    """Nested, training-only selection: filter on the training period, rank by permutation importance on its inner
    validation months, then pick each target size by inner-validation log loss. The fold's own validation rows are never seen."""
    inner_train = train[train['race_date'] < inner_split].reset_index(drop=True)
    inner_valid = train[train['race_date'] >= inner_split].reset_index(drop=True)
    filt = filter_features(inner_train, pool)
    model = fit_model(model_factory(), inner_train, filt['kept'])
    importance = permutation_importance(model, inner_valid, filt['kept'])
    ranked = sorted(filt['kept'], key=lambda c: -importance[c])
    chosen = {}
    for name, sizes in targets.items():
        scores = {}
        for k in sizes:
            cols = ranked[:k]
            scores[k] = metrics(inner_valid, fit_model(model_factory(), inner_train, cols).predict(inner_valid))['race_log_loss']
        best = min(scores, key=lambda k: (scores[k], k))
        chosen[name] = {'size': best, 'inner_log_loss_by_size': scores, 'features': ranked[:best]}
    return {'filter': filt, 'importance': importance, 'ranked': ranked, 'chosen': chosen}
