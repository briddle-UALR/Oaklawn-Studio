#!/usr/bin/env python3
"""Academic MVP experiment: logistic-regression baseline and TabNet on the frozen CC0 dataset
(TASK OAKLAWN-ACADEMIC-MVP-BASELINE-TABNET-V1; decision DEC-12: a separate, INACTIVE experiment).

What it does, in this fixed order:
  1. Reads the frozen dataset written by tools/academic_dataset_v1.py and checks every file against its manifest.
  2. Fits imputation, scaling and both models on the TRAIN split only.
  3. On the VALIDATION split only: picks the regularisation strength, early-stops TabNet, chooses the race-level
     scoring (normalised shares, or a softmax with one temperature) and selects the final model.
  4. Freezes that choice (selection.json, with the artifact hashes) BEFORE any test label is read.
  5. Scores the TEST split exactly once.
Outputs go to a NEW folder under %LOCALAPPDATA%\\OaklawnTabNet\\academic_mvp\\experiments (never overwritten; never in the
project, OneDrive or protected data). Nothing here imports models/training_gate.py, calls model_lab.train or
activate_candidate, opens a database, or touches models/: the saved models are inactive experiment artifacts.

Per-race metrics come from models/model_lab.evaluate (the project's own race-level evaluation): top-pick accuracy,
race log loss (-log of the winner's probability), race Brier score, and the uniform baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'tools', ROOT / 'models'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import academic_dataset_v1 as ad                        # frozen-dataset contract and output-location check
from model_lab import evaluate                          # race-level metrics (no training, no gate)

EXPERIMENT = 'academic_training_experiment_v1'
DEFAULT_DATASET = ad.DEFAULT_OUT / 'hk_cc0_academic_dataset_v1_e35645bf54e8'
DEFAULT_OUT = ad.DEFAULT_OUT.parent / 'experiments'
SEED = 42
LR_C_GRID = (0.01, 0.1, 1.0)
TEMPERATURES = tuple(np.round(np.arange(0.5, 3.01, 0.1), 2))
TABNET = {'n_d': 16, 'n_a': 16, 'n_steps': 4, 'gamma': 1.5, 'lr': 0.02, 'max_epochs': 60, 'patience': 8,
          'batch_size': 1024, 'virtual_batch_size': 128}
TORCH_THREADS = 4
BOOTSTRAP = 1000
RACE_KEY = ['race_date', 'track', 'race_number']


class ExperimentRefused(ValueError):
    pass


# The approval this experiment runs under (recorded in docs/ACADEMIC_MVP_BASELINE_TABNET_TRAINING_REPORT.md and
# TODO/DECISIONS_NEEDED.md). It covers CC0 sources only; it is not the Oaklawn training gate and never activates a model.
ACADEMIC_APPROVAL = {'decision': 'DEC-12', 'approved_by': 'project owner (chat)', 'approved_utc': '2026-10-30',
                     'scope': 'separate, inactive academic experiment on CC0 data; models/training_gate.py unchanged',
                     'allowed_licences': ('CC0',)}


def academic_authorization_problems(dataset: Path) -> list[str]:
    """[] only when fitting is covered by DEC-12: the frozen dataset is intact, every source file is CC0, the
    source database still matches (when present) and the dataset lies outside the project. Fails closed."""
    try:
        folder = Path(dataset).resolve()
        if folder == ROOT.resolve() or ROOT.resolve() in folder.parents:
            return ['the dataset must be outside the project']
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        problems = [f'{name} differs from the dataset manifest' for name, digest in manifest['files'].items()
                    if _sha(folder / name) != digest]
        files = manifest['source'].get('source_files') or []
        if not files or not all(any(l in str(f.get('license', '')) for l in ACADEMIC_APPROVAL['allowed_licences']) for f in files):
            problems.append('not every source file is CC0: DEC-12 does not cover it (Equibase needs DEC-09)')
        db = manifest['source'].get('database')
        if db and _sha(ROOT / db) != manifest['source'].get('database_sha256'):
            problems.append('the source database changed since the dataset was built')
        if not all(ACADEMIC_APPROVAL.get(k) for k in ('decision', 'approved_by', 'approved_utc', 'scope')):
            problems.append('no recorded approval')
        return problems
    except Exception as exc:
        return [f'academic authorization error: {type(exc).__name__}: {exc}']


# ------------------------------------------------------------------ data
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Features and labels of the frozen dataset; every file must match its manifest hash."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, digest in manifest['files'].items():
        if _sha(folder / name) != digest:
            raise ExperimentRefused(f'{name} does not match the dataset manifest: the dataset is not the frozen one')
    if not all('CC0' in f['license'] for f in manifest['source']['source_files']):
        raise ExperimentRefused('the dataset source is not CC0')
    features = pd.read_csv(folder / 'features.csv', dtype={'program_number': str, 'entry_id': str})
    labels = pd.read_csv(folder / 'labels.csv', dtype={'entry_id': str})
    if not (features['entry_id'].values == labels['entry_id'].values).all():
        raise ExperimentRefused('features and labels are not aligned')
    return features, labels, manifest


def feature_columns(manifest: dict) -> list[str]:
    cols = list(manifest['feature_columns'])
    forbidden = set(manifest['label_columns']) | {'won', 'finish_position', 'lengths_behind', 'market_final_odds'}
    if forbidden & set(cols):
        raise ExperimentRefused(f'label or outcome columns among the features: {sorted(forbidden & set(cols))}')
    return cols


def split(features: pd.DataFrame, labels: pd.DataFrame, name: str, *, with_labels: bool) -> pd.DataFrame:
    """Rows of one split in a fixed order (race, then program number). Labels are joined only when asked."""
    mask = features['split'] == name
    x = features[mask].copy()
    if with_labels:
        x['won'] = labels.loc[mask, 'won'].to_numpy()
        x['finish_position'] = labels.loc[mask, 'finish_position'].to_numpy()
    x['_prog'] = pd.to_numeric(x['program_number'], errors='coerce')
    x = x.sort_values(['race_date', 'race_id', '_prog', 'entry_id'], kind='mergesort').drop(columns='_prog')
    x['horse'] = x['entry_id']                         # model_lab.evaluate reports runners by this column
    return x.reset_index(drop=True)


# ------------------------------------------------------------------ race-level probabilities
def race_probabilities(frame: pd.DataFrame, raw: np.ndarray, method: str, temperature: float = 1.0) -> np.ndarray:
    """Non-negative probabilities summing to 1 within each race. 'share' divides each runner's binary win
    probability by the race total; 'softmax' applies a softmax to logit(p) / temperature within the race."""
    p = np.clip(np.asarray(raw, dtype=float), 1e-9, 1 - 1e-9)
    groups = frame['race_id'].to_numpy()
    if method == 'share':
        s = pd.Series(p).groupby(groups).transform('sum').to_numpy()
        return p / s
    if method == 'softmax':
        z = np.log(p / (1 - p)) / float(temperature)
        z = z - pd.Series(z).groupby(groups).transform('max').to_numpy()
        e = np.exp(z)
        return e / pd.Series(e).groupby(groups).transform('sum').to_numpy()
    raise ValueError(method)


def race_metrics(frame: pd.DataFrame, probs: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """model_lab.evaluate on race-normalised probabilities (its own normalisation leaves them unchanged)."""
    if frame.groupby(RACE_KEY).ngroups != frame['race_id'].nunique():
        raise ExperimentRefused('race_date/track/race_number does not identify races uniquely')
    summary, detail, _ = evaluate(frame[RACE_KEY + ['horse', 'won']], probs)
    return summary, detail


def random_pick_accuracy(frame: pd.DataFrame) -> float:
    """Expected top-pick accuracy of a random guess: the mean over races of 1 / field size. (The uniform row's own
    top-pick figure is not this: evaluate() breaks the all-equal tie by taking the first-listed runner.)"""
    return round(float((1.0 / frame.groupby('race_id').size()).mean()), 4)


def bootstrap_ci(detail: pd.DataFrame, columns=('top_pick_correct', 'log_loss', 'brier'), n=BOOTSTRAP, seed=SEED) -> dict:
    """95% percentile intervals of the per-race means, resampling races."""
    rng = np.random.default_rng(seed)
    values = detail[list(columns)].to_numpy(float)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return {c: [round(float(np.percentile(means[:, i], 2.5)), 4), round(float(np.percentile(means[:, i], 97.5)), 4)]
            for i, c in enumerate(columns)}


def calibration_table(frame: pd.DataFrame, probs: np.ndarray, bins=10) -> list[dict]:
    edges = np.quantile(probs, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    which = np.clip(np.searchsorted(edges, probs, side='right') - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = which == b
        if m.any():
            out.append({'bin': b + 1, 'runners': int(m.sum()), 'mean_predicted': round(float(probs[m].mean()), 4),
                        'observed_win_rate': round(float(frame['won'].to_numpy()[m].mean()), 4)})
    return out


# ------------------------------------------------------------------ models
def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, c: float, *, dataset: Path):
    problems = academic_authorization_problems(dataset)
    if problems:
        raise ExperimentRefused('training refused: ' + '; '.join(problems))
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    model = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                      ('scaler', StandardScaler()),
                      ('classifier', LogisticRegression(C=c, max_iter=2000, random_state=SEED))])
    return model.fit(x_train, y_train)


def fit_tabnet(x_train, y_train, x_valid, y_valid, cfg=TABNET, seed=SEED, *, dataset: Path):
    """TabNet on TRAIN; early stopping on VALIDATION log loss. Imputation statistics come from TRAIN only."""
    problems = academic_authorization_problems(dataset)
    if problems:
        raise ExperimentRefused('training refused: ' + '; '.join(problems))
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    from sklearn.impute import SimpleImputer
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(TORCH_THREADS)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(x_train)
    tr = imputer.transform(x_train).astype(np.float32)
    va = imputer.transform(x_valid).astype(np.float32)
    model = TabNetClassifier(n_d=cfg['n_d'], n_a=cfg['n_a'], n_steps=cfg['n_steps'], gamma=cfg['gamma'], seed=seed,
                             optimizer_params={'lr': cfg['lr']}, device_name='cpu', verbose=0)
    model.fit(X_train=tr, y_train=y_train, eval_set=[(va, y_valid)], eval_name=['validation'], eval_metric=['logloss'],
              max_epochs=cfg['max_epochs'], patience=cfg['patience'], batch_size=cfg['batch_size'],
              virtual_batch_size=cfg['virtual_batch_size'], drop_last=False)
    return imputer, model


def tabnet_predict(imputer, model, x) -> np.ndarray:
    return model.predict_proba(imputer.transform(x).astype(np.float32))[:, 1]


# ------------------------------------------------------------------ the experiment
def new_experiment_dir(out_root: Path) -> Path:
    out_root = ad.check_output_location(out_root)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = out_root / f'hk_cc0_mvp_{stamp}_{uuid.uuid4().hex[:6]}'
    if target.exists():
        raise ExperimentRefused(f'{target} exists; experiments are never overwritten')
    target.mkdir(parents=True)
    (target / 'models').mkdir()
    return target


def _dump(path: Path, obj) -> None:
    path.write_bytes((json.dumps(obj, indent=1, default=str, sort_keys=False) + '\n').encode('utf-8'))


def run(dataset: Path = DEFAULT_DATASET, out_root: Path = DEFAULT_OUT, *, tabnet_cfg: dict = TABNET, log=print) -> Path:
    features, labels, manifest = load_dataset(dataset)
    cols = feature_columns(manifest)
    out = new_experiment_dir(out_root)
    log(f'experiment folder: {out}')
    train = split(features, labels, 'train', with_labels=True)
    valid = split(features, labels, 'validation', with_labels=True)
    test = split(features, labels, 'test', with_labels=False)          # test labels are NOT read yet
    x_tr, y_tr = train[cols].to_numpy(float), train['won'].to_numpy(int)
    x_va, y_va = valid[cols].to_numpy(float), valid['won'].to_numpy(int)
    config = {'experiment': EXPERIMENT, 'decision': 'DEC-12 (separate, inactive academic CC0 experiment)',
              'dataset': str(dataset), 'dataset_manifest_files': manifest['files'], 'feature_columns': cols,
              'feature_definitions': manifest['feature_definitions'], 'seed': SEED, 'lr_c_grid': LR_C_GRID,
              'temperatures': [float(t) for t in TEMPERATURES], 'tabnet': tabnet_cfg, 'torch_threads': TORCH_THREADS,
              'splits': {k: {'rows': int((features['split'] == k).sum()), 'races': int(features.loc[features['split'] == k, 'race_id'].nunique()),
                             'first_date': features.loc[features['split'] == k, 'race_date'].min(),
                             'last_date': features.loc[features['split'] == k, 'race_date'].max()} for k in ('train', 'validation', 'test')},
              'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    _dump(out / 'config.json', config)

    # ---- validation-only model selection
    candidates, runtimes = {}, {}
    uni, uni_detail = race_metrics(valid, race_probabilities(valid, np.full(len(valid), 0.5), 'share'))
    candidates['uniform'] = {'summary': uni, 'ci': bootstrap_ci(uni_detail), 'random_expected_top_pick': random_pick_accuracy(valid)}
    lr_by_c = {}
    for c in LR_C_GRID:
        t0 = time.perf_counter()
        model = fit_logistic(x_tr, y_tr, c, dataset=dataset)
        runtimes[f'logistic_C{c}'] = round(time.perf_counter() - t0, 2)
        raw = model.predict_proba(x_va)[:, 1]
        summary, _ = race_metrics(valid, race_probabilities(valid, raw, 'share'))
        lr_by_c[c] = (model, raw, summary['race_log_loss'])
        log(f'logistic C={c}: validation race log loss {summary["race_log_loss"]:.4f}')
    best_c = min(LR_C_GRID, key=lambda c: (lr_by_c[c][2], c))
    lr_model, lr_raw_va = lr_by_c[best_c][0], lr_by_c[best_c][1]
    t0 = time.perf_counter()
    tn_status, tn_error = 'TRAINED', None
    try:
        tn_imputer, tn_model = fit_tabnet(x_tr, y_tr, x_va, y_va, tabnet_cfg, dataset=dataset)
        tn_raw_va = tabnet_predict(tn_imputer, tn_model, x_va)
    except Exception as exc:                          # bounded: record the failure, keep the baseline
        tn_status, tn_error, tn_model = 'FAILED', f'{type(exc).__name__}: {exc}', None
    runtimes['tabnet'] = round(time.perf_counter() - t0, 2)
    log(f'tabnet: {tn_status} in {runtimes["tabnet"]} s' + (f' ({tn_error})' if tn_error else ''))

    scored = {'logistic': lr_raw_va}
    if tn_model is not None:
        scored['tabnet'] = tn_raw_va
    for name, raw in scored.items():
        share, share_detail = race_metrics(valid, race_probabilities(valid, raw, 'share'))
        candidates[f'{name}/share'] = {'summary': share, 'ci': bootstrap_ci(share_detail), 'temperature': None}
        best_t = min(TEMPERATURES, key=lambda t: (race_metrics(valid, race_probabilities(valid, raw, 'softmax', t))[0]['race_log_loss'], t))
        soft, soft_detail = race_metrics(valid, race_probabilities(valid, raw, 'softmax', best_t))
        candidates[f'{name}/softmax'] = {'summary': soft, 'ci': bootstrap_ci(soft_detail), 'temperature': float(best_t),
                                         'note': 'temperature chosen on validation (in-sample there)'}
    selectable = [k for k in candidates if k != 'uniform']
    final = min(selectable, key=lambda k: (candidates[k]['summary']['race_log_loss'], k))
    val_cal = {k: calibration_table(valid, race_probabilities(valid, scored[k.split('/')[0]], k.split('/')[1],
                                                              candidates[k].get('temperature') or 1.0)) for k in selectable}
    _dump(out / 'validation_metrics.json', {'candidates': candidates, 'calibration': val_cal, 'logistic_best_C': best_c,
                                            'tabnet_status': tn_status, 'tabnet_error': tn_error,
                                            'tabnet_best_epoch': getattr(tn_model, 'best_epoch', None) if tn_model else None,
                                            'runtimes_seconds': runtimes, 'selected': final,
                                            'selection_rule': 'lowest validation race log loss'})

    # ---- freeze before any test label is read
    joblib.dump(lr_model, out / 'models' / 'logistic.joblib')
    artifacts = {'logistic': 'models/logistic.joblib'}
    if tn_model is not None:
        joblib.dump(tn_imputer, out / 'models' / 'tabnet_imputer.joblib')
        artifacts['tabnet'] = Path(tn_model.save_model(str(out / 'models' / 'tabnet'))).relative_to(out).as_posix()
        artifacts['tabnet_imputer'] = 'models/tabnet_imputer.joblib'
    selection = {'final_model': final, 'temperature': candidates[final].get('temperature'), 'logistic_C': best_c,
                 'artifacts': {k: {'path': v, 'sha256': _sha(out / v)} for k, v in artifacts.items()},
                 'frozen_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 'test_labels_read_before_freeze': False, 'status': 'INACTIVE experiment; never activated in Studio'}
    _dump(out / 'selection.json', selection)

    # ---- the single test evaluation
    report = evaluate_test_once(out, features, labels, cols, test, selection, scored_models={
        'logistic': lambda x: lr_model.predict_proba(x)[:, 1],
        **({'tabnet': lambda x: tabnet_predict(tn_imputer, tn_model, x)} if tn_model is not None else {})},
        candidates=candidates)
    report['runtimes_seconds'] = runtimes
    _dump(out / 'test_metrics.json', report)
    write_summary(out, config, candidates, report, selection, runtimes, tn_status, tn_error, best_c,
                  getattr(tn_model, 'best_epoch', None) if tn_model else None, lr_model, tn_model, cols)
    log(f'final model {final}: test {report["final"]["summary"]}')
    return out


def evaluate_test_once(out: Path, features, labels, cols, test, selection, *, scored_models, candidates) -> dict:
    """Score the frozen models on TEST exactly once. Refuses if a test result already exists in the folder or the
    frozen artifacts changed."""
    if (out / 'test_metrics.json').exists():
        raise ExperimentRefused('the test split was already scored for this experiment')
    for k, a in selection['artifacts'].items():
        if _sha(out / a['path']) != a['sha256']:
            raise ExperimentRefused(f'frozen artifact {k} changed before testing')
    x_te = test[cols].to_numpy(float)
    mask = features['split'] == 'test'
    won = dict(zip(features.loc[mask, 'entry_id'], labels.loc[mask, 'won']))
    fin = dict(zip(features.loc[mask, 'entry_id'], labels.loc[mask, 'finish_position']))
    test = test.assign(won=test['entry_id'].map(won).astype(int), finish_position=test['entry_id'].map(fin).astype(int))
    results, preds = {}, {}
    uni, uni_d = race_metrics(test, race_probabilities(test, np.full(len(test), 0.5), 'share'))
    results['uniform'] = {'summary': uni, 'ci': bootstrap_ci(uni_d), 'random_expected_top_pick': random_pick_accuracy(test)}
    for key in [k for k in candidates if k != 'uniform']:                # every frozen candidate, once each
        name, method = key.split('/')
        if name not in scored_models:
            continue
        raw = preds.setdefault(name, scored_models[name](x_te))
        probs = race_probabilities(test, raw, method, candidates[key].get('temperature') or 1.0)
        summary, detail = race_metrics(test, probs)
        results[key] = {'summary': summary, 'ci': bootstrap_ci(detail)}
        if key == selection['final_model']:
            final_probs, final_detail = probs, detail
    final = selection['final_model']
    pred = test[['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number', 'horse_key', 'won', 'finish_position']].copy()
    pred['probability'] = final_probs
    pred['rank'] = pred.groupby('race_id')['probability'].rank(ascending=False, method='first').astype(int)
    pred.to_csv(out / 'test_predictions.csv', index=False, float_format='%.6f', lineterminator='\n')
    sums = pred.groupby('race_id')['probability'].sum()
    diff = (final_detail['log_loss'].to_numpy() - uni_d['log_loss'].to_numpy())
    rng = np.random.default_rng(SEED)
    boot = diff[rng.integers(0, len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
    return {'final_model': final, 'results': results, 'final': results[final],
            'final_minus_uniform_log_loss': {'mean': round(float(diff.mean()), 4),
                                             'ci95': [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]},
            'probability_sum_per_race': {'min': float(sums.min()), 'max': float(sums.max())},
            'calibration': calibration_table(test, final_probs),
            'test_races': int(pred['race_id'].nunique()), 'test_runners': int(len(pred)),
            'scored_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}


def write_summary(out, config, candidates, report, selection, runtimes, tn_status, tn_error, best_c, best_epoch,
                  lr_model, tn_model, cols) -> None:
    def row(name, s, ci):
        return (f"| {name} | {s['top_pick_accuracy']:.3f} [{ci['top_pick_correct'][0]:.3f}, {ci['top_pick_correct'][1]:.3f}] | "
                f"{s['race_log_loss']:.4f} [{ci['log_loss'][0]:.4f}, {ci['log_loss'][1]:.4f}] | "
                f"{s['race_brier_score']:.4f} [{ci['brier'][0]:.4f}, {ci['brier'][1]:.4f}] |")
    head = '| Model / scoring | Top-pick accuracy [95% CI] | Race log loss [95% CI] | Race Brier [95% CI] |\n|---|---|---|---|'
    val = '\n'.join(row(k, v['summary'], v['ci']) for k, v in candidates.items())
    tst = '\n'.join(row(k, v['summary'], v['ci']) for k, v in report['results'].items())
    pred = pd.read_csv(out / 'test_predictions.csv', dtype={'program_number': str})
    sizes = pred.groupby('race_id').size()
    race = sorted(sizes[sizes == int(sizes.mode().min())].index)[0]          # first race of the most common field size
    ex = pred[pred['race_id'] == race].sort_values('rank')
    ex_rows = '\n'.join(f"| {r.rank} | {r.program_number} | {r.horse_key} | {r.probability:.3f} | {r.finish_position} |" for r in ex.itertuples())
    coef = dict(zip(cols, lr_model.named_steps['classifier'].coef_[0]))
    top_lr = sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:8]
    imp = dict(zip(cols, tn_model.feature_importances_)) if tn_model is not None else {}
    top_tn = sorted(imp.items(), key=lambda kv: -kv[1])[:8]
    text = f"""# Academic MVP experiment: baseline vs TabNet (CC0 Hong Kong data)

**INACTIVE experiment** (decision DEC-12). Not connected to Oaklawn Studio; models/training_gate.py was not used or changed.
Hong Kong races 1997-2005 (source dates obscured, order kept). **Not Oaklawn data; not a claim about Oaklawn accuracy.**

## Method (plain English)
Each runner gets 26 pre-race features (card values and its record from EARLIER dates only). Two models learn, from the
training races only, which runners tend to win: a logistic regression (C chosen on validation: {best_c}) and TabNet
({tn_status}; early-stopped on validation, best epoch {best_epoch}). Their per-runner scores are turned into race
probabilities that sum to 1 in every race. The validation races chose the final model and scoring
(**{selection['final_model']}**{', temperature ' + str(selection['temperature']) if selection['temperature'] else ''}); that
choice was frozen, and only then was the test split scored, once. The highest-probability runner is the predicted winner.

## Validation ({config['splits']['validation']['races']} races; used for choices)
{head}
{val}

## Test ({report['test_races']} races, {report['test_runners']} runners; scored once after freezing)
{head}
{tst}

Random-guess top-pick accuracy (mean of 1 / field size): validation {candidates['uniform']['random_expected_top_pick']}, test {report['results']['uniform']['random_expected_top_pick']}. (The uniform row's top-pick figure picks the first-listed runner.)

Final model minus uniform, race log loss: {report['final_minus_uniform_log_loss']['mean']} (95% CI {report['final_minus_uniform_log_loss']['ci95']}; negative = better).
Probability sum per race: {report['probability_sum_per_race']['min']:.6f} to {report['probability_sum_per_race']['max']:.6f}.

## Example test race ({race}, {len(ex)} runners; final model)
| Rank | Program | Horse (source ID) | Win probability | Actual finish |
|---|---|---|---|---|
{ex_rows}

## What the models used most
- Logistic regression (largest standardised coefficients): {', '.join(f'{k} {v:+.3f}' for k, v in top_lr)}
- TabNet (feature importance): {', '.join(f'{k} {v:.3f}' for k, v in top_tn) if top_tn else 'n/a'}

## Runtime (seconds, CPU, {TORCH_THREADS} torch threads)
{', '.join(f'{k}: {v}' for k, v in runtimes.items())}

## Reproduce
`%LOCALAPPDATA%\\OaklawnTabNet\\venv\\Scripts\\python.exe tools\\academic_training_experiment_v1.py` (a new folder each run; seed {SEED}).
"""
    (out / 'SUMMARY.md').write_bytes(text.encode('utf-8'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default=str(DEFAULT_DATASET))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    print(f'DONE {run(Path(a.dataset), Path(a.out))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
