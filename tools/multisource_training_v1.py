#!/usr/bin/env python3
"""Multi-source academic experiment: logistic regression and TabNet on Equibase 2023 and CC0 Hong Kong races.

In this fixed order:
  1. Check the frozen dataset (tools/multisource_dataset_v1.py) against its manifest and quality report.
  2. Fit each candidate on TRAIN rows only; imputers and scalers are fitted there too.
       equibase_full     Equibase rows, all Equibase pre-race features
       equibase_common   Equibase rows, only the features shared with Hong Kong
       combined_common   Equibase + Hong Kong rows, the shared features plus a source flag
  3. Use VALIDATION races only for hyperparameters, TabNet early stopping and race scoring (share or softmax), then choose
     the primary model by the lowest Equibase validation race log loss.
  4. Freeze that choice and every artifact's SHA-256 in selection.json. Test labels are not loaded before this point.
  5. Score the TEST split once: per source, per track, Oaklawn alone, and against random and morning-line baselines.
  6. Only then refit the frozen choice on every eligible record, as a separate model for future races. It has no reported
     performance, and it is never used to present a historical race as out-of-sample.

Outputs go to a new folder outside the project and OneDrive. The models are inactive research artifacts: nothing here
imports models/training_gate.py, calls model_lab.train or activates anything. The production gate is unchanged and still
blocks production training.
"""
from __future__ import annotations

import argparse
import json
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

import academic_dataset_v1 as ad
import academic_training_experiment_v1 as base            # race probabilities and metric helpers
import multisource_dataset_v1 as msd

EXPERIMENT, SEED = 'multisource_training_v1', 42
ALLOWED_SOURCES = ('equibase_2023', 'hk_cc0')
ACADEMIC_APPROVAL = {
    'decision': 'DEC-13', 'approved_by': 'project owner', 'approved_utc': '2026-10-31',
    'scope': 'separate, inactive academic experiment on Equibase 2023 and CC0 Hong Kong data; models/training_gate.py unchanged',
    'terms_note': 'The owner confirms Equibase provided the 2023 dataset for academic research. No written licence text was available '
                  'to review, and the files supplied state no restriction. Data and weights stay local; no live or wagering use.'}
LR_C_GRID = (0.01, 0.1, 1.0)
TEMPERATURES = base.TEMPERATURES
FAMILIES = ('equibase_full', 'equibase_common', 'combined_common')
TABNET_GRID = {'equibase_full': ({'n_d': 16, 'n_a': 16, 'n_steps': 4, 'gamma': 1.5}, {'n_d': 32, 'n_a': 32, 'n_steps': 5, 'gamma': 1.3}),
               'equibase_common': ({'n_d': 16, 'n_a': 16, 'n_steps': 4, 'gamma': 1.5},),
               'combined_common': ({'n_d': 16, 'n_a': 16, 'n_steps': 4, 'gamma': 1.5},)}
TABNET_TRAINING = {'lr': 0.02, 'max_epochs': 40, 'patience': 6, 'batch_size': 4096, 'virtual_batch_size': 512}
TORCH_THREADS = 8
PRIMARY_TRACK = 'OP'
MIN_TRACK_RACES = 50


class ExperimentRefused(ValueError):
    pass


def multisource_authorization_problems(dataset: Path) -> list[str]:
    """[] only when fitting is covered: an intact dataset from the reviewed builder, outside the project, whose quality report
    passed, with only the allowed sources and no post-race feature. Any problem or error refuses training."""
    try:
        folder = Path(dataset).resolve()
        if folder == ROOT.resolve() or ROOT.resolve() in folder.parents:
            return ['the dataset must be outside the project']
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        problems = [f'{name} differs from the dataset manifest' for name, digest in manifest['files'].items()
                    if ad.file_sha256(folder / name) != digest]
        if manifest.get('builder') != msd.BUILDER:
            problems.append('the dataset was not written by the reviewed builder')
        if ad.file_sha256(folder / 'quality_report.json') != manifest.get('quality_report_sha256'):
            problems.append('quality_report.json differs from the dataset manifest')
        if json.loads((folder / 'quality_report.json').read_text(encoding='utf-8')).get('result') != 'PASS':
            problems.append('the dataset quality report did not pass')
        if not all('CC0' in str(f.get('license', '')) for f in manifest.get('hk_source_files') or [{}]):
            problems.append('a Hong Kong source file is not CC0')
        used = set().union(*[set(v) for v in manifest['feature_sets'].values()])
        if used & msd.FORBIDDEN_FEATURES:
            problems.append(f'post-race columns among the features: {sorted(used & msd.FORBIDDEN_FEATURES)}')
        if set(manifest.get('splits', {})) - set(ALLOWED_SOURCES):
            problems.append('the dataset contains a source this approval does not cover')
        if not all(ACADEMIC_APPROVAL.get(k) for k in ('decision', 'approved_by', 'approved_utc', 'scope')):
            problems.append('no recorded approval')
        return problems
    except Exception as exc:
        return [f'authorization error: {type(exc).__name__}: {exc}']


# ------------------------------------------------------------------ data
def load_development(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Features of all splits, labels of TRAIN and VALIDATION only."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    features = pd.read_csv(folder / 'features.csv', dtype={'program_number': str, 'entry_id': str, 'jockey_key': str, 'trainer_key': str}, low_memory=False)
    labels = pd.read_csv(folder / 'labels.csv', dtype={'entry_id': str})
    if len(features) != len(labels) or not (features['entry_id'].values == labels['entry_id'].values).all():
        raise ExperimentRefused('features and labels are not aligned')
    develop = features['split'].isin(['train', 'validation']).to_numpy()
    return features, labels[develop].reset_index(drop=True), manifest


def family_rows(features: pd.DataFrame, family: str, split: str, source: str | None = None) -> pd.DataFrame:
    sources = list(ALLOWED_SOURCES) if family == 'combined_common' else ['equibase_2023']
    if source is not None:
        sources = [source]
    rows = features[(features['split'] == split) & features['source'].isin(sources)]
    return rows.sort_values(['race_date', 'race_id', 'entry_id'], kind='mergesort').assign(horse=lambda f: f['entry_id']).reset_index(drop=True)


def with_labels(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    won = labels.set_index('entry_id')['won']
    finish = labels.set_index('entry_id')['finish_position']
    return frame.assign(won=frame['entry_id'].map(won).astype(int), finish_position=frame['entry_id'].map(finish).astype(int))


def family_columns(manifest: dict, family: str) -> list[str]:
    if family == 'equibase_full':
        cols = manifest['feature_sets']['equibase_full']
    elif family == 'equibase_common':
        cols = [c for c in manifest['feature_sets']['combined_common'] if c != 'source_is_equibase']
    else:
        cols = manifest['feature_sets']['combined_common']
    if set(cols) & msd.FORBIDDEN_FEATURES:
        raise ExperimentRefused('label or outcome columns among the features')
    return list(cols)


# ------------------------------------------------------------------ models
def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, c: float, *, dataset: Path):
    problems = multisource_authorization_problems(dataset)
    if problems:
        raise ExperimentRefused('training refused: ' + '; '.join(problems))
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    model = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)), ('scaler', StandardScaler()),
                      ('classifier', LogisticRegression(C=c, max_iter=3000, random_state=SEED))])
    return model.fit(x_train, y_train)


def fit_tabnet(x_train, y_train, x_valid, y_valid, architecture: dict, training: dict, *, dataset: Path, fixed_epochs: int | None = None):
    """TabNet on TRAIN with early stopping on VALIDATION; imputation from TRAIN. With fixed_epochs it trains for exactly that
    many epochs on the rows given, with no evaluation set (the final all-data refit)."""
    problems = multisource_authorization_problems(dataset)
    if problems:
        raise ExperimentRefused('training refused: ' + '; '.join(problems))
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    from sklearn.impute import SimpleImputer
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(TORCH_THREADS)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(x_train)
    tr = imputer.transform(x_train).astype(np.float32)
    model = TabNetClassifier(seed=SEED, optimizer_params={'lr': training['lr']}, device_name='cpu', verbose=0, **architecture)
    fit_args = dict(max_epochs=training['max_epochs'], patience=training['patience'], batch_size=training['batch_size'],
                    virtual_batch_size=training['virtual_batch_size'], drop_last=False)
    if fixed_epochs is None:
        va = imputer.transform(x_valid).astype(np.float32)
        model.fit(X_train=tr, y_train=y_train, eval_set=[(va, y_valid)], eval_name=['validation'], eval_metric=['logloss'], **fit_args)
    else:
        fit_args.update(max_epochs=int(fixed_epochs), patience=0)
        model.fit(X_train=tr, y_train=y_train, **fit_args)
    return imputer, model


def tabnet_scores(imputer, model, x) -> np.ndarray:
    return model.predict_proba(imputer.transform(x).astype(np.float32))[:, 1]


def best_scoring(frame: pd.DataFrame, raw: np.ndarray) -> dict:
    """The race-level scoring with the lowest validation log loss on these rows."""
    share = base.race_metrics(frame, base.race_probabilities(frame, raw, 'share'))[0]['race_log_loss']
    temperature = min(TEMPERATURES, key=lambda t: (base.race_metrics(frame, base.race_probabilities(frame, raw, 'softmax', t))[0]['race_log_loss'], t))
    soft = base.race_metrics(frame, base.race_probabilities(frame, raw, 'softmax', temperature))[0]['race_log_loss']
    return {'method': 'softmax', 'temperature': float(temperature)} if soft <= share else {'method': 'share', 'temperature': 1.0}


def metric_row(frame: pd.DataFrame, probs: np.ndarray) -> dict:
    summary, detail = base.race_metrics(frame, probs)
    return {'races': int(frame['race_id'].nunique()), 'runners': int(len(frame)), 'correct_top_picks': int(detail['top_pick_correct'].sum()),
            'top_pick_accuracy': summary['top_pick_accuracy'], 'race_log_loss': summary['race_log_loss'], 'race_brier_score': summary['race_brier_score'],
            'random_expected_top_pick': base.random_pick_accuracy(frame), 'ci': base.bootstrap_ci(detail)}


def morning_line_probs(frame: pd.DataFrame) -> np.ndarray:
    """The printed morning line, normalised within each race. Runners without one get the lowest printed chance in the data."""
    return base.race_probabilities(frame, frame['morning_line_implied'].fillna(frame['morning_line_implied'].min()).to_numpy(float), 'share')


def explain_rows(entry: dict, x: np.ndarray, cols: list[str]) -> tuple[list[str], list[str]]:
    """The largest factors per runner, as ';'-joined feature names. Logistic: signed contributions. TabNet: attention masks."""
    if entry['algorithm'] == 'logistic':
        model = entry['model']
        contributions = model[:-1].transform(x) * model.named_steps['classifier'].coef_[0]
    else:
        contributions = entry['model'].explain(entry['imputer'].transform(x).astype(np.float32))[0]
    up, down = [], []
    for row in contributions:
        order = np.argsort(-row)
        up.append(';'.join(cols[j] for j in order[:3] if row[j] > 0))
        down.append(';'.join(cols[j] for j in order[::-1][:2] if row[j] < 0))
    return up, down


def _raw_scores(entry: dict, x: np.ndarray) -> np.ndarray:
    return entry['model'].predict_proba(x)[:, 1] if entry['algorithm'] == 'logistic' else tabnet_scores(entry['imputer'], entry['model'], x)


# ------------------------------------------------------------------ the experiment
def _dump(path: Path, obj) -> None:
    path.write_bytes((json.dumps(obj, indent=1, default=str) + '\n').encode('utf-8'))


def new_experiment_dir(out_root: Path) -> Path:
    out_root = ad.check_output_location(out_root)
    target = out_root / f"multisource_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    target.mkdir(parents=True)
    (target / 'models').mkdir()
    return target


def develop(dataset: Path, features: pd.DataFrame, labels: pd.DataFrame, manifest: dict, tabnet_grid: dict, training: dict, log) -> tuple[dict, dict]:
    """Fit every candidate on TRAIN and score it on VALIDATION. Test rows and test labels are not touched."""
    entries, report = {}, {'runtimes_seconds': {}}
    eq_valid_all = with_labels(family_rows(features, 'equibase_full', 'validation'), labels)
    report['baselines'] = {'uniform': metric_row(eq_valid_all, base.race_probabilities(eq_valid_all, np.full(len(eq_valid_all), 0.5), 'share')),
                           'morning_line': metric_row(eq_valid_all, morning_line_probs(eq_valid_all))}
    for family in FAMILIES:
        cols = family_columns(manifest, family)
        train = with_labels(family_rows(features, family, 'train'), labels)
        valid = with_labels(family_rows(features, family, 'validation'), labels)
        x_tr, y_tr, x_va, y_va = train[cols].to_numpy(float), train['won'].to_numpy(int), valid[cols].to_numpy(float), valid['won'].to_numpy(int)
        eq_mask = (valid['source'] == 'equibase_2023').to_numpy()
        eq_valid = valid[eq_mask].reset_index(drop=True)
        fits = []
        for c in LR_C_GRID:
            t0 = time.perf_counter()
            model = fit_logistic(x_tr, y_tr, c, dataset=dataset)
            report['runtimes_seconds'][f'{family}/logistic/C={c}'] = round(time.perf_counter() - t0, 2)
            fits.append(('logistic', {'C': c}, {'model': model, 'algorithm': 'logistic'}))
        for arch in tabnet_grid[family]:
            t0 = time.perf_counter()
            imputer, model = fit_tabnet(x_tr, y_tr, x_va, y_va, arch, training, dataset=dataset)
            label = f"{family}/tabnet/d{arch['n_d']}s{arch['n_steps']}"
            report['runtimes_seconds'][label] = round(time.perf_counter() - t0, 2)
            log(f"{label}: best epoch {getattr(model, 'best_epoch', None)} in {report['runtimes_seconds'][label]} s")
            fits.append(('tabnet', dict(arch, best_epoch=int(getattr(model, 'best_epoch', 0) or 0)), {'model': model, 'imputer': imputer, 'algorithm': 'tabnet'}))
        for algorithm in ('logistic', 'tabnet'):
            options = []
            for _, params, entry in [f for f in fits if f[0] == algorithm]:
                raw = _raw_scores(entry, x_va)
                scoring = best_scoring(valid, raw)
                probs = base.race_probabilities(eq_valid, raw[eq_mask], scoring['method'], scoring['temperature'])
                options.append((metric_row(eq_valid, probs), params, entry, scoring))
            metrics, params, entry, scoring = min(options, key=lambda o: o[0]['race_log_loss'])
            key = f'{family}/{algorithm}'
            entries[key] = dict(entry, family=family, params=params, scoring=scoring, cols=cols)
            report[key] = {'equibase_validation': metrics, 'params': params, 'scoring': scoring, 'all_options': [
                {'params': o[1], 'scoring': o[3], 'race_log_loss': o[0]['race_log_loss'], 'top_pick_accuracy': o[0]['top_pick_accuracy']} for o in options]}
            log(f"{key}: validation log loss {metrics['race_log_loss']:.4f}, top pick {metrics['top_pick_accuracy']:.3f} ({params})")
    return entries, report


def freeze(out: Path, entries: dict, report: dict, dataset: Path, manifest: dict, training: dict) -> dict:
    primary = min(entries, key=lambda k: (report[k]['equibase_validation']['race_log_loss'], k))
    artifacts = {}
    for key, entry in entries.items():
        stem = key.replace('/', '_')
        if entry['algorithm'] == 'logistic':
            joblib.dump(entry['model'], out / 'models' / f'{stem}.joblib')
            artifacts[key] = {'path': f'models/{stem}.joblib'}
        else:
            joblib.dump(entry['imputer'], out / 'models' / f'{stem}_imputer.joblib')
            saved = Path(entry['model'].save_model(str(out / 'models' / stem)))
            artifacts[key] = {'path': saved.relative_to(out).as_posix(), 'imputer_path': f'models/{stem}_imputer.joblib'}
        for field, sha_field in (('path', 'sha256'), ('imputer_path', 'imputer_sha256')):
            if field in artifacts[key]:
                artifacts[key][sha_field] = base._sha(out / artifacts[key][field])
    selection = {'primary_model': primary, 'selection_rule': 'lowest Equibase validation race log loss',
                 'candidates': {k: {'family': e['family'], 'algorithm': e['algorithm'], 'params': e['params'], 'scoring': e['scoring'], 'feature_columns': e['cols']}
                                for k, e in entries.items()},
                 'artifacts': artifacts, 'tabnet_training': training, 'dataset': Path(dataset).name, 'dataset_files': manifest['files'], 'seed': SEED,
                 'frozen_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'test_labels_read_before_freeze': False,
                 'status': 'INACTIVE academic experiment; never activated', 'approval': ACADEMIC_APPROVAL}
    _dump(out / 'selection.json', selection)
    return selection


def evaluate_test_once(out: Path, dataset: Path, features: pd.DataFrame, entries: dict, selection: dict, baseline_hk: dict | None = None) -> dict:
    """Score the frozen models on TEST exactly once. Refuses if a result exists or a frozen artifact changed."""
    if (out / 'test_metrics.json').exists():
        raise ExperimentRefused('the test split was already scored for this experiment')
    for key, art in selection['artifacts'].items():
        if base._sha(out / art['path']) != art['sha256'] or ('imputer_path' in art and base._sha(out / art['imputer_path']) != art['imputer_sha256']):
            raise ExperimentRefused(f'frozen artifact {key} changed before testing')
    labels = pd.read_csv(Path(dataset) / 'labels.csv', dtype={'entry_id': str})        # the first read of test labels
    eq_test = with_labels(family_rows(features, 'equibase_full', 'test'), labels)
    hk_test = with_labels(family_rows(features, 'combined_common', 'test', source='hk_cc0'), labels)
    uniform = base.race_probabilities(eq_test, np.full(len(eq_test), 0.5), 'share')
    ml = morning_line_probs(eq_test)
    results = {'baselines': {'equibase_2023': {'uniform': metric_row(eq_test, uniform), 'morning_line': metric_row(eq_test, ml)},
                             'hk_cc0': {'uniform': metric_row(hk_test, base.race_probabilities(hk_test, np.full(len(hk_test), 0.5), 'share'))}}, 'models': {}}
    if baseline_hk:
        results['baselines']['hk_cc0']['existing_hk_only_model_saved_result'] = baseline_hk
    probabilities = {}
    for key, entry in entries.items():
        raw = _raw_scores(entry, eq_test[entry['cols']].to_numpy(float))
        probs = base.race_probabilities(eq_test, raw, entry['scoring']['method'], entry['scoring']['temperature'])
        probabilities[key] = probs
        results['models'][key] = {'equibase_2023': metric_row(eq_test, probs)}
        if entry['family'] == 'combined_common':
            hk_raw = _raw_scores(entry, hk_test[entry['cols']].to_numpy(float))
            results['models'][key]['hk_cc0'] = metric_row(hk_test, base.race_probabilities(hk_test, hk_raw, entry['scoring']['method'], entry['scoring']['temperature']))
    primary = selection['primary_model']
    probs = probabilities[primary]
    tracks = []
    for track, idx in eq_test.groupby('track').groups.items():
        rows = eq_test.loc[idx]
        if track == PRIMARY_TRACK or rows['race_id'].nunique() >= MIN_TRACK_RACES:
            positions = eq_test.index.get_indexer(idx)
            tracks.append(dict(metric_row(rows.reset_index(drop=True), probs[positions]), track=track,
                               morning_line_top_pick=metric_row(rows.reset_index(drop=True), ml[positions])['top_pick_accuracy']))
    results['per_track_primary'] = sorted(tracks, key=lambda r: -r['races'])
    op_idx = np.flatnonzero((eq_test['track'] == PRIMARY_TRACK).to_numpy())
    if len(op_idx):
        rows = eq_test.iloc[op_idx].reset_index(drop=True)
        results['oaklawn'] = {'dates': [rows['race_date'].min(), rows['race_date'].max()], 'uniform': metric_row(rows, base.race_probabilities(rows, np.full(len(rows), 0.5), 'share')),
                              'morning_line': metric_row(rows, ml[op_idx]), 'models': {k: metric_row(rows, v[op_idx]) for k, v in probabilities.items()}}
    results['paired_log_loss_differences'] = {'primary_minus_morning_line': _paired(eq_test, probs, ml), 'primary_minus_uniform': _paired(eq_test, probs, uniform)}
    for family in FAMILIES:
        results['paired_log_loss_differences'][f'{family}: tabnet_minus_logistic'] = _paired(eq_test, probabilities[f'{family}/tabnet'], probabilities[f'{family}/logistic'])
    results['paired_log_loss_differences']['combined_minus_equibase_common (logistic)'] = _paired(eq_test, probabilities['combined_common/logistic'], probabilities['equibase_common/logistic'])
    sums = pd.Series(probs).groupby(eq_test['race_id'].to_numpy()).sum()
    results['probability_sum_per_race'] = {'min': float(sums.min()), 'max': float(sums.max())}
    results['calibration_primary'] = base.calibration_table(eq_test, probs)
    results['primary_model'] = primary
    results['scored_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    entry = entries[primary]
    up, down = explain_rows(entry, eq_test[entry['cols']].to_numpy(float), entry['cols'])
    predictions = eq_test[['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number', 'horse_key', 'won', 'finish_position']].copy()
    predictions['probability'] = probs
    predictions['rank'] = predictions.groupby('race_id')['probability'].rank(ascending=False, method='first').astype(int)
    predictions['reasons_up'], predictions['reasons_down'] = up, down
    predictions.to_csv(out / 'test_predictions.csv', index=False, float_format='%.6f', lineterminator='\n')
    _dump(out / 'test_metrics.json', results)
    return results


def _paired(frame: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> dict:
    diff = base.race_metrics(frame, a)[1]['log_loss'].to_numpy() - base.race_metrics(frame, b)[1]['log_loss'].to_numpy()
    boot = diff[np.random.default_rng(SEED).integers(0, len(diff), size=(base.BOOTSTRAP, len(diff)))].mean(axis=1)
    return {'mean': round(float(diff.mean()), 4), 'ci95': [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}


def fit_final_model(out: Path, dataset: Path, features: pd.DataFrame, entries: dict, selection: dict, training: dict) -> dict:
    """After the test result is recorded: refit the frozen choice on every eligible record of its scope. No metric is computed."""
    if not (out / 'test_metrics.json').is_file():
        raise ExperimentRefused('the final model can only be fitted after the test result is recorded')
    labels = pd.read_csv(Path(dataset) / 'labels.csv', dtype={'entry_id': str})
    primary = selection['primary_model']
    entry = entries[primary]
    frames = [family_rows(features, entry['family'], s) for s in ('train', 'validation', 'test')]
    rows = with_labels(pd.concat(frames, ignore_index=True), labels)
    x, y = rows[entry['cols']].to_numpy(float), rows['won'].to_numpy(int)
    folder = out / 'final_model'
    folder.mkdir()
    if entry['algorithm'] == 'logistic':
        model = fit_logistic(x, y, entry['params']['C'], dataset=dataset)
        joblib.dump(model, folder / 'final.joblib')
        artifact = {'path': 'final_model/final.joblib', 'sha256': base._sha(folder / 'final.joblib')}
    else:
        arch = {k: v for k, v in entry['params'].items() if k != 'best_epoch'}
        imputer, model = fit_tabnet(x, y, None, None, arch, training, dataset=dataset, fixed_epochs=max(1, entry['params']['best_epoch'] + 1))
        joblib.dump(imputer, folder / 'final_imputer.joblib')
        saved = Path(model.save_model(str(folder / 'final')))
        artifact = {'path': saved.relative_to(out).as_posix(), 'sha256': base._sha(saved),
                    'imputer_path': 'final_model/final_imputer.joblib', 'imputer_sha256': base._sha(folder / 'final_imputer.joblib')}
    meta = {'name': f'{primary} (full-history refit)', 'purpose': 'future, unseen races only', 'algorithm': entry['algorithm'], 'family': entry['family'],
            'params': entry['params'], 'scoring': entry['scoring'], 'feature_columns': entry['cols'], 'artifact': artifact, 'training_cutoff': rows['race_date'].max(),
            'training_races': int(rows['race_id'].nunique()), 'training_runners': int(len(rows)),
            'training_races_by_source': {k: int(v) for k, v in rows.groupby('source')['race_id'].nunique().items()},
            'reported_performance': None, 'performance_note': 'No independent test exists for this model: every eligible race is in its training data. Use the held-out model results.',
            'status': 'INACTIVE; never activated; not for live or wagering use', 'fitted_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    _dump(folder / 'final_model_meta.json', meta)
    return meta


def run(dataset: Path, out_root: Path, *, tabnet_grid: dict = TABNET_GRID, training: dict = TABNET_TRAINING, baseline_hk: dict | None = None, log=print) -> Path:
    problems = multisource_authorization_problems(dataset)
    if problems:
        raise ExperimentRefused('training refused: ' + '; '.join(problems))
    features, dev_labels, manifest = load_development(dataset)
    out = new_experiment_dir(out_root)
    log(f'experiment folder: {out}')
    _dump(out / 'config.json', {'experiment': EXPERIMENT, 'dataset': Path(dataset).name, 'dataset_manifest_files': manifest['files'], 'splits': manifest['splits'], 'families': FAMILIES,
                                'lr_c_grid': LR_C_GRID, 'tabnet_grid': tabnet_grid, 'tabnet_training': training, 'temperatures': [float(t) for t in TEMPERATURES], 'seed': SEED,
                                'approval': ACADEMIC_APPROVAL, 'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    entries, report = develop(dataset, features, dev_labels, manifest, tabnet_grid, training, log)
    _dump(out / 'validation_metrics.json', report)
    selection = freeze(out, entries, report, dataset, manifest, training)
    log(f"frozen primary model: {selection['primary_model']}")
    results = evaluate_test_once(out, dataset, features, entries, selection, baseline_hk)
    log('test: ' + json.dumps({k: v['equibase_2023']['top_pick_accuracy'] for k, v in results['models'].items()}))
    meta = fit_final_model(out, dataset, features, entries, selection, training)
    log(f"final model: {meta['name']}, cutoff {meta['training_cutoff']}, {meta['training_races']} races")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--hk-experiment', type=Path, help='a finished Hong Kong experiment folder, whose saved test result is quoted unchanged')
    a = ap.parse_args(argv)
    baseline = None
    if a.hk_experiment:
        saved = json.loads((a.hk_experiment / 'test_metrics.json').read_text(encoding='utf-8'))
        baseline = {'final_model': saved['final_model'], 'test_races': saved['test_races'], 'test_runners': saved['test_runners'], 'result': saved['final']}
    print(f'DONE {run(a.dataset, a.out, baseline_hk=baseline)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
