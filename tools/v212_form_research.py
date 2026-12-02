"""Three chronological V2.12 academic development folds, with a dedicated admission gate."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import academic_dataset_v1 as academic
import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v212_academic_admission as authority
import v2_form_dataset as prepared
import v2_model_lab as lab

ARMS = ('uniform', 'morning_line', 'conditional_37', 'conditional_42', 'catboost_37', 'catboost_42')
CATBOOST = {'loss_function': 'Logloss', 'iterations': 600, 'depth': 6, 'learning_rate': 0.05, 'l2_leaf_reg': 5.0,
            'random_seed': 42, 'thread_count': 6, 'verbose': False, 'allow_writing_files': False}
L2 = 1e-3


def _uniform(frame):
    codes, starts = lab.race_index(frame)
    return (1 / np.diff(np.r_[starts, len(frame)]))[codes]


def _conditional(admission, train, x):
    authority.require_v212_authorization(admission)
    from scipy.optimize import minimize

    codes, starts = lab.race_index(train)
    won = train.won.to_numpy()
    winners = won == 1
    n = len(starts)

    def loss(w):
        scores = x @ w
        p = lab.race_softmax(scores, codes, starts)
        log_loss = -np.log(np.clip(p[winners], lab.EPS, 1)).mean()
        return log_loss + L2 * (w @ w) / 2, (x.T @ (p - won)) / n + L2 * w

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 500, 'gtol': 1e-7, 'ftol': 1e-11})
    if not result.success:
        raise RuntimeError(f'conditional logit did not converge: {result.message}')
    return result.x


def _morning_line(admission, train, valid):
    authority.require_v212_authorization(admission)
    from scipy.optimize import minimize_scalar

    log_train = np.log(train.morning_line_implied.to_numpy())
    codes, starts = lab.race_index(train)
    winners = train.won.to_numpy() == 1

    def loss(alpha):
        probabilities = lab.race_softmax(log_train * alpha, codes, starts)
        return -np.log(np.clip(probabilities[winners], lab.EPS, 1)).mean()

    result = minimize_scalar(loss, bounds=(0, 5), method='bounded', options={'xatol': 1e-5})
    if not result.success or not 0.001 < result.x < 4.999:
        raise RuntimeError('morning-line calibration did not converge away from its bounds')
    codes, starts = lab.race_index(valid)
    p = lab.race_softmax(np.log(valid.morning_line_implied.to_numpy()) * result.x, codes, starts)
    return p, {'alpha': float(result.x), 'device': 'CPU'}


def fit_arm(admission, fold_index, arm, gpu, catboost_path):
    """Fit only an approved arm on the training window of an admitted development fold."""
    authority.require_v212_authorization(admission)
    if arm not in ARMS or not 0 <= fold_index < len(prepared.FOLDS):
        raise ValueError('unknown research arm or fold')
    fold = prepared.FOLDS[fold_index]
    train, valid = (lab.period(admission._frame, *fold[key]) for key in ('train', 'validation'))
    if arm == 'uniform':
        return _uniform(valid), {'device': 'none'}
    if arm == 'morning_line':
        return _morning_line(admission, train, valid)
    columns = list(form.ODDS_FREE if arm.endswith('_37') else form.CONFIGS['with_morning_line'])
    if arm.startswith('conditional_'):
        x = train[columns].to_numpy(float)
        prep = lab.Prep().fit(x)
        weights = _conditional(admission, train, prep.transform(x))
        codes, starts = lab.race_index(valid)
        p = lab.race_softmax(prep.transform(valid[columns].to_numpy(float)) @ weights, codes, starts)
        stats = {k: v.tolist() for k, v in prep.stats.items() if v is not None}
        return p, {'device': 'CPU', 'columns': columns, 'l2': L2, 'weights': weights.tolist(), 'preprocessing': stats}

    from catboost import CatBoostClassifier, CatBoostError

    catboost_path = academic.check_output_location(catboost_path.parent) / catboost_path.name
    if catboost_path.suffix != '.cbm' or catboost_path.exists() or catboost_path.is_symlink():
        raise ValueError('CatBoost output must be a new local .cbm file')
    params = dict(CATBOOST)
    device, fallback = 'CPU', None
    if gpu:
        try:
            model = CatBoostClassifier(**params, task_type='GPU', devices='0')
            model.fit(train[columns], train.won)
            device = 'GPU'
        except CatBoostError as exc:
            if not any(word in str(exc).lower() for word in ('cuda', 'gpu', 'driver', 'out of memory')):
                raise
            fallback = str(exc)
    if device == 'CPU':
        model = CatBoostClassifier(**params, task_type='CPU')
        model.fit(train[columns], train.won)
    raw = np.clip(model.predict(valid[columns], prediction_type='RawFormulaVal'), -50, 50)
    p = lab.race_share(1 / (1 + np.exp(-raw)), *lab.race_index(valid))
    model.save_model(str(catboost_path))
    return p, {'device': device, 'columns': columns, 'parameters': params,
               'gpu_fallback': fallback, 'artifact': catboost_path.name}


def _measures(frame, predictions):
    return lab.metrics(frame, predictions) | {'calibration': lab.calibration_table(frame.won.to_numpy(), predictions)}


def compare(admission, output):
    authority.require_v212_authorization(admission)
    from catboost.utils import get_gpu_device_count
    from threadpoolctl import threadpool_limits

    output = academic.check_output_location(output)
    output.mkdir(parents=True, exist_ok=False)
    gpu = get_gpu_device_count() > 0
    folds, parts = [], []
    for i, fold in enumerate(prepared.FOLDS):
        train, valid = (lab.period(admission._frame, *fold[key]) for key in ('train', 'validation'))
        observed = valid[['race_id', 'program_number', 'race_date', 'track', 'won']].copy()
        observed['fold'] = i + 1
        columns = list(form.CONFIGS['with_morning_line'])
        missing = pd.DataFrame({'train': train[columns].isna().mean(), 'validation': valid[columns].isna().mean()})
        fold_report = {'dates': fold, 'train_races': int(train.race_id.nunique()),
                       'validation_races': int(valid.race_id.nunique()), 'metrics': {},
                       'high_missingness': missing[missing.max(axis=1) >= 0.10].to_dict(orient='index')}
        for arm in ARMS:
            started = time.monotonic()
            stem = f'fold_{i+1}_{arm}'
            with threadpool_limits(limits=4, user_api='blas'):
                p, params = fit_arm(admission, i, arm, gpu, output / f'{stem}.cbm')
            params['seconds'] = time.monotonic() - started
            (output / f'{stem}.json').write_text(json.dumps(params, indent=2) + '\n', encoding='utf-8')
            fold_report['metrics'][arm] = _measures(valid, p) | {'device': params['device'], 'seconds': params['seconds']}
            observed[arm] = p
            print(f'Fold {i+1} {arm}: {fold_report["metrics"][arm]["race_log_loss"]:.6f} ({params["device"]})', flush=True)
        folds.append(fold_report)
        parts.append(observed)
    data = pd.concat(parts, ignore_index=True)
    if data.duplicated(['race_id', 'program_number']).any():
        raise RuntimeError('validation rows overlap between folds')
    data.to_csv(output / 'development_predictions.csv', index=False)
    overall = {arm: _measures(data, data[arm].to_numpy()) for arm in ARMS}
    tracks = {track: {arm: _measures(group.reset_index(drop=True), group[arm].to_numpy()) for arm in ARMS}
              for track, group in data.groupby('track', sort=True)}
    order = sorted(ARMS, key=lambda arm: overall[arm]['race_log_loss'])
    report = {'status': 'inactive_academic_development_only', 'admission': admission.evidence, 'folds': folds,
              'overall': overall, 'by_track': tracks, 'rank_by_race_log_loss': order,
              'best_odds_free': min(('conditional_37', 'catboost_37'), key=order.index),
              'best_market': min(('morning_line', 'conditional_42', 'catboost_42'), key=order.index),
              'cohort': 'verified actual starter groups with usable morning line on every starter',
              'tie_break': 'program number then program suffix', 'catboost_race_softmax_fitted': False,
              'files': {p.name: eq.file_sha256(p) for p in sorted(output.iterdir())}}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'freeze', 'upstream-manifest', 'source-db', 'replay', 'pp-archive', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    study = authority.admit(args.dataset, args.freeze, args.upstream_manifest, args.source_db, args.replay, args.pp_archive)
    print(f'Admitted {study.evidence["common_races"]} eligible races for local academic research', flush=True)
    report = compare(study, args.out)
    print(json.dumps({arm: report['overall'][arm]['race_log_loss'] for arm in report['rank_by_race_log_loss']}), flush=True)


if __name__ == '__main__':
    main()
