"""Fit the six shared-form comparisons after exact dataset-specific admission."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from academic_dataset_v1 import check_output_location
import equibase_dataset_v1 as eq
import shared_racing_form_v1 as shared
import v212_academic_admission as prior
from v212_form_research import ARMS as PRIOR_ARMS, CATBOOST, L2
from v213_pdf_compatibility import FREEZE_SHA256
import v213e_form_dataset as prepared
from v2_form_development import START, END
import v2_model_lab as lab

ARMS = ('uniform', 'morning_line', 'conditional_19', 'conditional_24', 'catboost_19', 'catboost_24')
FITTED_ARMS = ARMS[1:]
PAIRED_METRICS = ('log_loss', 'top_pick_correct', 'top2_correct', 'top3_correct', 'brier')
MATCH_KEYS = ['race_id', 'program_number', 'fold', 'won']
OWNER_AUTHORIZATION_SHA256 = 'b5de1ddda42ae6b735a7d7df8eebeb9833ebb42c46b62eacfacacac5c7e15d47'
_admitted = None


@dataclass(frozen=True, eq=False)
class Admission:
    frame: pd.DataFrame
    evidence: dict


def require_v213e_authorization(admission):
    if _admitted is None or admission is not _admitted:
        raise prior.AdmissionRefused('V2.13E fitting requires exact dataset-specific academic admission')


def admit(dataset, authorization):
    global _admitted
    _admitted = None
    if OWNER_AUTHORIZATION_SHA256 is None:
        raise prior.AdmissionRefused('dataset-specific Equibase academic permission has not been recorded')
    dataset = check_output_location(dataset)
    authorization = check_output_location(authorization.parent) / authorization.name
    approval = prior._read_pinned_json(authorization, OWNER_AUTHORIZATION_SHA256)
    if (approval.get('study') != 'V2.13E'
            or approval.get('owner_equibase_permission_confirmed') is not True
            or approval.get('independent_written_licence_verified') is not False
            or approval.get('scope') != 'local_inactive_academic_equibase_only'
            or approval.get('contract') != shared.CONTRACT
            or approval.get('date_range') != [START, END]):
        raise prior.AdmissionRefused('the owner record lacks authorization for this shared-form study')
    meta = prior._read_pinned_json(dataset / 'manifest.json', approval.get('dataset_manifest_sha256'))
    if (meta.get('status') != 'prepared_for_dataset_specific_academic_admission'
            or meta.get('scope') != approval['scope'] or meta.get('contract') != shared.CONTRACT
            or meta.get('date_range') != [START, END] or meta.get('field_scope') != 'published_programs'
            or meta.get('folds') != list(prepared.FOLDS)
            or {key: tuple(value) for key, value in meta.get('configs', {}).items()} != shared.CONFIGS
            or set(meta.get('files', {})) != {*prepared.FEATURES.values(), 'outcomes.csv'}
            or meta['files'] != approval.get('dataset_files_sha256')
            or meta.get('source_admission', {}).get('manifest_sha256') != prior.MANIFEST_SHA256):
        raise prior.AdmissionRefused('the pinned dataset differs from the shared academic study contract')
    for path, digest in [(dataset / key, value) for key, value in meta['files'].items()] + [
        (Path(shared.__file__), meta['shared_extractor_sha256']),
        (Path(prepared.__file__), meta['builder_sha256']), (prior.OWNER_RECORD, prior.OWNER_RECORD_SHA256),
    ]:
        if path.is_symlink() or eq.file_sha256(path) != digest:
            raise prior.AdmissionRefused(f'{path.name} differs from recorded study provenance')
    frame, validation = prepared.validate(dataset)
    if validation != meta['validation']:
        raise prior.AdmissionRefused('the validated race cohort or missingness differs from the approved dataset')
    for fold in prepared.FOLDS:
        train, valid = (lab.period(frame, *fold[key]) for key in ('train', 'validation'))
        if train.empty or valid.empty or train.race_date.max() >= valid.race_date.min():
            raise prior.AdmissionRefused('the authorized folds are empty or overlap')
    _admitted = Admission(frame, {'dataset_manifest_sha256': approval['dataset_manifest_sha256'],
                                 'owner_authorization_sha256': OWNER_AUTHORIZATION_SHA256,
                                 'independent_written_licence_verified': False,
                                 'scope': approval['scope'], 'validation': validation})
    return _admitted


def _conditional(admission, train, x):
    require_v213e_authorization(admission)
    from scipy.optimize import minimize

    codes, starts = lab.race_index(train)
    won = train.won.to_numpy()
    winners = won == 1

    def loss(weights):
        p = lab.race_softmax(x @ weights, codes, starts)
        value = -np.log(np.clip(p[winners], lab.EPS, 1)).mean() + L2 * (weights @ weights) / 2
        return value, x.T @ (p - won) / len(starts) + L2 * weights

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 500, 'gtol': 1e-7, 'ftol': 1e-11})
    if not result.success:
        raise RuntimeError(f'conditional logit failed: {result.message}')
    return result.x


def _morning_line(admission, train, valid):
    require_v213e_authorization(admission)
    from scipy.optimize import minimize_scalar

    odds = np.log(train.morning_line_implied.to_numpy())
    winners = train.won.to_numpy() == 1
    race = lab.race_index(train)
    result = minimize_scalar(
        lambda alpha: -np.log(np.clip(lab.race_softmax(odds * alpha, *race)[winners], lab.EPS, 1)).mean(),
        bounds=(0, 5), method='bounded', options={'xatol': 1e-5})
    if not result.success or not 0.001 < result.x < 4.999:
        raise RuntimeError('morning-line calibration did not converge away from its bounds')
    return (lab.race_softmax(np.log(valid.morning_line_implied.to_numpy()) * result.x, *lab.race_index(valid)),
            {'alpha': float(result.x), 'device': 'CPU'})


def fit_arm(admission, fold_index, arm, gpu, model_path):
    require_v213e_authorization(admission)
    if arm not in FITTED_ARMS or not 0 <= fold_index < len(prepared.FOLDS):
        raise ValueError('unknown shared research arm or fold')
    fold = prepared.FOLDS[fold_index]
    train, valid = (lab.period(admission.frame, *fold[key]) for key in ('train', 'validation'))
    race = lab.race_index(valid)
    if arm == 'morning_line':
        return _morning_line(admission, train, valid)
    columns = list(shared.ODDS_FREE if arm.endswith('_19') else shared.CONFIGS['with_morning_line'])
    if arm.startswith('conditional_'):
        x = train[columns].to_numpy(float)
        prep = lab.Prep().fit(x)
        weights = _conditional(admission, train, prep.transform(x))
        p = lab.race_softmax(prep.transform(valid[columns].to_numpy(float)) @ weights, *race)
        return p, {'device': 'CPU', 'columns': columns, 'l2': L2, 'weights': weights.tolist(),
                   'preprocessing': {key: v.tolist() for key, v in prep.stats.items() if v is not None},
                   'importance': dict(zip(columns, abs(weights).tolist()))}

    from catboost import CatBoostClassifier, CatBoostError

    model_path = check_output_location(model_path.parent) / model_path.name
    if model_path.suffix != '.cbm' or model_path.exists() or model_path.is_symlink():
        raise ValueError('CatBoost requires a new local model artifact path')
    device, fallback = 'CPU', None
    if gpu:
        try:
            model = CatBoostClassifier(**CATBOOST, task_type='GPU', devices='0')
            model.fit(train[columns], train.won)
            device = 'GPU'
        except CatBoostError as exc:
            if not any(term in str(exc).lower() for term in ('cuda', 'gpu', 'driver', 'out of memory')):
                raise
            fallback = str(exc)
    if device == 'CPU':
        model = CatBoostClassifier(**CATBOOST, task_type='CPU')
        model.fit(train[columns], train.won)
    raw = np.clip(model.predict(valid[columns], prediction_type='RawFormulaVal'), -50, 50)
    p = lab.race_share(1 / (1 + np.exp(-raw)), *race)
    model.save_model(str(model_path))
    return p, {'device': device, 'columns': columns, 'parameters': CATBOOST, 'gpu_fallback': fallback,
               'importance': dict(zip(columns, model.get_feature_importance().tolist()))}


def _metrics(frame, arm, *, calibration=False):
    p = frame[arm].to_numpy()
    values = lab.metrics(frame, p)
    if calibration:
        values['calibration'] = lab.calibration_table(frame.won.to_numpy(), p)
    return values


def paired(a, b):
    if not a.race_id.equals(b.race_id):
        raise ValueError('paired comparisons require identical ordered races')
    delta = (a[list(PAIRED_METRICS)] - b[list(PAIRED_METRICS)]).to_numpy()
    rng = np.random.default_rng(lab.SEED)
    samples = []
    for start in range(0, 1000, 25):
        idx = rng.integers(len(delta), size=(25, len(delta)))
        samples.append(delta[idx].mean(axis=1))
    lower, upper = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    return {key: {'delta': float(mean), 'ci95': [float(lo), float(hi)]}
            for key, mean, lo, hi in zip(PAIRED_METRICS, delta.mean(axis=0), lower, upper)}


def read_saved_predictions(saved, freeze):
    meta = prior._read_pinned_json(freeze / 'FROZEN.json', FREEZE_SHA256)
    if eq.file_sha256(saved) != meta['saved_predictions_sha256']:
        raise ValueError('saved V2.12 predictions differ from the frozen receipt')
    old = pd.read_csv(saved, dtype={'program_number': str})
    if not old.race_date.between('2023-05-01', END).all():
        raise ValueError('saved V2.12 predictions are outside the validation window')
    return old


def matched_predictions(data, old):
    old_names = {arm: f'v212_{arm}' for arm in PRIOR_ARMS}
    joined = data.merge(old[MATCH_KEYS + list(PRIOR_ARMS)].rename(columns=old_names),
                        on=MATCH_KEYS, how='inner', validate='one_to_one')
    race = joined.race_id
    sizes = race.map(joined.groupby('race_id').size())
    matched = joined[sizes.eq(race.map(data.groupby('race_id').size()))
                     & sizes.eq(race.map(old.groupby('race_id').size()))].reset_index(drop=True)
    report = {}
    if not matched.empty:
        for new, old in zip(ARMS, old_names.values()):
            report[new] = {'v213e': _metrics(matched, new, calibration=True),
                           'v212': _metrics(matched, old, calibration=True),
                           'paired': paired(lab.per_race(matched, matched[new].to_numpy()),
                                            lab.per_race(matched, matched[old].to_numpy()))}
    return {'races': matched.race_id.nunique(), 'runners': len(matched), 'comparisons': report}


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def compare(admission, output, saved, freeze):
    require_v213e_authorization(admission)
    from catboost.utils import get_gpu_device_count
    from threadpoolctl import threadpool_limits

    old = read_saved_predictions(saved, freeze)
    expected = pd.concat([
        lab.period(admission.frame, *fold['validation']).assign(fold=i + 1)[MATCH_KEYS]
        for i, fold in enumerate(prepared.FOLDS)
    ], ignore_index=True)
    if not expected.equals(old[MATCH_KEYS]):
        raise ValueError('saved V2.12 starter keys, labels or folds differ from the admitted validation cohort')
    lab.check_probabilities(old.uniform.to_numpy(), *lab.race_index(old))
    output = check_output_location(output)
    output.mkdir(parents=True, exist_ok=False)
    gpu = get_gpu_device_count() > 0
    observed, folds = [], []
    for i, fold in enumerate(prepared.FOLDS):
        train, valid = (lab.period(admission.frame, *fold[key]) for key in ('train', 'validation'))
        view = valid[['race_id', 'program_number', 'race_date', 'track', 'won']].copy()
        view['fold'] = i + 1
        for name, columns in shared.CONFIGS.items():
            row_complete = valid[list(columns)].notna().all(axis=1)
            view[f'complete_{name}'] = row_complete.groupby(valid.race_id).transform('all')
        detail = {'dates': fold, 'train_races': train.race_id.nunique(), 'validation_races': valid.race_id.nunique(),
                  'missing': {key: frame[list(shared.CONFIGS['with_morning_line'])].isna().mean().to_dict()
                              for key, frame in [('train', train), ('validation', valid)]}, 'arms': {}}
        view['uniform'] = old.loc[old.fold.eq(i + 1), 'uniform'].to_numpy()
        detail['arms']['uniform'] = _metrics(view, 'uniform') | {'device': 'saved'}
        for arm in FITTED_ARMS:
            stem = output / f'fold_{i + 1}_{arm}'
            with threadpool_limits(limits=4, user_api='blas'):
                view[arm], model = fit_arm(admission, i, arm, gpu, stem.with_suffix('.cbm'))
            _write_json(stem.with_suffix('.json'), model)
            detail['arms'][arm] = _metrics(view, arm) | {'device': model['device'],
                                                         'importance': model.get('importance', {})}
            print(f'Fold {i + 1} {arm} {model["device"]}: {detail["arms"][arm]["race_log_loss"]:.6f}', flush=True)
        observed.append(view)
        folds.append(detail)
    data = pd.concat(observed, ignore_index=True)
    if data.duplicated(prepared.KEYS).any():
        raise ValueError('development validation windows overlap')
    loss = {arm: lab.per_race(data, data[arm].to_numpy()) for arm in ARMS}
    report = {
        'status': 'inactive_academic_development_only', 'admission': admission.evidence, 'folds': folds,
        'overall': {arm: _metrics(data, arm, calibration=True) for arm in ARMS},
        'paired_95': {f'{a}_minus_{b}': paired(loss[a], loss[b]) for a, b in combinations(ARMS, 2)},
        'by_track': {track: {arm: _metrics(group, arm) for arm in ARMS}
                     for track, group in data.groupby('track', sort=True)},
        'by_completeness': {
            config: {'complete' if complete else 'missing': {arm: _metrics(group, arm) for arm in ARMS}
                     for complete, group in data.groupby(f'complete_{config}', sort=True)}
            for config in shared.CONFIGS},
        'matched_v212': matched_predictions(data, old),
        'uniform_baseline': 'reused saved V2.12 predictions on the identical validation cohort',
        'bootstrap': '1000 paired race resamples, percentile 95% intervals',
        'tie_break': 'ascending program number and suffix',
    }
    data.to_csv(output / 'development_predictions.csv', index=False)
    report['files'] = {path.name: eq.file_sha256(path) for path in sorted(output.iterdir())}
    _write_json(output / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'authorization', 'saved', 'freeze', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    study = admit(args.dataset, args.authorization)
    compare(study, args.output, args.saved, args.freeze)


if __name__ == '__main__':
    main()
