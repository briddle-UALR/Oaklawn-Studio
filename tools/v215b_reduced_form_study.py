"""Prepare and compare a reduced shared-form contract under separate academic admission."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import academic_dataset_v1 as academic
import equibase_dataset_v1 as eq
import shared_racing_form_v1 as shared
import v213e_form_dataset as prepared
import v213e_form_research as prior
import v213f_form_freeze as previous_freeze
import v2_model_lab as lab

CONTRACT = 'shared-printed-form-reduced-v1'
EXCLUDED = {
    'days_since_last_workout': 'Provider workout recency support differs.',
    'workout_days_last30': 'Visible workout reporting windows differ.',
    'printed_lines_last90': 'Printed-history depth differs across reporting windows.',
    'printed_finish_trend_last3': 'Requires temporally ordered, jointly observed calls. The joint profile failed the prior audit.',
    'printed_field_form_known_share': 'Reports provider record coverage rather than horse performance.',
    'morning_line_missing': 'Constant for verified actual starters in the matched development cohort.',
    'field_morning_line_known_share': 'Constant on prospective fields eligible for the market arm.',
}
CONFIGS = {name: tuple(col for col in columns if col not in EXCLUDED) for name, columns in shared.CONFIGS.items()}
MARKET = CONFIGS['with_morning_line']
SOURCE_SHA = previous_freeze.DATASET_SHA
OWNER_RECORD_SHA = '1ab0129721b6db90943d33d9f1b9b6cda374c1f070d20e3bd75e0e9dc79b7e84'
REPORT_SHA = '6b3ad0b25748662bd2dcee560a6fd28192872ebf590bee8ad9de5f1d495ffa66'
BASELINES = ('uniform', 'morning_line', 'catboost_19', 'catboost_24')
_admitted = None


def _verified(path, digest):
    return previous_freeze.verified(path, digest)


def _source(dataset, authorization):
    _verified(dataset / 'manifest.json', SOURCE_SHA)
    return prior.admit(dataset, authorization)


def _signature(features, cols):
    return tuple(col for col in cols if pd.isna(features[col]))


def input_audit(published, frame, pdfs):
    folds = {i: lab.period(frame, *fold['train']) for i, fold in enumerate(prepared.FOLDS, 1)}
    known = {i: {name: set(map(tuple, data[list(cols)].isna().to_numpy()))
                 for name, cols in CONFIGS.items()} for i, data in folds.items()}
    ranges = {key: (published[key].min(), published[key].max()) for key in MARKET}
    audits = {}
    for path in pdfs:
        card = shared.extract_pdf(path.read_bytes(), 'with_morning_line')
        if card['refused']:
            raise ValueError('A supplied PDF race failed the shared extractor.')
        races = {}
        for number, rows in card['races'].items():
            missing = Counter()
            unsupported = {str(i): {name: [] for name in CONFIGS} for i in folds}
            outside = Counter()
            for row in rows:
                values = row['features']
                missing.update(_signature(values, MARKET))
                outside.update(key for key in MARKET if values[key] is not None
                               and not ranges[key][0] <= values[key] <= ranges[key][1])
                for i in folds:
                    for name, cols in CONFIGS.items():
                        mask = tuple(pd.isna(values[c]) for c in cols)
                        if mask not in known[i][name]:
                            unsupported[str(i)][name].append(row['program_number'])
            races[number] = {'programs': len(rows), 'missing': dict(missing), 'outside': dict(outside),
                             'unsupported_profiles': unsupported}
        audits[card['race_date']] = {'sha256': card['source_sha256'], 'races': races}
    return audits


def prepare(dataset, authorization, output, pdfs):
    source = _source(dataset, authorization)
    output = academic.check_output_location(output)
    published = pd.read_csv(dataset / 'features_with_morning_line.csv',
                            usecols=[*prepared.PREFIX_COLUMNS, *MARKET], dtype={'program_number': str})
    published = published[[*prepared.PREFIX_COLUMNS, *MARKET]]
    audit = input_audit(published, source.frame, pdfs)
    output.mkdir(parents=True, exist_ok=False)
    for name, cols in CONFIGS.items():
        published[[*prepared.PREFIX_COLUMNS, *cols]].to_csv(output / f'features_{name}.csv', index=False)
    meta = {'contract': CONTRACT, 'status': 'prepared_for_separate_academic_admission',
            'source_manifest_sha256': SOURCE_SHA, 'source_authorization_sha256': prior.OWNER_AUTHORIZATION_SHA256,
            'outcomes_sha256': eq.file_sha256(dataset / 'outcomes.csv'), 'folds': prepared.FOLDS,
            'configs': CONFIGS, 'excluded': EXCLUDED, 'published_rows': len(published),
            'verified_starter_rows': len(source.frame), 'verified_starter_races': source.frame.race_id.nunique(),
            'builder_sha256': eq.file_sha256(Path(__file__)),
            'files': {p.name: eq.file_sha256(p) for p in sorted(output.glob('features_*.csv'))},
            'pdf_feature_only': audit, 'pdf_predictions_created': 0}
    prior._write_json(output / 'manifest.json', meta)
    return meta


def admit(dataset, authorization, reduced, owner_record):
    global _admitted
    _admitted = None
    if not OWNER_RECORD_SHA:
        raise prior.prior.AdmissionRefused('No pinned authorization for the reduced research dataset.')
    owner = json.loads(_verified(owner_record, OWNER_RECORD_SHA).read_bytes())
    if (owner.get('study') != 'V2.15C' or owner.get('owner_equibase_permission_confirmed') is not True
            or owner.get('independent_written_licence_verified') is not False
            or owner.get('scope') != 'local_inactive_academic_equibase_only' or owner.get('contract') != CONTRACT
            or owner.get('date_range') != ['2023-01-01', '2023-10-31']):
        raise prior.prior.AdmissionRefused('Owner evidence is outside the reduced research scope.')
    manifest = reduced / 'manifest.json'
    meta = json.loads(_verified(manifest, owner['dataset_manifest_sha256']).read_bytes())
    if (meta['contract'] != CONTRACT or meta['source_manifest_sha256'] != SOURCE_SHA
            or {name: tuple(cols) for name, cols in meta['configs'].items()} != CONFIGS
            or meta['folds'] != list(prepared.FOLDS)):
        raise prior.prior.AdmissionRefused('Reduced manifest differs from the approved contract.')
    feature_files = {f'features_{name}.csv' for name in CONFIGS}
    if (set(meta['files']) != feature_files
            or owner.get('dataset_files_sha256') != {**meta['files'], 'outcomes.csv': meta['outcomes_sha256']}):
        raise prior.prior.AdmissionRefused('Owner evidence does not pin the exact reduced files and outcomes.')
    for name, digest in meta['files'].items():
        _verified(reduced / name, digest)
    _verified(dataset / 'outcomes.csv', meta['outcomes_sha256'])
    source = _source(dataset, authorization)
    market, free = (pd.read_csv(reduced / f'features_{name}.csv', dtype={'program_number': str})
                    for name in ('with_morning_line', 'odds_free'))
    if not free.equals(market[list(free)]):
        raise prior.prior.AdmissionRefused('Reduced odds-free projection differs.')
    key = prepared.KEYS
    joined = source.frame[key].merge(market[key + list(MARKET)], on=key, validate='one_to_one', sort=False)
    pd.testing.assert_frame_equal(source.frame[key + list(MARKET)], joined)
    _admitted = source.frame
    return _admitted


def require_reduced_authorization(frame):
    if _admitted is None or frame is not _admitted:
        raise prior.prior.AdmissionRefused('Reduced fitting requires a separately admitted dataset in this process.')


def _fit(frame, train, valid, columns, model_path, gpu):
    require_reduced_authorization(frame)
    from catboost import CatBoostClassifier, CatBoostError

    params = dict(prior.CATBOOST)
    params.update(task_type='GPU', devices='0') if gpu else params.update(task_type='CPU')
    model = CatBoostClassifier(**params)
    try:
        model.fit(train[list(columns)], train.won)
    except CatBoostError as exc:
        if not gpu or not any(word in str(exc).lower() for word in ('cuda', 'gpu', 'driver', 'out of memory')):
            raise
        model = CatBoostClassifier(**prior.CATBOOST, task_type='CPU')
        model.fit(train[list(columns)], train.won)
    x = valid[list(columns)]
    logits = model.predict(x, prediction_type='RawFormulaVal')
    model.save_model(str(model_path))
    reloaded = CatBoostClassifier().load_model(str(model_path))
    reloaded_logits = reloaded.predict(x, prediction_type='RawFormulaVal')
    np.testing.assert_array_equal(logits, reloaded_logits)
    race_index = lab.race_index(valid)
    p = lab.race_share(1 / (1 + np.exp(-np.clip(logits, -50, 50))), *race_index)
    reloaded_p = lab.race_share(1 / (1 + np.exp(-np.clip(reloaded_logits, -50, 50))), *race_index)
    np.testing.assert_array_equal(p, reloaded_p)
    return p, model.get_all_params()['task_type']


def compare(frame, output, baseline_dir, reduced):
    require_reduced_authorization(frame)
    from catboost.utils import get_gpu_device_count

    old_report = json.loads(_verified(baseline_dir / 'report.json', previous_freeze.REPORT_SHA).read_bytes())
    pred = baseline_dir / 'development_predictions.csv'
    old = pd.read_csv(_verified(pred, old_report['files'][pred.name]), dtype={'program_number': str},
                      float_precision='round_trip')
    output = academic.check_output_location(output)
    output.mkdir(parents=True, exist_ok=False)
    gpu = get_gpu_device_count() > 0
    parts, devices = [], {}
    for i, fold in enumerate(prepared.FOLDS, 1):
        train, valid = (lab.period(frame, *fold[k]) for k in ('train', 'validation'))
        rows = valid[prior.MATCH_KEYS[:-2] + ['won']].assign(fold=i)
        reference = old[old.fold.eq(i)].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[prior.MATCH_KEYS].reset_index(drop=True), reference[prior.MATCH_KEYS])
        for arm in BASELINES:
            rows[arm] = reference[arm].to_numpy()
        for name, columns in CONFIGS.items():
            stem = f'fold_{i}_{name}'
            rows[name], devices[stem] = _fit(frame, train, valid, columns, output / f'{stem}.cbm', gpu)
        parts.append(rows)
    joined = pd.concat(parts, ignore_index=True)
    metrics = {arm: prior._metrics(joined, arm, calibration=True) for arm in (*BASELINES, *CONFIGS)}
    race_metrics = {arm: lab.per_race(joined, joined[arm].to_numpy()) for arm in metrics}
    pairs = {arm: {baseline: prior.paired(race_metrics[arm], race_metrics[baseline]) for baseline in BASELINES}
             for arm in CONFIGS}
    pairs['with_morning_line']['odds_free'] = prior.paired(race_metrics['with_morning_line'],
                                                           race_metrics['odds_free'])
    joined.to_csv(output / 'development_predictions.csv', index=False)
    prior._write_json(output / 'report.json', {'status': 'inactive_equibase_development_comparison',
                     'devices': devices, 'metrics': metrics, 'paired_baselines': pairs, 'configs': CONFIGS,
                     'parameters': prior.CATBOOST, 'reload_predictions_exact': True,
                     'dataset_sha256': eq.file_sha256(reduced / 'manifest.json'),
                     'owner_record_sha256': OWNER_RECORD_SHA, 'pdf_scoring_enabled': False,
                     'files': {p.name: eq.file_sha256(p) for p in sorted(output.iterdir())}})


def freeze(frame, reduced, experiment, output, pdfs):
    require_reduced_authorization(frame)
    manifest = reduced / 'manifest.json'
    report_path = _verified(experiment / 'report.json', REPORT_SHA)
    report = json.loads(report_path.read_bytes())
    if (report['dataset_sha256'] != eq.file_sha256(manifest)
            or report['owner_record_sha256'] != OWNER_RECORD_SHA or report['pdf_scoring_enabled']):
        raise ValueError('The completed experiment does not match the admitted reduced research.')
    artifacts = {name: _verified(experiment / name, digest) for name, digest in report['files'].items()}
    predictions = pd.read_csv(artifacts['development_predictions.csv'], dtype={'program_number': str},
                              float_precision='round_trip')
    published = pd.read_csv(reduced / 'features_with_morning_line.csv', usecols=list(MARKET))
    audit = input_audit(published, frame, pdfs)
    staged_audit = json.loads(manifest.read_bytes())['pdf_feature_only']
    if json.loads(json.dumps(audit)) != staged_audit:
        raise ValueError('The repeated PDF feature audit differs from the pinned original-sample audit.')
    proof, support = {}, {}
    for i, fold in enumerate(prepared.FOLDS, 1):
        training, validation = (lab.period(frame, *fold[key]) for key in ('train', 'validation'))
        expected = predictions[predictions.fold.eq(i)].reset_index(drop=True)
        keys = prior.MATCH_KEYS
        pd.testing.assert_frame_equal(expected[keys], validation.assign(fold=i)[keys].reset_index(drop=True))
        for arm, columns in CONFIGS.items():
            name = f'fold_{i}_{arm}.cbm'
            p, _ = previous_freeze._reload_equibase(artifacts[name], validation, columns)
            np.testing.assert_array_equal(p, expected[arm].to_numpy())
            proof[name] = {'races': validation.race_id.nunique(), 'runners': len(p), 'exact_match': True}
            patterns = Counter(previous_freeze._missing_signatures(training, columns))
            support[name] = [{'missing_columns': cols, 'training_starters': count}
                             for cols, count in sorted(patterns.items())]

    output = academic.check_output_location(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='reduced-freeze-', dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for name in proof:
            copyfile(artifacts[name], staged / name)
            _verified(staged / name, report['files'][name])
        copyfile(report_path, staged / 'report.json')
        prior._write_json(staged / 'pdf_feature_audit.json', audit)
        prior._write_json(staged / 'FROZEN.json', {
            'status': 'inactive_local_academic_research',
            'contract': CONTRACT, 'configs': CONFIGS, 'folds': prepared.FOLDS,
            'primary_research_candidate': 'fold_3_with_morning_line.cbm',
            'odds_free_research_comparator': 'fold_3_odds_free.cbm',
            'selection_rule': 'Latest established fold for each prespecified arm, including all folds for replay.',
            'source_manifest_sha256': SOURCE_SHA, 'dataset_manifest_sha256': report['dataset_sha256'],
            'owner_record_sha256': OWNER_RECORD_SHA, 'experiment_report_sha256': REPORT_SHA,
            'saved_development_predictions_sha256': report['files']['development_predictions.csv'],
            'versions': {name: version(name) for name in ('catboost', 'numpy', 'pandas', 'PyMuPDF')},
            'probability_contract': {'missing_values': 'CatBoost Min, preserve source nulls',
                                     'raw_logit_clip': [-50, 50], 'normalization': 'sigmoid and race share',
                                     'development_scope': 'verified actual starters',
                                     'future_prospective_scope': 'complete reviewed published field'},
            'published_feature_ranges': {key: [float(published[key].min()), float(published[key].max())]
                                         for key in MARKET},
            'training_missingness_by_model': support, 'reload': proof,
            'pdf_scoring_enabled': False, 'future_pdf_policy': previous_freeze.PDF_POLICY,
            'code_sha256': {str(path.relative_to(previous_freeze.ROOT)): eq.file_sha256(path) for path in (
                Path(__file__).resolve(), Path(shared.__file__), Path(lab.__file__),
                Path(previous_freeze.__file__))},
            'files': {p.name: eq.file_sha256(p) for p in sorted(staged.iterdir())},
        })
        staged.rename(output)
    return eq.file_sha256(output / 'FROZEN.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'compare', 'freeze'))
    for name in ('dataset', 'authorization', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--pdf', type=Path, action='append', default=[])
    for name in ('reduced', 'owner-record', 'baseline-dir', 'experiment'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.dataset, args.authorization, args.output, args.pdf)
        return
    if not (args.reduced and args.owner_record):
        parser.error('compare and freeze require --reduced and --owner-record')
    if args.action == 'compare' and not args.baseline_dir:
        parser.error('compare requires --baseline-dir')
    if args.action == 'freeze' and not (args.experiment and args.pdf):
        parser.error('freeze requires --experiment and the original --pdf samples')
    frame = admit(args.dataset, args.authorization, args.reduced, args.owner_record)
    if args.action == 'compare':
        compare(frame, args.output, args.baseline_dir, args.reduced)
    else:
        print(freeze(frame, args.reduced, args.experiment, args.output, args.pdf))


if __name__ == '__main__':
    main()
