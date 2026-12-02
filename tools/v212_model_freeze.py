"""Verify the completed V2.12 development run and freeze its selected fold artifacts."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from shutil import copyfile

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import academic_dataset_v1 as academic
from equibase_dataset_v1 import file_sha256
import racing_form_features_v1 as form
import v212_academic_admission as admission
import v2_form_dataset as prepared
import v2_model_lab as lab

ROOT = Path(__file__).resolve().parents[1]
REPORT_SHA = '6bdfd9c0d0abf599e3829a39003afb41a74322d65b2631b2aaeb7239b9da820c'
SELECTED = ('catboost_42', 'catboost_37', 'conditional_42')
BASELINES = ('morning_line', 'uniform')
PROTECTED_V2 = 'v2_final_20261201T231140Z'


def verified(path, expected):
    if path.is_symlink() or file_sha256(path) != expected:
        raise ValueError(f'Hash mismatch: {path}')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def protected_hashes(base, source_data):
    """Compare protected bytes with prior evidence without querying source or test rows."""
    dev = base / 'v2_development'
    evidence = dev / 'evidence'
    v1 = (evidence / 'protected_after_v210.txt').read_text(encoding='utf-8').splitlines()
    integrity = read_json(evidence / 'v211_final_integrity.json')
    freeze = dev / 'models' / PROTECTED_V2
    manifest = read_json(verified(freeze / 'FROZEN.json', admission.FROZEN_MANIFEST_SHA256))
    v1_hashes = {name: digest for digest, name in (line.split('  ', 1) for line in v1)}
    sources = {name: digest for _, digest, name in (
        line.split('  ', 2) for line in (evidence / 'restored_source_hashes.txt').read_text().splitlines() if line
    )}
    if (len(v1_hashes), len(sources), len(manifest['files']), len(manifest['code_sha256'])) != (35, 2, 9, 4):
        raise ValueError('Protected inventory is incomplete')
    groups = {
        'v1_files': (base, v1_hashes),
        'source_databases': (source_data.parent, sources),
        'v29_models': (freeze, manifest['files']),
        'v29_code': (ROOT, manifest['code_sha256']),
        'v29_evidence': (freeze, integrity['freeze_manifest_and_test_sha']),
    }
    if set(groups['v29_evidence'][1]) != {'FROZEN.json', 'TEST_EVALUATED.lock', 'test_results.json'}:
        raise ValueError('Protected V2.9 evidence inventory is incomplete')
    for parent, items in groups.values():
        for name, digest in items.items():
            verified(parent / name, digest)
    return {name: items for name, (_, items) in groups.items()}


def columns_for(arm):
    return form.ODDS_FREE if arm == 'catboost_37' else form.CONFIGS['with_morning_line']


def reload_scores(meta_path, path, arm, frame):
    meta = read_json(meta_path)
    codes, starts = lab.race_index(frame)
    if arm == 'uniform':
        return (1 / np.diff(np.r_[starts, len(frame)]))[codes]
    if arm == 'morning_line':
        return lab.race_softmax(np.log(frame.morning_line_implied.to_numpy()) * meta['alpha'], codes, starts)

    columns = columns_for(arm)
    if tuple(meta['columns']) != columns:
        raise ValueError(f'Unexpected ordered features: {arm}')
    lab.check_config(columns, market=arm != 'catboost_37')
    inputs = frame[list(columns)]
    if arm == 'conditional_42':
        stats = {name: np.asarray(value) for name, value in meta['preprocessing'].items()}
        weights = np.asarray(meta['weights'])
        if (set(stats) != {'median', 'mean', 'sd'} or np.any(stats['sd'] <= 0)
                or any(v.shape != (len(columns),) or not np.isfinite(v).all() for v in (*stats.values(), weights))):
            raise ValueError('Invalid saved conditional-logistic preprocessing or coefficients')
        prep = lab.Prep(stats=stats)
        return lab.race_softmax(prep.transform(inputs.to_numpy(float)) @ weights, codes, starts)

    model = CatBoostClassifier().load_model(str(path))
    if tuple(model.feature_names_) != columns or model.get_all_params()['loss_function'] != 'Logloss':
        raise ValueError(f'Unexpected embedded model contract: {path.name}')
    raw = np.clip(model.predict(inputs, prediction_type='RawFormulaVal'), -50, 50)
    return lab.race_share(1 / (1 + np.exp(-raw)), codes, starts)


def freeze(base, source_data, destination):
    dev = base / 'v2_development'
    dataset = dev / 'datasets' / 'v212c_form_dev_2023'
    run = dev / 'experiments' / 'v212cb_research'
    out = academic.check_output_location(destination)
    if out.exists():
        raise FileExistsError(out)

    report = read_json(verified(run / 'report.json', REPORT_SHA))
    manifest = admission._read_pinned_json(dataset / 'manifest.json', admission.MANIFEST_SHA256)
    admission._check_contract(manifest)
    verified(Path(form.__file__), manifest['extractor_sha256'])
    verified(Path(prepared.__file__), manifest['dataset_builder_sha256'])
    verified(admission.OWNER_RECORD, admission.OWNER_RECORD_SHA256)
    for name, digest in manifest['files'].items():
        verified(dataset / name, digest)
    for name, digest in report['files'].items():
        verified(run / name, digest)
    prepared._verify_feature_files(dataset, manifest['counts']['active_printed_rows'])
    if (report['admission']['manifest_sha256'] != admission.MANIFEST_SHA256
            or report['best_market'] != SELECTED[0] or report['best_odds_free'] != SELECTED[1]
            or [fold['dates'] for fold in report['folds']] != list(prepared.FOLDS)):
        raise ValueError('Unexpected experiment provenance or selection')

    frame = admission._eligible_frame(dataset, manifest)
    complete = frame.morning_line_implied.between(0, 1, inclusive='neither').groupby(frame.race_id).transform('all')
    frame = frame[complete]
    saved = pd.read_csv(run / 'development_predictions.csv', dtype={'program_number': str}, float_precision='round_trip')
    keys = ['race_id', 'program_number', 'race_date', 'track', 'won']
    blocks, copies, parity = [], [], {}
    for index, fold in enumerate(prepared.FOLDS, 1):
        valid = lab.period(frame, *fold['validation']).reset_index(drop=True)
        expected = saved[saved.fold == index].reset_index(drop=True)
        pd.testing.assert_frame_equal(valid[keys], expected[keys])
        parity[str(index)] = {}
        for arm in (*SELECTED, *BASELINES):
            stem = f'fold_{index}_{arm}'
            meta_path = run / f'{stem}.json'
            model_path = run / f'{stem}.cbm'
            with threadpool_limits(limits=4, user_api='blas'):
                actual = reload_scores(meta_path, model_path, arm, valid)
                repeated = reload_scores(meta_path, model_path, arm, valid)
            if not np.array_equal(actual, repeated):
                raise ValueError(f'Independent reloads differ: {stem}')
            reference = expected[arm].to_numpy()
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-14)
            parity[str(index)][arm] = {'reloads_bit_identical': True,
                                      'matches_saved_bit_for_bit': bool(np.array_equal(actual, reference)),
                                      'max_abs_diff_vs_saved': float(np.max(np.abs(actual - reference)))}
            copies.append(meta_path)
            if arm.startswith('catboost_'):
                copies.append(model_path)
        blocks.append(expected)
    predictions = pd.concat(blocks, ignore_index=True)
    pd.testing.assert_frame_equal(saved, predictions)
    for arm in (*SELECTED, *BASELINES):
        loss = lab.metrics(predictions, predictions[arm].to_numpy())['race_log_loss']
        if not math.isclose(loss, report['overall'][arm]['race_log_loss'], rel_tol=0, abs_tol=1e-14):
            raise ValueError(f'Saved log loss differs from report: {arm}')
    paired = {}
    baselines = [(arm, baseline) for arm in SELECTED for baseline in BASELINES]
    for arm, baseline in [*baselines, (SELECTED[0], SELECTED[2]), (SELECTED[0], SELECTED[1])]:
        paired[f'{arm} vs {baseline}'] = lab.paired_difference(predictions, predictions[arm].to_numpy(),
                                                              predictions[baseline].to_numpy())

    frozen = {
        'status': 'inactive_academic_development_only', 'selected': SELECTED, 'baselines': BASELINES,
        'feature_contract': form.CONTRACT, 'features': {arm: columns_for(arm) for arm in SELECTED},
        'odds_free_serialized_projection_rows': manifest['counts']['active_printed_rows'],
        'feature_definitions': 'docs/V2_RACING_FORM_FEATURES.md', 'folds': prepared.FOLDS,
        'scoring': {'catboost': 'Native numeric missing values; clipped raw logits, sigmoid, race-share normalization',
                    'conditional_42': 'Saved median, mean and scale; linear score and race softmax'},
        'races': int(predictions.race_id.nunique()), 'runners': len(predictions), 'reloads': parity,
        'reference_tolerance_abs': 1e-14,
        'reload_dependency_versions': {name: version(name) for name in ('catboost', 'numpy', 'pandas', 'threadpoolctl')},
        'paired': paired, 'bootstrap': {'unit': 'race', 'draws': lab.BOOTSTRAP, 'seed': lab.SEED, 'level': 0.95},
        'protected': protected_hashes(base, source_data),
        'dataset_manifest_sha256': admission.MANIFEST_SHA256, 'research_report_sha256': REPORT_SHA,
        'saved_predictions_sha256': report['files']['development_predictions.csv'],
        'code_and_contract_sha256': {name: file_sha256(ROOT / name) for name in (
            'tools/v212_model_freeze.py', 'tools/v212_form_research.py', 'tools/v212_academic_admission.py',
            'tools/v2_model_lab.py', 'tools/racing_form_features_v1.py', 'tools/v2_form_dataset.py',
            'docs/V2_RACING_FORM_FEATURES.md')},
        'files': {path.name: report['files'][path.name] for path in copies},
        'refit_performed': False,
    }
    out.mkdir()
    for path in copies:
        target = out / path.name
        copyfile(path, target)
        verified(target, frozen['files'][path.name])
    with (out / 'FROZEN.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return frozen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path(os.environ['LOCALAPPDATA']) / 'OaklawnTabNet')
    parser.add_argument('--source-data', type=Path, required=True, help='Original Oaklawn project data directory')
    parser.add_argument('--out', type=Path, required=True, help='New local freeze directory')
    args = parser.parse_args()
    result = freeze(args.base, args.source_data, args.out)
    print(json.dumps({key: result[key] for key in ('races', 'runners', 'reloads', 'paired')}, indent=2))
