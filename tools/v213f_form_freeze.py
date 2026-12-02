"""Freeze selected shared-form fold artifacts and audit PDF inputs without predicting PDF races."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

from academic_dataset_v1 import check_output_location
from equibase_dataset_v1 import file_sha256
import shared_racing_form_v1 as shared
from v212_model_freeze import ROOT, protected_hashes, read_json, verified
from v213_pdf_compatibility import FREEZE_SHA256 as PRIOR_FREEZE_SHA
import v213e_form_dataset as prepared
import v213e_form_research as research
import v2_model_lab as lab

REPORT_SHA = 'd1fc8725006e0ca31b24087d831b7717f4bb495224cfb9daa72de1a6a32c7ca3'
DATASET_SHA = '52be25f5ab0620bfc3ba8974cb76d0cacfb4b1b4e4bbac5df67eb0d3fa413f6a'
PRIMARY, COMPARATOR = 'catboost_24', 'catboost_19'
CANDIDATES = {PRIMARY: shared.CONFIGS['with_morning_line'], COMPARATOR: shared.ODDS_FREE}
REFERENCE_TOLERANCE = 1e-14
PDF_POLICY = {
    'status': 'disabled_pending_separate_authorization_and_drf_predictive_validation',
    'primary_route': 'compatible shared features and usable morning line for every reviewed published program',
    'comparator_route': 'compatible odds-free features and absent or incomplete usable morning line',
    'refuse': ['unsupported or unauthenticated source', 'unreviewed or incomplete published roster',
               'ambiguous card, runner or feature provenance', 'invalid or incompatible required inputs',
               'missing required evidence or approved source-specific missingness support',
               'missing approved artifact, source authorization or DRF validation'],
}


def _protected(base, source_data):
    hashes = protected_hashes(base, source_data)
    directory = base / 'v2_development/models/v212d_form_research_freeze'
    meta = read_json(verified(directory / 'FROZEN.json', PRIOR_FREEZE_SHA))
    for root, files in ((directory, meta['files']), (ROOT, meta['code_and_contract_sha256'])):
        for name, digest in files.items():
            verified(root / name, digest)
    hashes['v212d_models'] = meta['files']
    hashes['v212d_code_and_contract'] = meta['code_and_contract_sha256']
    hashes['v212d_manifest'] = {'FROZEN.json': PRIOR_FREEZE_SHA}
    return hashes


def _reload_equibase(path, frame, columns, model_json=None):
    model = CatBoostClassifier().load_model(str(path))
    params = model.get_all_params()
    if (tuple(model.feature_names_) != columns or params['loss_function'] != 'Logloss'
            or params['nan_mode'] != 'Min'):
        raise ValueError(f'Unexpected embedded model contract for {path.name}')
    if model_json is not None:
        model.save_model(str(model_json), format='json')
        floats = read_json(model_json)['features_info']['float_features']
        treatment = {row['feature_id']: {'has_nans': row['has_nans'], 'treatment': row['nan_value_treatment']}
                     for row in floats}
    else:
        treatment = None
    raw = np.clip(model.predict(frame[list(columns)], prediction_type='RawFormulaVal'), -50, 50)
    return lab.race_share(1 / (1 + np.exp(-raw)), *lab.race_index(frame)), treatment


def _stats(frame, columns):
    stats = {}
    for key in columns:
        values = frame[key].dropna().to_numpy()
        stats[key] = {'missing': int(frame[key].isna().sum()), 'total': len(frame),
                      'min_p05_median_p95_max': (np.quantile(values, [0, .05, .5, .95, 1]).tolist()
                                                 if len(values) else None)}
    return stats


def _missing_signatures(frame, columns):
    return [tuple(key for key, missing in zip(columns, row) if missing)
            for row in frame[list(columns)].isna().to_numpy()]


def audit_pdf(paths, published, objective):
    """Compare feature availability and distributions. This path never loads a model."""
    races = {}
    documents = {}
    for path in paths:
        card = shared.extract_pdf(path.read_bytes(), 'with_morning_line')
        day = card['race_date']
        if card['refused'] or day in documents or card['field_scope'] != 'published_programs':
            raise ValueError('Unexpected PDF audit inventory')
        documents[day] = {'sha256': card['source_sha256'], 'track': card['track'],
                          'races': len(card['races']), 'runners': sum(map(len, card['races'].values()))}
        for number, runners in card['races'].items():
            races[day, number] = pd.DataFrame(row['features'] for row in runners)
    pdf = pd.concat(races.values(), ignore_index=True)
    if len(documents) != 3 or len(races) != 30 or len(pdf) != 311:
        raise ValueError('Expected the three supplied PDFs, 30 races and 311 runners')
    profiles = {}
    for index, fold in enumerate(prepared.FOLDS, 1):
        fit = lab.period(objective, *fold['train'])
        profiles[str(index)] = {}
        for arm, columns in CANDIDATES.items():
            observed = Counter(_missing_signatures(fit, columns))
            signature = {key: _missing_signatures(rows, columns) for key, rows in races.items()}
            profiles[str(index)][arm] = {
                'training_starters': len(fit), 'training_missing_signatures': len(observed),
                'sample_unseen_signature_runners': sum(s not in observed for rows in signature.values() for s in rows),
                'sample_races_with_unseen_signature': sum(any(s not in observed for s in rows)
                                                         for rows in signature.values()),
                'per_race_unseen_signature_runners': {f'{day}:{number}': sum(s not in observed for s in rows)
                                                      for (day, number), rows in signature.items()},
                'sample_unseen_signatures': [list(s) for s in sorted(
                    {s for rows in signature.values() for s in rows if s not in observed})],
            }
    return {'documents': documents, 'races': len(races), 'runners': len(pdf),
            'distributions': {
                'drf_published': _stats(pdf, CANDIDATES[PRIMARY]),
                'equibase_published': _stats(published, CANDIDATES[PRIMARY]),
                'equibase_oaklawn_published': _stats(published[published.track.eq('OP')], CANDIDATES[PRIMARY]),
            },
            'fold_missingness': profiles, 'pdf_predictions_created': 0,
            'feature_profiles_only_races': len(races), 'pdf_scoring_eligible_races': 0}


def _check_paired(first, second):
    for key in research.PAIRED_METRICS:
        np.testing.assert_allclose([first[key]['delta'], *first[key]['ci95']],
                                   [second[key]['delta'], *second[key]['ci95']],
                                   rtol=0, atol=REFERENCE_TOLERANCE)


def _verify_validation(saved, report, prior):
    old = {PRIMARY: 'catboost_42', COMPARATOR: 'catboost_37'}
    scores = {}
    for arm in (*CANDIDATES, 'morning_line', 'uniform'):
        p = saved[arm].to_numpy()
        metrics = lab.metrics(saved, p)
        for key, value in metrics.items():
            np.testing.assert_allclose(value, report['overall'][arm][key], rtol=0, atol=REFERENCE_TOLERANCE)
        if lab.calibration_table(saved.won.to_numpy(), p) != report['overall'][arm]['calibration']:
            raise ValueError(f'Saved calibration differs for {arm}')
        scores[arm] = lab.per_race(saved, p)
    paired = {}
    for arm, prior_arm in old.items():
        previous = lab.per_race(saved, prior[prior_arm].to_numpy())
        linked = research.paired(scores[arm], previous)
        _check_paired(linked, report['matched_v212']['comparisons'][arm]['paired'])
        paired[f'{arm}_minus_v212_{prior_arm}'] = linked
        morning = research.paired(scores['morning_line'], scores[arm])
        _check_paired(morning, report['paired_95'][f'morning_line_minus_{arm}'])
        paired[f'morning_line_minus_{arm}'] = morning
    return paired


def freeze(base, source_data, output, pdfs):
    output = check_output_location(output)
    if output.exists():
        raise FileExistsError(output)
    before = _protected(base, source_data)
    dev = base / 'v2_development'
    dataset = dev / 'datasets/v213e_shared_form_dev_2023'
    authorization = dev / 'evidence/v213e_owner_authorization.json'
    run = dev / 'experiments/v213e_shared_form_research'
    report = read_json(verified(run / 'report.json', REPORT_SHA))
    verified(dataset / 'manifest.json', DATASET_SHA)
    admission = research.admit(dataset, authorization)
    if (report['admission'] != admission.evidence or [f['dates'] for f in report['folds']] != list(prepared.FOLDS)
            or report['status'] != 'inactive_academic_development_only'):
        raise ValueError('V2.13E run differs from admitted development evidence')
    for name, digest in report['files'].items():
        verified(run / name, digest)
    frame = admission.frame
    keys = ['race_id', 'program_number', 'race_date', 'track', 'won', 'fold']
    saved = pd.read_csv(run / 'development_predictions.csv', dtype={'program_number': str},
                        float_precision='round_trip')
    previous = research.read_saved_predictions(dev / 'experiments/v212cb_research/development_predictions.csv',
                                               dev / 'models/v212d_form_research_freeze')
    pd.testing.assert_frame_equal(saved[keys], previous[keys])
    paired = _verify_validation(saved, report, previous)
    published = pd.read_csv(dataset / prepared.FEATURES['with_morning_line'], usecols=['track', *CANDIDATES[PRIMARY]])
    audit = audit_pdf(pdfs, published, frame)
    parity, files, preprocessing = {}, {}, {}
    with TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / 'freeze'
        staging.mkdir()
        for index, fold in enumerate(prepared.FOLDS, 1):
            valid = lab.period(frame, *fold['validation']).assign(fold=index)
            reference = saved[saved.fold.eq(index)].reset_index(drop=True)
            pd.testing.assert_frame_equal(valid[keys], reference[keys])
            for arm, columns in CANDIDATES.items():
                stem = f'fold_{index}_{arm}'
                model, metadata = f'{stem}.cbm', f'{stem}.json'
                if tuple(read_json(run / metadata)['columns']) != columns:
                    raise ValueError(f'Fold feature order has changed for {stem}')
                for name in (model, metadata):
                    copyfile(run / name, staging / name)
                    files[name] = report['files'][name]
                    verified(staging / name, files[name])
                actual, treatment = _reload_equibase(staging / model, valid, columns, Path(scratch) / 'inspect.json')
                repeated, _ = _reload_equibase(staging / model, valid, columns)
                expected = reference[arm].to_numpy()
                if not np.array_equal(actual, repeated):
                    raise ValueError(f'Independent reloads differ for {stem}')
                np.testing.assert_allclose(actual, expected, rtol=0, atol=REFERENCE_TOLERANCE)
                parity[stem] = {'independent_reloads_bit_identical': True,
                                'saved_bit_identical': bool(np.array_equal(actual, expected)),
                                'max_absolute_difference_vs_saved': float(np.max(np.abs(actual - expected)))}
                preprocessing[stem] = treatment
        audit_file = staging / 'pdf_feature_audit.json'
        audit_file.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        files[audit_file.name] = file_sha256(audit_file)
        if _protected(base, source_data) != before:
            raise ValueError('Protected hashes changed during freeze')
        manifest = {
            'status': 'inactive_academic_model_candidates_equibase_development_only',
            'primary': PRIMARY, 'odds_free_comparator': COMPARATOR, 'feature_contract': shared.CONTRACT,
            'features': CANDIDATES, 'folds': prepared.FOLDS,
            'preprocessing': {'numeric_missing_value': 'NaN', 'imputation': None, 'scaling': None,
                              'nan_mode': 'Min', 'embedded_treatment': preprocessing},
            'scoring': {'raw_logit_clip': [-50, 50], 'link': 'sigmoid', 'normalization': 'race_share',
                        'feature_roster': 'published_programs', 'validation_probability_roster': 'verified_actual_starters'},
            'validation_races': int(saved.race_id.nunique()), 'validation_starters': len(saved),
            'reloads': parity, 'saved_reference_tolerance_abs': REFERENCE_TOLERANCE,
            'versions': {key: version(key) for key in ('catboost', 'numpy', 'pandas')}, 'paired': paired,
            'dataset_manifest_sha256': DATASET_SHA, 'authorization_sha256': research.OWNER_AUTHORIZATION_SHA256,
            'research_report_sha256': REPORT_SHA, 'predictions_sha256': report['files']['development_predictions.csv'],
            'protected': before, 'files': files, 'pdf_inference_enabled': False, 'refit_performed': False,
            'pdf_policy': PDF_POLICY,
            'code_and_contract_sha256': {name: file_sha256(ROOT / name) for name in (
                'tools/v213f_form_freeze.py', 'tools/shared_racing_form_v1.py', 'tools/v213e_form_dataset.py',
                'tools/v213e_form_research.py', 'tools/v2_model_lab.py', 'docs/V2_13D_SHARED_FORM_FEATURES.md')},
        }
        (staging / 'FROZEN.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.rename(staging, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('base', 'source-data', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    parser.add_argument('pdfs', type=Path, nargs=3)
    manifest = freeze(**vars(parser.parse_args()))
    print(json.dumps({key: manifest[key] for key in ('validation_races', 'validation_starters', 'reloads')}, indent=2))


if __name__ == '__main__':
    main()
