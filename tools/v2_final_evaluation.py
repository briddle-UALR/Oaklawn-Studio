#!/usr/bin/env python3
"""V2.9 final selection, freeze and ONE test evaluation (academic research only; nothing is activated or used for wagering).

Stages (run in order; each refuses if its predecessor is missing or was altered):
  select    write the pre-registered size rule FIRST, run only the missing development fits (Sep-Oct), apply the rule
  freeze    train the frozen models on Jan-Aug (V1's training period), run the leakage audit, save versioned artifacts
            outside the project and OneDrive, verify reproducible inference, write FROZEN.json with every hash
  evaluate  verify FROZEN.json, refuse if the test was already evaluated by this freeze, load November-December 2023 ONCE,
            score the frozen models and the saved V1 predictions on identical races, write the results and a lock file

November-December 2023 was already scored once by V1 (2026-10-31), so this is a second look at that split, not an
independent test. Nothing here is tuned on, or changed because of, the test results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import academic_dataset_v1 as ad    # noqa: E402  output-location check
import v2_experiments as ex         # noqa: E402
import v2_feature_builder as vb     # noqa: E402
import v2_model_lab as lab          # noqa: E402

TEST_PERIOD = ('2023-11-01', '2023-12-31')
NEGLIGIBLE = 0.002                  # pre-registered: a larger configuration must beat a smaller one by more than this
SIZES = {'optimized': 60, 'extended': 100, 'enhanced': 207}
FAMILIES = {'primary_catboost_race_softmax': ['optimized', 'extended', 'enhanced'],
            'secondary_catboost_race_softmax_no_market': ['optimized_noml', 'extended_noml', 'enhanced_noml']}
V1_EXPERIMENT = 'multisource_20261031T064111Z_433582'
CODE_FILES = ['tools/v2_model_lab.py', 'tools/v2_final_evaluation.py', 'tools/v2_experiments.py', 'tools/v2_feature_builder.py']


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path: Path, obj) -> None:
    path.write_bytes(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)).encode('utf-8'))


def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------------------------------------------ select
def choose_size(scores: dict, smallest_first: list[str]) -> str:
    """Pre-registered rule: the smallest configuration within NEGLIGIBLE of the best log loss."""
    best = min(scores.values())
    return next(c for c in smallest_first if scores[c] <= best + NEGLIGIBLE)


def dev_key(cfg: str) -> str:
    return f'final/catboost_querysoftmax_{cfg}'


def stage_select(frame, manifest, run: Path) -> dict:
    rule_path = run / 'v29_selection_rule.json'
    if not rule_path.exists():   # written BEFORE any new fit
        dump(rule_path, {'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'families': FAMILIES,
                         'rule': f'reference = lowest Sep-Oct race log loss in the family; choose the smallest configuration '
                                 f'(60 < 100 < 207) whose log loss is within {NEGLIGIBLE} of the reference',
                         'model': 'CatBoost QuerySoftMax (race softmax), raw probabilities (V2.8: temperature scaling did not help)',
                         'training_period': 'January-August 2023 (V1 training period)'})
    res = json.loads((run / 'v28_results.json').read_text(encoding='utf-8'))
    sel = ex.selections(run)
    f = lab.fold_frames(frame, 'final')
    for cfgs in FAMILIES.values():
        for cfg in cfgs:
            key = dev_key(cfg)
            if key in res:
                continue
            cols = ex.config_columns(manifest, sel, 'final', cfg)
            p, info = lab.timed_fit_predict(lab.CatBoostModel(loss='QuerySoftMax', gpu=ex.GPU), f['train'], cols, f['valid'], f)
            res[key] = dict(lab.metrics(f['valid'], p, ci=True), **info, features=len(cols), config=cfg, fold='final',
                            model='catboost', added_in='v29')
            np.save(ex.prediction_path(run, 'v28', key), p)
            dump(run / 'v28_results.json', res)
            log(f'{key}: {res[key]["race_log_loss"]:.4f}')
    choice = {}
    for family, cfgs in FAMILIES.items():
        scores = {c: res[dev_key(c)]['race_log_loss'] for c in cfgs}
        choice[family] = {'scores': scores, 'reference': min(scores, key=scores.get), 'chosen': choose_size(scores, cfgs)}
    dump(run / 'v29_selection.json', choice)
    return choice


# ------------------------------------------------------------------------------------------------------------ freeze
def leakage_audit(manifest: dict, run: Path, frozen: dict) -> dict:
    original = set(manifest['feature_configs']['original_49'])
    out = {}
    for name, spec in frozen.items():
        cols = spec['features']
        classes = {c: ex.availability(c, original) for c in cols}
        out[name] = {'features': len(cols), 'availability': pd.Series(classes).value_counts().to_dict(),
                     'chart_post_time': sorted(c for c in cols if c.startswith(vb.POST_TIME_PREFIX)),
                     'starter_derived': sorted(c for c in cols if vb.is_starter_derived(c)),
                     'market': sorted(c for c in cols if lab.is_market(c))}
        if out[name]['chart_post_time'] or out[name]['starter_derived']:
            raise lab.LabRefused(f'{name}: selected features are not card-time')
        if spec.get('no_market') and out[name]['market']:
            raise lab.LabRefused(f'{name}: market information in an odds-free model: {out[name]["market"]}')
    sel_mtime = datetime.fromtimestamp((run / 'v26_selection.json').stat().st_mtime, timezone.utc).isoformat(timespec='seconds')
    out['feature_selection'] = {'source': 'v26_selection.json, final fold (training rows 2023-01-01..2023-08-31 only)',
                                'written_utc': sel_mtime, 'test_rows_loaded_by_selection': False}
    out['late_scratches'] = {'card_field_size_equals_v1_field_size_share': manifest['card_field_consistency']['cf_field_size_equals_v1_field_size_share'],
                             'card_entries_reproduce_starter_values': {k: v for k, v in manifest['card_field_consistency'].items()
                                                                       if k in ('speed_ref', 'best_speed_last_5', 'last_class_rating',
                                                                                'class_rating_today', 'actual_weight', 'morning_line_implied')},
                             'synthetic_test': 'tests/test_v2_feature_builder.py::test_card_field_features_ignore_who_actually_started'}
    out['scoring_protocol'] = ('Features are card-time. Probabilities are normalised over the runners that actually started '
                               '(V1 retrospective post-time scoring protocol): a card-time prediction for a horse that later '
                               'scratches is renormalised over the starters at post time.')
    return out


def stage_freeze(frame, manifest, run: Path, dataset: Path, out_root: Path) -> Path:
    choice = json.loads((run / 'v29_selection.json').read_text(encoding='utf-8'))
    sel = ex.selections(run)
    f = lab.fold_frames(frame, 'final')
    if f['train']['race_date'].max() > '2023-08-31' or (f['train']['split'] == 'test').any():
        raise lab.LabRefused('training rows outside January-August')
    p_cfg, s_cfg = choice['primary_catboost_race_softmax']['chosen'], choice['secondary_catboost_race_softmax_no_market']['chosen']
    lr = json.loads((run / 'v27_results.json').read_text(encoding='utf-8'))['final/lr_enhanced']
    specs = {'primary': {'model': 'catboost_querysoftmax', 'config': p_cfg, 'no_market': False,
                         'dev_key': dev_key(p_cfg), 'make': lambda: lab.CatBoostModel(loss='QuerySoftMax', gpu=ex.GPU)},
             'secondary_no_market': {'model': 'catboost_querysoftmax', 'config': s_cfg, 'no_market': True,
                                     'dev_key': dev_key(s_cfg), 'make': lambda: lab.CatBoostModel(loss='QuerySoftMax', gpu=ex.GPU)},
             'academic_logistic_full': {'model': 'logistic_share', 'config': 'enhanced', 'no_market': False, 'C': lr['C'],
                                        'dev_key': 'final/lr_enhanced',
                                        'make': lambda: lab.BinaryLogistic(c=lr['C'], clip=True, indicators=True)}}
    for spec in specs.values():
        spec['features'] = ex.config_columns(manifest, sel, 'final', spec['config'])
    audit = leakage_audit(manifest, run, specs)
    target = ad.check_output_location(out_root) / f'v2_final_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
    target.mkdir(parents=True)
    frozen = {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'status': 'ACADEMIC RESEARCH MODELS; NOT ACTIVE; NOT FOR WAGERING',
              'dataset': dataset.name, 'dataset_manifest_sha256': sha(dataset / 'manifest.json'), 'experiment_run': run.name,
              'training_period': ['2023-01-01', '2023-08-31'], 'scoring': 'raw race-normalised probabilities (no temperature)',
              'selection': choice, 'leakage_audit': audit, 'models': {}, 'files': {},
              'code_sha256': {c: sha(ROOT / c) for c in CODE_FILES}, 'test_period': TEST_PERIOD,
              'test_disclosure': 'November-December 2023 was scored once by V1 on 2026-10-31; this is a second look, not independent.'}
    # morning-line baseline (alpha fitted on Jan-Aug)
    ml = lab.fit_model(lab.MorningLine(), f['train'], None)
    (target / 'morning_line_baseline.pkl').write_bytes(pickle.dumps(ml))
    frozen['models']['morning_line_baseline'] = {'alpha': float(ml.cl.w[0]), 'fill': ml.fill}
    for name, spec in specs.items():
        t0 = time.perf_counter()
        model = spec['make']()
        p, info = lab.timed_fit_predict(model, f['train'], spec['features'], f['valid'], f)
        saved = np.load(ex.prediction_path(run, 'v28' if 'catboost' in spec['model'] else 'v27', spec['dev_key']))
        blob = pickle.dumps(model)
        (target / f'{name}.pkl').write_bytes(blob)
        if isinstance(model, lab.CatBoostModel):
            model.model.save_model(str(target / f'{name}.cbm'))
        reloaded = pickle.loads((target / f'{name}.pkl').read_bytes())
        p2 = reloaded.predict(f['valid'])
        frozen['models'][name] = {k: v for k, v in spec.items() if k != 'make'} | {
            'iterations': getattr(model, 'iterations', None), 'device': getattr(model, 'device', 'CPU'), 'train_seconds': info['train_seconds'],
            'dev_log_loss_refit': lab.metrics(f['valid'], p)['race_log_loss'], 'dev_log_loss_saved': lab.metrics(f['valid'], saved)['race_log_loss'],
            'dev_max_abs_diff_vs_saved_run': float(np.abs(p - saved).max()), 'reload_identical': bool(np.array_equal(p, p2)),
            'build_seconds': round(time.perf_counter() - t0, 1)}
        if not frozen['models'][name]['reload_identical']:
            raise lab.LabRefused(f'{name}: reloaded artifact does not reproduce its predictions')
        (target / f'{name}_features.json').write_bytes(json.dumps(spec['features'], indent=1).encode('utf-8'))
        log(f'{name}: {spec["config"]} ({len(spec["features"])}), dev {frozen["models"][name]["dev_log_loss_refit"]:.4f} '
            f'(saved run {frozen["models"][name]["dev_log_loss_saved"]:.4f}, max diff {frozen["models"][name]["dev_max_abs_diff_vs_saved_run"]:.2e})')
    frozen['files'] = {p.name: sha(p) for p in sorted(target.iterdir()) if p.is_file()}
    dump(target / 'FROZEN.json', frozen)
    log(f'FROZEN {target}')
    return target


# ---------------------------------------------------------------------------------------------------------- evaluate
def load_test_rows(dataset: Path) -> pd.DataFrame:
    """The November-December rows, read ONLY by stage_evaluate after the freeze. Same checks as the development loader."""
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    for name in ('features.csv', 'labels.csv'):
        if sha(dataset / name) != manifest['files'][name]:
            raise lab.LabRefused(f'{name} does not match the V2 manifest')
    features = pd.read_csv(dataset / 'features.csv', dtype={'entry_id': str, 'program_number': str, 'horse_key': str,
                                                         'jockey_key': str, 'trainer_key': str}, low_memory=False)
    labels = pd.read_csv(dataset / 'labels.csv', dtype={'entry_id': str})
    keep = ((features['split'] == 'test') & (features['race_date'] >= TEST_PERIOD[0]) & (features['race_date'] <= TEST_PERIOD[1])).values
    frame = features[keep].assign(won=labels.loc[keep, 'won'].to_numpy())
    if not (features.loc[keep, 'entry_id'].values == labels.loc[keep, 'entry_id'].values).all():
        raise lab.LabRefused('test feature and label rows do not align')
    frame['_prog'] = pd.to_numeric(frame['program_number'], errors='coerce')
    frame = frame.sort_values(['race_date', 'race_id', '_prog', 'entry_id'], kind='mergesort').drop(columns='_prog').reset_index(drop=True)
    if not (frame.groupby('race_id')['won'].sum() == 1).all():
        raise lab.LabRefused('a test race does not have exactly one winner')
    if frame['race_id'].ne(frame['race_id'].shift()).cumsum().max() != frame['race_id'].nunique():
        raise lab.LabRefused('test runner groups are not contiguous')
    return frame


def verify_frozen(folder: Path) -> dict:
    frozen = json.loads((folder / 'FROZEN.json').read_text(encoding='utf-8'))
    for name, digest in frozen['files'].items():
        if sha(folder / name) != digest:
            raise lab.LabRefused(f'{name} changed after the freeze')
    for code, digest in frozen['code_sha256'].items():
        if sha(ROOT / code) != digest:
            raise lab.LabRefused(f'{code} changed after the freeze')
    return frozen


def stage_evaluate(dataset: Path, frozen_dir: Path, v1_dir: Path) -> dict:
    frozen = verify_frozen(frozen_dir)
    lock = frozen_dir / 'TEST_EVALUATED.lock'
    if lock.exists():
        raise lab.LabRefused('this freeze was already evaluated on the test split; a second evaluation is refused')
    lock.write_bytes(f'opened {datetime.now(timezone.utc).isoformat(timespec="seconds")}\n'.encode())   # before any test row is read
    test = load_test_rows(dataset)
    codes, starts = lab.race_index(test)
    v1 = pd.read_csv(v1_dir / 'test_predictions.csv', dtype={'entry_id': str})
    if set(v1['entry_id']) != set(test['entry_id']):
        raise lab.LabRefused('V1 saved test predictions and the V2 test rows are not the same runners')
    preds = {'V1 logistic (saved)': v1.set_index('entry_id').loc[test['entry_id'], 'probability'].to_numpy(float)}
    preds['V1 logistic (saved)'] = lab.race_share(preds['V1 logistic (saved)'], codes, starts)   # saved values are rounded to 6 d.p.
    ml = pickle.loads((frozen_dir / 'morning_line_baseline.pkl').read_bytes())
    preds['Calibrated morning line'] = ml.predict(test)
    for name in ('primary', 'secondary_no_market', 'academic_logistic_full'):
        preds[name] = pickle.loads((frozen_dir / f'{name}.pkl').read_bytes()).predict(test)
    out = {'disclosure': frozen['test_disclosure'], 'races': int(test['race_id'].nunique()), 'runners': int(len(test)),
           'dates': [test['race_date'].min(), test['race_date'].max()], 'models': {}, 'paired': {}, 'segments': {}, 'oaklawn': {}}
    for name, p in preds.items():
        lab.check_probabilities(p, codes, starts)
        m = lab.metrics(test, p, ci=True)
        m['calibration'] = lab.calibration_table(test['won'].to_numpy(), p)
        out['models'][name] = m
        out['segments'][name] = lab.segments(test, p)
        op = (test['track'] == 'OP').to_numpy()
        if op.any():
            sub = test[op].reset_index(drop=True)
            out['oaklawn'][name] = lab.metrics(sub, lab.race_share(p[op], *lab.race_index(sub)), ci=True)
    pairs = [('primary', 'V1 logistic (saved)'), ('secondary_no_market', 'V1 logistic (saved)'), ('primary', 'academic_logistic_full'),
             ('primary', 'Calibrated morning line'), ('secondary_no_market', 'Calibrated morning line'), ('primary', 'secondary_no_market'),
             ('academic_logistic_full', 'V1 logistic (saved)')]
    for a, b in pairs:
        out['paired'][f'{a} vs {b}'] = lab.paired_difference(test, preds[a], preds[b])
    op = (test['track'] == 'OP').to_numpy()
    if op.any():
        sub = test[op].reset_index(drop=True)
        c2 = lab.race_index(sub)
        out['oaklawn']['paired'] = {f'{a} vs {b}': lab.paired_difference(sub, lab.race_share(preds[a][op], *c2), lab.race_share(preds[b][op], *c2))
                                    for a, b in pairs[:2]}
    out['frozen_dir'] = frozen_dir.name
    out['evaluated_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    dump(frozen_dir / 'test_results.json', out)
    lock.write_bytes(lock.read_bytes() + f'completed {out["evaluated_utc"]}\n'.encode())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--run', required=True, type=Path, help='the batch-2 experiment run folder')
    ap.add_argument('--models-out', required=True, type=Path)
    ap.add_argument('--stage', required=True, choices=['select', 'freeze', 'evaluate'])
    ap.add_argument('--frozen', type=Path, help='the frozen model folder (evaluate)')
    ap.add_argument('--v1', type=Path, help='the V1 experiment folder with test_predictions.csv (evaluate)')
    ap.add_argument('--gpu', action='store_true')
    a = ap.parse_args(argv)
    ex.GPU = a.gpu
    lab.authorize_v2(a.dataset)
    if a.stage == 'evaluate':
        out = stage_evaluate(a.dataset, a.frozen, a.v1)
        log(json.dumps({k: round(v['race_log_loss'], 4) for k, v in out['models'].items()}))
        return 0
    frame, manifest = lab.load_dataset(a.dataset)       # development rows only
    ex.guard(manifest)
    if a.stage == 'select':
        log(json.dumps(stage_select(frame, manifest, a.run), indent=1))
    else:
        stage_freeze(frame, manifest, a.run, a.dataset, a.models_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
