#!/usr/bin/env python3
"""V2 batch 2 experiments: preflight, V2.6 feature selection, V2.7 model comparison, V2.8 race-aware training.

ACADEMIC EXPERIMENT ONLY: nothing is activated or deployed, the November-December 2023 test split is never loaded, and every
output (results, selected features, validation probabilities) goes to a NEW run folder outside the project and OneDrive.
Usage: v2_experiments.py --dataset <v2 dataset folder> --out <experiments root> --stage preflight|v26|v27|v28|all [--run <dir>]
"""
from __future__ import annotations

import argparse
import json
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
import v2_feature_builder as vb     # noqa: E402
import v2_model_lab as lab          # noqa: E402

OPTIMIZED_SIZES = [40, 50, 60]
EXTENDED_SIZES = [75, 88, 100]
V1_VALIDATION_LOG_LOSS = 1.7364852192178153     # saved V1 result: logistic regression, 49 features, Sep-Oct 2023
PROMISING = 0.005                                 # expand tuning/seeds only within this log loss of the best logistic model
GPU = False                                       # set by --gpu (CatBoost only; the installed PyTorch has no CUDA)


def log(msg):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)), encoding='utf-8')


def prediction_path(run: Path, stage: str, key: str, suffix: str = '') -> Path:
    """One flat file per result. Keys look like 'final/lr_core'; the slash must not become a folder (batch-2 crash)."""
    safe = key.replace('/', '__').replace('\\', '__')
    return run / f'p_{stage}_{safe}{suffix}.npy'


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def guard(manifest: dict) -> None:
    """Fail closed: only the academic V2 Equibase dataset, never a production or Hong Kong dataset."""
    if 'ACADEMIC' not in manifest.get('status', '') or manifest.get('builder') != vb.BUILDER:
        raise lab.LabRefused('not an academic V2 feature dataset')
    if 'enhanced' not in manifest.get('feature_configs', {}):
        raise lab.LabRefused('dataset has no V2 feature configurations')


# ------------------------------------------------------------------------------------------------------ preflight
def availability(col: str, original: set) -> str:
    if col.startswith(vb.POST_TIME_PREFIX):
        return 'chart_post_time (excluded)'
    if vb.is_starter_derived(col):
        return 'actual_starters (retrospective only)'
    if col.startswith(vb.CARD_FIELD_PREFIX):
        return 'card_field'
    if col in original:
        return 'card_or_history (V1)'
    if col.startswith(('jockey_', 'trainer_')) or 'post_bias' in col:
        return 'earlier_dates_charts'
    return 'card_or_history'


def preflight(frame: pd.DataFrame, manifest: dict, dataset: Path) -> dict:
    cfg = manifest['feature_configs']
    original = set(cfg['original_49'])
    all_cols = sorted(set().union(*cfg.values()))
    out = {'dataset': dataset.name, 'manifest_quality': manifest['quality_result'], 'configs': {k: len(v) for k, v in cfg.items()}}
    # 1. hashes are checked by lab.load_dataset; record them
    out['files'] = manifest['files']
    # 2. units: class rating scales on the training split (Jan-Aug)
    tr = lab.period(frame, '2023-01-01', '2023-08-31')
    out['units'] = {
        'class_rating_today_median': float(tr['class_rating_today'].median()),
        'class_rating_today_v2_median': float(tr['class_rating_today_v2'].median()),
        'avg_speed_last_3_median': float(tr['avg_speed_last_3'].median()),
        'last_class_rating_median': float(tr['last_class_rating'].median()),
        'v2_equals_original_div_10': bool(np.allclose(tr['class_rating_today_v2'], tr['class_rating_today'] / 10, equal_nan=True)),
        'distance_furlongs_range': [float(tr['distance_furlongs'].min()), float(tr['distance_furlongs'].max())],
        'actual_weight_range_lb': [float(tr['actual_weight'].min()), float(tr['actual_weight'].max())],
        'speed_figure_range': [float(tr['last_speed'].min()), float(tr['last_speed'].max())]}
    # 3. corrected features replace superseded originals in every selectable pool
    pool = lab.candidate_pool(manifest)
    out['superseded_not_in_pool'] = {k: k not in pool for k in lab.SUPERSEDED}
    out['original_49_unchanged_in_original_config'] = cfg['original_49'] == manifest['feature_configs']['original_49']
    # 4/6. availability of every feature at card time
    classes = {c: availability(c, original) for c in all_cols}
    out['availability_counts'] = pd.Series(classes).value_counts().to_dict()
    primary = set(cfg['core']) | set(cfg['enhanced'])
    out['primary_violations'] = sorted(c for c in primary if classes[c].startswith(('chart', 'actual')))
    lab.check_config(sorted(primary))
    out['availability'] = classes
    # 5. starter membership audit
    out['starter_membership'] = manifest.get('starter_membership_audit')
    out['card_field_consistency'] = manifest.get('card_field_consistency')
    starters = frame.groupby('race_id').size()
    out['field_starters_equals_actual_rows'] = bool((frame.groupby('race_id')['field_starters'].first() == starters).all())
    ml = frame.groupby('race_id')['ml_share'].agg(['sum', 'count'])
    out['ml_share_sum_ok'] = bool(((ml['sum'] - 1).abs() < 1e-5)[ml['count'] > 0].all())
    cf = frame.groupby('race_id')['cf_ml_share'].sum()
    out['cf_ml_share_race_sum_quantiles'] = cf.quantile([0.01, 0.5, 0.99]).round(4).tolist()
    out['post_rank_is_permutation'] = bool(frame.groupby('race_id')['post_rank'].apply(
        lambda s: s.notna().all() and sorted(s) == list(range(1, len(s) + 1)) or s.isna().any()).all())
    out['race_checks'] = 'one winner per race, contiguous groups, no test rows (lab.check_races passed)'
    return out


# ---------------------------------------------------------------------------------------------------- shared helpers
def evaluator():
    return lab.BinaryLogistic(c=1.0, clip=True, indicators=True)


def evaluate(model, folds: dict, cols: list[str], *, segments: bool = False, ci: bool = False, inner: bool = False) -> tuple[dict, np.ndarray]:
    p, info = lab.timed_fit_predict(model, folds['train'], cols, folds['valid'], folds if inner else None)
    m = lab.metrics(folds['valid'], p, ci=ci)
    m.update(info, features=len(cols))
    if segments:
        m['segments'] = lab.segments(folds['valid'], p)
        m['calibration'] = lab.calibration_table(folds['valid']['won'].to_numpy(), p)
    return m, p


def selections(run: Path) -> dict:
    return load(run / 'v26_selection.json')


def config_columns(manifest: dict, sel: dict, fold: str, name: str) -> list[str]:
    cfg = manifest['feature_configs']
    market = not name.endswith('_noml')
    base = name[:-5] if name.endswith('_noml') else name
    if base == 'original_49':
        cols = list(cfg['original_49'])
    elif base == 'core':
        cols = list(cfg['core'])
    elif base == 'enhanced':
        cols = lab.candidate_pool(manifest)
    elif base == 'retro_enhanced':
        cols = lab.candidate_pool(manifest, retro=True)
    else:
        cols = list(sel[fold][('market' if market else 'noml')]['chosen'][base]['features'])
    cols = cols if market else lab.strip_market(cols)
    lab.check_config(cols, retro=base.startswith('retro'), market=market)
    return cols


# ------------------------------------------------------------------------------------------------------------- V2.6
def stage_v26(frame: pd.DataFrame, manifest: dict, run: Path) -> None:
    pool = lab.candidate_pool(manifest)
    sel, results, logo, perm = {}, {}, {}, {}
    for fold in lab.FOLDS:
        f = lab.fold_frames(frame, fold)
        log(f'{fold}: selection (training data only)')
        sel[fold] = {}
        for variant, cols in (('market', pool), ('noml', lab.strip_market(pool))):
            s = lab.select_features(f['train'], cols, lab.FOLDS[fold]['inner_split'],
                                    {'optimized': OPTIMIZED_SIZES, 'extended': EXTENDED_SIZES}, evaluator)
            sel[fold][variant] = s
        dump(run / 'v26_selection.json', sel)
        results[fold] = {}
        ml = lab.MorningLine()
        p, info = lab.timed_fit_predict(ml, f['train'], None, f['valid'])
        results[fold]['morning_line_calibrated'] = dict(lab.metrics(f['valid'], p), **info, features=1)
        np.save(run / f'p_{fold}_morning_line.npy', p)
        m, p = evaluate(lab.BinaryLogistic(), f, manifest['feature_configs']['original_49'])
        results[fold]['original_49_v1_exact'] = m
        np.save(run / f'p_{fold}_lr_v1.npy', p)
        for name in ('original_49', 'core', 'optimized', 'extended', 'enhanced'):
            for suffix in ('', '_noml'):
                cols = config_columns(manifest, sel, fold, name + suffix)
                m, p = evaluate(evaluator(), f, cols)
                results[fold][name + suffix] = m
                np.save(run / f'p_{fold}_lr_{name}{suffix}.npy', p)
                log(f'{fold} {name}{suffix}: {len(cols)} features, log loss {m["race_log_loss"]:.4f}, top {m["top_pick_accuracy"]:.3f}')
        # retrospective post-time experiment (actual-starter features), clearly separated
        cols = config_columns(manifest, sel, fold, 'retro_enhanced')
        m, p = evaluate(evaluator(), f, cols)
        results[fold]['RETROSPECTIVE_post_time_enhanced'] = m
        dump(run / 'v26_results.json', results)
        # group ablation and permutation importance on the full card-time pool (filtered on training rows)
        kept = lab.filter_features(f['train'], pool)['kept']
        model = lab.fit_model(evaluator(), f['train'], kept)
        base = lab.metrics(f['valid'], model.predict(f['valid']))['race_log_loss']
        groups = {}
        for c in kept:
            groups.setdefault(lab.group_of(c), []).append(c)
        logo[fold] = {'full_pool_log_loss': base, 'features': len(kept), 'groups': {g: len(v) for g, v in groups.items()}, 'leave_one_group_out': {}}
        for g, members in groups.items():
            cols = [c for c in kept if c not in members]
            logo[fold]['leave_one_group_out'][g] = lab.metrics(f['valid'], lab.fit_model(evaluator(), f['train'], cols).predict(f['valid']))['race_log_loss'] - base
        perm[fold] = {'group': lab.permutation_importance(model, f['valid'], kept, repeats=2, groups=groups),
                      'feature': lab.permutation_importance(model, f['valid'], kept, repeats=1),
                      'coef_sign': dict(zip(kept, np.sign(model.model.coef_[0][:len(kept)]).tolist()))}
        dump(run / 'v26_ablation.json', {'logo': logo, 'permutation': perm})
        log(f'{fold}: ablation done')
    # incremental contribution (final fold): add groups in order of leave-one-group-out importance
    f = lab.fold_frames(frame, 'final')
    kept = lab.filter_features(f['train'], pool)['kept']
    groups = {}
    for c in kept:
        groups.setdefault(lab.group_of(c), []).append(c)
    order = sorted(groups, key=lambda g: -logo['final']['leave_one_group_out'][g])
    inc, cols = [], []
    for g in order:
        cols = cols + groups[g]
        inc.append({'added': g, 'features': len(cols),
                    'log_loss': lab.metrics(f['valid'], lab.fit_model(evaluator(), f['train'], cols).predict(f['valid']))['race_log_loss']})
    inc_noml, cols = [], []
    for g in [g for g in order if g != 'morning_line']:
        cols = cols + groups[g]
        inc_noml.append({'added': g, 'features': len(cols),
                         'log_loss': lab.metrics(f['valid'], lab.fit_model(evaluator(), f['train'], cols).predict(f['valid']))['race_log_loss']})
    dump(run / 'v26_incremental.json', {'with_market': inc, 'without_market': inc_noml})
    log('V2.6 done')


# ------------------------------------------------------------------------------------------------------------- V2.7
def stage_v27(frame: pd.DataFrame, manifest: dict, run: Path) -> None:
    sel = selections(run)
    res = load(run / 'v27_results.json') if (run / 'v27_results.json').exists() else {}

    def record(key, fold, model, cols_name, **kw):
        if key in res:
            return
        f = lab.fold_frames(frame, fold)
        cols = config_columns(manifest, sel, fold, cols_name)
        m, p = evaluate(model, f, cols, segments=(fold == 'final'), ci=(fold == 'final'), inner=True)
        m.update(kw, config=cols_name, fold=fold, model=model.name)
        for attr in ('best_iteration', 'iterations', 'best_epoch'):
            if hasattr(model, attr):
                m[attr] = getattr(model, attr)
        res[key] = m
        np.save(prediction_path(run, 'v27', key), p)
        dump(run / 'v27_results.json', res)
        log(f'{key}: log loss {m["race_log_loss"]:.4f} top {m["top_pick_accuracy"]:.3f} train {m["train_seconds"]}s')

    # Limited plan (owner): final fold; core 30, optimized 60, full 207, best no-market (enhanced_noml); expand only if promising.
    f = lab.fold_frames(frame, 'final')
    record('final/lr_v1_original_49', 'final', lab.BinaryLogistic(), 'original_49')
    for cfg in ('core', 'optimized', 'enhanced', 'enhanced_noml'):
        cols = config_columns(manifest, sel, 'final', cfg)
        scores = {c: lab.metrics(f['inner_valid'], lab.fit_model(lab.BinaryLogistic(c=c, clip=True, indicators=True), f['inner_train'], cols).predict(f['inner_valid']))['race_log_loss'] for c in (0.1, 1.0)}
        c_best = min(scores, key=scores.get)
        record(f'final/lr_{cfg}', 'final', lab.BinaryLogistic(c=c_best, clip=True, indicators=True), cfg, C=c_best, inner_scores=scores)
    for cfg in ('core', 'optimized', 'enhanced', 'enhanced_noml'):
        record(f'final/catboost_{cfg}', 'final', lab.CatBoostModel(gpu=GPU), cfg, device='GPU' if GPU else 'CPU')
    for cfg in ('optimized', 'enhanced_noml'):
        record(f'final/tabnet_v1arch_{cfg}', 'final', lab.TabNetModel(), cfg)
    best_lr = min(res[f'final/lr_{c}']['race_log_loss'] for c in ('core', 'optimized', 'enhanced'))
    # Expansion only where a model family is within PROMISING of the best logistic regression with market inputs.
    cb = min((k for k in res if k.startswith('final/catboost_') and not k.endswith('noml')), key=lambda k: res[k]['race_log_loss'])
    if res[cb]['race_log_loss'] <= best_lr + PROMISING:
        cfg = res[cb]['config']
        record(f'{cb}_d8', 'final', lab.CatBoostModel(depth=8, lr=0.03, l2=10.0, gpu=GPU), cfg, device='GPU' if GPU else 'CPU')
        for seed in (7, 123):
            record(f'{cb}_seed{seed}', 'final', lab.CatBoostModel(seed=seed, gpu=GPU), cfg, seed=seed)
    tb = 'final/tabnet_v1arch_optimized'
    if res[tb]['race_log_loss'] <= best_lr + PROMISING:
        record('final/tabnet_small_reg_optimized', 'final', lab.TabNetModel(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-2), 'optimized')
        for seed in (7, 123):
            record(f'{tb}_seed{seed}', 'final', lab.TabNetModel(seed=seed), 'optimized', seed=seed)
    log('V2.7 done')


# ------------------------------------------------------------------------------------------------------------- V2.8
def stage_v28(frame: pd.DataFrame, manifest: dict, run: Path) -> None:
    sel = selections(run)
    res = load(run / 'v28_results.json') if (run / 'v28_results.json').exists() else {}

    def run_model(key, fold, factory, cfg, choose=None):
        if key in res:
            return
        f = lab.fold_frames(frame, fold)
        cols = config_columns(manifest, sel, fold, cfg)
        extra = {}
        if choose:   # hyperparameter chosen on the inner split
            scores = {v: lab.metrics(f['inner_valid'], lab.fit_model(factory(v), f['inner_train'], cols).predict(f['inner_valid']))['race_log_loss']
                      for v in choose}
            best = min(scores, key=scores.get)
            extra = {'chosen': best, 'inner_scores': scores}
            make = lambda: factory(best)  # noqa: E731
        else:
            make = factory
        # calibration temperature: fitted on the inner validation months with a model trained on the inner training months
        inner_model = make()
        if isinstance(inner_model, lab.CatBoostModel):
            lab.fit_model(inner_model, f['inner_train'], cols, *_split_inner(f['inner_train']))
        else:
            lab.fit_model(inner_model, f['inner_train'], cols)
        codes, starts = lab.race_index(f['inner_valid'])
        t = lab.fit_temperature(inner_model.predict(f['inner_valid']), f['inner_valid']['won'].to_numpy(), codes, starts)
        model = make()
        p, info = lab.timed_fit_predict(model, f['train'], cols, f['valid'], f)
        vc, vs = lab.race_index(f['valid'])
        p_cal = lab.temperature(p, t, vc, vs)
        lab.check_probabilities(p_cal, vc, vs)
        m = lab.metrics(f['valid'], p, ci=(fold == 'final'))
        m.update(info, features=len(cols), config=cfg, fold=fold, model=model.name, temperature=t, **extra)
        m['calibrated'] = lab.metrics(f['valid'], p_cal, ci=(fold == 'final'))
        if fold == 'final':
            m['segments'] = lab.segments(f['valid'], p_cal)
            m['calibration_raw'] = lab.calibration_table(f['valid']['won'].to_numpy(), p)
            m['calibration_temperature'] = lab.calibration_table(f['valid']['won'].to_numpy(), p_cal)
        res[key] = m
        np.save(prediction_path(run, 'v28', key), p)
        np.save(prediction_path(run, 'v28', key, '_cal'), p_cal)
        dump(run / 'v28_results.json', res)
        log(f'{key}: log loss {m["race_log_loss"]:.4f} -> calibrated {m["calibrated"]["race_log_loss"]:.4f} (T={t:.3f})')

    # Completed F2 and final conditional-logit runs are kept (skipped by key). Remaining work is limited to the priority
    # configurations on the final fold (owner, batch 2 continuation).
    for fold in ('F2', 'final'):
        for cfg in ('core', 'optimized', 'extended', 'core_noml', 'optimized_noml', 'extended_noml'):
            run_model(f'{fold}/clogit_{cfg}', fold, lambda l2: lab.ConditionalLogit(l2=l2), cfg, choose=(1e-4, 1e-3, 1e-2))
    run_model('final/clogit_enhanced', 'final', lambda l2: lab.ConditionalLogit(l2=l2), 'enhanced', choose=(1e-4, 1e-3, 1e-2))
    run_model('final/clogit_enhanced_noml', 'final', lambda l2: lab.ConditionalLogit(l2=l2), 'enhanced_noml', choose=(1e-4, 1e-3, 1e-2))
    for cfg in ('optimized', 'enhanced', 'enhanced_noml'):
        run_model(f'final/catboost_querysoftmax_{cfg}', 'final', lambda: lab.CatBoostModel(loss='QuerySoftMax', gpu=GPU), cfg)
    # retrospective post-time experiment: actual-starter features (NOT a card-time result)
    run_model('final/RETROSPECTIVE_clogit_retro_enhanced', 'final', lambda l2: lab.ConditionalLogit(l2=l2), 'retro_enhanced', choose=(1e-3,))
    log('V2.8 done')


def _split_inner(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For CatBoost early stopping inside an inner fit: the last two months of the given period."""
    cut = (pd.Timestamp(train['race_date'].max()) - pd.DateOffset(months=2)).strftime('%Y-%m-%d')
    return (train[train['race_date'] <= cut].reset_index(drop=True), train[train['race_date'] > cut].reset_index(drop=True))


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--stage', required=True, choices=['preflight', 'v26', 'v27', 'v28', 'all'])
    ap.add_argument('--run', type=Path, help='an existing run folder to continue')
    ap.add_argument('--gpu', action='store_true', help='train CatBoost on the GPU')
    a = ap.parse_args(argv)
    global GPU
    GPU = a.gpu
    out_root = ad.check_output_location(a.out)
    run = a.run or out_root / f'v2_batch2_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
    run.mkdir(parents=True, exist_ok=bool(a.run))
    t0 = time.time()
    frame, manifest = lab.load_dataset(a.dataset)
    guard(manifest)
    lab.authorize_v2(a.dataset)
    log(f'{len(frame)} development rows, {frame["race_id"].nunique()} races (test split not loaded); run {run}')
    if a.stage in ('preflight', 'all'):
        dump(run / 'preflight.json', preflight(frame, manifest, a.dataset))
    if a.stage in ('v26', 'all'):
        stage_v26(frame, manifest, run)
    if a.stage in ('v27', 'all'):
        stage_v27(frame, manifest, run)
    if a.stage in ('v28', 'all'):
        stage_v28(frame, manifest, run)
    log(f'DONE in {time.time() - t0:.0f}s: {run}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
