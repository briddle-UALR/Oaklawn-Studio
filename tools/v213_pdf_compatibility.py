"""Read-only compatibility audit of DRF PDFs against the frozen Equibase feature contract."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from drf_pp_adapter_v1 import parse_pdf
import racing_form_features_v1 as form
from v212_model_freeze import verified
from v212_academic_admission import MANIFEST_SHA256

FREEZE_SHA256 = 'bf65a417909ada8746da7c2addd6fa8d2edd4a1cac052f94354444516c7b86d0'
DIRECT, CALCULATED, MISSING, INCOMPATIBLE = 'direct', 'calculated', 'missing', 'incompatible'
CATEGORIES = (DIRECT, CALCULATED, MISSING, INCOMPATIBLE)
MODEL_CONFIG = {'catboost_37': 'odds_free', 'catboost_42': 'with_morning_line',
                'conditional_42': 'with_morning_line'}
NUMERIC_SPEED = ('last_speed', 'mean_speed_last3', 'best_speed_last5', 'speed_std_last5',
                 'speed_trend_last3', 'speed_rank_pct', 'speed_vs_field_mean')
SOURCE_INCOMPATIBLE = NUMERIC_SPEED + (
    'last_speed_missing', 'field_speed_known_share', 'days_since_last', 'days_since_last_missing',
    'printed_starts_last90', 'last_finish_score', 'mean_finish_score_last3', 'finish_score_trend_last3',
    'top3_rate_last5', 'near_distance_starts_last5', 'near_distance_mean_finish_last5',
    'form_rank_pct', 'field_form_known_share',
)
FIELD_MISSING = ('field_size', 'post_rank_pct', 'weight_vs_field_mean', 'morning_line_share',
                 'morning_line_rank_pct', 'field_morning_line_known_share')
BLOCKERS = (
    'PDF source outside the frozen Equibase contract',
    'no authorized Equibase race snapshot and validation fold',
    'declared active field, confirmed starters and registration identity unavailable',
    'Equibase official-history semantics and speed figures unverified',
)


def model_columns(manifest):
    columns = {arm: tuple(features) for arm, features in manifest['features'].items()}
    expected = {arm: form.CONFIGS[config] for arm, config in MODEL_CONFIG.items()}
    if columns != expected or manifest['feature_contract'] != form.CONTRACT:
        raise ValueError('frozen model columns differ from the audited input contract')
    return columns


def _runner(race, entry, today):
    values = dict.fromkeys(SOURCE_INCOMPATIBLE, INCOMPATIBLE) | dict.fromkeys(FIELD_MISSING, MISSING)
    history = sorted(entry['pp_lines'], key=lambda line: line['past_date'], reverse=True)
    work_ages = {(today - date.fromisoformat(work['work_date'])).days for work in entry['workouts']}
    work_ages = {age for age in work_ages if age > 0}
    # A six-work list can be truncated. An earlier printed day demonstrates the cutoff was crossed.
    workout_window = bool(work_ages and max(work_ages) > 30)
    odds = bool(form._implied_odds(entry.get('morning_line') or ''))
    surface = race.get('surface') in ('Dirt', 'Turf', 'Synthetic')
    values.update(
        distance_furlongs=CALCULATED if race.get('distance_furlongs') else MISSING,
        log_purse=CALCULATED if race.get('purse_usd') else MISSING,
        horse_age=DIRECT if entry['extra'].get('age_printed') else MISSING,
        is_female=CALCULATED if entry.get('sex') in {'F', 'M', 'C', 'H', 'R', 'G'} else MISSING,
        actual_weight=DIRECT if entry.get('weight_lbs') else MISSING,
        post_position=MISSING,  # A printed program number is not an assigned post.
        surface_dirt=CALCULATED if surface else MISSING, surface_turf=CALCULATED if surface else MISSING,
        surface_synthetic=CALCULATED if surface else MISSING,
        same_surface_starts_last5=INCOMPATIBLE if surface else MISSING,
        same_surface_mean_finish_last5=INCOMPATIBLE if surface else MISSING,
        days_since_last_workout=CALCULATED if work_ages else MISSING,
        workout_days_last30=CALCULATED if workout_window else MISSING,
        workout_missing=CALCULATED if work_ages else MISSING,
        morning_line_implied=CALCULATED if odds else MISSING, morning_line_missing=CALCULATED,
    )
    eligible_finishes = []
    beyers = []
    evidence = Counter(history_runners=bool(history), odds_runners=odds, workout_runners=bool(work_ages),
                       workout_windows_closed=workout_window, workouts=len(entry['workouts']), past_lines=len(history))
    if len(history) >= 12 and (today - date.fromisoformat(history[-1]['past_date'])).days <= 90:
        evidence['possible_truncated_90_day_history'] += 1
    for line in history:
        detail = json.loads(line['detail_json'])
        n = detail.get('printed_field_size', 0)
        finish = line.get('official_finish')
        published_finish = bool(finish and 2 <= n and finish <= n)
        printed_beyer = detail.get('speed_source') == 'DRF Beyer Speed Figure' and line['speed_figure'] is not None
        evidence.update(printed_field_sizes=n > 0, printed_finish_with_size=published_finish,
                        printed_beyer=printed_beyer, historical_distances=bool(line.get('distance_text')),
                        historical_surfaces=bool(line.get('surface')))
        eligible_finishes.append(published_finish)
        beyers.append(printed_beyer)
    evidence.update(printed_finish_trend_runners=sum(eligible_finishes[:3]) >= 2,
                    beyer_trend_runners=sum(beyers[:3]) >= 2,
                    beyer_consistency_runners=sum(beyers[:5]) >= 3)
    return values, evidence


def audit(cards, models):
    """Return only aggregate feature coverage and a readiness refusal for every race/model."""
    keys = set(form.CONFIGS['with_morning_line'])
    reports = []
    for card in cards:
        if card.get('parser_layout') != 'DRF_PADDOCK' or card['document_class'] != 'PRE_RACE_CARD':
            raise ValueError('only positioned DRF pre-race PDFs may enter the audit')
        today = date.fromisoformat(card['race_date'])
        for race in card['races']:
            if any(entry.get('result') is not None for entry in race['entries']):
                raise ValueError('a target-race result reached the audit')
            evidence = Counter()
            features = {key: Counter(dict.fromkeys(CATEGORIES, 0)) for key in form.CONFIGS['with_morning_line']}
            for entry in race['entries']:
                values, observed = _runner(race, entry, today)
                if values.keys() != keys:
                    raise ValueError('a frozen feature lacks a compatibility classification')
                evidence.update(observed)
                for key, category in values.items():
                    features[key][category] += 1
            reports.append(dict(track=card['track'], date=card['race_date'], race=race['race_number'],
                                runners=len(race['entries']), features=features, evidence=evidence,
                                models={arm: {'ready': False, 'blockers': BLOCKERS,
                                              'coverage': {key: features[key] for key in columns}}
                                        for arm, columns in models.items()}))
    return reports


def development_missingness(dataset, manifest, frozen_path):
    """Read admitted January–October feature metadata and frozen missing-value handling, with no scoring."""
    import pandas as pd
    from catboost import CatBoostClassifier

    dataset_manifest = json.loads(verified(dataset / 'manifest.json', MANIFEST_SHA256).read_bytes())
    feature_path = verified(dataset / 'features_with_morning_line.csv',
                            dataset_manifest['files']['features_with_morning_line.csv'])
    member_path = verified(dataset / 'outcomes.csv', dataset_manifest['files']['outcomes.csv'])
    join = ['race_id', 'program_number']
    use = join + ['race_date', 'morning_line_implied', 'last_speed_missing', 'field_speed_known_share',
                  'post_position', 'surface_dirt', *NUMERIC_SPEED]
    frame = pd.read_csv(feature_path, usecols=use, dtype={'program_number': str})
    # Only starter identifiers are read from the admitted development membership table.
    members = pd.read_csv(member_path, usecols=join, dtype={'program_number': str})
    if not (frame.race_date.between('2023-01-01', '2023-10-31').all()
            and members.race_id.str.split(':').str[1].between('2023-01-01', '2023-10-31').all()):
        raise ValueError('development input contains an out-of-window race')
    frame = frame.merge(members, on=join, validate='one_to_one')
    market_ok = frame.morning_line_implied.between(0, 1, inclusive='neither')
    frame = frame[market_ok.groupby(frame.race_id).transform('all')]
    summary = []
    for fold_number, fold in enumerate(manifest['folds'], 1):
        train = frame[frame.race_date.between(*fold['train'])]
        no_speed = train[list(NUMERIC_SPEED)].isna().all(axis=1)
        all_zero_races = train.field_speed_known_share.eq(0).groupby(train.race_id).all()
        result = dict(fold=fold_number, runners=len(train), races=len(all_zero_races),
                      individual_numeric_speed_missing={col: int(train[col].isna().sum()) for col in NUMERIC_SPEED},
                      all_numeric_speed_missing=int(no_speed.sum()),
                      all_numeric_speed_missing_with_post_and_surface_missing=int(
                          (no_speed & train.post_position.isna() & train.surface_dirt.isna()).sum()),
                      zero_speed_share_races=int(all_zero_races.sum()), catboost={}, conditional={})
        for arm in MODEL_CONFIG:
            stem = f'fold_{fold_number}_{arm}'
            if arm.startswith('catboost'):
                name = stem + '.cbm'
                model = CatBoostClassifier().load_model(str(verified(frozen_path / name, manifest['files'][name])))
                if model.feature_names_ != list(manifest['features'][arm]):
                    raise ValueError(f'{name} has different embedded input columns')
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'model.json'
                    model.save_model(str(path), format='json')
                    features = json.loads(path.read_bytes())['features_info']['float_features']
                result['catboost'][arm] = {f['feature_id']: {'has_nans': f['has_nans'],
                                                           'treatment': f['nan_value_treatment'],
                                                           'splits': len(f['borders'])}
                                            for f in features if f['feature_id'] in NUMERIC_SPEED}
            else:
                name = stem + '.json'
                meta = json.loads(verified(frozen_path / name, manifest['files'][name]).read_bytes())
                if meta['columns'] != manifest['features'][arm]:
                    raise ValueError(f'{name} has different preprocessing columns')
                result['conditional'] = {col: {'median': meta['preprocessing']['median'][meta['columns'].index(col)],
                                               'weight': meta['weights'][meta['columns'].index(col)]}
                                         for col in NUMERIC_SPEED}
        summary.append(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--development-data', type=Path)
    parser.add_argument('pdfs', nargs='+', type=Path)
    args = parser.parse_args()
    manifest = json.loads(verified(args.freeze / 'FROZEN.json', FREEZE_SHA256).read_bytes())
    cards = [parse_pdf(path.read_bytes())[0] for path in args.pdfs]
    result = {'races': audit(cards, model_columns(manifest))}
    if args.development_data:
        result['development_missingness'] = development_missingness(args.development_data, manifest, args.freeze)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
