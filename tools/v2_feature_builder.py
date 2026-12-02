#!/usr/bin/env python3
"""V2 feature engineering (phases V2.1-V2.5) for the Equibase 2023 academic dataset. NO MODEL IS TRAINED HERE.

Authoritative inputs (all read-only):
  - the frozen V1 multi-source dataset (features.csv, labels.csv, exclusions.csv, verified against its manifest). It is the
    ONLY source of which races and runners are eligible and of each row's card date (card_known_as_of). The V1 label-tier
    and card-timestamp CSVs are lost; they are NOT reconstructed. Their effect is already recorded in the frozen dataset.
  - the restored Equibase 2023 SQLite, opened with mode=ro&immutable=1 (it cannot be written), and checked against the
    SHA-256 recorded by V1 before use.

Prediction time is the same as V1: post time on race day, after scratches, before the start. Point-in-time rules:
  - Past-performance lines and workouts count only if dated BEFORE the row's card_known_as_of and first seen no later than
    race day (exactly V1's rule, reused from tools/multisource_dataset_v1.py semantics).
  - Statistics built from official charts (jockey, trainer, post position) use only race dates STRICTLY BEFORE race day,
    so earlier races on the same card never count.
  - Race-relative features use only pre-race values of the other runners that started in the same race (V1's scoring set).
  - The target race's finish, odds, times, comments, track condition and weather are never inputs.

The 49 original features are copied unchanged; every V2 feature is a new column. Output goes to a new folder outside the
project and outside OneDrive; nothing is ever overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import academic_dataset_v1 as ad            # noqa: E402  read-only SQLite opener, hashing, output-location check
import multisource_dataset_v1 as ms         # noqa: E402  V1 parsing rules, reused unchanged

BUILDER, VERSION = 'v2_feature_builder', '2'
EQUIBASE_SOURCE = 'equibase_2023'
EXPECTED_DB_SHA256 = '5eb96b310d24da48c8779892f6502aed634959627e68b73284febd7692ee0f76'
DAY0 = date(2022, 1, 1)                     # day numbers are offsets from this date; all 2023 data is positive
KEY_SPAN = 10_000                           # composite key = code * KEY_SPAN + day (days < 10,000)

# Smoothing: a priori constants, chosen before looking at any result and never tuned on validation or test data.
P0_WIN = 0.125                              # prior win rate: one in eight (a typical field), not estimated from the data
K_HORSE = 5.0                               # pseudo-starts for a horse's career win rate
K_SUB = 3.0                                 # pseudo-starts for a horse's surface / distance / track / combo rates (toward its career rate)
K_PERSON = 30.0                             # pseudo-starts for jockey and trainer win rates
K_AE = 10.0                                 # pseudo expected wins for actual/expected ratios
K_POST = 20.0                               # pseudo expected wins for track post-position bias (heavy: small cells)
ROUTE_FURLONGS = 8.0                        # a route is 8 furlongs (one mile) or longer
LAYOFF_DAYS = 60
MAX_BEATEN_LENGTHS = 30.0
PERSON_WINDOWS = (30, 60, 90)

MAIDEN_TYPES = {'MSW', 'MCL', 'MDN', 'MOC'}
RACE_CATEGORY = {  # card race-type code -> V2 category; anything unlisted is "other"
    'MCL': 'maiden_claiming', 'MSW': 'maiden_special', 'MDN': 'maiden_special', 'MOC': 'maiden_special',
    'CLM': 'claiming', 'WCL': 'claiming', 'CLT': 'claiming', 'CLS': 'claiming', 'CST': 'claiming',
    'STR': 'starter', 'SHP': 'starter', 'SST': 'starter', 'SCN': 'starter',
    'ALW': 'allowance', 'AOC': 'allowance', 'OCL': 'allowance', 'SOC': 'allowance',
    'STK': 'stakes', 'HCP': 'stakes', 'FUT': 'stakes', 'DBY': 'stakes', 'INV': 'stakes', 'STA': 'stakes'}
CATEGORIES = ('maiden_claiming', 'maiden_special', 'claiming', 'starter', 'allowance', 'stakes', 'other')
JUMP_COURSES = {'M', 'B'}                   # card course codes: M = hurdle, B = timber (match the charts exactly in 2023)
OFF_TRACK = {'GD', 'SY', 'MY', 'SL', 'WF', 'HY', 'YL', 'SF', 'GS', 'FZ'}   # anything but fast / firm / standard
# Post-time, chart-sourced: the surface actually used and the track condition. Both are announced before the race (like
# scratches, which V1 already applies), but this project can read them only from the official chart, a post-race document.
# They are kept in their own configuration and are NOT part of 'core' or 'enhanced' until the owner accepts that source.
POST_TIME_PREFIX = 'pt_'
# Card-time race field (V2 batch 2): entries printed on the card without a scratch, also-eligible or main-track-only code
# (V1's field_size definition). Race-relative features over this field use no information from the target race's chart.
CARD_FIELD_PREFIX = 'cf_'
CARD_FIELD_CODES = {''}
# Batch-1 features computed over the runners that ACTUALLY STARTED. Valid only in a retrospective post-time experiment
# (they reveal late scratches and also-eligibles that drew in); never in the primary card-time configurations.
STARTER_DERIVED = {'field_starters', 'card_minus_starters', 'ml_share', 'post_rank', 'post_norm', 'post_rail',
                   'post_outside_quarter', 'rr_known_speed_share', 'field_early_speed_others', 'lone_early_speed',
                   'post_bias_ae_smoothed', 'post_bias_starts', 'track_post_cell_lt_100'}
STARTER_DERIVED_PREFIXES = ('rr_',)


def is_starter_derived(column: str) -> bool:
    return column in STARTER_DERIVED or column.startswith(STARTER_DERIVED_PREFIXES)


class BuildRefused(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------- helpers
def day_number(iso: str) -> int:
    return (date.fromisoformat(iso) - DAY0).days


def smooth(wins, starts, prior, k):
    """(wins + k * prior) / (starts + k), elementwise; NaN where starts is NaN."""
    wins, starts = np.asarray(wins, float), np.asarray(starts, float)
    return (np.nan_to_num(wins) + k * prior) / (starts + k)


def card_surface_v2(surface, course) -> str:
    """V1 maps anything that is not turf or all-weather to dirt. V2 returns U when the card gives no surface at all."""
    surface, course = str(surface or '').strip().upper(), str(course or '').strip().upper()
    if course == 'E':
        return 'E'
    if surface == 'T':
        return 'T'
    if surface == 'D':
        return 'D'
    return 'U'


def line_surface(surface, course) -> str:
    surface, course = str(surface or '').strip().upper(), str(course or '').strip().upper()
    if surface == 'E' or course in ('E', 'A'):
        return 'E'
    return surface if surface in ('D', 'T') else 'U'


def race_category(race_type) -> str:
    return RACE_CATEGORY.get(str(race_type or '').strip().upper(), 'other')


def parse_calls(detail_json, finish: int, starters: float) -> tuple:
    """(first-call position, lengths behind at first call, lengths behind at finish) from a past line's points of call.
    Lengths are stored in hundredths. A winner is 0 lengths behind."""
    try:
        calls = json.loads(detail_json or '{}').get('points_of_call') or []
    except ValueError:
        return math.nan, math.nan, math.nan
    first = next((c for c in calls if c.get('PointOfCall') == '1' and c.get('PointOfCallPrint') == 'Y'), None)
    if first is None:
        first = next((c for c in calls if c.get('PointOfCall') == '2' and c.get('PointOfCallPrint') == 'Y'), None)
    fin = next((c for c in calls if c.get('PointOfCall') == 'F'), None)
    pos = ms.number(first.get('Position')) if first else math.nan
    behind1 = ms.number(first.get('LengthsBehind')) / 100.0 if first else math.nan
    if not (pos >= 1 and pos <= max(starters, 1)):
        pos, behind1 = math.nan, math.nan
    final = 0.0 if finish == 1 else (ms.number(fin.get('LengthsBehind')) / 100.0 if fin else math.nan)
    if not final >= 0:
        final = math.nan
    return pos, behind1, min(final, MAX_BEATEN_LENGTHS) if final == final else final


# ----------------------------------------------------------------------------------------------------------- loading
def load_frozen(folder: Path) -> dict:
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name in ('features.csv', 'labels.csv', 'exclusions.csv'):
        if ad.file_sha256(folder / name) != manifest['files'][name]:
            raise BuildRefused(f'{name} does not match the frozen dataset manifest')
    features = pd.read_csv(folder / 'features.csv', dtype={'program_number': str, 'entry_id': str, 'horse_key': str,
                                                         'jockey_key': str, 'trainer_key': str}, low_memory=False)
    labels = pd.read_csv(folder / 'labels.csv', dtype={'entry_id': str})
    exclusions = pd.read_csv(folder / 'exclusions.csv', dtype=str, keep_default_na=False)
    eq = features[features['source'] == EQUIBASE_SOURCE].reset_index(drop=True)
    eq_labels = labels.set_index('entry_id').loc[eq['entry_id']].reset_index()
    for col in ('jockey_key', 'trainer_key'):
        eq[col] = eq[col].fillna('').astype(str).str.strip()
    return {'features': eq, 'labels': eq_labels, 'exclusions': exclusions, 'manifest': manifest, 'folder': folder}


def check_prerequisites(frozen: dict) -> dict:
    """V2.0 gate: the frozen dataset must carry everything V1's leakage rules need. Refuses if anything is missing."""
    f = frozen['features']
    problems, facts = [], {}
    for col in ('race_id', 'entry_id', 'race_date', 'track', 'horse_key', 'jockey_key', 'trainer_key', 'card_known_as_of',
                'person_stats_as_of', 'pre_race_known_as_of', 'identity_verified', 'split'):
        if col not in f:
            problems.append(f'frozen features lack {col}')
    if problems:
        raise BuildRefused('; '.join(problems))
    facts['rows'], facts['races'] = int(len(f)), int(f['race_id'].nunique())
    facts['card_known_missing'] = int(f['card_known_as_of'].isna().sum())
    facts['card_known_not_before_race'] = int((f['card_known_as_of'] >= f['race_date']).sum())
    facts['card_known_varies_within_race'] = int((f.groupby('race_id')['card_known_as_of'].nunique() > 1).sum())
    facts['entry_id_matches_race'] = bool((f['entry_id'].str.split('#').str[0] == f['race_id']).all())
    facts['labels_aligned'] = bool((frozen['labels']['entry_id'].values == f['entry_id'].values).all())
    facts['review_tier_races_in_exclusions'] = int((frozen['exclusions']['reason'] == 'LABEL_TIER_EXCLUDE_REVIEW').sum())
    for key, bad in (('card_known_missing', 0), ('card_known_not_before_race', 0), ('card_known_varies_within_race', 0)):
        if facts[key] != bad:
            problems.append(f'{key} = {facts[key]}')
    if not facts['entry_id_matches_race'] or not facts['labels_aligned']:
        problems.append('entry or label alignment failed')
    if problems:
        raise BuildRefused('; '.join(problems))
    return facts


def load_raw(db_path: Path, frozen: dict, verify_hash: bool = True, log=print) -> dict:
    if verify_hash and ad.file_sha256(db_path) != EXPECTED_DB_SHA256:
        raise BuildRefused('the Equibase database does not match the SHA-256 recorded by V1')
    f = frozen['features']
    races = set(f['race_id'])
    regs = set(f.loc[f['identity_verified'] == 1, 'horse_key'].str[4:])
    with closing(ad._ro(db_path)) as conn:
        pr = pd.read_sql_query('''SELECT race_key, card_key, surface, course_type, race_type, grade, sex_restriction,
                                  age_restriction, breed, purse_usd, max_claim_price FROM pp_races''', conn)
        ps = pd.read_sql_query('''SELECT race_key, registration_id, post_position, weight, morning_line_odds, scratch_indicator,
                                  todays_class_rating, jockey_id, jockey, trainer_id, trainer, summaries_json FROM pp_starters''', conn)
        rr = pd.read_sql_query('SELECT race_key, track_code, race_date, surface AS chart_surface FROM results_races', conn)
        rd = pd.read_sql_query('SELECT race_key, result_track_condition FROM equibase_race_details', conn)
        re_ = pd.read_sql_query("""SELECT race_key, entry_key, finish_position, original_row_json FROM results_entries
                                   WHERE runner_status = 'STARTER'""", conn)
        log('reading past-performance lines')
        lines = pd.read_sql_query('''SELECT registration_id, pp_track, pp_date, pp_race_number, first_seen_as_of, race_type,
                  course_type, surface, distance_id, distance_unit, track_condition, number_of_starters, purse_usd,
                  max_claim_price, odds_raw, favorite, post_position, official_finish, class_rating, speed_figure, claimed,
                  jockey_id, trainer_id, detail_json FROM pp_lines WHERE official_indicator = 'Y' ''', conn)
        works = pd.read_sql_query('''SELECT registration_id, work_date, first_seen_as_of, distance_id, timing_raw, course_type,
                  gate, workout_type, ranking, ranking_group FROM pp_workouts''', conn)
    regs |= set(ps.loc[ps['race_key'].isin(races), 'registration_id'].fillna('').astype(str).str.strip()) - {''}
    lines = lines[lines['registration_id'].astype(str).isin(regs)].copy()
    works = works[works['registration_id'].astype(str).isin(regs)].copy()
    pr = pr[pr['race_key'].isin(races)].copy()
    log(f'{len(lines)} lines and {len(works)} workouts for {len(regs)} horses (verified starters and card entries)')
    parsed = [json.loads(j) for j in re_['original_row_json']]
    re_['chart_jockey_id'] = [str(p.get('jockey_key', '')).strip() for p in parsed]
    re_['chart_trainer_id'] = [str(p.get('trainer_key', '')).strip() for p in parsed]
    re_ = re_.drop(columns='original_row_json').merge(rr, on='race_key', how='left')
    return {'pp_races': pr, 'pp_starters': ps, 'chart': re_, 'chart_races': rr.merge(rd, on='race_key', how='left'),
            'lines': lines, 'works': works,
            'db_sha256': EXPECTED_DB_SHA256 if verify_hash else 'NOT_VERIFIED'}


# ----------------------------------------------------------------------------------------------------- horse history
def prepare_lines(lines: pd.DataFrame) -> dict:
    """registration_id -> list of line tuples, newest first. Tuple fields are named in LINE_FIELDS."""
    out = defaultdict(list)
    lines = lines.sort_values(['registration_id', 'pp_date', 'pp_race_number'], ascending=[True, False, False])
    for x in lines.itertuples(index=False):
        fv = ms.number(x.official_finish)
        finish = int(fv) if fv == fv and fv > 0 else 0
        starters = ms.number(x.number_of_starters)
        starters = starters if starters == starters else 0.0
        pos1, behind1, beaten = parse_calls(x.detail_json, finish, starters)
        odds = ms.number(x.odds_raw)
        out[str(x.registration_id)].append((
            x.pp_date, x.first_seen_as_of, x.pp_track, ms.distance_furlongs(x.distance_id, x.distance_unit),
            line_surface(x.surface, x.course_type), finish, starters, ms.figure(x.speed_figure, 10.0), ms.figure(x.class_rating),
            ms.number(x.purse_usd), ms.number(x.max_claim_price), odds / 100.0 if odds > 0 else math.nan,
            str(x.favorite or '').upper() == 'F', str(x.race_type or '').upper(), str(x.claimed or '').upper() in ('Y', '1', 'T'),
            str(x.jockey_id or '').strip(), str(x.trainer_id or '').strip(), pos1, behind1, beaten,
            str(x.track_condition or '').strip().upper()))
    return out


LINE_FIELDS = ('date', 'seen', 'track', 'furlongs', 'surface', 'finish', 'starters', 'speed', 'class_rating', 'purse', 'claim',
               'odds', 'favorite', 'race_type', 'claimed', 'jockey', 'trainer', 'pos1', 'behind1', 'beaten', 'cond')
L = {name: i for i, name in enumerate(LINE_FIELDS)}


def prepare_works(works: pd.DataFrame) -> dict:
    out = defaultdict(list)
    # Same-date workouts are ordered deterministically (V1 left their order to SQLite; 21 rows differ because of it).
    works = works.assign(_d=pd.to_numeric(works['distance_id'], errors='coerce'), _t=pd.to_numeric(works['timing_raw'], errors='coerce'))
    works = works.sort_values(['registration_id', 'work_date', '_d', '_t'], ascending=[True, False, False, True])
    for w in works.itertuples(index=False):
        furlongs = ms.number(w.distance_id) / 100.0
        secs = ms.number(w.timing_raw) / 100.0
        out[str(w.registration_id)].append((w.work_date, w.first_seen_as_of, furlongs if furlongs > 0 else math.nan,
                                            secs if secs > 0 else math.nan, str(w.gate or '').upper() == 'G',
                                            str(w.workout_type or '').upper(), ms.number(w.ranking), ms.number(w.ranking_group)))
    return out


def _mean(values):
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else math.nan


def _std(values, minimum=3):
    values = [v for v in values if v == v]
    return float(np.std(values, ddof=1)) if len(values) >= minimum else math.nan


def horse_line_features(lines: list, card_known: str, race_date: str, today: date, ctx: dict) -> dict:
    """V2.2/V2.3/V2.5 features from past-performance lines dated before the card and seen by race day (V1's rule)."""
    known = [x for x in lines if x[L['date']] < card_known and x[L['seen']] <= race_date]
    out = {}
    if not known:
        return out
    last = known[0]
    norm = [(x[L['finish']] - 1) / (x[L['starters']] - 1) if x[L['finish']] > 0 and x[L['starters']] > 1 else math.nan
            for x in known]
    out['nf_last'] = norm[0]
    out['nf_avg3'] = _mean(norm[:3])
    out['nf_avg5'] = _mean(norm[:5])
    out['nf_std5'] = _std(norm[:5])
    last5 = known[:5]
    out['top3_rate_last5'] = sum(0 < x[L['finish']] <= 3 for x in last5) / len(last5)
    out['wins_last5'] = float(sum(x[L['finish']] == 1 for x in last5))
    out['beaten_lengths_last'] = last[L['beaten']]
    out['beaten_lengths_avg3'] = _mean([x[L['beaten']] for x in known[:3]])
    odds = [1.0 / (x[L['odds']] + 1.0) if x[L['odds']] == x[L['odds']] else math.nan for x in known]
    out['odds_implied_last'] = odds[0]
    out['odds_implied_avg3'] = _mean(odds[:3])
    out['favorite_last'] = float(last[L['favorite']])
    # speed figures (V1 scale: Equibase figure / 10)
    speeds = [x[L['speed']] for x in known if x[L['speed']] == x[L['speed']]]
    out['speed_figs_last5'] = float(len([x for x in known[:5] if x[L['speed']] == x[L['speed']]]))
    out['speed_std5'] = _std(speeds[:5])
    out['speed_change_last'] = speeds[0] - speeds[1] if len(speeds) >= 2 else math.nan
    out['speed_slope3'] = float(np.polyfit([0, 1, 2], speeds[:3][::-1], 1)[0]) if len(speeds) >= 3 else math.nan
    # class progression
    crs = [x[L['class_rating']] for x in known if x[L['class_rating']] == x[L['class_rating']]]
    out['class_rating_avg3'] = _mean(crs[:3])
    out['class_rating_trend'] = crs[0] - _mean(crs[:3]) if crs else math.nan
    out['purse_change_log'] = ctx['log_purse'] - math.log1p(last[L['purse']]) if last[L['purse']] >= 0 else math.nan
    out['claim_change_log'] = (ctx['log_claim'] - math.log1p(last[L['claim']])
                               if last[L['claim']] > 0 and ctx['log_claim'] == ctx['log_claim'] else math.nan)
    last_maiden = last[L['race_type']] in MAIDEN_TYPES
    last_claiming = 'CL' in last[L['race_type']] or last[L['race_type']] == 'MCL'
    out['maiden_to_winners'] = float(last_maiden and not ctx['is_maiden'])
    out['claiming_move'] = float(ctx['is_claiming']) - float(last_claiming)
    out['claimed_last'] = float(last[L['claimed']])
    # rest and frequency
    ages = [(today - date.fromisoformat(x[L['date']])).days for x in known]
    for window in (90, 180, 365):
        out[f'starts_last_{window}d'] = float(sum(a <= window for a in ages))
    if len(known) >= 2:
        gap = (date.fromisoformat(last[L['date']]) - date.fromisoformat(known[1][L['date']])).days
        out['gap_prev_start'] = float(gap)
        out['second_off_layoff'] = float(gap >= LAYOFF_DAYS and ages[0] < LAYOFF_DAYS)
    else:
        out['second_off_layoff'] = 0.0
    # distance and surface
    out['distance_change_last'] = ctx['furlongs'] - last[L['furlongs']] if last[L['furlongs']] == last[L['furlongs']] else math.nan
    if last[L['surface']] != 'U' and ctx['surface'] != 'U':
        out['surface_switch'] = float(last[L['surface']] != ctx['surface'])
    route = ctx['furlongs'] >= ROUTE_FURLONGS
    same = [x for x in known if x[L['furlongs']] == x[L['furlongs']] and (x[L['furlongs']] >= ROUTE_FURLONGS) == route]
    out['dist_cat_starts'] = float(len(same))
    out['dist_cat_wins'] = float(sum(x[L['finish']] == 1 for x in same))
    surf = [x for x in known if x[L['surface']] == ctx['surface'] and ctx['surface'] != 'U']
    out['surface_lines_starts'] = float(len(surf))
    out['surface_lines_nf_avg'] = _mean([(x[L['finish']] - 1) / (x[L['starters']] - 1) for x in surf[:10]
                                         if x[L['finish']] > 0 and x[L['starters']] > 1])
    wet = [x for x in known if x[L['cond']] in OFF_TRACK]
    out['wet_starts'] = float(len(wet))
    out['wet_wins'] = float(sum(x[L['finish']] == 1 for x in wet))
    # pace and running style (points of call)
    early = [(x[L['pos1']] - 1) / (x[L['starters']] - 1) if x[L['pos1']] == x[L['pos1']] and x[L['starters']] > 1 else math.nan
             for x in known[:5]]
    out['early_pos_last'] = early[0]
    out['early_pos_avg5'] = _mean(early)
    out['early_behind_avg5'] = _mean([x[L['behind1']] for x in known[:5]])
    led = [x[L['pos1']] == 1 for x in known[:5] if x[L['pos1']] == x[L['pos1']]]
    out['led_early_share5'] = float(np.mean(led)) if led else math.nan
    out['late_gain_avg5'] = _mean([e - n for e, n in zip(early, norm[:5])])
    if out['early_pos_avg5'] == out['early_pos_avg5']:
        out['style_early'] = float(out['early_pos_avg5'] <= 0.25)
        out['style_closer'] = float(out['early_pos_avg5'] >= 0.6)
    # connections: full-career combinations from the lines
    jockey, trainer = ctx['jockey'], ctx['trainer']
    if jockey:
        with_j = [x for x in known if x[L['jockey']] == jockey]
        out['jh_starts'] = float(len(with_j))
        out['jh_wins'] = float(sum(x[L['finish']] == 1 for x in with_j))
        out['same_jockey_last'] = float(last[L['jockey']] == jockey) if last[L['jockey']] else math.nan
    if trainer:
        with_t = [x for x in known if x[L['trainer']] == trainer]
        out['th_starts'] = float(len(with_t))
        out['th_wins'] = float(sum(x[L['finish']] == 1 for x in with_t))
        if last[L['trainer']]:
            out['trainer_change'] = float(last[L['trainer']] != trainer)
            out['first_start_for_trainer'] = float(not with_t)
    out['last_start_date_day'] = float(day_number(last[L['date']]))
    return out


def horse_work_features(works: list, card_known: str, race_date: str, today: date, last_start_day: float) -> dict:
    """Improved workout features (V1's availability rule: dated before the card, seen by race day)."""
    known = [w for w in works if w[0] < card_known and w[1] <= race_date]
    if not known:
        return {}
    ages = [(today - date.fromisoformat(w[0])).days for w in known]
    pct = [w[6] / w[7] if w[6] > 0 and w[7] > 0 else math.nan for w in known]
    out = {'works_last_60d': float(sum(a <= 60 for a in ages)), 'work_rank_pct_avg3': _mean(pct[:3]),
           'work_best_rank_pct5': min([p for p in pct[:5] if p == p], default=math.nan),
           'bullet_last3': float(any(w[6] == 1 for w in known[:3])), 'gate_work_share5': float(np.mean([w[4] for w in known[:5]])),
           'last_work_furlongs': known[0][2],
           'last_work_sec_per_f': known[0][3] / known[0][2] if known[0][2] == known[0][2] and known[0][3] == known[0][3] else math.nan,
           'last_work_handily': float(known[0][5] == 'H')}
    if last_start_day == last_start_day:
        out['works_since_last_start'] = float(sum(day_number(w[0]) > last_start_day for w in known))
    return out


# ----------------------------------------------------------------------------------------------- cross-row statistics
def prior_sums(hist_codes, hist_days, hist_values, q_codes, q_days, window: int | None = None) -> np.ndarray:
    """Sums of hist_values over history rows with the same code and a day in [q_day - window, q_day - 1]
    (all earlier days when window is None). Same-day history never counts. Rows with q_code < 0 get NaN."""
    hist_values = np.asarray(hist_values, float).reshape(len(hist_codes), -1)
    keep = np.asarray(hist_codes) >= 0
    comp = np.asarray(hist_codes, np.int64)[keep] * KEY_SPAN + np.asarray(hist_days, np.int64)[keep]
    order = np.argsort(comp, kind='stable')
    comp, values = comp[order], hist_values[keep][order]
    out = np.full((len(q_codes), hist_values.shape[1]), np.nan)
    if len(comp) == 0:
        valid = np.asarray(q_codes) >= 0
        out[valid] = 0.0
        return out
    uniq, start = np.unique(comp, return_index=True)
    sums = np.add.reduceat(values, start, axis=0)
    cum = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(sums, axis=0)])
    q_codes, q_days = np.asarray(q_codes, np.int64), np.asarray(q_days, np.int64)
    valid = q_codes >= 0
    hi = np.searchsorted(uniq, q_codes * KEY_SPAN + q_days, side='left')
    low_day = q_days - window if window is not None else np.zeros_like(q_days)
    lo = np.searchsorted(uniq, q_codes * KEY_SPAN + low_day, side='left')
    out[valid] = (cum[hi] - cum[lo])[valid]
    return out


def shared_codes(hist_keys: pd.Series, query_keys: pd.Series, unknown: set) -> tuple[np.ndarray, np.ndarray]:
    both = pd.concat([hist_keys.astype(str), query_keys.astype(str)], ignore_index=True)
    codes, _ = pd.factorize(both)
    codes = codes.astype(np.int64)
    codes[both.isin(unknown).to_numpy()] = -1
    return codes[:len(hist_keys)], codes[len(hist_keys):]


def person_features(chart: pd.DataFrame, rows: pd.DataFrame, review: set, bad_jockeys: set, bad_trainers: set) -> pd.DataFrame:
    """Jockey and trainer statistics from official charts of EARLIER dates (V1's PersonStats source, extended)."""
    hist = chart[~chart['race_key'].isin(review) & chart['race_date'].notna()].copy()
    hist['won'] = (pd.to_numeric(hist['finish_position'], errors='coerce') == 1).astype(float)
    hist['expected'] = 1.0 / hist.groupby('race_key')['race_key'].transform('size')
    hist['top3'] = (pd.to_numeric(hist['finish_position'], errors='coerce') <= 3).astype(float)
    h_days = hist['race_date'].map(day_number).to_numpy()
    q_days = rows['race_date'].map(day_number).to_numpy()
    values = hist[['won', 'expected', 'top3']].to_numpy(float)
    out = {}
    for role, hist_col, q_col, bad in (('jockey', 'chart_jockey_id', 'jockey_key', bad_jockeys),
                                       ('trainer', 'chart_trainer_id', 'trainer_key', bad_trainers)):
        unknown = ms.PLACEHOLDER_IDS | bad | {'nan'}
        hc, qc = shared_codes(hist[hist_col], rows[q_col], unknown)
        for window in PERSON_WINDOWS + (None,):
            starts = prior_sums(hc, h_days, np.ones(len(hist)), qc, q_days, window)[:, 0]
            sums = prior_sums(hc, h_days, values, qc, q_days, window)
            tag = f'{window}d' if window else 'all'
            out[f'{role}_{tag}_starts'] = starts
            out[f'{role}_{tag}_win_smoothed'] = smooth(sums[:, 0], starts, P0_WIN, K_PERSON)
            if window in (90, None):
                out[f'{role}_{tag}_ae_smoothed'] = (np.nan_to_num(sums[:, 0]) + K_AE) / (sums[:, 1] + K_AE)
                out[f'{role}_{tag}_top3_rate'] = np.where(starts > 0, sums[:, 2] / np.where(starts > 0, starts, 1), np.nan)
        # track-specific
        hc_t, qc_t = shared_codes(hist[hist_col] + '@' + hist['track_code'], rows[q_col] + '@' + rows['track'],
                                  {u + '@' + t for u in unknown for t in set(hist['track_code']) | set(rows['track'])})
        starts = prior_sums(hc_t, h_days, np.ones(len(hist)), qc_t, q_days)[:, 0]
        wins = prior_sums(hc_t, h_days, hist['won'].to_numpy(), qc_t, q_days)[:, 0]
        out[f'{role}_track_starts'] = starts
        out[f'{role}_track_win_smoothed'] = (np.nan_to_num(wins) + K_PERSON * out[f'{role}_all_win_smoothed']) / (starts + K_PERSON)
    return pd.DataFrame(out, index=rows.index)


def post_bias_features(rows: pd.DataFrame, won: np.ndarray) -> pd.DataFrame:
    """Track post-position bias from EARLIER dates of eligible races: actual/expected wins for the same track, surface,
    sprint-or-route and post rank among starters (11+ pooled), heavily shrunk toward 1."""
    key = (rows['track'] + '|' + rows['v2_surface'] + '|' + (rows['distance_furlongs'] >= ROUTE_FURLONGS).astype(int).astype(str)
           + '|' + rows['post_rank'].clip(upper=11).fillna(-1).astype(int).astype(str))
    codes, _ = pd.factorize(key)
    codes = codes.astype(np.int64)
    codes[key.str.endswith('|-1').to_numpy()] = -1
    days = rows['race_date'].map(day_number).to_numpy()
    expected = 1.0 / rows['field_starters'].to_numpy(float)
    sums = prior_sums(codes, days, np.column_stack([won, expected, np.ones(len(rows))]), codes, days)
    return pd.DataFrame({'post_bias_ae_smoothed': (np.nan_to_num(sums[:, 0]) + K_POST) / (sums[:, 1] + K_POST),
                         'post_bias_starts': sums[:, 2]}, index=rows.index)


# -------------------------------------------------------------------------------------------------- race-relative
def race_relative(rows: pd.DataFrame, col: str, higher_is_better: bool, prefix: str, best_rival: bool = False) -> pd.DataFrame:
    """Rank (0 = best, 1 = worst, among runners with a value), difference from the mean of the OTHER runners with a
    value, and optionally the difference from the best rival. Uses only this race's starters."""
    x = rows[col].astype(float)
    g = x.groupby(rows['race_id'])
    known = g.transform('count')
    total = g.transform('sum')
    rank = g.rank(ascending=not higher_is_better, method='average')
    out = pd.DataFrame(index=rows.index)
    out[f'{prefix}_rank_pct'] = np.where(known > 1, (rank - 1) / (known - 1).where(known > 1, 1), np.nan)
    others = known - 1
    out[f'{prefix}_vs_field'] = np.where(x.notna() & (others > 0), x - (total - x) / others.where(others > 0, 1), np.nan)
    if best_rival:
        sign = 1.0 if higher_is_better else -1.0
        s = x * sign
        first = s.groupby(rows['race_id']).transform('max')
        count_first = (s == first).groupby(rows['race_id']).transform('sum')
        second = s.where(s < first).groupby(rows['race_id']).transform('max')
        rival = np.where((s == first) & (count_first == 1), second, first)
        out[f'{prefix}_vs_best_rival'] = np.where(x.notna() & (others > 0), s - rival, np.nan)   # > 0: better than every rival
    return out


# -------------------------------------------------------------------------------------------- card-time race field
CF_VALUES = (  # (name, higher is better, best-rival column)
    ('speed', True, True), ('best_speed', True, True), ('last_class', True, False), ('class_today', True, True),
    ('weight', False, False), ('form', False, False), ('career_win', True, False), ('jockey', True, False),
    ('trainer', True, False), ('jockey_90d', True, False), ('ml', True, True), ('early_pos', False, False))


def card_entries(rows: pd.DataFrame, pp_starters: pd.DataFrame, line_map: dict, work_map: dict) -> pd.DataFrame:
    """Every card entry of the eligible races with its pre-race values, computed with the same rules as the starter rows."""
    race = rows.groupby('race_id').first()[['race_date', 'track', 'distance_furlongs', 'v2_surface', 'card_known_as_of',
                                            'log_purse', 'log_claim_price', 'is_maiden', 'is_claiming']]
    e = pp_starters[pp_starters['race_key'].isin(race.index)].copy()
    e['reg'] = e['registration_id'].fillna('').astype(str).str.strip()
    e['code'] = e['scratch_indicator'].fillna('').astype(str).str.strip().str.upper()
    e = e.join(race, on='race_key').reset_index(drop=True)
    e['in_field'] = e['code'].isin(CARD_FIELD_CODES)
    e['post'] = e['post_position'].map(ms.number)
    e['weight_v'] = e['weight'].map(ms.number)
    e['ml_v'] = e['morning_line_odds'].map(ms.morning_line)
    e['class_today_v'] = e['todays_class_rating'].map(ms.figure) / 10.0
    vals, v1_cache = [], {}
    for x in e.itertuples(index=False):
        today = date.fromisoformat(x.race_date)
        if x.reg not in v1_cache:
            v1_cache[x.reg] = _v1_lines(line_map.get(x.reg, []))
        v1 = ms.line_features(v1_cache[x.reg], x.card_known_as_of, x.race_date, today, x.distance_furlongs, x.track)
        jockey, trainer = str(x.jockey_id or '').strip(), str(x.trainer_id or '').strip()
        ctx = {'log_purse': x.log_purse, 'log_claim': x.log_claim_price, 'furlongs': x.distance_furlongs, 'surface': x.v2_surface,
               'is_maiden': x.is_maiden == 1, 'is_claiming': x.is_claiming == 1, 'jockey': jockey, 'trainer': trainer}
        h = horse_line_features(line_map.get(x.reg, []), x.card_known_as_of, x.race_date, today, ctx)
        record = ms.lifetime_record(x.summaries_json, x.v2_surface)
        vals.append({'speed_v': v1.get('avg_speed_last_3', math.nan) if v1.get('avg_speed_last_3', math.nan) == v1.get('avg_speed_last_3', math.nan)
                     else v1.get('last_speed', math.nan), 'best_speed_v': v1.get('best_speed_last_5', math.nan),
                     'last_class_v': v1.get('last_class_rating', math.nan), 'form_v': h.get('nf_avg3', math.nan),
                     'early_pos_v': h.get('early_pos_avg5', math.nan), 'style_early_v': h.get('style_early', math.nan),
                     'past_starts': record['past_starts'], 'past_wins': record['past_wins']})
    e = pd.concat([e, pd.DataFrame(vals, index=e.index)], axis=1)
    e['career_win_v'] = smooth(e['past_wins'], e['past_starts'], P0_WIN, K_HORSE)
    e['jockey_key'], e['trainer_key'] = e['jockey_id'].fillna('').astype(str).str.strip(), e['trainer_id'].fillna('').astype(str).str.strip()
    return e


def _v1_lines(lines: list) -> list:
    """V2 line tuples -> the dicts V1's line_features expects (same values, same order)."""
    return [{'pp_track': x[L['track']], 'pp_date': x[L['date']], 'first_seen_as_of': x[L['seen']], 'furlongs': x[L['furlongs']],
             'finish': x[L['finish']], 'starters': x[L['starters']], 'speed': x[L['speed']], 'class_rating': x[L['class_rating']]}
            for x in lines]


def field_pairs(rows: pd.DataFrame, entries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row index, entry index) for every row and every OTHER in-field card entry of its race; plus each row's own entry
    index (-1 when unverified). A starter outside the card field (also-eligible, main-track-only) is compared with the
    whole card field."""
    own = pd.Series(-1, index=rows.index, dtype=np.int64)
    verified = rows['identity_verified'] == 1
    key = pd.Series(entries.index, index=pd.MultiIndex.from_arrays([entries['race_key'], entries['reg']]))
    lookup = pd.MultiIndex.from_arrays([rows.loc[verified, 'race_id'], rows.loc[verified, 'horse_key'].str[4:]])
    own.loc[verified] = key.reindex(lookup).fillna(-1).astype(np.int64).to_numpy()
    field = entries[entries['in_field']]
    pairs = rows[['race_id']].reset_index().rename(columns={'index': 'row'}).merge(
        field[['race_key']].reset_index().rename(columns={'index': 'entry'}), left_on='race_id', right_on='race_key')
    pairs = pairs[pairs['entry'].to_numpy() != own.to_numpy()[pairs['row'].to_numpy()]]
    return pairs['row'].to_numpy(), pairs['entry'].to_numpy(), own.to_numpy()


def _relative(t_idx, f_idx, own_values, field_values, n_rows, higher_is_better):
    sign = 1.0 if higher_is_better else -1.0
    st, sf = own_values[t_idx] * sign, field_values[f_idx] * sign
    kf = ~np.isnan(sf)
    n = np.bincount(t_idx, weights=kf, minlength=n_rows)
    total = np.bincount(t_idx, weights=np.where(kf, field_values[f_idx], 0.0), minlength=n_rows)
    better = np.bincount(t_idx, weights=kf & (sf > st), minlength=n_rows)
    ties = np.bincount(t_idx, weights=kf & (sf == st), minlength=n_rows)
    best = np.full(n_rows, -np.inf)
    np.maximum.at(best, t_idx[kf], sf[kf])
    ok = ~np.isnan(own_values) & (n > 0)
    safe = np.where(n > 0, n, 1)
    return {'rank_pct': np.where(ok, (better + 0.5 * ties) / safe, np.nan),
            'vs_field': np.where(ok, own_values - total / safe, np.nan),
            'vs_best_rival': np.where(ok, own_values * sign - best, np.nan), 'n_known': n}


def card_field_features(rows, pp_starters, line_map, work_map, chart, review, bad_j, bad_t, won) -> tuple[pd.DataFrame, dict]:
    entries = card_entries(rows, pp_starters, line_map, work_map)
    people = person_features(chart, entries.rename(columns={'race_key': 'race_id'}), review, bad_j, bad_t)
    entries['jockey_v'] = people['jockey_all_win_smoothed'].to_numpy()
    entries['trainer_v'] = people['trainer_all_win_smoothed'].to_numpy()
    entries['jockey_90d_v'] = people['jockey_90d_win_smoothed'].to_numpy()
    t_idx, f_idx, own = field_pairs(rows, entries)
    n = len(rows)
    out = pd.DataFrame(index=rows.index)
    has = own >= 0
    consistency = {}
    for name, better, rival in CF_VALUES:
        field_values = entries[f'{name}_v'].to_numpy(float)
        own_values = np.where(has, field_values[np.where(has, own, 0)], np.nan)
        r = _relative(t_idx, f_idx, own_values, field_values, n, better)
        out[f'cf_{name}_rank_pct'] = r['rank_pct']
        out[f'cf_{name}_vs_field'] = r['vs_field']
        if rival:
            out[f'cf_{name}_vs_best_rival'] = r['vs_best_rival']
    # morning line share over the card field (+ self when the starter is outside it)
    ml = entries['ml_v'].to_numpy(float)
    own_ml = np.where(has, ml[np.where(has, own, 0)], np.nan)
    others = np.bincount(t_idx, weights=np.nan_to_num(ml[f_idx]), minlength=n)
    out['cf_ml_share'] = own_ml / (others + own_ml)
    # post position within the card field: 0 = rail, 1 = widest
    post = entries['post'].to_numpy(float)
    own_post = np.where(has, post[np.where(has, own, 0)], rows['post_position'].to_numpy(float))
    inside = np.bincount(t_idx, weights=post[f_idx] < own_post[t_idx], minlength=n)
    known_posts = np.bincount(t_idx, weights=~np.isnan(post[f_idx]), minlength=n)
    field_count = rows['race_id'].map(entries.loc[entries['in_field']].groupby('race_key').size()).fillna(0).to_numpy(float)
    own_in_field = has & entries['in_field'].to_numpy()[np.where(has, own, 0)]
    out['cf_field_size'] = field_count + (has & ~own_in_field)
    out['cf_post_rank'] = np.where(~np.isnan(own_post), inside + 1, np.nan)
    out['cf_post_norm'] = np.where(~np.isnan(own_post) & (known_posts > 0), inside / np.where(known_posts > 0, known_posts, 1), np.nan)
    out['cf_post_rail'] = np.where(~np.isnan(own_post), (inside == 0).astype(float), np.nan)
    # pace scenario from the card field
    early = np.nan_to_num(entries['style_early_v'].to_numpy(float))
    out['cf_field_early_speed_others'] = np.bincount(t_idx, weights=early[f_idx], minlength=n)
    own_early = np.where(has, entries['style_early_v'].to_numpy(float)[np.where(has, own, 0)], np.nan)
    out['cf_lone_early_speed'] = np.where(~np.isnan(own_early), ((own_early == 1) & (out['cf_field_early_speed_others'] == 0)).astype(float), np.nan)
    out['cf_known_speed_share'] = (np.bincount(t_idx, weights=~np.isnan(entries['speed_v'].to_numpy(float)[f_idx]), minlength=n)
                                   / np.maximum(np.bincount(t_idx, minlength=n), 1))
    code = np.where(has, entries['code'].to_numpy()[np.where(has, own, 0)], '')
    out['cf_also_eligible'] = (code == 'A').astype(float)
    out['cf_main_track_only'] = (code == 'M').astype(float)
    # track post-position bias keyed on the card-field post rank (history: earlier dates only)
    frame = rows[['track', 'v2_surface', 'distance_furlongs', 'race_date']].assign(post_rank=out['cf_post_rank'].to_numpy(),
                                                                                   field_starters=rows['field_starters'].to_numpy())
    bias = post_bias_features(frame, won)
    out['cf_post_bias_ae_smoothed'] = bias['post_bias_ae_smoothed'].to_numpy()
    out['cf_post_bias_starts'] = bias['post_bias_starts'].to_numpy()
    # consistency: values recomputed from card entries must equal the starter rows' own values
    def mismatches(a, b):   # relative 1e-5: the frozen CSV stores 6 significant figures (63.3333 for 190/3)
        return int((~((np.abs(a - b) <= 1e-5 * np.maximum(1.0, np.abs(a))) | (np.isnan(a) & np.isnan(b))))[has].sum())
    pick = lambda col: np.where(has, entries[col].to_numpy(float)[np.where(has, own, 0)], np.nan)
    speed_ref = rows['avg_speed_last_3'].fillna(rows['last_speed']).to_numpy(float)
    consistency['speed_ref'] = mismatches(speed_ref, pick('speed_v'))
    consistency['best_speed_last_5'] = mismatches(rows['best_speed_last_5'].to_numpy(float), pick('best_speed_v'))
    consistency['last_class_rating'] = mismatches(rows['last_class_rating'].to_numpy(float), pick('last_class_v'))
    consistency['class_rating_today'] = mismatches(rows['class_rating_today'].to_numpy(float) / 10.0, pick('class_today_v'))
    consistency['actual_weight'] = mismatches(rows['actual_weight'].to_numpy(float), pick('weight_v'))
    consistency['morning_line_implied'] = mismatches(rows['morning_line_implied'].to_numpy(float), own_ml)
    consistency['rows_with_card_entry'] = int(has.sum())
    consistency['entries'] = int(len(entries))
    consistency['in_field_entries'] = int(entries['in_field'].sum())
    consistency['starters_outside_card_field'] = int((has & ~own_in_field).sum())
    consistency['cf_field_size_equals_v1_field_size_share'] = round(float((field_count == rows['field_size'].to_numpy()).mean()), 6)
    return out, consistency


# ------------------------------------------------------------------------------------------------------------ build
def build(frozen: dict, raw: dict, *, cutoff: str | None = None, label_override: pd.Series | None = None, log=print) -> dict:
    """All V2 columns. `cutoff` simulates the world as of that date (later rows, results, lines and workouts removed);
    `label_override` (entry_id -> won) replaces labels and chart wins for leakage tests. Both exist only for verification."""
    rows = frozen['features'].copy()
    labels = frozen['labels'].copy()
    chart = raw['chart'].copy()
    lines, works = raw['lines'], raw['works']
    if cutoff:
        keep = rows['race_date'] <= cutoff
        rows, labels = rows[keep].reset_index(drop=True), labels[keep.values].reset_index(drop=True)
        chart = chart[chart['race_date'] <= cutoff]
        lines = lines[lines['first_seen_as_of'] <= cutoff]
        works = works[works['first_seen_as_of'] <= cutoff]
    won = labels['won'].to_numpy(float)
    if label_override is not None:
        won = labels['entry_id'].map(label_override).fillna(labels['won']).to_numpy(float)
        chart_entry = chart['race_key'] + '#' + chart['entry_key'].astype(str)
        override = chart_entry.map(label_override)
        chart.loc[override.notna(), 'finish_position'] = np.where(override[override.notna()] == 1, 1, 99)
    original = list(frozen['manifest']['feature_sets']['equibase_full'])
    v2 = pd.DataFrame(index=rows.index)

    # --- V2.1 cleanup -------------------------------------------------------------------------------------------
    pr = raw['pp_races'].drop_duplicates('race_key').set_index('race_key')
    surf = {k: card_surface_v2(a, b) for k, a, b in zip(pr.index, pr['surface'], pr['course_type'])}
    rows['v2_surface'] = rows['race_id'].map(surf).fillna('U')
    rows['race_type_code'] = rows['race_id'].map(pr['race_type']).fillna('').astype(str).str.strip().str.upper()
    grade = rows['race_id'].map(pr['grade']).fillna('').astype(str).str.strip()
    sex_restriction = rows['race_id'].map(pr['sex_restriction']).fillna('').astype(str).str.strip().str.upper()
    v2['surface_unknown'] = (rows['v2_surface'] == 'U').astype(float)
    verified = rows['identity_verified'] == 1
    first_timer = verified & (rows['first_time_starter'] == 1)
    has_lines = verified & (rows['recent_lines_known'].fillna(0) > 0)
    v2['hist_unverified'] = (~verified).astype(float)
    v2['hist_first_time_starter'] = first_timer.astype(float)
    v2['hist_has_lines'] = has_lines.astype(float)
    v2['hist_starts_without_lines'] = (verified & ~first_timer & ~has_lines).astype(float)
    v2['ml_missing'] = rows['morning_line_implied'].isna().astype(float)
    v2['speed_missing'] = (has_lines & rows['last_speed'].isna()).astype(float)
    v2['class_rating_today_missing'] = (verified & ~first_timer & rows['class_rating_today'].isna()).astype(float)
    v2['work_record_missing'] = (verified & rows['days_since_last_work'].isna()).astype(float)
    v2['jockey_unknown'] = rows['jockey_starts'].isna().astype(float)
    v2['trainer_unknown'] = rows['trainer_starts'].isna().astype(float)
    v2['claiming_price_missing'] = ((rows['is_claiming'] == 1) & rows['log_claim_price'].isna()).astype(float)
    v2['class_rating_today_v2'] = rows['class_rating_today'] / 10.0          # tenths -> speed-figure scale
    v2['field_starters'] = rows.groupby('race_id')['entry_id'].transform('size').astype(float)
    v2['card_minus_starters'] = rows['field_size'] - v2['field_starters']
    v2['is_jump_race'] = rows['race_id'].map(pr['course_type']).fillna('').astype(str).str.strip().str.upper().isin(JUMP_COURSES).astype(float)
    v2['log_days_since_last'] = np.log1p(rows['days_since_last'])
    v2['layoff_60d'] = np.where(rows['days_since_last'].notna(), (rows['days_since_last'] >= LAYOFF_DAYS).astype(float), np.nan)

    # --- V2.2 / V2.3 horse history and workouts ---------------------------------------------------------------
    log('horse history features')
    line_map, work_map = prepare_lines(lines), prepare_works(works)
    horse_rows = []
    for r in rows.itertuples(index=False):
        if r.identity_verified != 1:
            horse_rows.append({})
            continue
        reg = r.horse_key[4:]
        today = date.fromisoformat(r.race_date)
        ctx = {'log_purse': r.log_purse, 'log_claim': r.log_claim_price, 'furlongs': r.distance_furlongs,
               'surface': r.v2_surface, 'is_maiden': r.is_maiden == 1, 'is_claiming': r.is_claiming == 1,
               'jockey': '' if r.jockey_key in ms.PLACEHOLDER_IDS else r.jockey_key,
               'trainer': '' if r.trainer_key in ms.PLACEHOLDER_IDS else r.trainer_key}
        feats = horse_line_features(line_map.get(reg, []), r.card_known_as_of, r.race_date, today, ctx)
        feats.update(horse_work_features(work_map.get(reg, []), r.card_known_as_of, r.race_date, today,
                                         feats.get('last_start_date_day', math.nan)))
        horse_rows.append(feats)
    horse = pd.DataFrame(horse_rows, index=rows.index).drop(columns=['last_start_date_day'], errors='ignore')
    v2 = v2.join(horse)

    career = smooth(rows['past_wins'], rows['past_starts'], P0_WIN, K_HORSE)
    v2['career_win_smoothed'] = career
    for name, starts, rate in (('surface', 'surface_starts', 'surface_win_pct'), ('distance', 'distance_starts', 'distance_win_pct'),
                               ('track', 'track_starts', 'track_win_pct')):
        wins = rows[rate].fillna(0) * rows[starts].fillna(0)
        v2[f'{name}_win_smoothed'] = (wins + K_SUB * career) / (rows[starts] + K_SUB)
    v2['dist_cat_win_smoothed'] = (v2['dist_cat_wins'].fillna(0) + K_SUB * career) / (v2['dist_cat_starts'] + K_SUB)
    v2['jh_win_smoothed'] = (v2['jh_wins'].fillna(0) + K_SUB * career) / (v2['jh_starts'] + K_SUB)
    v2['th_win_smoothed'] = (v2['th_wins'].fillna(0) + K_SUB * career) / (v2['th_starts'] + K_SUB)
    v2['wet_win_smoothed'] = (v2['wet_wins'].fillna(0) + K_SUB * career) / (v2['wet_starts'] + K_SUB)
    v2['speed_trend'] = rows['last_speed'] - rows['avg_speed_last_3']
    v2['speed_best_minus_last'] = rows['best_speed_last_5'] - rows['last_speed']
    v2['speed_best_minus_avg'] = rows['best_speed_last_5'] - rows['avg_speed_last_3']
    v2['worked_since_last_start'] = np.where(rows['days_since_last'].notna() & rows['days_since_last_work'].notna(),
                                             (rows['days_since_last_work'] < rows['days_since_last']).astype(float), np.nan)

    # --- V2.3 jockey and trainer ---------------------------------------------------------------------------------
    log('jockey and trainer statistics')
    review = set(frozen['exclusions'].loc[frozen['exclusions']['reason'] == 'LABEL_TIER_EXCLUDE_REVIEW', 'race_id'])
    ps = raw['pp_starters']
    for col in ('jockey_id', 'trainer_id'):
        ps[col] = ps[col].fillna('').astype(str).str.strip()
    bad_j, bad_t = ms.person_ids(ps, 'jockey_id', 'jockey'), ms.person_ids(ps, 'trainer_id', 'trainer')
    v2 = v2.join(person_features(chart, rows, review, bad_j, bad_t))

    # --- V2.4 race-relative ---------------------------------------------------------------------------------------
    log('race-relative features')
    rows['speed_ref'] = rows['avg_speed_last_3'].fillna(rows['last_speed'])
    rows['ml_share'] = rows['morning_line_implied'] / rows.groupby('race_id')['morning_line_implied'].transform('sum')
    v2['ml_share'] = rows['ml_share']
    rows['post_rank'] = rows.groupby('race_id')['post_position'].rank(method='first')
    v2['post_rank'] = rows['post_rank']
    v2['post_norm'] = np.where(v2['field_starters'] > 1, (rows['post_rank'] - 1) / (v2['field_starters'] - 1), np.nan)
    v2['post_rail'] = (rows['post_rank'] == 1).astype(float)
    v2['post_outside_quarter'] = np.where(rows['post_rank'].notna(), (v2['post_norm'] >= 0.75).astype(float), np.nan)
    for col, source, better, rival in (('speed', rows['speed_ref'], True, True), ('best_speed', rows['best_speed_last_5'], True, True),
                                       ('last_class', rows['last_class_rating'], True, False),
                                       ('class_today', v2['class_rating_today_v2'], True, True),
                                       ('weight', rows['actual_weight'], False, False), ('form', v2['nf_avg3'], False, False),
                                       ('career_win', v2['career_win_smoothed'], True, False),
                                       ('jockey', v2['jockey_all_win_smoothed'], True, False),
                                       ('trainer', v2['trainer_all_win_smoothed'], True, False),
                                       ('jockey_90d', v2['jockey_90d_win_smoothed'], True, False),
                                       ('ml', rows['ml_share'], True, True), ('early_pos', v2['early_pos_avg5'], False, False)):
        frame = rows[['race_id']].assign(_v=source.to_numpy())
        v2 = v2.join(race_relative(frame, '_v', better, f'rr_{col}', rival))
    v2['rr_known_speed_share'] = rows['speed_ref'].notna().groupby(rows['race_id']).transform('mean')
    early = v2['style_early'].fillna(0)
    v2['field_early_speed_others'] = early.groupby(rows['race_id']).transform('sum') - early
    v2['lone_early_speed'] = ((v2['style_early'] == 1) & (v2['field_early_speed_others'] == 0)).astype(float)

    # --- V2.5 track and race specialisation ---------------------------------------------------------------------
    rows['field_starters'] = v2['field_starters']
    v2 = v2.join(post_bias_features(rows, won))
    v2['is_route'] = (rows['distance_furlongs'] >= ROUTE_FURLONGS).astype(float)
    cats = rows['race_type_code'].map(race_category)
    for cat in CATEGORIES:
        v2[f'cat_{cat}'] = (cats == cat).astype(float)
    v2['is_graded_stakes'] = grade.isin(['1', '2', '3']).astype(float)
    v2['female_only_race'] = sex_restriction.isin(['F', 'M', 'B']).astype(float)
    v2['is_oaklawn'] = (rows['track'] == 'OP').astype(float)
    v2['track_post_cell_lt_100'] = (v2['post_bias_starts'] < 100).astype(float)
    v2['oaklawn_jockey_win_smoothed'] = np.where(rows['track'] == 'OP', v2['jockey_track_win_smoothed'], np.nan)
    v2['oaklawn_trainer_win_smoothed'] = np.where(rows['track'] == 'OP', v2['trainer_track_win_smoothed'], np.nan)

    # Post-time, chart-sourced conditions (separate configuration; see POST_TIME_PREFIX)
    cr = raw['chart_races'].drop_duplicates('race_key').set_index('race_key')
    run = rows['race_id'].map(cr['chart_surface']).fillna('').astype(str).str.lower()
    cond = rows['race_id'].map(cr['result_track_condition']).fillna('').astype(str).str.strip().str.upper()
    run_code = np.select([run.str.contains('all weather'), run.str.contains('dirt'), run.str.contains('turf|hurdle|timber')],
                         ['E', 'D', 'T'], 'U')
    v2['pt_surface_known'] = (run_code != 'U').astype(float)
    v2['pt_off_turf'] = ((rows['v2_surface'] == 'T') & np.isin(run_code, ['D', 'E'])).astype(float)
    v2['pt_condition_known'] = (cond != '').astype(float)
    v2['pt_off_track_today'] = np.where(cond != '', cond.isin(OFF_TRACK).astype(float), np.nan)
    v2['pt_wet_record_if_off_track'] = np.where(v2['pt_off_track_today'] == 1, v2['wet_win_smoothed'], np.nan)
    v2['pt_turf_horse_on_dirt'] = np.where(v2['pt_off_turf'] == 1, v2['surface_win_smoothed'], np.nan)

    # --- Card-time race field (batch 2) ---------------------------------------------------------------------------
    log('card-field features')
    cf, consistency = card_field_features(rows, raw['pp_starters'], line_map, work_map, chart, review, bad_j, bad_t, won)
    v2 = v2.join(cf)

    # Unverified rows keep unknown history everywhere (V1 rule): no horse-level V2 value may be filled for them.
    return {'card_field_consistency': consistency, 'rows': rows, 'v2': v2, 'original': original, 'labels': labels, 'won': won, 'horse_columns': list(horse.columns),
            'counts': {'review_races': len(review), 'bad_jockey_ids': len(bad_j), 'bad_trainer_ids': len(bad_t)}}


# ---------------------------------------------------------------------------------------------- configurations
# Card-time core (batch 2): the batch-1 core used starter-derived race-relative columns; these are their card-field twins.
CORE_FEATURES = ['cf_ml_share', 'ml_missing', 'cf_post_norm', 'field_size', 'distance_furlongs', 'is_turf', 'is_synthetic',
                 'horse_age', 'is_female', 'cf_weight_vs_field', 'hist_first_time_starter', 'log_days_since_last',
                 'career_win_smoothed', 'cf_speed_vs_field', 'cf_speed_rank_pct', 'cf_speed_vs_best_rival', 'speed_missing',
                 'speed_trend', 'nf_avg3', 'cf_last_class_vs_field', 'jockey_all_win_smoothed', 'trainer_all_win_smoothed',
                 'cf_post_bias_ae_smoothed', 'surface_lines_nf_avg', 'distance_win_smoothed', 'early_pos_avg5',
                 'works_last_30d', 'work_record_missing', 'log_purse', 'is_maiden']
HELPER_COLUMNS = {'jh_wins', 'th_wins', 'dist_cat_wins', 'wet_wins'}   # raw counts kept for audit; their smoothed rates are the features


def feature_configs(original: list[str], v2_columns: list[str]) -> dict:
    """Primary configurations are card-time only. Chart-sourced pt_ features are excluded from every configuration (owner
    decision, batch 2); starter-derived features appear only in the clearly labelled retrospective post-time configuration."""
    added = [c for c in v2_columns if c not in HELPER_COLUMNS and c not in original and not c.startswith(POST_TIME_PREFIX)]
    enhanced = list(original) + [c for c in added if not is_starter_derived(c)]
    return {'original_49': list(original), 'core': list(CORE_FEATURES), 'enhanced': enhanced,
            'retro_post_time_enhanced': enhanced + [c for c in added if is_starter_derived(c)]}


def quality(result: dict, configs: dict) -> dict:
    rows, v2 = result['rows'], result['v2']
    checks = {}

    def add(name, passed, detail):
        checks[name] = {'status': 'PASS' if passed else 'FAIL', 'detail': detail}
    all_cols = set().union(*configs.values())
    add('no_post_race_inputs', not (all_cols & ms.FORBIDDEN_FEATURES), sorted(all_cols & ms.FORBIDDEN_FEATURES))
    add('core_size_20_to_30', 20 <= len(configs['core']) <= 30, len(configs['core']))
    primary = set(configs['core']) | set(configs['enhanced'])
    bad = sorted(c for c in primary if is_starter_derived(c) or c.startswith(POST_TIME_PREFIX))
    add('primary_configs_card_time_only', not bad, bad)
    consistency = result.get('card_field_consistency', {})
    mism = {k: v for k, v in consistency.items() if k in ('speed_ref', 'best_speed_last_5', 'last_class_rating',
                                                          'class_rating_today', 'actual_weight', 'morning_line_implied') and v}
    add('card_entries_reproduce_starter_values', not mism, consistency)
    add('original_49_preserved', len(configs['original_49']) == 49, len(configs['original_49']))
    missing = [c for c in all_cols if c not in rows.columns and c not in v2.columns]
    add('all_config_columns_exist', not missing, missing)
    unverified = rows['identity_verified'] == 0
    horse_cols = [c for c in result['horse_columns'] if c in v2.columns]
    leaked = int(v2.loc[unverified, horse_cols].notna().any(axis=1).sum()) if horse_cols else 0
    add('unverified_rows_have_no_horse_history', leaked == 0, f'{leaked} unverified rows with horse history')
    add('surface_matches_v1', bool(((rows['v2_surface'] == 'D') == (rows['is_dirt'] == 1)).all()
                                   and ((rows['v2_surface'] == 'T') == (rows['is_turf'] == 1)).all()
                                   and ((rows['v2_surface'] == 'E') == (rows['is_synthetic'] == 1)).all()),
        {k: int(v) for k, v in rows['v2_surface'].value_counts().items()})
    grouped = v2.groupby(rows['race_id'])['ml_share']
    ml, known = grouped.sum(), grouped.count()
    off = ((ml - 1).abs() >= 1e-6) & (known > 0)
    add('ml_share_sums_to_one', not off.any(), f'{int(off.sum())} races off; {int((known == 0).sum())} races have no morning line at all')
    add('rank_pct_in_unit_interval', bool(all(v2[c].dropna().between(0, 1).all() for c in v2 if c.endswith('_rank_pct'))), '')
    return {'result': 'PASS' if all(c['status'] == 'PASS' for c in checks.values()) else 'FAIL', 'checks': checks}


def missing_report(result: dict, configs: dict) -> dict:
    rows, v2 = result['rows'], result['v2']
    frame = pd.concat([rows, v2[[c for c in v2.columns if c not in rows.columns]]], axis=1)
    return {name: {c: round(float(frame[c].isna().mean()), 5) for c in cols} for name, cols in configs.items()}


def write(result: dict, frozen: dict, raw: dict, out_root: Path, extra: dict | None = None) -> Path:
    out_root = ad.check_output_location(out_root)
    rows, v2 = result['rows'], result['v2']
    configs = feature_configs(result['original'], list(v2.columns))
    id_cols = [c for c in ms.ID_COLUMNS if c in rows.columns]
    features = pd.concat([rows[id_cols + result['original']], v2], axis=1)
    if not features[result['original']].equals(frozen['features'][result['original']]):
        raise BuildRefused('the original 49 features changed; refusing to write')
    report = quality(result, configs)
    payload = {'features.csv': features.to_csv(index=False, lineterminator='\n', float_format='%.6g').encode('utf-8'),
               'labels.csv': result['labels'].to_csv(index=False, lineterminator='\n').encode('utf-8')}
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
    build_id = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:12]
    target = out_root / f'v2_feature_dataset_{build_id}'
    if target.exists():
        raise BuildRefused(f'{target} exists; datasets are never overwritten')
    target.mkdir(parents=True)
    for k, v in payload.items():
        (target / k).write_bytes(v)
    (target / 'quality_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    manifest = {'builder': BUILDER, 'version': VERSION, 'build_id': build_id,
                'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'status': 'ACADEMIC EXPERIMENT DATA (Equibase 2023 only); never redistributed; no model trained',
                'files': digests, 'quality_result': report['result'], 'frozen_dataset': frozen['manifest']['build_id'],
                'frozen_files': {k: frozen['manifest']['files'][k] for k in ('features.csv', 'labels.csv', 'exclusions.csv')},
                'equibase_db_sha256': raw['db_sha256'], 'feature_configs': configs,
                'missing_share': missing_report(result, configs), 'counts': result['counts'],
                'smoothing': {'P0_WIN': P0_WIN, 'K_HORSE': K_HORSE, 'K_SUB': K_SUB, 'K_PERSON': K_PERSON, 'K_AE': K_AE, 'K_POST': K_POST},
                'prediction_time': 'post time on race day, after scratches (V1 definition)'}
    manifest.update(extra or {})
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str), encoding='utf-8')
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frozen-dataset', required=True, type=Path)
    ap.add_argument('--equibase-db', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    frozen = load_frozen(a.frozen_dataset)
    facts = check_prerequisites(frozen)
    raw = load_raw(a.equibase_db, frozen)
    result = build(frozen, raw)
    print(f'DONE {write(result, frozen, raw, a.out, {"prerequisites": facts})}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
