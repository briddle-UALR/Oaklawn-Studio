#!/usr/bin/env python3
"""Multi-source academic race dataset: Equibase 2023 (thoroughbred charts + past-performance cards) and the frozen
CC0 Hong Kong dataset. One row per actual starter, pre-race features, a separate label file, whole-date chronological
splits per source and a provenance manifest. Every source is opened read-only; the output goes to a NEW folder outside
the project and OneDrive, and existing folders are never overwritten. No racing data is stored in this repository.

Point-in-time rules (tests/test_multisource_dataset_v1.py):
  - A race is eligible only if its past-performance card file was last written BEFORE race day (the ZIP modification
    date, supplied by --card-timestamps). That date is the row's card_known_as_of.
  - History lines and workouts count only if they happened before card_known_as_of and were seen no later than race day.
    Same-day results never count, even from earlier races on the card.
  - Lifetime records come from the summaries printed on the card. Surface codes overlap (O is part of D, F of T), so only
    D + T + E + J are added up.
  - Jockey and trainer statistics use official charts of earlier dates only, keyed by ID. Placeholder IDs and IDs carrying
    more than one surname are treated as unknown.
  - Post position, weight, morning line and field size come from the card, never from the chart: charts renumber posts
    after scratches. Race-day scratches are not inputs; a race is scored across the runners that actually started.
  - The target race's finish, final odds, payoffs, margins, times and comments are never read into features.

Identity: REG:<registration id> only when the chart row's identity_source shows a program/name match on the card, the link
is LINKED, and the ID is not repeated in the race. Anything else gets a race-scoped source key and unknown history. Names
are display data only and are never used to link anything. Dual-ID foreign horses stay separate identities.

Labels: the official chart order. Dead heats for the win and races in the review tier are excluded, using the label-tier
file given by --label-tiers. Charts are Equibase's own record, so these labels are NOT independently verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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

import academic_dataset_v1 as ad           # read-only SQLite opener, hashing and the output-location check

BUILDER, VERSION = 'multisource_dataset_v1', '1'
ELIGIBLE_TIERS = ('L2_RECONCILED_ALL_STARTERS', 'L2_RECONCILED_PARTIAL', 'L1_CHART_ONLY', 'L1_DQ_PP_RUNNING_ORDER')
VERIFIED_IDENTITY_SOURCES = ('PP_PROGRAM_AND_NAME', 'PP_NAME_UNIQUE_IN_RACE')
PLACEHOLDER_IDS = {'', '0', '9999998'}
SURNAME_SUFFIXES = {'jr', 'sr', 'ii', 'iii', 'iv'}
SPLIT_BOUNDARIES = {'train': ('2023-01-01', '2023-08-31'), 'validation': ('2023-09-01', '2023-10-31'),
                    'test': ('2023-11-01', '2023-12-31')}
SUMMARY_SURFACES = ('D', 'T', 'E', 'J')      # O is part of D and F is part of T: adding them would double count
DISTANCE_WINDOW = 1.0                        # furlongs either side of today's distance

COMMON_FEATURES = ['post_position', 'distance_furlongs', 'field_size', 'horse_age', 'actual_weight', 'days_since_last',
                   'past_starts', 'past_wins', 'career_win_pct', 'last_finish', 'avg_finish_last_3', 'surface_starts',
                   'surface_win_pct', 'jockey_starts', 'jockey_win_pct', 'trainer_starts', 'trainer_win_pct', 'is_dirt',
                   'is_turf', 'is_synthetic', 'history_known', 'source_is_equibase']
EQUIBASE_FEATURES = ['morning_line_implied', 'ml_known', 'class_rating_today', 'apprentice_allowance', 'log_purse',
                     'log_claim_price', 'is_claiming', 'is_maiden', 'is_stakes', 'is_allowance', 'is_female', 'is_intact_male',
                     'blinkers', 'lasix', 'first_time_starter', 'recent_lines_known', 'last_speed', 'avg_speed_last_3',
                     'best_speed_last_5', 'last_class_rating', 'last_finish_fraction', 'distance_starts', 'distance_win_pct',
                     'track_starts', 'track_win_pct', 'works_last_30d', 'days_since_last_work', 'last_work_rank_pct']
FEATURE_DEFINITIONS = {
    'post_position': 'card: drawn post (HK: stall)', 'distance_furlongs': 'card: distance in furlongs',
    'field_size': 'card: entries without a scratch or also-eligible flag (HK: runners at post)', 'horse_age': 'card: age in years',
    'actual_weight': 'card: weight carried in lb', 'days_since_last': 'history: days since the previous start',
    'past_starts': 'history: lifetime starts on the card (HK: starts in the data window)', 'past_wins': 'history: lifetime wins',
    'career_win_pct': 'past_wins / past_starts', 'last_finish': 'history: official finish of the previous start',
    'avg_finish_last_3': 'history: mean finish of the last three starts', 'surface_starts': "history: starts on today's surface",
    'surface_win_pct': "history: win rate on today's surface", 'jockey_starts': 'earlier-date rides, by ID',
    'jockey_win_pct': 'earlier-date win rate, by ID', 'trainer_starts': 'earlier-date runners, by ID',
    'trainer_win_pct': 'earlier-date win rate, by ID', 'is_dirt': 'card: dirt', 'is_turf': 'card: turf',
    'is_synthetic': 'card: all-weather', 'history_known': '1 if the horse has a verified identity',
    'source_is_equibase': '1 for Equibase rows, 0 for Hong Kong rows', 'morning_line_implied': 'card: implied chance of the morning line',
    'ml_known': '1 if a morning line was printed', 'class_rating_today': 'card: class rating (0 treated as missing)',
    'apprentice_allowance': 'card: apprentice allowance in lb', 'log_purse': 'card: log(1 + purse in USD)',
    'log_claim_price': 'card: log(1 + claim price)', 'is_claiming': 'card: claiming race', 'is_maiden': 'card: maiden race',
    'is_stakes': 'card: stakes or graded race', 'is_allowance': 'card: allowance race', 'is_female': 'card: filly or mare',
    'is_intact_male': 'card: colt, horse or ridgling', 'blinkers': 'card: blinkers on', 'lasix': 'card: Lasix',
    'first_time_starter': 'card: verified horse with no lifetime starts', 'recent_lines_known': 'history: past-performance lines available',
    'last_speed': 'history: last speed figure', 'avg_speed_last_3': 'history: mean of the last three speed figures',
    'best_speed_last_5': 'history: best of the last five speed figures', 'last_class_rating': 'history: last class rating',
    'last_finish_fraction': 'history: last finish / starters in that race', 'distance_starts': 'history: known lines within 1 furlong of today',
    'distance_win_pct': 'history: win rate at similar distances', 'track_starts': 'history: known lines at this track',
    'track_win_pct': 'history: win rate at this track', 'works_last_30d': 'history: published workouts in the 30 days before the card',
    'days_since_last_work': 'history: days since the last published workout', 'last_work_rank_pct': 'history: last workout rank / group size'}
FORBIDDEN_FEATURES = {'won', 'finish_position', 'lengths_behind', 'market_final_odds', 'final_odds', 'odds', 'odds_raw', 'win_payoff',
                      'place_payoff', 'show_payoff', 'speed_rating', 'comment', 'points_of_call', 'win_time', 'final_time',
                      'start_position', 'runner_status', 'dead_heat', 'dq_flag', 'is_winner'}
ID_COLUMNS = ['entry_id', 'source', 'race_id', 'race_date', 'track', 'race_number', 'program_number', 'horse_key', 'jockey_key',
              'trainer_key', 'split', 'card_known_as_of', 'person_stats_as_of', 'pre_race_known_as_of', 'identity_verified']
LABEL_COLUMNS = ['entry_id', 'race_id', 'finish_position', 'won']


class DatasetRefused(ValueError):
    pass


def number(value) -> float:
    try:
        v = float(str(value).replace(',', '').strip())
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def figure(value, scale: float = 1.0) -> float:
    """Past-performance figures: 0 means not recorded, 999 and above are sentinels."""
    v = number(value)
    return math.nan if not v > 0 or v >= 999 else v / scale


def distance_furlongs(distance_id, unit) -> float:
    """Card distance codes: furlong and mile units are hundredths of a furlong; yards are converted."""
    v = number(distance_id)
    if not v > 0:
        return math.nan
    unit = str(unit or '').upper()
    return v / 220.0 if unit == 'Y' else v / 100.0 if unit in ('F', 'M') else math.nan


def morning_line(text) -> float:
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*[/-]\s*(\d+(?:\.\d+)?)\s*', str(text or ''))
    if not match or float(match.group(2)) == 0:
        return math.nan
    return float(match.group(2)) / (float(match.group(1)) + float(match.group(2)))


def surname(name) -> str:
    parts = [p for p in re.sub(r'[^a-z ]', ' ', str(name or '').lower()).split() if p not in SURNAME_SUFFIXES]
    return parts[-1] if parts else ''


def card_surface(surface, course) -> str:
    """D, T or E for the card's surface. Course E is all-weather; a turf surface stays turf whichever course is used."""
    if str(course or '').upper() == 'E':
        return 'E'
    return 'T' if str(surface or '').upper() == 'T' else 'D'


def lifetime_record(summaries_json, today_surface: str) -> dict:
    """Lifetime starts and wins from the card's summaries. Only the non-overlapping surface codes are added up."""
    totals = {'past_starts': 0.0, 'past_wins': 0.0, 'surface_starts': 0.0, 'surface_wins': 0.0}
    try:
        rows = json.loads(summaries_json or '[]')
    except ValueError:
        return {k: math.nan for k in totals}
    for row in rows:
        code = row.get('Surface')
        if code not in SUMMARY_SURFACES:
            continue
        starts, wins = number(row.get('NumberOfStarts')), number(row.get('NumberOfWins'))
        if math.isnan(starts) or math.isnan(wins):
            continue
        totals['past_starts'] += starts
        totals['past_wins'] += wins
        if code == today_surface:
            totals['surface_starts'] += starts
            totals['surface_wins'] += wins
    return totals


def safe_rate(wins, starts) -> float:
    return wins / starts if starts and starts > 0 else math.nan


def line_features(lines: list[dict], card_known: str, race_date: str, today: date, furlongs: float, track: str) -> dict:
    """History from past-performance lines (newest first) that happened before the card existed and were seen by race day."""
    known = [x for x in lines if x['pp_date'] < card_known and x['first_seen_as_of'] <= race_date]
    if not known:
        return {'recent_lines_known': 0.0}
    finishes = [x['finish'] for x in known if x['finish'] > 0]
    speeds = [x['speed'] for x in known if not math.isnan(x['speed'])]
    last = known[0]
    near = [x for x in known if not math.isnan(x['furlongs']) and not math.isnan(furlongs)
            and abs(x['furlongs'] - furlongs) <= DISTANCE_WINDOW]
    here = [x for x in known if x['pp_track'] == track]
    fraction = last['finish'] / last['starters'] if last['finish'] > 0 and last['starters'] > 0 else math.nan
    return {'recent_lines_known': float(len(known)),
            'days_since_last': float((today - date.fromisoformat(last['pp_date'])).days),
            'last_finish': float(last['finish']) if last['finish'] > 0 else math.nan,
            'avg_finish_last_3': float(np.mean(finishes[:3])) if finishes else math.nan,
            'last_speed': last['speed'], 'avg_speed_last_3': float(np.mean(speeds[:3])) if speeds else math.nan,
            'best_speed_last_5': float(max(speeds[:5])) if speeds else math.nan, 'last_class_rating': last['class_rating'],
            'last_finish_fraction': fraction, 'distance_starts': float(len(near)),
            'distance_win_pct': safe_rate(sum(x['finish'] == 1 for x in near), len(near)),
            'track_starts': float(len(here)), 'track_win_pct': safe_rate(sum(x['finish'] == 1 for x in here), len(here))}


def work_features(works: list[tuple], card_known: str, race_date: str, today: date) -> dict:
    """Published workouts (newest first) dated before the card and seen by race day."""
    known = [w for w in works if w[0] < card_known and w[1] <= race_date]
    if not known:
        return {'works_last_30d': 0.0}
    days = [(today - date.fromisoformat(w[0])).days for w in known]
    rank, group = known[0][2], known[0][3]
    return {'works_last_30d': float(sum(d <= 30 for d in days)), 'days_since_last_work': float(days[0]),
            'last_work_rank_pct': rank / group if rank > 0 and group > 0 else math.nan}


def person_ids(frame: pd.DataFrame, id_col: str, name_col: str) -> set[str]:
    """IDs that carry two or more surnames on the cards: unknown until reviewed."""
    pairs = frame[[id_col, name_col]].drop_duplicates()
    seen = defaultdict(set)
    for pid, name in pairs.itertuples(index=False):
        if pid not in PLACEHOLDER_IDS and surname(name):
            seen[pid].add(surname(name))
    return {pid for pid, names in seen.items() if len(names) > 1}


class PersonStats:
    """Cumulative starts and wins by ID, advanced one whole date at a time: a date's results count only after that date."""

    def __init__(self, results: pd.DataFrame, id_col: str, excluded: set[str]):
        self.excluded = excluded
        self.by_date = defaultdict(list)
        for d, pid, won in results[['race_date', id_col, 'won']].itertuples(index=False):
            if pid not in PLACEHOLDER_IDS and pid not in excluded:
                self.by_date[d].append((pid, won))
        self.dates = sorted(self.by_date)
        self.position = 0
        self.starts, self.wins = defaultdict(int), defaultdict(int)
        self.last_date = ''

    def advance_to(self, race_date: str) -> None:
        while self.position < len(self.dates) and self.dates[self.position] < race_date:
            day = self.dates[self.position]
            for pid, won in self.by_date[day]:
                self.starts[pid] += 1
                self.wins[pid] += won
            self.last_date = day
            self.position += 1

    def lookup(self, pid: str) -> tuple[float, float]:
        if pid in PLACEHOLDER_IDS or pid in self.excluded:
            return math.nan, math.nan
        starts = self.starts.get(pid, 0)
        return float(starts), safe_rate(self.wins.get(pid, 0), starts)


def assign_split(race_date: str) -> str:
    for name, (first, last) in SPLIT_BOUNDARIES.items():
        if first <= race_date <= last:
            return name
    raise DatasetRefused(f'race date {race_date} is outside the Equibase split boundaries')


def read_card_timestamps(path: Path) -> dict[str, str]:
    """card_key -> file date, kept only when the file was last written before race day."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {'card_key', 'card_date', 'file_ts'} - set(frame.columns)
    if missing:
        raise DatasetRefused(f'card timestamp file lacks {sorted(missing)}')
    frame['file_date'] = frame['file_ts'].str[:10]
    return dict(zip(frame.loc[frame['file_date'] < frame['card_date'], 'card_key'],
                    frame.loc[frame['file_date'] < frame['card_date'], 'file_date']))


def build_equibase(db_path: Path, tiers_path: Path, timestamps_path: Path, log=print) -> dict:
    """Rows, labels, runner display data, exclusions and counts. The target race's outcome is read only for the labels and
    for later dates' person statistics, and never reaches this race's features."""
    tiers = pd.read_csv(tiers_path, dtype=str, keep_default_na=False)
    tier_of = dict(zip(tiers['race_key'], tiers['tier']))
    known_as_of = read_card_timestamps(timestamps_path)
    with closing(ad._ro(db_path)) as conn:
        races = pd.read_sql_query('''SELECT r.race_key, r.track_code, r.race_date, r.race_number, p.card_key, p.surface AS card_surface,
                  p.course_type, p.distance_id, p.distance_unit, p.race_type, p.purse_usd, p.max_claim_price, r.distance_furlongs AS chart_furlongs
                  FROM results_races r LEFT JOIN pp_races p ON p.race_key = r.race_key''', conn)
        chart = pd.read_sql_query('''SELECT e.race_key, e.entry_key, e.horse, e.program_number, e.finish_position, e.registration_id,
                  e.original_row_json, COALESCE(l.status, '') AS link_status
                  FROM results_entries e LEFT JOIN horse_entry_links l
                    ON l.source_table = 'results_entries' AND l.race_key = e.race_key AND l.entry_key = e.entry_key
                  WHERE e.runner_status = 'STARTER' ''', conn)
        card = pd.read_sql_query('''SELECT race_key, program_number, registration_id, foaling_year, sex, post_position, weight, equipment,
                  medication, scratch_indicator, claim_price, morning_line_odds, apprentice_allowance, todays_class_rating,
                  jockey_id, jockey, trainer_id, trainer, summaries_json FROM pp_starters''', conn)
        lines = pd.read_sql_query('''SELECT registration_id, pp_track, pp_date, first_seen_as_of, distance_id, distance_unit, number_of_starters,
                  official_finish, speed_figure, class_rating FROM pp_lines WHERE official_indicator = 'Y' ORDER BY registration_id, pp_date DESC''', conn)
        works = pd.read_sql_query('''SELECT registration_id, work_date, first_seen_as_of, ranking, ranking_group FROM pp_workouts
                  ORDER BY registration_id, work_date DESC''', conn)
    for col in ('registration_id', 'jockey_id', 'trainer_id'):
        card[col] = card[col].fillna('').astype(str).str.strip()
    chart['registration_id'] = chart['registration_id'].fillna('').astype(str).str.strip()
    parsed = [json.loads(j) for j in chart['original_row_json']]
    chart['identity_source'] = [p.get('identity_source', '') for p in parsed]
    chart['chart_jockey_id'] = [str(p.get('jockey_key', '')).strip() for p in parsed]
    chart['chart_trainer_id'] = [str(p.get('trainer_key', '')).strip() for p in parsed]
    chart = chart.drop(columns='original_row_json')
    chart['won'] = (chart['finish_position'] == 1).astype(int)
    log(f'loaded {len(races)} chart races, {len(chart)} starters, {len(lines)} lines, {len(works)} workouts')

    exclusions = []
    winners = chart.groupby('race_key')['won'].sum().to_dict()
    starters = chart.groupby('race_key').size().to_dict()
    eligible = []
    for r in races.itertuples(index=False):
        tier = tier_of.get(r.race_key, 'NO_TIER')
        reason = ('LABEL_TIER_' + tier if tier not in ELIGIBLE_TIERS else
                  'NO_CARD' if not r.card_key or r.card_key != r.card_key else
                  'CARD_TIME_NOT_PROVEN' if r.card_key not in known_as_of else
                  'NOT_ONE_WINNER' if winners.get(r.race_key, 0) != 1 else
                  'FEWER_THAN_TWO_STARTERS' if starters.get(r.race_key, 0) < 2 else '')
        if reason:
            exclusions.append({'race_id': r.race_key, 'race_date': r.race_date, 'track': r.track_code, 'reason': reason,
                               'starters': int(starters.get(r.race_key, 0))})
        else:
            eligible.append(r)
    eligible.sort(key=lambda r: (r.race_date, r.race_key))
    log(f'{len(eligible)} eligible races, {len(exclusions)} excluded')

    line_map = defaultdict(list)
    for x in lines.itertuples(index=False):
        line_map[x.registration_id].append({'pp_track': x.pp_track, 'pp_date': x.pp_date, 'first_seen_as_of': x.first_seen_as_of,
                                            'furlongs': distance_furlongs(x.distance_id, x.distance_unit), 'finish': int(number(x.official_finish) or 0),
                                            'starters': number(x.number_of_starters) or 0, 'speed': figure(x.speed_figure, 10.0),
                                            'class_rating': figure(x.class_rating)})
    work_map = defaultdict(list)
    for w in works.itertuples(index=False):
        work_map[w.registration_id].append((w.work_date, w.first_seen_as_of, number(w.ranking) or 0, number(w.ranking_group) or 0))
    del lines, works

    # Results by person, for earlier dates only. The review tier is left out; dead heats still count as wins for both horses.
    review = {k for k, t in tier_of.items() if t == 'EXCLUDE_REVIEW'}
    dates = dict(zip(races['race_key'], races['race_date']))
    results = chart[~chart['race_key'].isin(review)].assign(race_date=lambda f: f['race_key'].map(dates))
    bad_jockeys, bad_trainers = person_ids(card, 'jockey_id', 'jockey'), person_ids(card, 'trainer_id', 'trainer')
    jockeys = PersonStats(results, 'chart_jockey_id', bad_jockeys)
    trainers = PersonStats(results, 'chart_trainer_id', bad_trainers)

    cards_by_race = {k: g for k, g in card.groupby('race_key', sort=False)}
    charts_by_race = {k: g for k, g in chart.groupby('race_key', sort=False)}
    rows, label_rows, runner_rows = [], [], []
    counts = {'unverified_identity_rows': 0, 'no_card_row_rows': 0}
    for r in eligible:
        jockeys.advance_to(r.race_date)
        trainers.advance_to(r.race_date)
        race_card = cards_by_race.get(r.race_key)
        race_chart = charts_by_race[r.race_key]
        card_rows = {} if race_card is None else {x.registration_id: x for x in race_card.itertuples(index=False) if x.registration_id}
        if race_card is None:
            field_size = math.nan
        else:
            field_size = float(race_card['scratch_indicator'].fillna('').isin(['', 'N']).sum())
        reg_counts = race_chart['registration_id'].value_counts().to_dict()
        today = date.fromisoformat(r.race_date)
        surface = card_surface(r.card_surface, r.course_type)
        furlongs = distance_furlongs(r.distance_id, r.distance_unit)
        race_type = str(r.race_type or '').upper()
        card_known = known_as_of[r.card_key]
        person_as_of = max(jockeys.last_date, trainers.last_date)
        split = assign_split(r.race_date)
        for e in race_chart.itertuples(index=False):
            reg = e.registration_id
            verified = bool(reg and e.identity_source in VERIFIED_IDENTITY_SOURCES and e.link_status == 'LINKED'
                            and reg_counts.get(reg, 0) == 1 and reg in card_rows)
            row = {'entry_id': f'{r.race_key}#{e.entry_key}', 'source': 'equibase_2023', 'race_id': r.race_key, 'race_date': r.race_date,
                   'track': r.track_code, 'race_number': int(r.race_number), 'program_number': str(e.program_number or ''),
                   'horse_key': f'REG:{reg}' if verified else f'SRC:EQB:{r.race_key}:{e.entry_key}', 'split': split,
                   'card_known_as_of': card_known, 'person_stats_as_of': person_as_of,
                   'pre_race_known_as_of': max(card_known, person_as_of), 'identity_verified': int(verified),
                   'distance_furlongs': furlongs, 'field_size': field_size, 'is_dirt': float(surface == 'D'),
                   'is_turf': float(surface == 'T'), 'is_synthetic': float(surface == 'E'), 'history_known': float(verified),
                   'source_is_equibase': 1.0, 'log_purse': math.log1p(number(r.purse_usd)) if number(r.purse_usd) >= 0 else math.nan,
                   'is_claiming': float('CL' in race_type or race_type == 'MCL'), 'is_maiden': float(race_type in ('MSW', 'MCL', 'MDN', 'MOC')),
                   'is_stakes': float(race_type in ('STK', 'HCP', 'FUT', 'DBY', 'INV')), 'is_allowance': float(race_type in ('ALW', 'AOC', 'SOC', 'OCL'))}
            if verified:
                c = card_rows[reg]
                row['jockey_key'], row['trainer_key'] = c.jockey_id, c.trainer_id
                record = lifetime_record(c.summaries_json, surface)
                implied = morning_line(c.morning_line_odds)
                claim = number(c.claim_price)
                jock, train = jockeys.lookup(c.jockey_id), trainers.lookup(c.trainer_id)
                sex, equipment, medication = str(c.sex or '').upper(), str(c.equipment or '').upper(), str(c.medication or '').upper()
                row.update({'post_position': number(c.post_position), 'horse_age': today.year - c.foaling_year if c.foaling_year else math.nan,
                            'actual_weight': number(c.weight), 'past_starts': record['past_starts'], 'past_wins': record['past_wins'],
                            'career_win_pct': safe_rate(record['past_wins'], record['past_starts']), 'surface_starts': record['surface_starts'],
                            'surface_win_pct': safe_rate(record['surface_wins'], record['surface_starts']),
                            'jockey_starts': jock[0], 'jockey_win_pct': jock[1], 'trainer_starts': train[0], 'trainer_win_pct': train[1],
                            'morning_line_implied': implied, 'ml_known': float(not math.isnan(implied)),
                            'class_rating_today': figure(c.todays_class_rating), 'apprentice_allowance': number(c.apprentice_allowance),
                            'log_claim_price': math.log1p(claim) if claim > 0 else math.nan, 'is_female': float(sex in ('F', 'M')),
                            'is_intact_male': float(sex in ('C', 'H', 'R')), 'blinkers': float('B' in equipment), 'lasix': float('L' in medication),
                            'first_time_starter': float(record['past_starts'] == 0)})
                row.update(line_features(line_map.get(reg, []), card_known, r.race_date, today, furlongs, r.track_code))
                row.update(work_features(work_map.get(reg, []), card_known, r.race_date, today))
            else:
                counts['unverified_identity_rows'] += 1
                counts['no_card_row_rows'] += int(not (reg and reg in card_rows))
                row['jockey_key'], row['trainer_key'] = '', ''
            rows.append(row)
            label_rows.append({'entry_id': row['entry_id'], 'race_id': r.race_key, 'finish_position': int(e.finish_position), 'won': int(e.won)})
            runner_rows.append({'entry_id': row['entry_id'], 'runner_name': e.horse})
    features = pd.DataFrame(rows)
    for col in EQUIBASE_FEATURES + COMMON_FEATURES:
        if col not in features:
            features[col] = math.nan
    exclusion_frame = pd.DataFrame(exclusions, columns=['race_id', 'race_date', 'track', 'reason', 'starters'])
    distance_check = races[races['distance_unit'].notna()].assign(
        card=lambda f: [distance_furlongs(a, b) for a, b in zip(f['distance_id'], f['distance_unit'])])
    agree = float(((distance_check['card'] - distance_check['chart_furlongs']).abs() <= 0.26).mean())
    return {'features': features, 'labels': pd.DataFrame(label_rows), 'runners': pd.DataFrame(runner_rows), 'exclusions': exclusion_frame,
            'counts': dict(counts, chart_races=int(len(races)), chart_starters=int(len(chart)), card_distance_agrees_with_chart=round(agree, 4),
                           jockey_ids_with_two_surnames=len(bad_jockeys), trainer_ids_with_two_surnames=len(bad_trainers))}


def load_hong_kong(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The frozen CC0 Hong Kong dataset, verified against its manifest, mapped to the common columns. Its own splits are kept."""
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, digest in manifest['files'].items():
        if ad.file_sha256(folder / name) != digest:
            raise DatasetRefused(f'{name} does not match the Hong Kong dataset manifest')
    if not all('CC0' in str(f.get('license', '')) for f in manifest['source']['source_files']):
        raise DatasetRefused('the Hong Kong dataset is not CC0')
    features = pd.read_csv(folder / 'features.csv', dtype={'program_number': str, 'entry_id': str})
    labels = pd.read_csv(folder / 'labels.csv', dtype={'entry_id': str})
    features['source'] = 'hk_cc0'
    features['identity_verified'] = features['history_known'].astype(int)
    features['source_is_equibase'] = 0.0
    # The source obscures calendar dates, so the row's known-as-of can only be expressed as "an earlier date in the data".
    features['card_known_as_of'] = features['person_stats_as_of'] = features['pre_race_known_as_of'] = 'EARLIER_SOURCE_DATE'
    keep = [c for c in ID_COLUMNS if c in features.columns] + COMMON_FEATURES
    return features[keep].copy(), labels[LABEL_COLUMNS].copy(), manifest


def quality_report(features: pd.DataFrame, labels: pd.DataFrame, feature_sets: dict) -> dict:
    """Recomputed checks, equivalent in intent to models/training_gate.py checks 4 and 7-9, per source."""
    checks = {}
    used = set().union(*feature_sets.values())

    def add(name, passed, detail):
        checks[name] = {'status': 'PASS' if passed else 'FAIL', 'detail': detail}
    leaked = sorted(used & FORBIDDEN_FEATURES)
    add('no_post_race_inputs', not leaked, f'post-race columns among inputs: {leaked}')
    add('unique_entries', features['entry_id'].is_unique and labels['entry_id'].is_unique, 'each starter appears once')
    add('labels_aligned', (features['entry_id'].values == labels['entry_id'].values).all(), 'feature and label rows align')
    per_race = labels.groupby('race_id')['won'].sum()
    add('one_winner_per_race', bool((per_race == 1).all()), f'{int((per_race != 1).sum())} races without exactly one winner')
    for source, rows in features.groupby('source'):
        by_date = rows.groupby('race_date')['split'].nunique()
        add(f'{source}:whole_date_splits', bool((by_date == 1).all()), 'no date spans two splits')
        order = rows.groupby('split')['race_date'].agg(['min', 'max'])
        add(f'{source}:chronological_splits', bool(order.loc['train', 'max'] < order.loc['validation', 'min']
                                                   and order.loc['validation', 'max'] < order.loc['test', 'min']),
            {k: [order.loc[k, 'min'], order.loc[k, 'max']] for k in order.index})
        share = float(rows['identity_verified'].mean())
        add(f'{source}:identity_share', share >= 0.90, f'{share:.4%} verified; {int((rows["identity_verified"] == 0).sum())} unresolved rows keep unknown history')
    eq = features[features['source'] == 'equibase_2023']
    if len(eq):
        late = int((eq['pre_race_known_as_of'] >= eq['race_date']).sum())
        add('equibase_2023:known_before_race', late == 0, f'{late} rows known on or after race day')
        verified = eq[eq['identity_verified'] == 1]
        coverage = float((verified['recent_lines_known'].fillna(0) > 0).mean()) if len(verified) else 0.0
        debut = float(verified['first_time_starter'].mean()) if len(verified) else 0.0
        add('equibase_2023:history_coverage', coverage + debut >= 0.85, f'{coverage:.2%} have a past-performance line; {debut:.2%} are debuts')
        add('equibase_2023:post_position_present', float(verified['post_position'].isna().mean()) <= 0.05, f'{verified["post_position"].isna().mean():.3%} missing')
        add('equibase_2023:morning_line_present', float(verified['morning_line_implied'].isna().mean()) <= 0.01, f'{verified["morning_line_implied"].isna().mean():.3%} missing')
        add('equibase_2023:distance_present', float(eq['distance_furlongs'].isna().mean()) == 0.0, f'{eq["distance_furlongs"].isna().mean():.3%} missing')
    return {'result': 'PASS' if all(c['status'] == 'PASS' for c in checks.values()) else 'FAIL', 'checks': checks}


def _describe(features: pd.DataFrame) -> dict:
    out = {}
    for (source, split), rows in features.groupby(['source', 'split']):
        out.setdefault(source, {})[split] = {'races': int(rows['race_id'].nunique()), 'runners': int(len(rows)),
                                             'first_date': rows['race_date'].min(), 'last_date': rows['race_date'].max()}
    return out


def write_dataset(equibase: dict, hk: tuple, out_root: Path, *, sources: dict, name: str = 'multisource_academic_dataset_v1') -> Path:
    out_root = ad.check_output_location(out_root)
    hk_features, hk_labels, hk_manifest = hk
    features = pd.concat([equibase['features'], hk_features], ignore_index=True, sort=False)
    labels = pd.concat([equibase['labels'], hk_labels], ignore_index=True, sort=False)
    feature_sets = {'equibase_full': COMMON_FEATURES[:-1] + EQUIBASE_FEATURES, 'combined_common': list(COMMON_FEATURES)}
    columns = ID_COLUMNS + list(dict.fromkeys(COMMON_FEATURES + EQUIBASE_FEATURES))
    features = features[columns]
    report = quality_report(features, labels, feature_sets)
    payload = {'features.csv': features.to_csv(index=False, lineterminator='\n', float_format='%.6g').encode('utf-8'),
               'labels.csv': labels.to_csv(index=False, lineterminator='\n').encode('utf-8'),
               'runners.csv': equibase['runners'].to_csv(index=False, lineterminator='\n').encode('utf-8'),
               'exclusions.csv': equibase['exclusions'].to_csv(index=False, lineterminator='\n').encode('utf-8')}
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
    build_id = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:12]
    target = out_root / f'{name}_{build_id}'
    if target.exists():
        raise DatasetRefused(f'{target} exists; datasets are never overwritten')
    target.mkdir(parents=True)
    for k, v in payload.items():
        (target / k).write_bytes(v)
    (target / 'quality_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    exclusions_by_reason = equibase['exclusions'].groupby('reason').agg(races=('race_id', 'size'), starters=('starters', 'sum')).reset_index().to_dict('records')
    manifest = {'builder': BUILDER, 'version': VERSION, 'build_id': build_id, 'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'status': 'ACADEMIC EXPERIMENT DATA; never redistributed; never a production training dataset',
                'files': digests, 'quality_report_sha256': ad.file_sha256(target / 'quality_report.json'), 'quality_result': report['result'],
                'sources': sources, 'hk_manifest_files': hk_manifest['files'], 'hk_source_files': hk_manifest['source']['source_files'],
                'feature_sets': feature_sets, 'feature_definitions': {k: FEATURE_DEFINITIONS[k] for k in columns if k in FEATURE_DEFINITIONS},
                'label_columns': LABEL_COLUMNS, 'id_columns': ID_COLUMNS, 'split_boundaries_equibase': SPLIT_BOUNDARIES, 'splits': _describe(features),
                'equibase_counts': equibase['counts'], 'equibase_exclusions_by_reason': exclusions_by_reason}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str), encoding='utf-8')
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--equibase-db', required=True, type=Path)
    ap.add_argument('--label-tiers', required=True, type=Path, help='CSV: race_key, tier, ...')
    ap.add_argument('--card-timestamps', required=True, type=Path, help='CSV: card_key, card_date, file_ts, ...')
    ap.add_argument('--hk-dataset', required=True, type=Path, help='a frozen dataset written by tools/academic_dataset_v1.py')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    equibase = build_equibase(a.equibase_db, a.label_tiers, a.card_timestamps)
    hk = load_hong_kong(a.hk_dataset)
    sources = {'equibase_db_sha256': ad.file_sha256(a.equibase_db), 'label_tiers_sha256': ad.file_sha256(a.label_tiers),
               'card_timestamps_sha256': ad.file_sha256(a.card_timestamps), 'hk_dataset': a.hk_dataset.name}
    print(f'DONE {write_dataset(equibase, hk, a.out, sources=sources)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
