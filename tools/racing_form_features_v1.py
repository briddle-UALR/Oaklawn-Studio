"""V2.12B card-time feature contract for Equibase SIMD past-performance XML."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import PurePosixPath
from statistics import fmean, pstdev
from typing import NamedTuple

import equibase_dataset_v1 as eq

CONTRACT = 'equibase-pp-card-v1'
ODDS_FREE = (
    'distance_furlongs', 'log_purse', 'horse_age', 'is_female', 'actual_weight',
    'surface_dirt', 'surface_turf', 'surface_synthetic', 'field_size', 'post_position', 'post_rank_pct',
    'days_since_last', 'days_since_last_missing', 'printed_starts_last90',
    'last_finish_score', 'mean_finish_score_last3', 'finish_score_trend_last3', 'top3_rate_last5',
    'last_speed', 'mean_speed_last3', 'best_speed_last5', 'speed_std_last5', 'speed_trend_last3', 'last_speed_missing',
    'same_surface_starts_last5', 'same_surface_mean_finish_last5',
    'near_distance_starts_last5', 'near_distance_mean_finish_last5',
    'days_since_last_workout', 'workout_days_last30', 'workout_missing',
    'speed_rank_pct', 'speed_vs_field_mean', 'form_rank_pct', 'weight_vs_field_mean',
    'field_speed_known_share', 'field_form_known_share',
)
MARKET = ('morning_line_implied', 'morning_line_missing', 'morning_line_share', 'morning_line_rank_pct',
          'field_morning_line_known_share')
CONFIGS = {'odds_free': ODDS_FREE, 'with_morning_line': ODDS_FREE + MARKET}
ACTIVE = {'', 'N'}
EXCLUDED = {'A', 'M', 'S'}
PROGRAM = re.compile(r'[1-9][0-9]{0,2}[A-Z]?')
FRACTIONAL_ODDS = re.compile(r'(\d+(?:\.\d+)?)\s*[/-]\s*(\d+(?:\.\d+)?)')
OUTCOME_TAGS = {'result', 'results', 'start', 'officialfinish', 'finishposition', 'finalodds', 'winodds',
                'won', 'iswinner', 'payoff'}


class FeatureRefused(ValueError):
    """A source is outside the supported feature contract."""


class PastLine(NamedTuple):
    day: date
    finish: float | None
    top3: int | None
    speed: float | None
    surface: str | None
    distance: float | None


def _positive_integer(value):
    text = str(value or '').strip()
    if re.fullmatch(r'[0-9]{1,6}', text) and int(text) > 0:
        return int(text)
    return None


def _number(value):
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def _surface(record):
    if record['course_type'] == 'E' or record['surface'] == 'E':
        return 'E'
    return record['surface'] if record['surface'] in {'D', 'T'} else None


def _distance(record):
    raw = record['distance_id']
    if not _positive_integer(raw):
        return None
    return eq.furlongs(raw, record['distance_unit'])


def _values(values):
    return [x for x in values if x is not None]


def _mean(values):
    known = _values(values)
    return fmean(known) if known else None


def _trend(values):
    known = _values(values)
    return known[0] - known[-1] if len(known) >= 2 else None


def _past_lines(lines, today):
    """Project only supported fields. Omit ambiguous duplicate starts and count exact duplicates once."""
    versions = defaultdict(set)
    for line in lines:
        day = date.fromisoformat(line['pp_date'])
        rn = line['pp_race_number']
        if day >= today or line['official_indicator'] != 'Y' or not line['pp_track'] or rn < 1:
            continue
        size = _positive_integer(line['number_of_starters'])
        pos = _positive_integer(line['official_finish'])
        valid_finish = size is not None and size >= 2 and pos is not None and pos <= size
        speed = _number(line['speed_figure'])
        versions[day, line['pp_track'], rn].add((
            1 - (pos - 1) / (size - 1) if valid_finish else None,
            int(pos <= 3) if valid_finish else None,
            speed if speed is not None and 0 < speed < 999 else None,
            _surface(line), _distance(line),
        ))
    return [PastLine(key[0], *next(iter(versions[key]))) for key in sorted(versions, reverse=True) if len(versions[key]) == 1]


def _condition_history(recent, attr, match):
    comparable = [line for line in recent if getattr(line, attr) is not None]
    if match is None or not comparable:
        return None, None
    selected = [line for line in comparable if match(getattr(line, attr))]
    return len(selected), _mean(line.finish for line in selected)


def _history_features(lines, workouts, today, surface, distance):
    history = _past_lines(lines, today)
    recent = history[:5]
    finishes = [line.finish for line in recent]
    speeds = [line.speed for line in recent]
    valid_speeds = _values(speeds)
    layoff = (today - recent[0].day).days if recent else None
    starts_90 = sum((today - line.day).days <= 90 for line in history) if recent else None
    same_count, same_mean = _condition_history(
        recent, 'surface', (lambda value: value == surface) if surface is not None else None)
    near_count, near_mean = _condition_history(
        recent, 'distance', (lambda value: abs(value - distance) <= 0.5) if distance is not None else None)
    work_days = {date.fromisoformat(work['work_date']) for work in workouts}
    work_ages = [(today - day).days for day in work_days if day < today]
    return {
        'days_since_last': layoff, 'days_since_last_missing': int(layoff is None), 'printed_starts_last90': starts_90,
        'last_finish_score': finishes[0] if finishes else None, 'mean_finish_score_last3': _mean(finishes[:3]),
        'finish_score_trend_last3': _trend(finishes[:3]), 'top3_rate_last5': _mean(line.top3 for line in recent),
        'last_speed': speeds[0] if speeds else None, 'mean_speed_last3': _mean(speeds[:3]),
        'best_speed_last5': max(valid_speeds, default=None),
        'speed_std_last5': pstdev(valid_speeds) if len(valid_speeds) >= 3 else None,
        'speed_trend_last3': _trend(speeds[:3]), 'last_speed_missing': int(not speeds or speeds[0] is None),
        'same_surface_starts_last5': same_count, 'same_surface_mean_finish_last5': same_mean,
        'near_distance_starts_last5': near_count, 'near_distance_mean_finish_last5': near_mean,
        'days_since_last_workout': min(work_ages, default=None),
        'workout_days_last30': sum(age <= 30 for age in work_ages) if work_ages else None,
        'workout_missing': int(not work_ages),
    }


def _implied_odds(text):
    match = FRACTIONAL_ODDS.fullmatch(text)
    if not match:
        return None
    numerator, denominator = map(float, match.groups())
    total = numerator + denominator
    return denominator / total if numerator > 0 and denominator > 0 and math.isfinite(total) else None


def _percentile(value, field):
    """Best is 1. Ties use the midpoint between the tied positions."""
    if value is None or len(field) < 2:
        return None
    return (sum(x < value for x in field) + (field.count(value) - 1) / 2) / (len(field) - 1)


def _field_features(rows, with_market):
    n = len(rows)
    posts = _values([r['post_position'] for r in rows])
    all_posts = sorted(posts) if len(set(posts)) == n else []
    speeds = _values([r['mean_speed_last3'] for r in rows])
    forms = _values([r['mean_finish_score_last3'] for r in rows])
    weights = _values([r['actual_weight'] for r in rows])
    speed_mean, weight_mean = _mean(speeds), _mean(weights)
    market = _values([r['morning_line_implied'] for r in rows]) if with_market else []
    for row in rows:
        speed, weight = row['mean_speed_last3'], row['actual_weight']
        row.update(
            field_size=n,
            post_rank_pct=all_posts.index(row['post_position']) / (n - 1) if all_posts else None,
            speed_rank_pct=_percentile(speed, speeds),
            speed_vs_field_mean=speed - speed_mean if speed is not None and len(speeds) > 1 else None,
            form_rank_pct=_percentile(row['mean_finish_score_last3'], forms),
            weight_vs_field_mean=weight - weight_mean if weight is not None and len(weights) > 1 else None,
            field_speed_known_share=len(speeds) / n,
            field_form_known_share=len(forms) / n,
        )
        if with_market:
            implied = row['morning_line_implied']
            row.update(morning_line_missing=int(implied is None),
                       morning_line_share=implied / sum(market) if len(market) == n else None,
                       morning_line_rank_pct=_percentile(implied, market) if len(market) == n else None,
                       field_morning_line_known_share=len(market) / n)


def _race_features(race, entries, today, shared_ids, lines, workouts, config):
    if race['breed'] != 'TB':
        raise FeatureRefused('unsupported_breed')
    if _positive_integer(race['number_of_runners']) != len(entries):
        raise FeatureRefused('declared_field_count_mismatch')
    programs = [entry['program_number'].upper() for entry in entries]
    if not all(PROGRAM.fullmatch(p) for p in programs) or len(set(programs)) != len(programs):
        raise FeatureRefused('missing_or_duplicate_program')
    ids = [entry['registration_id'] for entry in entries if entry['registration_id']]
    if len(ids) != len(set(ids)) or any(not entry['horse_name'] for entry in entries):
        raise FeatureRefused('ambiguous_runner_identity')
    codes = [entry['scratch_indicator'].upper() for entry in entries]
    if set(codes) - ACTIVE - EXCLUDED:
        raise FeatureRefused('unknown_field_status')
    active = [entry for entry, code in zip(entries, codes) if code in ACTIVE]
    if len(active) < 2:
        raise FeatureRefused('fewer_than_two_active_entries')
    surface, distance = _surface(race), _distance(race)
    if distance is None:
        raise FeatureRefused('unsupported_race_distance')
    purse = _number(race['purse_usd'])
    with_market = config == 'with_morning_line'
    features = []
    for e in active:
        yob, reg, sex = e['foaling_year'], e['registration_id'], e['sex']
        age = today.year - yob if yob else None
        weight = _positive_integer(e['weight'])
        row = dict(distance_furlongs=distance, log_purse=math.log1p(purse) if purse is not None and purse > 0 else None,
                   horse_age=age if age is not None and age > 0 else None,
                   is_female=int(sex in {'F', 'M'}) if sex in {'F', 'M', 'C', 'H', 'R', 'G'} else None,
                   actual_weight=weight,
                   post_position=_positive_integer(e['post_position']),
                   **{f'surface_{label}': int(surface == code) if surface is not None else None
                      for label, code in (('dirt', 'D'), ('turf', 'T'), ('synthetic', 'E'))})
        row.update(_history_features(lines.get(reg, ()) if reg not in shared_ids else (),
                                     workouts.get(reg, ()) if reg not in shared_ids else (), today, surface, distance))
        if with_market:
            row['morning_line_implied'] = _implied_odds(e['morning_line_odds'])
        features.append(row)
    _field_features(features, with_market)
    return {
        'declared_entries': len(entries),
        'excluded': [{'program_number': p, 'status': code} for p, code in zip(programs, codes) if code in EXCLUDED],
        'runners': [
            {'program_number': e['program_number'].upper(), 'registration_id': e['registration_id'] or None,
             'features': {key: row[key] for key in CONFIGS[config]}}
            for e, row in zip(active, features)
        ],
    }


def extract_xml(data: bytes, filename: str, config: str = 'odds_free') -> dict:
    """Return ordered card features and refusal reasons for races outside the contract.

    Both development replay and prospective use call this entry point with the original XML.
    Missing numeric values are None. Only explicit card-time entry status determines the field.
    """
    if config not in CONFIGS:
        raise FeatureRefused('unknown feature configuration')
    name = PurePosixPath(filename.replace('\\', '/')).name
    if not name.lower().endswith('.xml') or not data or len(data) > eq.MAX_XML_BYTES:
        raise FeatureRefused('expected one supported Equibase PP XML card')
    try:
        root = eq.parse_xml(data, name)
        if root.tag != 'EntryRaceCard':
            raise eq.DatasetRefused('unsupported card root')
        if not eq.PP_RE.fullmatch(name):
            track = eq._t(root, 'Track/TrackID').upper()
            day = eq._date(eq._t(root, 'RaceDate'))
            name = f'SIMD{day.replace("-", "")}{track}_USA.xml'
    except (eq.DatasetRefused, ValueError) as exc:
        raise FeatureRefused('expected a valid Equibase PP XML card with a consistent track and date') from exc
    if any(node.tag.casefold() in OUTCOME_TAGS
           for parent in (root, *root.findall('Race'), *root.findall('Race/Starters')) for node in parent):
        raise FeatureRefused('target_race_outcome_fields')
    del root
    try:
        card = eq.parse_pp_card(data, name)
    except (eq.DatasetRefused, ValueError) as exc:
        raise FeatureRefused('expected a valid Equibase PP XML card with a consistent track and date') from exc
    numbers = [_positive_integer(r['race_number']) for r in card['races']]
    if (card['complete'] != 'Y' or _positive_integer(card['number_of_races']) != len(numbers)
            or None in numbers or len(numbers) != len(set(numbers))):
        raise FeatureRefused('incomplete_or_ambiguous_card')

    entries, lines, workouts = defaultdict(list), defaultdict(list), defaultdict(list)
    for entry in card['starters']:
        entries[_positive_integer(entry['race_number'])].append(entry)
    counts = Counter(e['registration_id'] for e in card['starters'] if e['registration_id'])
    shared_ids = {reg for reg, n in counts.items() if n > 1}
    for line in card['lines']:
        lines[line['registration_id']].append(line)
    for work in card['workouts']:
        workouts[work['registration_id']].append(work)

    today = date.fromisoformat(card['card_date'])
    accepted, refused = {}, {}
    for number, race in zip(numbers, card['races']):
        try:
            accepted[number] = _race_features(race, entries[number], today, shared_ids, lines, workouts, config)
        except FeatureRefused as exc:
            refused[number] = str(exc)
    return {'contract': CONTRACT, 'config': config, 'track': card['track'], 'race_date': card['card_date'],
            'races': accepted, 'refused': refused}
