"""Source-neutral, card-time racing-form features for local academic research."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from fractions import Fraction
import json
import math
from pathlib import PurePosixPath
import re
from typing import NamedTuple

import equibase_dataset_v1 as eq
from racing_form_features_v1 import (
    MARKET, OUTCOME_TAGS, PROGRAM, FeatureRefused, _implied_odds, _mean, _number,
    _percentile, _positive_integer, _trend,
)

CONTRACT = 'shared-printed-racing-form-v1'
ODDS_FREE = (
    'distance_furlongs', 'log_purse', 'horse_age', 'is_female', 'actual_weight',
    'printed_field_size', 'days_since_last_printed_line', 'printed_lines_last90',
    'last_printed_finish_score', 'mean_printed_finish_score_last3', 'printed_finish_trend_last3',
    'printed_top3_rate_last5', 'near_distance_lines_last5', 'near_distance_mean_printed_finish_last5',
    'days_since_last_workout', 'workout_days_last30', 'printed_form_rank_pct',
    'weight_vs_printed_field_mean', 'printed_field_form_known_share',
)
CONFIGS = {'odds_free': ODDS_FREE, 'with_morning_line': ODDS_FREE + MARKET}
SEX_CODES = {'F', 'M', 'C', 'H', 'R', 'G'}
DRF_DISTANCE = re.compile(r'(?:about )?(\d+)(?: (\d+/[1-9]\d*))?\s*(f|mi)')
DISTANCE_FRACTIONS = str.maketrans({'½': ' 1/2', '¼': ' 1/4', '¾': ' 3/4'})


class Line(NamedTuple):
    day: date
    track: str
    race: int
    finish: int | None
    size: int | None
    distance: float | None


class Runner(NamedTuple):
    program: str
    age: int | None
    sex: str
    weight: int | None
    odds: str
    lines: list[Line]
    workouts: list[date | None]


def _day(raw):
    try:
        return date.fromisoformat(eq._date(raw))
    except (eq.DatasetRefused, ValueError):
        return None


def _xml_distance(node):
    value = eq.furlongs(eq._t(node, 'Distance/DistanceId'), eq._t(node, 'Distance/DistanceUnit/Value'))
    return value if value is not None and value > 0 else None


def _xml_runner(entry, today):
    t = eq._t
    lines = []
    for past in entry.findall('PastPerformance'):
        day, track, race = _day(t(past, 'RaceDate')), t(past, 'Track/TrackID'), _positive_integer(t(past, 'RaceNumber'))
        if not day or day >= today or not track or not race:
            continue
        finishes = {_positive_integer(t(call, 'Position')) for call in past.findall('Start/PointOfCall')
                    if t(call, 'PointOfCall') == 'F' and t(call, 'PointOfCallPrint') == 'Y'}
        finish = finishes.pop() if len(finishes) == 1 else None
        lines.append(Line(day, track.upper(), race, finish, _positive_integer(t(past, 'NumberOfStarters')),
                          _xml_distance(past)))
    birth = _positive_integer(t(entry, 'Horse/YearOfBirth'))
    return Runner(t(entry, 'ProgramNumber').upper(), today.year - birth if birth else None,
                  t(entry, 'Horse/Sex/Value'), _positive_integer(t(entry, 'WeightCarried')), t(entry, 'Odds'),
                  lines, [_day(t(work, 'Date')) for work in entry.findall('Workout')])


def _pdf_distance(raw):
    match = DRF_DISTANCE.fullmatch((raw or '').translate(DISTANCE_FRACTIONS))
    if not match:
        return None
    whole, fraction, unit = match.groups()
    amount = int(whole) + (Fraction(fraction) if fraction else 0)
    return float(amount * (8 if unit == 'mi' else 1)) if amount > 0 else None


def _pdf_runner(entry, today):
    lines = []
    for past in entry['pp_lines']:
        day, track = _day(past['past_date']), past['past_track']
        race = _positive_integer(past['past_race_number'])
        if not day or day >= today or not track or not race:
            continue
        detail = json.loads(past['detail_json'])
        finish = (_positive_integer(past['official_finish'])
                  if detail.get('finish_source') == 'printed running-line finish (DRF)' else None)
        lines.append(Line(day, track.upper(), race, finish, _positive_integer(detail.get('printed_field_size')),
                          _pdf_distance(past.get('distance_text'))))
    return Runner((entry.get('program_number') or '').upper(), entry['extra'].get('age_printed'),
                  entry.get('sex') or '', _positive_integer(entry.get('weight_lbs')),
                  entry.get('morning_line') or '', lines, [_day(work['work_date']) for work in entry['workouts']])


def _finish_score(line):
    if line.size and line.size >= 2 and line.finish and line.finish <= line.size:
        return 1 - (line.finish - 1) / (line.size - 1)
    return None


def _window_count(ages, cutoff):
    # A visible observation beyond the cutoff establishes that the printed list crossed it.
    return sum(age <= cutoff for age in ages) if ages and max(ages) > cutoff else None


def _history(runner, today, distance):
    versions = defaultdict(set)
    for line in runner.lines:
        versions[line.day, line.track, line.race].add(line)
    history = [next(iter(versions[key])) for key in sorted(versions, reverse=True) if len(versions[key]) == 1]
    ages = [(today - line.day).days for line in history]
    workouts = {(today - day).days for day in runner.workouts if day and day < today}
    recent = history[:5]
    scores = [_finish_score(line) for line in recent]
    # Do not order two historical lines on the same date by an arbitrary track/race key.
    dates = Counter(line.day for line in history)
    first = scores[0] if recent and dates[recent[0].day] == 1 else None
    three_clear = len(history) <= 3 or history[2].day != history[3].day
    three = scores[:3] if three_clear else []
    trend = _trend(three) if all(dates[line.day] == 1 for line in recent[:3]) else None
    comparable = [line for line in recent if line.distance is not None]
    five_clear = len(history) <= 5 or history[4].day != history[5].day
    near = [line for line in comparable if distance is not None and abs(line.distance - distance) <= 0.5]
    return {
        'days_since_last_printed_line': ages[0] if ages else None,
        'printed_lines_last90': _window_count(ages, 90),
        'last_printed_finish_score': first,
        'mean_printed_finish_score_last3': _mean(three),
        'printed_finish_trend_last3': trend,
        'printed_top3_rate_last5': (_mean(int(line.finish <= 3) for line, score in zip(recent, scores)
                                         if score is not None) if five_clear else None),
        'near_distance_lines_last5': len(near) if five_clear and distance is not None and comparable else None,
        'near_distance_mean_printed_finish_last5': _mean(map(_finish_score, near)) if five_clear else None,
        'days_since_last_workout': min(workouts, default=None),
        'workout_days_last30': _window_count(workouts, 30),
    }


def _race(runners, today, distance, purse, config):
    programs = [runner.program for runner in runners]
    if (len(programs) < 2 or not all(PROGRAM.fullmatch(p) for p in programs)
            or len(set(programs)) != len(programs)):
        raise FeatureRefused('missing, duplicate or unsupported printed programs')
    rows = []
    for runner in runners:
        rows.append(dict(distance_furlongs=distance, log_purse=math.log1p(purse) if purse and purse > 0 else None,
                         horse_age=runner.age if runner.age and runner.age > 0 else None,
                         is_female=int(runner.sex in {'F', 'M'}) if runner.sex in SEX_CODES else None,
                         actual_weight=runner.weight, **_history(runner, today, distance)))
    weights = [row['actual_weight'] for row in rows if row['actual_weight'] is not None]
    forms = [row['mean_printed_finish_score_last3'] for row in rows
             if row['mean_printed_finish_score_last3'] is not None]
    weight_mean = _mean(weights)
    market = [_implied_odds(runner.odds) for runner in runners] if config == 'with_morning_line' else []
    market_known = [value for value in market if value is not None]
    market_complete = len(market_known) == len(rows)
    market_total = sum(market_known)
    for i, row in enumerate(rows):
        weight = row['actual_weight']
        row.update(printed_field_size=len(rows),
                   printed_form_rank_pct=_percentile(row['mean_printed_finish_score_last3'], forms),
                   weight_vs_printed_field_mean=weight - weight_mean if weight is not None and len(weights) > 1 else None,
                   printed_field_form_known_share=len(forms) / len(rows))
        if market:
            implied = market[i]
            row.update(morning_line_implied=implied, morning_line_missing=int(implied is None),
                       morning_line_share=implied / market_total if market_complete else None,
                       morning_line_rank_pct=_percentile(implied, market_known) if market_complete else None,
                       field_morning_line_known_share=len(market_known) / len(rows))
    return [{'program_number': p, 'features': {key: row[key] for key in CONFIGS[config]}}
            for p, row in zip(programs, rows)]


def _card(data, provider, track, today, races, config):
    accepted, refused = {}, {}
    for number, rows, distance, purse in races:
        try:
            accepted[number] = _race(rows, today, distance, purse, config)
        except FeatureRefused as exc:
            refused[number] = str(exc)
    return {'contract': CONTRACT, 'config': config, 'provider': provider, 'track': track,
            'race_date': today.isoformat(), 'source_sha256': eq.sha256(data), 'field_scope': 'published_programs',
            'races': accepted, 'refused': refused}


def extract_xml(data: bytes, filename: str, config: str = 'odds_free') -> dict:
    """Extract Equibase SIMD pre-race XML using source-local starter sections."""
    name = PurePosixPath(filename.replace('\\', '/')).name
    if config not in CONFIGS or not name.lower().endswith('.xml') or not data or len(data) > eq.MAX_XML_BYTES:
        raise FeatureRefused('expected one Equibase PP XML card and a supported configuration')
    try:
        root = eq.parse_xml(data, name)
    except eq.DatasetRefused as exc:
        raise FeatureRefused(str(exc)) from exc
    t = eq._t
    track, today = t(root, 'Track/TrackID').upper(), _day(t(root, 'RaceDate'))
    match = eq.PP_RE.fullmatch(name)
    if root.tag != 'EntryRaceCard' or not track or not today:
        raise FeatureRefused('expected an Equibase pre-race card with a track and date')
    if match and (match[1] != today.strftime('%Y%m%d') or match[2].upper() != track):
        raise FeatureRefused('XML file name does not match the card track/date')
    races = root.findall('Race')
    numbers = [_positive_integer(t(race, 'RaceNumber')) for race in races]
    if (t(root, 'CompleteIndicator') != 'Y' or _positive_integer(t(root, 'NumberOfRaces')) != len(races)
            or None in numbers or len(set(numbers)) != len(numbers)):
        raise FeatureRefused('incomplete or ambiguous XML card')
    if any(node.tag.casefold() in OUTCOME_TAGS
           for parent in (root, *races, *root.findall('Race/Starters')) for node in parent):
        raise FeatureRefused('target-race outcome fields are outside the shared feature contract')
    projected = ((number, [_xml_runner(e, today) for e in race.findall('Starters')],
                  _xml_distance(race), _number(t(race, 'PurseUSA'))) for number, race in zip(numbers, races))
    return _card(data, 'EQUIBASE', track, today, projected, config)


def extract_pdf(data: bytes, config: str = 'odds_free') -> dict:
    """Extract positioned DRF Paddock text via the Studio parser."""
    import pymupdf
    import drf_paddock_pdf_v1 as paddock
    from drf_pp_adapter_v1 import DrfError

    if config not in CONFIGS or not data.startswith(b'%PDF-'):
        raise FeatureRefused('expected a DRF text PDF and a supported configuration')
    try:
        with pymupdf.open(stream=data, filetype='pdf') as document:
            if not document.page_count or not paddock.matches(document[0]):
                raise FeatureRefused('only positioned DRF Paddock text PDFs are supported')
            parsed = paddock.parse(document)
    except (pymupdf.FileDataError, DrfError) as exc:
        raise FeatureRefused(str(exc)) from exc
    today = date.fromisoformat(parsed['race_date'])
    numbers = [race['race_number'] for race in parsed['races']]
    if len(numbers) != len(set(numbers)):
        raise FeatureRefused('ambiguous PDF race numbers')
    projected = ((race['race_number'], [_pdf_runner(e, today) for e in race['entries']],
                  race['distance_furlongs'], race['purse_usd']) for race in parsed['races'])
    return _card(data, 'DRF', parsed['track'], today, projected, config) | {'import_warnings': parsed['warnings']}
