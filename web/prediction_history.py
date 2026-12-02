"""Track immutable academic predictions against independently imported outcomes."""
from collections import defaultdict
import csv
from datetime import date, datetime, timezone
from functools import lru_cache
import json
import math
import re

import form_research as legacy
from track_registry import track_codes

MODE = {'prospective': 'Prospective', 'retrospective': 'Retrospective'}
UPCOMING_MODELS = {'with_morning_line': 'CatBoost 17', 'odds_free': 'CatBoost 14'}
FIELDS = legacy.FIELDS
STATUSES = {'Completed': 'pill-green', 'Pending': 'pill-amber', 'Ineligible': 'pill-red'}
METRICS = {'winner': 'Winner accuracy', 'top2': 'Top-2', 'top3': 'Top-3',
           'log_loss': 'Log loss', 'brier': 'Brier score'}
HASH = re.compile(r'[0-9a-f]{64}')
PROGRAM = re.compile(r'[1-9][0-9]{0,2}[A-Z]?')
RACE = re.compile(r'[A-Z0-9]{1,4}:\d{4}-\d{2}-\d{2}:[1-9]\d?')
XML = 'Equibase XML'
FILTER_KEYS = ('from_date', 'to_date', 'track', 'model', 'format', 'mode', 'field', 'race', 'status')


def filters(args):
    cleaned = {}
    for key in ('from_date', 'to_date'):
        raw = args.get(key, '')
        try:
            cleaned[key] = date.fromisoformat(raw).isoformat()
        except ValueError:
            cleaned[key] = ''
    track = args.get('track', '').strip()[:90]
    cleaned['track'] = track.upper() if re.fullmatch('[A-Za-z0-9]{1,4}', track) else track
    for key, values in (('model', legacy.MODELS | UPCOMING_MODELS), ('format', (XML, 'DRF PDF')), ('mode', MODE),
                        ('field', FIELDS), ('status', STATUSES)):
        value = args.get(key, '')
        cleaned[key] = value if value in values else ''
    race = args.get('race', '')
    cleaned['race'] = race if RACE.fullmatch(race) else ''
    return cleaned


def choices(records):
    tracks, races = set(), set()
    for saved in records:
        record = saved['record'] or {}
        if isinstance(record.get('race'), str) and RACE.fullmatch(record['race']) and record.get('track'):
            tracks.add(record['track'])
            races.add(record['race'])
    return {'tracks': sorted(tracks),
            'races': sorted(races, key=lambda race: (race.split(':')[1], race), reverse=True)}


@lru_cache(maxsize=2)
def _official_labels(path, digest, stamp):
    legacy._check_large(path, digest, stamp)
    labels = defaultdict(dict)
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            key = row['race_id']
            day = key.split(':')[1]
            if not '2023-01-01' <= day <= '2023-10-31':
                raise legacy.Refused('Outcome evidence is outside the admitted development dates.')
            program = row['program_number']
            if program in labels[key]:
                raise legacy.Refused('Duplicate program in pinned outcome evidence.')
            labels[key][program] = int(row['finish_position'])
    return labels


def official_labels(study):
    directory = study.base / 'datasets/v212c_form_dev_2023'
    manifest = json.loads(legacy._checked_bytes(directory / 'manifest.json', study.manifest['dataset_manifest_sha256']))
    path = directory / 'outcomes.csv'
    return _official_labels(path, manifest['files'][path.name], legacy._stamp(path))


def _probabilities(record, arm):
    roster = record['scored_programs']
    if (len(roster) < 2 or len(roster) != len(set(roster))
            or not all(PROGRAM.fullmatch(program) for program in roster)
            or not HASH.fullmatch(record['card_sha256'])
            or not HASH.fullmatch(record['artifacts'][arm]['input_sha256'])):
        raise ValueError('Prediction roster or input hashes are invalid.')
    rows = [row for row in record['rows'] if arm in row['scores']]
    if len(rows) != len(roster) or {row['program'] for row in rows} != set(roster):
        raise ValueError('Saved probabilities do not cover the full recorded roster.')
    probabilities = {row['program']: row['scores'][arm]['probability'] for row in rows}
    ranks = {row['program']: row['scores'][arm]['rank'] for row in rows}
    if (not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
            or not math.isclose(math.fsum(probabilities.values()), 1, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('Saved probabilities are invalid for the full recorded roster.')
    ordered = sorted(roster, key=lambda key: (-probabilities[key], legacy.program_key(key)))
    if any(ranks[key] != i for i, key in enumerate(ordered, 1)):
        raise ValueError('Saved ranking differs from the frozen tie order.')
    return probabilities, ranks


def calculate(probabilities, ranks, finishes):
    if probabilities.keys() != finishes.keys() or list(finishes.values()).count(1) != 1:
        raise ValueError('Metrics require the entire verified starter field and one winner.')
    winner = next(program for program, position in finishes.items() if position == 1)
    rank = ranks[winner]
    return {'winner': int(rank == 1), 'top2': int(rank <= 2), 'top3': int(rank <= 3),
            'log_loss': -math.log(max(1e-15, probabilities[winner])),
            'brier': sum((p - (program == winner)) ** 2 for program, p in probabilities.items())}


def evaluate_prospective(store, record, now=None):
    """Evaluate a sealed card against subsequently imported charts without editing its forecast."""
    now = now or datetime.now(timezone.utc)
    generated = datetime.fromisoformat(record['created_utc'])
    cutoff = datetime.fromisoformat(record['pre_race_cutoff'])
    results, completed, bins = {}, [], defaultdict(list)
    for race in record['races']:
        number = race['number']
        if race['blocked']:
            results[number] = {'status': 'Ineligible', 'reason': race['blocked']}
            continue
        results[number] = {'status': 'Pending', 'reason': 'Awaiting a separate official result chart.'}
        if now < cutoff:
            continue
        published = {row['program']: row['probability'] for row in race['rows']}
        try:
            chart = legacy.imported_result(
                store,
                {'track': record['track'], 'race_date': record['race_date'], 'number': number,
                 'rows': [{'program': row['program'], 'name': row['horse'], 'registration': None}
                          for row in race['rows']]},
                set(published), published_after=generated)
            if chart is None:
                continue
            finishes = {row['program']: row['finish'] for row in chart['rows']}
            mass = math.fsum(published[program] for program in finishes)
            if len(finishes) < 2 or mass <= 0:
                raise ValueError('Evaluation requires at least two reconciled actual starters.')
            probabilities = {program: published[program] / mass for program in finishes}
            ordered = sorted(finishes, key=lambda p: (-probabilities[p], legacy.program_key(p)))
            ranks = {p: i for i, p in enumerate(ordered, 1)}
            metrics = calculate(probabilities, ranks, finishes)
            names = {row['program']: row['horse'] for row in race['rows']}
            winner = next(program for program, finish in finishes.items() if finish == 1)
            results[number] = {'status': 'Completed', 'metrics': metrics, 'result_job': chart['job_id'],
                               'result_sha256': chart['sha256'], 'starters': len(finishes),
                               'predicted': ordered[0], 'winner': winner,
                               'predicted_name': names[ordered[0]], 'winner_name': names[winner]}
            completed.append(metrics)
            for program, p in probabilities.items():
                bins[min(9, int(p * 10))].append((p, int(finishes[program] == 1)))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            results[number] = {'status': 'Ineligible', 'reason': str(exc)}
    calibration = [{'bin': index, 'runners': len(values),
                    'mean_predicted': sum(p for p, _ in values) / len(values),
                    'observed': sum(won for _, won in values) / len(values)}
                   for index, values in sorted(bins.items())]
    summary = {key: sum(row[key] for row in completed) / len(completed) for key in METRICS} if completed else None
    return {'races': results, 'summary': summary, 'calibration': calibration,
            'ece': sum(b['runners'] * abs(b['mean_predicted'] - b['observed']) for b in calibration)
                   / sum(b['runners'] for b in calibration) if calibration else None}


def _outcome(store, record, study, load_labels):
    try:
        result = legacy.imported_result(store, record, set(record['scored_programs']))
    except legacy.Refused as exc:
        return {'status': 'Ineligible', 'reason': str(exc)}
    if result is None:
        return {'status': 'Pending', 'reason': 'Awaiting separately imported race results.'}
    outcomes = {row['program']: row['finish'] for row in result['rows']}
    linked = {'result_job': result['job_id'], 'result_sha256': result['sha256']}
    try:
        expected = load_labels(study).get(record['race'])
    except (OSError, KeyError, TypeError, ValueError):
        return linked | {'status': 'Pending', 'reason': 'Pinned outcome evidence is unavailable.'}
    if expected != outcomes:
        return linked | {'status': 'Ineligible',
                         'reason': 'Imported results differ from the complete admitted starter outcomes.'}
    return linked | {'status': 'Completed', 'reason': 'Separate import matches the pinned verified chart outcomes.',
                     'finishes': outcomes}


def history(records, store, criteria, study=None, load_labels=official_labels, *, saved_records=None):
    study = study or legacy.Research()
    rows, seen = [], set()
    buckets = defaultdict(list)
    selected_tracks = set(track_codes(criteria['track'])) if criteria['track'] else set()
    show_unidentified = (criteria['status'] in ('', 'Ineligible')
                         and not any(criteria[key] for key in FILTER_KEYS if key != 'status'))
    for saved in records.history() if saved_records is None else saved_records:
        record = saved['record']
        required = {'race', 'track', 'race_date', 'field', 'version', 'card_sha256', 'models'}
        if (not record or not required.issubset(record) or record['field'] not in FIELDS
                or record['version'] != legacy.FREEZE or not isinstance(record['models'], list)
                or not record['models'] or any(arm not in legacy.MODELS for arm in record['models'])):
            if show_unidentified:
                rows.append({'id': saved['id'], 'created': saved['created'], 'status': 'Ineligible',
                             'reason': 'Saved prediction failed its integrity check.'})
            continue
        # Schema 1 can only be saved by the historical archived-XML route.
        mode = record.get('evaluation_mode', 'retrospective')
        fmt = record.get('document_format', XML)
        if (criteria['track'] and record['track'] not in selected_tracks
                or criteria['format'] and criteria['format'] != fmt
                or criteria['mode'] and criteria['mode'] != mode
                or criteria['field'] and criteria['field'] != record['field']
                or criteria['race'] and criteria['race'] != record['race']
                or criteria['from_date'] and record['race_date'] < criteria['from_date']
                or criteria['to_date'] and record['race_date'] > criteria['to_date']):
            continue
        arms = [arm for arm in record['models'] if not criteria['model'] or criteria['model'] == arm]
        outcome = None
        for arm in arms:
            row = {key: record[key] for key in ('race', 'track', 'race_date', 'field', 'version', 'card_sha256')}
            row.update(id=saved['id'], created=saved['created'], arm=arm, mode=mode, format=fmt)
            try:
                if mode != 'retrospective' or fmt != XML:
                    raise ValueError('This record has no approved prospective or PDF scoring provenance.')
                probabilities, ranks = _probabilities(record, arm)
                row['input_sha256'] = record['artifacts'][arm]['input_sha256']
                if outcome is None:
                    outcome = _outcome(store, record, study, load_labels)
                row.update({key: value for key, value in outcome.items() if key != 'finishes'})
                if outcome['status'] == 'Completed':
                    row['metrics'] = calculate(probabilities, ranks, outcome['finishes'])
                    key = (mode, fmt, record['field'], record['version'], arm)
                    race_key = (*key, record['race'])
                    if race_key not in seen:
                        seen.add(race_key)
                        buckets[key].append(row['metrics'])
            except (ValueError, TypeError, KeyError) as exc:
                row.update(status='Ineligible', reason=str(exc) if isinstance(exc, ValueError)
                           else 'Saved model inputs are incomplete.')
            if not criteria['status'] or criteria['status'] == row['status']:
                rows.append(row)
    if criteria['status'] in ('Pending', 'Ineligible'):
        buckets.clear()
    summary = [{'mode': mode, 'format': fmt, 'field': field, 'version': version, 'arm': arm,
                'races': len(values), 'metrics': {key: sum(row[key] for row in values) / len(values) for key in METRICS}}
               for (mode, fmt, field, version, arm), values in sorted(buckets.items())]
    return list(reversed(rows)), summary

def prospective_history(saved_records, store, criteria, *, now=None):
    """Return race-level views from sealed daily reports for the shared history page."""
    if criteria['mode'] == 'retrospective' or criteria['field'] not in ('', 'printed'):
        return [], []
    rows, buckets, seen = [], defaultdict(list), set()
    allowed_tracks = set(track_codes(criteria['track'])) if criteria['track'] else None
    for saved in saved_records:
        record = saved['record']
        if not record:
            continue
        day, track, arm = record['race_date'], record['track'], record['arm']
        fmt = record['document_format']
        if ((allowed_tracks is not None and track not in allowed_tracks)
                or (criteria['model'] and arm != criteria['model'])
                or (criteria['format'] and fmt != criteria['format'])
                or (criteria['from_date'] and day < criteria['from_date'])
                or (criteria['to_date'] and day > criteria['to_date'])):
            continue
        results = evaluate_prospective(store, record, now)['races']
        for number, outcome in results.items():
            race = f'{track}:{day}:{number}'
            if ((criteria['race'] and criteria['race'] != race)
                    or (criteria['status'] and criteria['status'] != outcome['status'])):
                continue
            version = record['model_version']
            rows.append({'id': saved['id'], 'created': saved['created'], 'mode': 'prospective', 'arm': arm,
                         'format': fmt, 'field': 'printed', 'version': version, 'race': race,
                         'race_number': number, 'track': track, 'race_date': day} | outcome)
            key = (fmt, version, arm, race)
            if outcome['status'] == 'Completed' and key not in seen:
                seen.add(key)
                buckets[fmt, version, arm].append(outcome['metrics'])
    groups = [{'mode': 'prospective', 'format': fmt, 'field': 'printed', 'version': version,
               'arm': arm, 'races': len(values),
               'metrics': {key: sum(row[key] for row in values) / len(values) for key in METRICS}}
              for (fmt, version, arm), values in sorted(buckets.items())]
    return list(reversed(rows)), groups
