"""Build a local, development-only racing-form dataset. No training or scoring."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from itertools import islice, zip_longest
from pathlib import Path
from typing import NamedTuple

import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v2_form_development as dev

DEVELOPMENT_ROWS = 226_604
SPLIT_ROWS = {'train': 177_664, 'validation': 48_940}
EXPECTED_CARDS, EXPECTED_RACES = 3865, 30_984
FROZEN_MANIFEST = 'v2_feature_dataset_dfad371ab5b6'
PREFIX_COLUMNS = ('race_id', 'race_date', 'track', 'split', 'program_number')
OUTCOME_COLUMNS = ('race_id', 'program_number', 'chart_entry_id', 'finish_position', 'won')
FOLDS = (
    {'train': ['2023-01-01', '2023-04-30'], 'validation': ['2023-05-01', '2023-06-30']},
    {'train': ['2023-01-01', '2023-06-30'], 'validation': ['2023-07-01', '2023-08-31']},
    {'train': ['2023-01-01', '2023-08-31'], 'validation': ['2023-09-01', '2023-10-31']},
)

_worker_archive = None


class Starter(NamedTuple):
    entry_id: str
    program: str
    registration_id: str
    finish: int
    won: int
    verified: bool


def _open_archive(path):
    global _worker_archive
    _worker_archive = zipfile.ZipFile(path)


def _replay_card(task):
    key, eligible, receipt = task
    return next(dev._replay({key: eligible}, {key: receipt} if receipt else {}, _worker_archive, 'with_morning_line'))


def _manifest(dataset, freeze):
    meta = json.loads((freeze / 'FROZEN.json').read_text(encoding='utf-8'))
    digest = eq.file_sha256(dataset / 'manifest.json')
    if meta['dataset'] != FROZEN_MANIFEST or digest != meta['dataset_manifest_sha256']:
        raise form.FeatureRefused('expected the frozen V2.9 development inventory')
    return digest


def replay_to_file(dataset, freeze, database, archive, spool, workers):
    """Stage one immutable local replay so the outcome stage can be retried without rebuilding inputs."""
    from academic_dataset_v1 import check_output_location

    if workers < 1:
        raise form.FeatureRefused('worker count must be positive')
    check_output_location(spool.parent)
    digest = _manifest(dataset, freeze)
    cards = dev._eligibility(dataset, database, development_rows=DEVELOPMENT_ROWS)
    if (len(cards), sum(map(len, cards.values()))) != (EXPECTED_CARDS, EXPECTED_RACES):
        raise form.FeatureRefused('development inventory totals differ from the frozen January–October range')
    receipts = dev._receipts(database)
    tasks = [(key, cards[key], receipts.get(key)) for key in sorted(cards)]
    sources = {'dataset_manifest_sha256': digest, 'contract': form.CONTRACT,
               'extractor_sha256': eq.file_sha256(Path(form.__file__)), 'cards': len(cards), 'races': EXPECTED_RACES}
    with spool.open('x', encoding='utf-8', newline='\n') as output:
        output.write(json.dumps(sources) + '\n')
        with ProcessPoolExecutor(max_workers=workers, initializer=_open_archive, initargs=(archive,)) as pool:
            for start in range(0, len(tasks), 64):
                for record in pool.map(_replay_card, tasks[start:start + 64], chunksize=1):
                    output.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
                output.flush()
                print(f'Replayed {min(start + 64, len(tasks))}/{len(tasks)} cards', flush=True)
        output.write(json.dumps({'complete': True, 'cards': len(cards)}) + '\n')


def _frozen_starters(dataset):
    races = defaultdict(dict)
    splits = Counter()
    with (dataset / 'features.csv').open(newline='', encoding='utf-8') as inputs, \
            (dataset / 'labels.csv').open(newline='', encoding='utf-8') as outcomes:
        for row, label in islice(zip(csv.DictReader(inputs), csv.DictReader(outcomes)), DEVELOPMENT_ROWS):
            day = row['race_date']
            split = 'validation' if day >= dev.VALIDATION else 'train'
            race_id, entry_id = row['race_id'], row['entry_id']
            if not dev.START <= day <= dev.END or row['split'] != split or row['source'] != 'equibase_2023':
                raise form.FeatureRefused('starter prefix extends outside the development inventory')
            if (row['race_date'] != race_id.split(':')[1] or not entry_id.startswith(race_id + '#')
                    or (label['race_id'], label['entry_id']) != (race_id, entry_id)
                    or entry_id in races[race_id]):
                raise form.FeatureRefused('frozen development starters and labels do not align')
            reg = row['horse_key'].removeprefix('REG:') if row['horse_key'].startswith('REG:') else ''
            finish, won = int(label['finish_position']), int(label['won'])
            races[race_id][entry_id] = Starter(entry_id, row['program_number'].strip().upper(), reg, finish, won,
                                             row['identity_verified'] == '1' and bool(reg))
            splits[split] += 1
    if splits != SPLIT_ROWS or len(races) != EXPECTED_RACES:
        raise form.FeatureRefused('unexpected frozen development starter totals')
    return races


def _chart_starters(database, eligible):
    """Read exactly the eligible race keys, with a second SQL date guard before accessing entries."""
    charts = defaultdict(dict)
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA query_only = ON')
        race_ids = sorted(eligible)
        for offset in range(0, len(race_ids), 500):
            batch = race_ids[offset:offset + 500]
            params = ','.join('?' for _ in batch)
            query = f'''SELECT r.race_key, e.entry_key, e.program_number, e.registration_id, e.finish_position,
                               l.status, s.source_name
                        FROM results_races r CROSS JOIN results_entries e ON e.race_key = r.race_key
                        JOIN results_sources s ON s.source_sha256 = r.source_sha256
                        LEFT JOIN horse_entry_links l ON l.source_table = 'results_entries'
                             AND l.race_key = e.race_key AND l.entry_key = e.entry_key
                        WHERE r.race_key IN ({params}) AND r.race_date BETWEEN ? AND ?
                          AND e.runner_status = 'STARTER' '''
            for race, key, program, reg, finish, status, source in db.execute(query, (*batch, dev.START, dev.END)):
                entry_id = f'{race}#{key}'
                charts[race][entry_id] = Starter(entry_id, (program or '').strip().upper(), (reg or '').strip(),
                                                 finish, int(finish == 1),
                                                 status == 'LINKED' and source == eq.SOURCE_NAME and bool(reg))
    return charts


def _resolve_outcomes(printed_race, frozen, chart):
    """Keep a whole actual-starter group only when every runner maps to a verified active printed entry."""
    if len(frozen) < 2 or frozen.keys() != chart.keys():
        return [], 'starter_inventory_mismatch'
    if any(not starter.verified or not chart[key].verified for key, starter in frozen.items()):
        return [], 'unverified_starter_identity'
    if any(starter != chart[key] or starter.finish < 1 or starter.won != int(starter.finish == 1)
           for key, starter in frozen.items()):
        return [], 'frozen_chart_outcome_mismatch'
    if sum(s.won for s in frozen.values()) != 1:
        return [], 'non_unique_winner'
    printed = {r['registration_id']: r['program_number'] for r in printed_race['runners'] if r['registration_id']}
    ids = [s.registration_id for s in frozen.values()]
    if len(set(ids)) != len(ids):
        return [], 'duplicate_starter_registration'
    if any(reg not in printed for reg in ids):
        return [], 'starter_outside_active_printed_field'
    if any(printed[s.registration_id] != s.program for s in frozen.values()):
        return [], 'starter_program_mismatch'
    return [(printed[s.registration_id], s.entry_id, s.finish, s.won) for s in frozen.values()], None


def _groups(day, track):
    return (('all', '', ''), ('month', day[:7], ''), ('track', '', track), ('month_track', day[:7], track))


def _verify_parity(card, archive, receipt):
    blob, name = dev._snapshot(archive, *receipt)
    with_market = form.extract_xml(blob, name, 'with_morning_line')
    odds_free = form.extract_xml(blob, name, 'odds_free')
    poisoned, replacements = re.subn(rb'(<Odds>)[^<]*(</Odds>)', rb'\g<1>997/1\2', blob)
    if not replacements or form.extract_xml(poisoned, name, 'odds_free') != odds_free:
        raise form.FeatureRefused('odds-free extraction changed after mutating source odds')
    rows = 0
    for number, stored in card['races'].items():
        if stored != with_market['races'][int(number)]:
            raise form.FeatureRefused('live and replayed market features differ')
        expected = odds_free['races'][int(number)]['runners']
        projected = [runner | {'features': {col: runner['features'][col] for col in form.ODDS_FREE}}
                     for runner in stored['runners']]
        if projected != expected:
            raise form.FeatureRefused('live and replayed odds-free features differ')
        rows += len(expected)
    return rows


def _write_report(out, counts):
    fields = ('scope', 'month', 'track', *sorted({k for c in counts.values() for k in c}))
    with (out / 'coverage.csv').open('x', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fields, restval=0)
        writer.writeheader()
        for (scope, month, track), totals in sorted(counts.items()):
            writer.writerow(dict(scope=scope, month=month, track=track) | totals)


def _verify_feature_files(out, count):
    """Cross-check the serialized odds-free projection against the complete market file."""
    with (out / 'features_odds_free.csv').open(newline='', encoding='utf-8') as base, \
            (out / 'features_with_morning_line.csv').open(newline='', encoding='utf-8') as full:
        rows, market_rows = csv.reader(base), csv.reader(full)
        cols = PREFIX_COLUMNS + form.ODDS_FREE
        if tuple(next(rows)) != cols or tuple(next(market_rows)) != cols + form.MARKET:
            raise form.FeatureRefused('unexpected columns in the serialized feature files')
        seen = 0
        for row, market in zip_longest(rows, market_rows):
            if market is None or row != market[:len(cols)] or len(market) != len(cols) + len(form.MARKET):
                raise form.FeatureRefused('serialized feature configurations differ')
            seen += 1
        if seen != count:
            raise form.FeatureRefused('unexpected serialized feature row count')


def _distributions(out):
    import pandas as pd

    market = form.CONFIGS['with_morning_line']
    inputs = pd.read_csv(out / 'features_with_morning_line.csv', dtype={'program_number': str},
                         keep_default_na=False, na_values=[''])
    outcomes = pd.read_csv(out / 'outcomes.csv', usecols=['race_id', 'program_number'], dtype={'program_number': str})
    key = ['race_id', 'program_number']
    actual = inputs.merge(outcomes, on=key, how='inner', validate='one_to_one', sort=False)
    if actual.empty or len(actual) != len(outcomes):
        raise form.FeatureRefused('no complete training cohort or outcomes do not join to the feature rows')
    with (out / 'feature_distributions.csv').open('x', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['cohort', 'scope', 'month', 'track', 'feature', 'present', 'missing',
                         'min', 'p05', 'median', 'p95', 'mean', 'sample_stddev', 'max'])
        for cohort, frame in (('printed_active', inputs), ('verified_actual_starters', actual)):
            frame['month'] = frame['race_date'].str[:7]
            frame['all'] = ''
            for scope, columns in (('all', ['all']), ('month', ['month']), ('track', ['track']),
                                   ('month_track', ['month', 'track'])):
                grouped = frame.groupby(columns, sort=True)
                stats = grouped[list(market)].agg(['count', 'min', 'mean', 'std', 'max'])
                quantiles = grouped[list(market)].quantile([0.05, 0.5, 0.95]).unstack()
                if not quantiles.index.equals(stats.index):
                    raise form.FeatureRefused('distribution groups are inconsistent')
                rows = zip(stats.index, grouped.size(), stats.itertuples(index=False, name=None),
                           quantiles.itertuples(index=False, name=None), strict=True)
                for key, total, row, quantile in rows:
                    values = dict(zip(columns, key if isinstance(key, tuple) else (key,)))
                    for i, feature in enumerate(market):
                        n, low, mean, std, high = row[5 * i:5 * i + 5]
                        metrics = (low, *quantile[3 * i:3 * i + 3], mean, std, high)
                        writer.writerow([cohort, scope, values.get('month', ''), values.get('track', ''), feature,
                                         int(n), total - int(n), *['' if pd.isna(x) else x for x in metrics]])


def build(dataset, freeze, database, archive_path, spool, out):
    from academic_dataset_v1 import check_output_location

    out = check_output_location(out)
    source_manifest = _manifest(dataset, freeze)
    expected_source = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))['equibase_db_sha256']
    if eq.file_sha256(database) != expected_source:
        raise form.FeatureRefused('source database differs from the frozen manifest')
    starters = _frozen_starters(dataset)
    chart = _chart_starters(database, starters)
    expected_cards = {(day, track) for track, day, _ in (race.split(':') for race in starters)}
    extractor = eq.file_sha256(Path(form.__file__))
    receipts = dev._receipts(database)
    counts = defaultdict(Counter)
    reviewed, seen_cards, seen_races = {}, set(), set()
    with ExitStack() as stack:
        source = stack.enter_context(spool.open(encoding='utf-8'))
        header = json.loads(next(source))
        if header != {'dataset_manifest_sha256': source_manifest, 'contract': form.CONTRACT,
                      'extractor_sha256': extractor, 'cards': EXPECTED_CARDS, 'races': EXPECTED_RACES}:
            raise form.FeatureRefused('replay header does not match this build')
        archive = stack.enter_context(zipfile.ZipFile(archive_path))
        out.mkdir(parents=True, exist_ok=False)

        def table(name, columns):
            writer = csv.writer(stack.enter_context((out / name).open('x', newline='', encoding='utf-8')))
            writer.writerow(columns)
            return writer

        outputs = {name: table(f'features_{name}.csv', PREFIX_COLUMNS + cols) for name, cols in form.CONFIGS.items()}
        outcomes = table('outcomes.csv', OUTCOME_COLUMNS)
        exclusions = table('race_exclusions.csv', ('race_id', 'phase', 'reason'))
        listed_nonstarters = table('excluded_printed_entries.csv', ('race_id', 'program_number', 'printed_status'))
        complete = False
        for line in source:
            card = json.loads(line)
            if card.get('complete'):
                complete = card['cards'] == EXPECTED_CARDS and not source.readline()
                break
            day, track, split = (card[k] for k in ('date', 'track', 'split'))
            card_key = (day, track)
            if (card_key in seen_cards or card_key not in expected_cards
                    or split != ('validation' if day >= dev.VALIDATION else 'train')):
                raise form.FeatureRefused('unexpected or repeated development card')
            seen_cards.add(card_key)
            groups = [counts[k] for k in _groups(day, track)]
            for group in groups:
                group.update(cards=1)
            if day[:7] not in reviewed and card['races']:
                reviewed[day[:7]] = _verify_parity(card, archive, receipts[card_key])
            for phase, number_rows in (('feature', card['refused']), ('accepted', card['races'])):
                for number, race in number_rows.items():
                    race_id = f'{track}:{day}:{number}'
                    if race_id in seen_races or race_id not in starters:
                        raise form.FeatureRefused('unexpected or repeated development race')
                    seen_races.add(race_id)
                    event = Counter(eligible_races=1)
                    if phase == 'feature':
                        exclusions.writerow((race_id, phase, race))
                        event.update(feature_refused_races=1)
                        event[f'feature_refused_{race}'] += 1
                    else:
                        event.update(feature_races=1, active_printed_rows=len(race['runners']),
                                     excluded_printed_rows=len(race['excluded']))
                        for runner in race['runners']:
                            values = runner['features']
                            if tuple(values) != form.CONFIGS['with_morning_line']:
                                raise form.FeatureRefused('unexpected replay feature columns')
                            prefix = (race_id, day, track, split, runner['program_number'])
                            for config, cols in form.CONFIGS.items():
                                outputs[config].writerow((*prefix, *(values[k] for k in cols)))
                        for excluded in race['excluded']:
                            listed_nonstarters.writerow((race_id, excluded['program_number'], excluded['status']))
                            event[f'printed_status_{excluded["status"]}'] += 1
                        labels, reason = _resolve_outcomes(race, starters[race_id], chart.get(race_id, {}))
                        if reason:
                            exclusions.writerow((race_id, 'outcome', reason))
                            event.update(outcome_refused_races=1)
                            event[f'outcome_refused_{reason}'] += 1
                        else:
                            outcomes.writerows((race_id, *row) for row in labels)
                            event.update(objective_races=1, objective_rows=len(labels),
                                         active_rows_without_outcome_in_objective_races=len(race['runners']) - len(labels))
                    for group in groups:
                        group.update(event)
        expected_months = {day[:7] for day, _ in expected_cards}
        if not complete or seen_cards != expected_cards or seen_races != starters.keys() or reviewed.keys() != expected_months:
            raise form.FeatureRefused('incomplete replay or missing monthly parity evidence')
    _verify_feature_files(out, counts['all', '', '']['active_printed_rows'])
    _write_report(out, counts)
    _distributions(out)
    files = {p.name: eq.file_sha256(p) for p in sorted(out.iterdir())}
    report = {'status': 'prepared_for_review', 'contract': form.CONTRACT, 'configs': form.CONFIGS,
              'source_dataset_manifest_sha256': source_manifest, 'source_database_sha256': expected_source,
              'extractor_sha256': extractor, 'dataset_builder_sha256': eq.file_sha256(Path(__file__)),
              'replay_sha256': eq.file_sha256(spool), 'join_keys': ['race_id', 'program_number'],
              'objective': 'complete_verified_actual_starter_groups',
              'date_range': [dev.START, dev.END], 'folds': FOLDS, 'counts': dict(counts['all', '', '']),
              'parity_and_odds_invariance_sample_rows': reviewed, 'serialized_projection_verified': True, 'files': files}
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['counts'], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay', 'build'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--source-db', type=Path, required=True)
    parser.add_argument('--pp-archive', type=Path)
    parser.add_argument('--spool', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.stage == 'replay':
        if args.pp_archive is None:
            parser.error('replay requires --pp-archive')
        replay_to_file(args.dataset, args.freeze, args.source_db, args.pp_archive, args.spool, args.workers)
    else:
        if args.out is None or args.pp_archive is None:
            parser.error('build requires --out and --pp-archive')
        build(args.dataset, args.freeze, args.source_db, args.pp_archive, args.spool, args.out)


if __name__ == '__main__':
    main()
