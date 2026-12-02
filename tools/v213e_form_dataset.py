"""Prepare the shared-form January–October academic dataset without fitting."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import islice
import json
import math
from pathlib import Path
import re
import shutil
import zipfile

import pandas as pd

from academic_dataset_v1 import check_output_location
import equibase_dataset_v1 as eq
import shared_racing_form_v1 as shared
import v212_academic_admission as prior
from v2_form_dataset import FOLDS, PREFIX_COLUMNS
from v2_form_development import START, END, VALIDATION, _receipts, _same_track, _snapshot
from v213d_shared_form_coverage import _card_batches, _check_anchors

FEATURES = {config: f'features_{config}.csv' for config in shared.CONFIGS}
KEYS = ['race_id', 'program_number']
EXPECTED = (3855, 30301, 251746, 244039)
_archive = None


def _open_archive(path):
    global _archive
    _archive = zipfile.ZipFile(path)


def _projection(races):
    return {race: [{'program_number': row['program_number'],
                    'features': {key: row['features'][key] for key in shared.ODDS_FREE}} for row in rows]
            for race, rows in races.items()}


def _verify_field(runners):
    values = [row['features'] for row in runners]
    n = len(values)
    weights = [row['weight_vs_printed_field_mean'] for row in values if row['actual_weight'] is not None]
    market = [row['morning_line_implied'] for row in values if row['morning_line_implied'] is not None]
    shares = [row['morning_line_share'] for row in values if row['morning_line_share'] is not None]
    form_coverage = sum(row['mean_printed_finish_score_last3'] is not None for row in values) / n
    if (any(row['printed_field_size'] != n or row['printed_field_form_known_share'] != form_coverage
            or row['field_morning_line_known_share'] != len(market) / n for row in values)
            or len(weights) > 1 and (None in weights or not math.isclose(sum(weights), 0, abs_tol=1e-9))
            or (len(shares) != n or not math.isclose(sum(shares), 1, abs_tol=1e-12) if len(market) == n else shares)):
        raise ValueError('shared features violate published-field invariants')


def _extract(task):
    (day, track), receipt, races, parity = task
    blob, name = _snapshot(_archive, *receipt)
    card = shared.extract_xml(blob, name, 'with_morning_line')
    if card['race_date'] != day or not _same_track(card['track'], track):
        raise ValueError('archived XML differs from the expected development card')
    if parity:
        free = shared.extract_xml(blob, name)
        changed, count = re.subn(rb'(<Odds>)[^<]*(</Odds>)', rb'\g<1>997/1\2', blob)
        if not count or free['races'] != _projection(card['races']) or shared.extract_xml(changed, name)['races'] != free['races']:
            raise ValueError('shared odds-free parity or odds invariance failed')
    output, matched = [], 0
    for race, prior_rows in races:
        runners = card['races'][race]
        by_program = {runner['program_number']: runner['features'] for runner in runners}
        programs = {row['program_number'] for row in prior_rows}
        if len(programs) != len(prior_rows) or not programs <= by_program.keys():
            raise ValueError('shared race lacks programs from the pinned published field')
        _verify_field(runners)
        for row in prior_rows:
            _check_anchors(by_program[row['program_number']], row)
        matched += len(programs)
        for program, features in by_program.items():
            prefix = (f'{track}:{day}:{race}', day, track, 'validation' if day >= VALIDATION else 'train', program)
            output.append(prefix + tuple(features[key] for key in shared.CONFIGS['with_morning_line']))
    return len(races), matched, output


def _tasks(features, receipts):
    seen = set()
    for key, receipt, races in _card_batches(features, receipts):
        month = key[0][:7]
        yield key, receipt, races, month not in seen
        seen.add(month)


def _write_features(output, source, archive, database, workers):
    prefix = len(PREFIX_COLUMNS)
    counts = Counter()
    with ((output / FEATURES['odds_free']).open('x', newline='', encoding='utf-8') as free,
          (output / FEATURES['with_morning_line']).open('x', newline='', encoding='utf-8') as market,
          ProcessPoolExecutor(max_workers=workers, initializer=_open_archive, initargs=(archive,)) as pool):
        free_writer, market_writer = csv.writer(free), csv.writer(market)
        free_writer.writerow(PREFIX_COLUMNS + shared.ODDS_FREE)
        market_writer.writerow(PREFIX_COLUMNS + shared.CONFIGS['with_morning_line'])
        tasks = _tasks(source, _receipts(database))
        while batch := list(islice(tasks, 4 * workers)):
            for races, matched, rows in pool.map(_extract, batch):
                counts.update(cards=1, races=races, published_rows=len(rows), matched_prior_rows=matched)
                market_writer.writerows(rows)
                free_writer.writerows(row[:prefix + len(shared.ODDS_FREE)] for row in rows)
            if counts['cards'] % 256 == 0:
                print(f'Validated {counts["cards"]}/{EXPECTED[0]} archived cards', flush=True)
    return dict(counts)


def validate(output):
    market, free = (pd.read_csv(output / FEATURES[config], dtype={'program_number': str}, keep_default_na=False,
                                na_values=['']) for config in ('with_morning_line', 'odds_free'))
    labels = pd.read_csv(output / 'outcomes.csv', dtype={'program_number': str})
    if (tuple(market) != PREFIX_COLUMNS + shared.CONFIGS['with_morning_line']
            or tuple(free) != PREFIX_COLUMNS + shared.ODDS_FREE or not free.equals(market[list(free.columns)])
            or market.duplicated(KEYS).any() or not market.race_date.between(START, END).all()
            or not market.race_id.str.split(':').str[1].eq(market.race_date).all()
            or not market.race_id.str.split(':').str[0].eq(market.track).all()
            or not market.split.eq(market.race_date.ge(VALIDATION).map({True: 'validation', False: 'train'})).all()):
        raise ValueError('serialized dataset violates the shared feature or date contract')
    objective = market.merge(labels, on=KEYS, how='inner', validate='one_to_one')
    if (tuple(labels) != prior.prepared.OUTCOME_COLUMNS or len(objective) != len(labels)
            or not objective.won.isin([0, 1]).all() or not objective.finish_position.ge(1).all()
            or not objective.won.eq(objective.finish_position.eq(1).astype(int)).all()):
        raise ValueError('verified outcome groups do not join to the shared printed field')
    races = objective.groupby('race_id', sort=False)
    if races.size().min() < 2 or not races.won.sum().eq(1).all():
        raise ValueError('a verified starter race has an invalid group or winner')
    complete_odds = objective.morning_line_implied.between(0, 1, inclusive='neither')
    common = objective[complete_odds.groupby(objective.race_id).transform('all')].copy()
    common['_program'] = common.program_number.str.extract(r'^(\d+)', expand=False).astype(int)
    common = common.sort_values(['race_date', 'race_id', '_program', 'program_number']).drop(columns='_program')
    common.reset_index(drop=True, inplace=True)
    cols = list(shared.CONFIGS['with_morning_line'])
    summary = {'published_rows': len(market), 'published_races': market.race_id.nunique(),
               'starter_rows': len(objective), 'starter_races': objective.race_id.nunique(),
               'common_rows': len(common), 'common_races': common.race_id.nunique(),
               'missing_counts': {name: data[cols].isna().sum().to_dict()
                                  for name, data in [('published', market), ('verified_starters', objective),
                                                     ('common', common)]}}
    return common, summary


def prepare(source, freeze, upstream, database, replay, archive, output, workers):
    # Reuse the pinned source admission to independently verify the complete chart starter groups.
    upstream_admission = prior.admit(source, freeze, upstream, database, replay, archive)
    output = check_output_location(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = _write_features(output, source / FEATURES['with_morning_line'], archive, database, workers)
    if tuple(counts[key] for key in ('cards', 'races', 'published_rows', 'matched_prior_rows')) != EXPECTED:
        raise ValueError('shared replay totals differ from the verified V2.13D inventory')
    shutil.copyfile(source / 'outcomes.csv', output / 'outcomes.csv')
    common, summary = validate(output)
    old = upstream_admission._frame
    if not common[KEYS + ['won']].equals(old[KEYS + ['won']]):
        raise ValueError('common starter cohort differs from the pinned V2.12 cohort')
    meta = {'status': 'prepared_for_dataset_specific_academic_admission', 'contract': shared.CONTRACT,
            'scope': 'local_inactive_academic_equibase_only', 'field_scope': 'published_programs',
            'labels': 'pinned_complete_verified_equibase_chart_starter_groups',
            'source_admission': upstream_admission.evidence, 'date_range': [START, END], 'folds': FOLDS,
            'configs': shared.CONFIGS, 'replay_counts': counts, 'validation': summary,
            'shared_extractor_sha256': eq.file_sha256(Path(shared.__file__)),
            'builder_sha256': eq.file_sha256(Path(__file__)),
            'files': {name: eq.file_sha256(output / name) for name in (*FEATURES.values(), 'outcomes.csv')}}
    (output / 'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Prepared {len(common)} objective rows across {summary["common_races"]} common races', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'freeze', 'upstream', 'database', 'replay', 'archive', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == '__main__':
    main()
