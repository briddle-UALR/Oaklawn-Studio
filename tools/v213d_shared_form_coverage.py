"""Check shared card features against pinned local development data and DRF PDFs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import groupby, islice
import json
import math
from pathlib import Path
import zipfile

import equibase_dataset_v1 as eq
import shared_racing_form_v1 as shared
from v212_academic_admission import MANIFEST_SHA256, OWNER_RECORD, OWNER_RECORD_SHA256
from v2_form_development import START, END, _receipts, _same_track, _snapshot

CONFIG = 'with_morning_line'
ANCHORS = ('distance_furlongs', 'log_purse', 'horse_age', 'is_female', 'actual_weight', 'morning_line_implied')


class Coverage:
    def __init__(self):
        self.races = self.runners = 0
        self.present = Counter()
        self.complete = Counter()

    def add(self, runners):
        self.races += 1
        self.runners += len(runners)
        for runner in runners:
            row = runner['features']
            self.present.update(key for key, value in row.items() if value is not None)
            self.complete.update(config for config, cols in shared.CONFIGS.items()
                                 if all(row[key] is not None for key in cols))

    def summary(self):
        return {'races': self.races, 'runners': self.runners,
                'present': {key: self.present[key] for key in shared.CONFIGS[CONFIG]},
                'complete_runners': {key: self.complete[key] for key in shared.CONFIGS}}

    def merge(self, other):
        self.races += other.races
        self.runners += other.runners
        self.present.update(other.present)
        self.complete.update(other.complete)


def _verify(path, expected):
    if eq.file_sha256(path) != expected:
        raise shared.FeatureRefused(f'development integrity check failed for {path.name}')


def _race_key(row):
    track, day, race = row['race_id'].split(':')
    expected_split = 'validation' if day >= '2023-09-01' else 'train'
    if (track != row['track'] or day != row['race_date'] or not START <= day <= END
            or row['split'] != expected_split):
        raise shared.FeatureRefused('race is outside the verified development split')
    return day, track, int(race)


def _check_anchors(actual, saved):
    for key in ANCHORS:
        expected = float(saved[key]) if saved[key] else None
        observed = actual[key]
        if observed is None or expected is None:
            matches = observed is expected
        else:
            matches = math.isclose(observed, expected, rel_tol=1e-10, abs_tol=1e-12)
        if not matches:
            raise shared.FeatureRefused(f'development parity failed for {saved["race_id"]} on {key}')


def _verify_card(archive, key, receipt, race_groups):
    day, track = key
    blob, name = _snapshot(archive, *receipt)
    card = shared.extract_xml(blob, name, CONFIG)
    if card['race_date'] != day or not _same_track(card['track'], track):
        raise shared.FeatureRefused('development XML and inventory card identities differ')
    coverage = Coverage()
    matched = 0
    for race, saved_rows in race_groups:
        if race not in card['races']:
            raise shared.FeatureRefused(f'missing development race {day}/{track}/{race}')
        runners = card['races'][race]
        by_program = {runner['program_number']: runner['features'] for runner in runners}
        programs = set()
        for saved in saved_rows:
            program = saved['program_number']
            if program in programs or program not in by_program:
                raise shared.FeatureRefused('duplicate or missing development program')
            programs.add(program)
            _check_anchors(by_program[program], saved)
        matched += len(programs)
        coverage.add(runners)
    return coverage, matched


def _verify_batch(pp_archive, batch):
    coverage, months = Coverage(), Counter()
    matched = 0
    with zipfile.ZipFile(pp_archive) as archive:
        for key, receipt, races in batch:
            card, count = _verify_card(archive, key, receipt, races)
            coverage.merge(card)
            months[key[0][:7]] += card.races
            matched += count
    return coverage, months, matched


def _card_batches(features, receipts):
    with features.open(newline='', encoding='utf-8') as stream:
        rows = ((_race_key(row), row) for row in csv.DictReader(stream))
        seen = set()
        for key, group in groupby(rows, key=lambda item: item[0][:2]):
            if key in seen:
                raise shared.FeatureRefused(f'repeated development card {key}')
            seen.add(key)
            races = {}
            for (_, _, race), row in group:
                races.setdefault(race, []).append(row)
            yield key, receipts[key], tuple(races.items())


def development_coverage(dataset, source_db, pp_archive, workers=1):
    """Replay only the prepared January–October race keys. Read no outcomes or charts."""
    manifest_path = dataset / 'manifest.json'
    _verify(manifest_path, MANIFEST_SHA256)
    _verify(OWNER_RECORD, OWNER_RECORD_SHA256)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    features = dataset / 'features_with_morning_line.csv'
    _verify(features, manifest['files'][features.name])
    _verify(source_db, manifest['source_database_sha256'])
    coverage, months = Coverage(), Counter()
    cards = matched = 0
    inventory = _card_batches(features, _receipts(source_db))
    batches = iter(lambda: list(islice(inventory, 32)), [])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while wave := list(islice(batches, workers)):
            cards += sum(map(len, wave))
            jobs = [pool.submit(_verify_batch, pp_archive, batch) for batch in wave]
            for job in jobs:
                checks, counts, runners = job.result()
                coverage.merge(checks)
                months.update(counts)
                matched += runners
    return coverage.summary() | {'cards': cards, 'races_by_month': dict(sorted(months.items())),
                                 'matched_development_runners': matched, 'matched_anchor_columns': ANCHORS}


def pdf_coverage(paths):
    total = Coverage()
    reports = {}
    for path in paths:
        card = shared.extract_pdf(path.read_bytes(), CONFIG)
        key = card['race_date']
        if key in reports or card['refused']:
            raise shared.FeatureRefused('repeated PDF date or refused PDF race')
        coverage, races = Coverage(), {}
        for number, runners in sorted(card['races'].items()):
            race = Coverage()
            race.add(runners)
            races[number] = race.summary()
            coverage.add(runners)
            total.add(runners)
        reports[key] = coverage.summary() | {'source_sha256': card['source_sha256'], 'race_coverage': races}
    return total.summary() | {'documents': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--source-db', type=Path, required=True)
    parser.add_argument('--pp-archive', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('pdfs', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps({'contract': shared.CONTRACT, 'configs': shared.CONFIGS,
                      'pdf': pdf_coverage(args.pdfs),
                      'development': development_coverage(args.dataset, args.source_db, args.pp_archive,
                                                          args.workers)}, indent=2))


if __name__ == '__main__':
    main()
