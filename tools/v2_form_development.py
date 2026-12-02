"""Replay V2 development races from their exact archived Equibase PP snapshots.

The frozen feature CSV provides race eligibility only. Labels and chart tables are never opened.
The shared XML extractor builds every runner input from the full printed field.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from itertools import islice
from pathlib import Path

import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
from racing_multitrack_v1 import normalize_track

START, VALIDATION, END = '2023-01-01', '2023-09-01', '2023-10-31'


def _eligibility(dataset: Path, source_db: Path, *, development_rows: int | None = None):
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    features = dataset / 'features.csv'
    checks = [(source_db, manifest['equibase_db_sha256'])]
    if development_rows is None:
        checks.append((features, manifest['files']['features.csv']))
    for path, expected in checks:
        if eq.file_sha256(path) != expected:
            raise form.FeatureRefused(f'{path.name} differs from the development dataset manifest')
    cards = defaultdict(set)
    known_dates = {}
    with features.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = reader if development_rows is None else islice(reader, development_rows)
        seen = 0
        for row in rows:
            day = row['race_date']
            if day > END:
                if development_rows is not None:
                    raise form.FeatureRefused('development inventory extends beyond the allowed window')
                break
            split = 'validation' if day >= VALIDATION else 'train'
            if day < START or row['split'] != split or row['source'] != 'equibase_2023':
                raise form.FeatureRefused('unexpected development date, source or split')
            track, key_date, race = row['race_id'].split(':')
            if track != row['track'] or key_date != day or int(race) != int(row['race_number']):
                raise form.FeatureRefused('inconsistent development race key')
            key = (day, track)
            known = row['card_known_as_of']
            if date.fromisoformat(known) >= date.fromisoformat(day) or known_dates.setdefault(key, known) != known:
                raise form.FeatureRefused('development card does not have a consistent pre-race as-of date')
            cards[key].add(int(race))
            seen += 1
        if development_rows is not None and seen != development_rows:
            raise form.FeatureRefused('incomplete development inventory')
    if not cards:
        raise form.FeatureRefused('no 2023 development races found')
    return cards


def _sample(cards, per_month):
    if per_month is None:
        return cards
    if per_month < 1:
        raise form.FeatureRefused('cards per month must be positive')
    groups = defaultdict(list)
    for key in sorted(cards):
        groups[key[0][:7]].append(key)
    selected = {}
    for keys in groups.values():
        n = min(len(keys), per_month)
        for i in range(n):
            key = keys[(2 * i + 1) * len(keys) // (2 * n)]
            selected[key] = cards[key]
    return selected


def _receipts(source_db):
    with closing(sqlite3.connect(source_db.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
        conn.execute('PRAGMA query_only = ON')
        return {(day, track): (member, digest) for day, track, member, digest in conn.execute(
            '''SELECT card_date, track_code, source_member, source_sha256 FROM pp_cards
               WHERE card_date BETWEEN ? AND ?''', (START, END))}


def _snapshot(archive, member, digest):
    outer, _, inner = member.partition('!')
    info = archive.getinfo(outer)
    name = eq._check_member(info, 'PP archive')
    blob = eq._read(archive, info)
    if inner:
        with zipfile.ZipFile(io.BytesIO(blob)) as nested:
            info = nested.getinfo(inner)
            name = eq._check_member(info, 'nested PP archive')
            blob = eq._read(nested, info)
    if eq.sha256(blob) != digest:
        raise form.FeatureRefused('source_snapshot_hash_mismatch')
    return blob, name


def _same_track(printed, expected):
    if printed == expected:
        return True
    try:
        return normalize_track(printed) == expected
    except ValueError:
        return False


def _replay(cards, receipts, archive, config):
    if config not in form.CONFIGS:
        raise form.FeatureRefused('unknown feature configuration')
    for key, eligible in sorted(cards.items()):
        day, track = key
        split = 'validation' if day >= VALIDATION else 'train'
        record = {'date': day, 'track': track, 'split': split, 'races': {}, 'refused': {}}
        try:
            if key not in receipts:
                raise form.FeatureRefused('source_receipt_missing')
            blob, name = _snapshot(archive, *receipts[key])
            card = form.extract_xml(blob, name, config)
            if card['race_date'] != day or not _same_track(card['track'], track):
                raise form.FeatureRefused('source_card_identity_mismatch')
        except form.FeatureRefused as exc:
            record['refused'] = dict.fromkeys(eligible, str(exc))
        except (KeyError, eq.DatasetRefused, zipfile.BadZipFile, ValueError):
            record['refused'] = dict.fromkeys(eligible, 'unreadable_archived_snapshot')
        else:
            record['races'] = {r: card['races'][r] for r in sorted(eligible & card['races'].keys())}
            record['refused'] = {r: card['refused'].get(r, 'race_absent_from_snapshot')
                                 for r in sorted(eligible - card['races'].keys())}
        yield record


def replay_development(dataset: Path, source_db: Path, pp_archive: Path, config: str = 'odds_free',
                       *, cards_per_month: int | None = None):
    """Yield feature rows by eligible development race, with no join to outcomes or restriction to actual starters."""
    cards = _sample(_eligibility(dataset, source_db), cards_per_month)
    with zipfile.ZipFile(pp_archive) as archive:
        yield from _replay(cards, _receipts(source_db), archive, config)


def coverage(dataset: Path, source_db: Path, pp_archive: Path, config: str, cards_per_month: int | None):
    eligible = _eligibility(dataset, source_db)
    selected = _sample(eligible, cards_per_month)
    counts = defaultdict(Counter)
    rejected, present = Counter(), Counter()
    with zipfile.ZipFile(pp_archive) as archive:
        for card in _replay(selected, _receipts(source_db), archive, config):
            c = counts[card['split']]
            c.update(cards=1, accepted_races=len(card['races']), refused_races=len(card['refused']))
            rejected.update(card['refused'].values())
            for race in card['races'].values():
                c.update(active_runners=len(race['runners']), excluded_entries=len(race['excluded']))
                for runner in race['runners']:
                    present.update(name for name, value in runner['features'].items() if value is not None)
    n = sum(c['active_runners'] for c in counts.values())
    return {'contract': form.CONTRACT, 'config': config, 'eligible_cards': len(eligible),
            'eligible_races': sum(map(len, eligible.values())), 'cards_per_month': cards_per_month,
            'splits': dict(counts), 'refusal_reasons': dict(rejected),
            'features_present': {name: {'present': present[name], 'total': n} for name in form.CONFIGS[config]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--source-db', type=Path, required=True)
    parser.add_argument('--pp-archive', type=Path, required=True)
    parser.add_argument('--config', choices=form.CONFIGS, default='odds_free')
    parser.add_argument('--cards-per-month', type=int)
    args = parser.parse_args()
    print(json.dumps(coverage(args.dataset, args.source_db, args.pp_archive, args.config, args.cards_per_month), indent=2))


if __name__ == '__main__':
    main()
