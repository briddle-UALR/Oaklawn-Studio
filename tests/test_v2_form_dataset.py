"""V2.12C development-only dataset checks with synthetic cards and outcomes."""
import csv
import io
import json
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v2_form_dataset as ds
from test_equibase_dataset_v1 import zip_bytes
from test_racing_form_features_v1 import NAME, card, entry, pp

RACE = 'OP:2023-03-10:1'


def starter(program, finish, verified=True):
    return ds.Starter(f'{RACE}#e{program}', str(program), f'R{program}', finish, int(finish == 1), verified)


def by_entry(*starters):
    return {s.entry_id: s for s in starters}


class OutcomePolicyTests(unittest.TestCase):
    def setUp(self):
        self.data = card([entry(1, 1, history=pp(speed=90)), entry(2, 2, history=pp(speed=95)),
                          entry(3, 3, history=pp(speed=75)), entry(4, 4, code='A')])
        self.printed = form.extract_xml(self.data, NAME)['races'][1]
        self.actual = by_entry(starter(1, 1), starter(3, 2))

    def test_late_nonstarter_has_no_label_and_stays_in_feature_field(self):
        outcomes, reason = ds._resolve_outcomes(self.printed, self.actual, self.actual)
        self.assertIsNone(reason)
        self.assertEqual([(r[0], r[3]) for r in outcomes], [('1', 1), ('3', 0)])
        rows = {r['program_number']: r['features'] for r in self.printed['runners']}
        self.assertEqual(rows['1']['field_size'], 3)
        self.assertEqual(rows['1']['speed_rank_pct'], 0.5)
        self.assertEqual(set(rows), {'1', '2', '3'})
        self.assertEqual(self.printed['excluded'], [{'program_number': '4', 'status': 'A'}])

    def test_incomplete_or_ambiguous_actual_field_withholds_all_outcomes(self):
        for frozen, chart, reason in (
            (self.actual, by_entry(starter(1, 1)), 'starter_inventory_mismatch'),
            (self.actual, by_entry(starter(1, 1, False), starter(3, 2)), 'unverified_starter_identity'),
            (self.actual, by_entry(starter(1, 2), starter(3, 1)), 'frozen_chart_outcome_mismatch'),
            (by_entry(starter(1, 1), starter(4, 2)), by_entry(starter(1, 1), starter(4, 2)),
             'starter_outside_active_printed_field'),
            (by_entry(starter(1, 1), starter(3, 1)), by_entry(starter(1, 1), starter(3, 1)), 'non_unique_winner'),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(ds._resolve_outcomes(self.printed, frozen, chart), ([], reason))

    def test_real_extractor_parity_check_mutates_past_and_morning_line_odds(self):
        stored = form.extract_xml(self.data, NAME, 'with_morning_line')
        record = {'races': {'1': stored['races'][1]}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'synthetic.zip'
            path.write_bytes(zip_bytes([(NAME, self.data)]))
            with zipfile.ZipFile(path) as arc:
                self.assertEqual(ds._verify_parity(record, arc, (NAME, eq.sha256(self.data))), 3)

    def test_build_writes_separate_feature_and_outcome_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            freeze = root / 'frozen'
            freeze.mkdir()
            database, spool, archive, out = (root / name for name in ('source', 'replay.jsonl', 'pps.zip', 'prepared'))
            database.write_bytes(b'synthetic source receipt')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'equibase_db_sha256': eq.file_sha256(database)}), encoding='utf-8')
            digest = eq.file_sha256(manifest)
            (freeze / 'FROZEN.json').write_text(json.dumps({
                'dataset': ds.FROZEN_MANIFEST, 'dataset_manifest_sha256': digest}), encoding='utf-8')
            archive.write_bytes(zip_bytes([(NAME, self.data)]))
            header = {'dataset_manifest_sha256': digest, 'contract': form.CONTRACT,
                      'extractor_sha256': eq.file_sha256(Path(form.__file__)), 'cards': 1, 'races': 1}
            replay = {'date': '2023-03-10', 'track': 'OP', 'split': 'train', 'refused': {},
                      'races': form.extract_xml(self.data, NAME, 'with_morning_line')['races']}
            spool.write_text('\n'.join(map(json.dumps, [header, replay, {'complete': True, 'cards': 1}])) + '\n',
                             encoding='utf-8')
            receipts = {('2023-03-10', 'OP'): (NAME, eq.sha256(self.data))}
            with patch.multiple(ds, EXPECTED_CARDS=1, EXPECTED_RACES=1), \
                    patch.object(ds, '_frozen_starters', return_value={RACE: self.actual}), \
                    patch.object(ds, '_chart_starters', return_value={RACE: self.actual}), \
                    patch.object(ds.dev, '_receipts', return_value=receipts), redirect_stdout(io.StringIO()):
                ds.build(root, freeze, database, archive, spool, out)
            report = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual((report['counts']['active_printed_rows'], report['counts']['objective_rows']), (3, 2))
            with (out / 'features_odds_free.csv').open(newline='', encoding='utf-8') as inputs, \
                    (out / 'outcomes.csv').open(newline='', encoding='utf-8') as outcomes:
                features, labels = csv.DictReader(inputs), csv.DictReader(outcomes)
                self.assertNotIn('won', features.fieldnames)
                self.assertNotIn('morning_line_implied', features.fieldnames)
                self.assertEqual([row['program_number'] for row in features], ['1', '2', '3'])
                self.assertEqual([row['program_number'] for row in labels], ['1', '3'])


class DevelopmentBoundsTests(unittest.TestCase):
    def test_frozen_starters_consume_only_the_explicit_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            card_rows = 'entry_id,source,race_id,race_date,split,program_number,horse_key,identity_verified\n'
            card_rows += f'{RACE}#e1,equibase_2023,{RACE},2023-03-10,train,1,REG:R1,1\n'
            invalid_test = 'invalid_test_prefix,equibase_2023,OP:2023-11-01:1,2023-11-01,test,1,,0\n'
            (root / 'features.csv').write_text(card_rows + invalid_test, encoding='utf-8')
            (root / 'labels.csv').write_text(f'entry_id,race_id,finish_position,won\n{RACE}#e1,{RACE},1,1\ninvalid\n',
                                             encoding='utf-8')
            with patch.multiple(ds, DEVELOPMENT_ROWS=1, EXPECTED_RACES=1, SPLIT_ROWS={'train': 1}):
                self.assertEqual(ds._frozen_starters(root), {RACE: by_entry(starter(1, 1))})

    def test_chart_sql_bounds_date_and_refuses_nonrunners(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'source.sqlite3'
            november = 'OP:2023-11-15:1'
            with closing(sqlite3.connect(p)) as c, c:
                c.executescript('''
                    CREATE TABLE results_races(race_key TEXT PRIMARY KEY, race_date TEXT, source_sha256 TEXT);
                    CREATE TABLE results_sources(source_sha256 TEXT PRIMARY KEY, source_name TEXT);
                    CREATE TABLE results_entries(race_key TEXT, entry_key TEXT, program_number TEXT,
                        registration_id TEXT, finish_position INTEGER, runner_status TEXT);
                    CREATE TABLE horse_entry_links(source_table TEXT, race_key TEXT, entry_key TEXT, status TEXT);
                ''')
                c.execute('INSERT INTO results_sources VALUES (?,?)', ('S', eq.SOURCE_NAME))
                c.executemany('INSERT INTO results_races VALUES (?,?,?)', [(RACE, '2023-03-10', 'S'), (november, '2023-11-15', 'S')])
                c.executemany('INSERT INTO results_entries VALUES (?,?,?,?,?,?)',
                              [(RACE, 'e1', '1', 'R1', 1, 'STARTER'), (RACE, 'e2', '2', 'R2', None, 'NON_RUNNER'),
                               (november, 'e1', '1', 'R1', 1, 'STARTER')])
                c.execute('INSERT INTO horse_entry_links VALUES (?,?,?,?)', ('results_entries', RACE, 'e1', 'LINKED'))
            self.assertEqual(ds._chart_starters(p, {RACE, november}), {RACE: by_entry(starter(1, 1))})

    def test_distributions_report_month_and_track_with_explicit_nulls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with (root / 'features_with_morning_line.csv').open('w', newline='', encoding='utf-8') as fp:
                w = csv.writer(fp)
                w.writerow(ds.PREFIX_COLUMNS + form.CONFIGS['with_morning_line'])
                w.writerows([(RACE, '2023-03-10', 'OP', 'train', '1', *[1] * 42),
                             (RACE, '2023-03-10', 'OP', 'train', '2', *[None] * 42)])
            (root / 'outcomes.csv').write_text(f'race_id,program_number\n{RACE},1\n', encoding='utf-8')
            ds._distributions(root)
            with (root / 'feature_distributions.csv').open(newline='', encoding='utf-8') as fp:
                rows = [r for r in csv.DictReader(fp) if r['scope'] == 'month_track' and r['feature'] == 'last_speed']
            self.assertEqual([(r['cohort'], r['month'], r['track'], r['present'], r['missing']) for r in rows],
                             [('printed_active', '2023-03', 'OP', '1', '1'), ('verified_actual_starters', '2023-03', 'OP', '1', '0')])
