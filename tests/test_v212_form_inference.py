"""Synthetic Studio inference tests. No fitting or private fixtures are required."""
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'tools')]
from app import app
import form_research as research
from test_racing_form_features_v1 import card, entry, pp

NAME = 'SIMD20230510OP_USA.xml'
RACE = 'OP:2023-05-10:1'


def xml(entries=None):
    return card(entries or [entry('1', 1, history=pp()), entry('2', 2), entry('3', 3),
                            entry('4', 4, code='S'), entry('5A', 5, code='A')]).replace(b'2023-03-10', b'2023-05-10')


def receipt(blob, roster=None):
    roster = roster or [('1', 'R1'), ('2', 'R2')]
    return '2023-05-09', NAME, research.eq.sha256(blob), {p for p, _ in roster}, roster


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.study = object.__new__(research.Research)

    def predict(self, blob=None, field='starters', model='catboost_37', roster=None):
        blob = blob or xml()
        inputs = []

        def score(fold, arm, data):
            self.assertEqual(fold, 1)
            inputs.extend(data)
            return [1 / len(data)] * len(data), [[] for _ in data], {'metadata_sha256': 'test'}

        with patch.object(self.study, 'provenance', return_value=receipt(blob, roster)), patch.object(self.study, 'score', score):
            return self.study.predict(blob, NAME, 1, field, [model]), inputs

    def test_printed_and_actual_fields_preserve_original_features_and_scratches(self):
        printed, before = self.predict(field='printed')
        starters, after = self.predict()
        self.assertEqual(before[:2], after)
        self.assertEqual(before[0]['field_size'], 3)
        self.assertEqual(tuple(before[0]), research.form.ODDS_FREE)
        self.assertEqual(printed['artifacts'], starters['artifacts'])
        self.assertEqual(printed['scored_programs'], ['1', '2', '3'])
        self.assertEqual(starters['scored_programs'], ['1', '2'])
        self.assertEqual(starters['rows'][2]['scores'], {})
        self.assertEqual(starters['rows'][2]['status'], 'Did not start')
        self.assertEqual([r['status'] for r in starters['excluded']], ['S', 'A'])
        self.assertEqual([r['scores']['catboost_37']['rank'] for r in starters['rows'][:2]], [1, 2])

    def test_draw_in_and_mismatched_identity_refuse_whole_starter_prediction(self):
        for roster in ([('1', 'R1'), ('5A', 'R5A')], [('1', 'R1'), ('2', 'wrong')], [('1', 'R1'), ('2', 'R1')]):
            with self.subTest(roster=roster), self.assertRaisesRegex(research.Refused, 'complete verified starter'):
                self.predict(roster=roster)

    def test_target_outcomes_and_incomplete_cards_are_refused(self):
        tests = [(xml().replace(b'</Race>', b'<FinalOdds>2/1</FinalOdds></Race>'), 'Target race outcome'),
                 (xml().replace(b'<CompleteIndicator>Y', b'<CompleteIndicator>N'), 'incomplete or ambiguous')]
        for blob, msg in tests:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, '(?i)' + msg):
                self.predict(blob)

    def test_pdf_and_out_of_fold_cards_refused_before_provenance(self):
        with patch.object(self.study, 'provenance') as provenance:
            with self.assertRaisesRegex(research.Refused, 'PDF, OCR'):
                self.study.predict(xml(), 'card.pdf', 1, 'printed', ['catboost_37'])
            with self.assertRaisesRegex(research.Refused, 'November–December'):
                self.study.predict(xml().replace(b'2023-05-10', b'2023-11-10'), NAME, 1, 'printed', ['catboost_37'])
            provenance.assert_not_called()

    def test_modified_archive_bytes_and_missing_market_lines_are_refused(self):
        with patch.object(self.study, 'provenance', return_value=receipt(xml())):
            with self.assertRaisesRegex(research.Refused, 'archive receipt'):
                self.study.predict(xml() + b' ', NAME, 1, 'printed', ['catboost_37'])
        blob = xml([entry('1', 1), entry('2', 2, odds='')])
        with self.assertRaisesRegex(research.Refused, 'Missing for program 2'):
            self.predict(blob=blob, model='catboost_42')
        self.assertEqual(self.predict(blob=blob)[0]['scored_programs'], ['1', '2'])

    def test_frozen_metadata_binary_and_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            self.study.freeze = Path(folder)
            files = {}
            features = {}

            def artifact(name, data):
                (self.study.freeze / name).write_bytes(data)
                files[name] = research.eq.sha256(data)

            for arm in ('conditional_42', 'catboost_37'):
                columns = list(research.form.ODDS_FREE if arm == 'catboost_37' else research.form.CONFIGS['with_morning_line'])
                features[arm] = columns
                n = len(columns)
                record = {'columns': columns, 'weights': [2.0] + [0.0] * (n - 1),
                          'preprocessing': {'median': [0.0] * n, 'mean': [0.0] * n, 'sd': [1.0] * n}}
                artifact(f'fold_1_{arm}.json', json.dumps(record).encode())
            artifact('fold_1_catboost_37.cbm', b'original')
            self.study.manifest = {'files': files, 'features': features}
            rows = [dict.fromkeys(features['conditional_42'], v) for v in (1, 2, None)]
            probs, factors, _ = self.study.score(1, 'conditional_42', rows)
            np.testing.assert_allclose(probs, np.exp([2, 4, 0]) / np.exp([2, 4, 0]).sum())
            self.assertEqual(factors[1][0]['direction'], 'up')
            with self.assertRaisesRegex(research.Refused, 'feature orders'):
                self.study.score(1, 'conditional_42', [dict(reversed(list(row.items()))) for row in rows])
            (self.study.freeze / 'fold_1_conditional_42.json').write_text('{}')
            with self.assertRaisesRegex(research.Refused, 'integrity'):
                self.study.score(1, 'conditional_42', rows)
            (self.study.freeze / 'fold_1_catboost_37.cbm').write_bytes(b'tampered')
            with patch('catboost.CatBoostClassifier') as loader, self.assertRaisesRegex(research.Refused, 'integrity'):
                self.study.score(1, 'catboost_37', [dict.fromkeys(features['catboost_37'], v) for v in (1, 2)])
            loader.assert_not_called()

    def test_records_are_immutable_and_imported_results_match_separately(self):
        result, _ = self.predict()
        with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(':memory:')) as db:
            records = research.Records(Path(folder))
            record_id = records.save(result)
            self.assertEqual(records.save(result), record_id)
            db.row_factory = sqlite3.Row
            db.executescript('''CREATE TABLE races (race_id, card_id, track, race_date, race_number);
                CREATE TABLE cards (card_id, job_id, file_sha256, completeness, document_class);
                CREATE TABLE import_jobs (job_id, status);
                CREATE TABLE entries (entry_id, race_id, program_number, horse_name, registration_id, scratch_indicator, duplicate_of);
                CREATE TABLE results (entry_id, finish_position, verification_status);
                INSERT INTO races VALUES (1, 1, 'OP', '2023-05-10', 1);
                INSERT INTO cards VALUES (1, 1, 'result-sha', 'COMPLETE', 'RESULT_CHART');
                INSERT INTO import_jobs VALUES (1, 'SAVED');
                INSERT INTO entries VALUES (1,1,'1','Horse 1','R1',NULL,NULL), (2,1,'2','Horse 2',NULL,NULL,NULL),
                                           (3,1,'3','Horse 3',NULL,'NON_RUNNER',NULL);
                INSERT INTO results VALUES (1,2,'VERIFIED'), (2,1,'UNVERIFIED');''')
            store = type('Store', (), {'reading': lambda self: nullcontext(db)})()
            outcome = research.imported_result(store, result, {'1', '2'})
            self.assertEqual([(r['program'], r['verified']) for r in outcome['rows']], [('2', False), ('1', True)])
            self.assertEqual(records.get(record_id), result)
            self.assertEqual(len(records.recent()), 1)
            with closing(sqlite3.connect(records.path)) as saved, self.assertRaisesRegex(sqlite3.IntegrityError, 'append-only'):
                saved.execute('UPDATE predictions SET payload = ?', ('{}',))
            db.execute("UPDATE entries SET registration_id = 'WRONG' WHERE entry_id = 2")
            with self.assertRaisesRegex(research.Refused, 'conflicting runner identity'):
                research.imported_result(store, result, {'1', '2'})

    def test_render_preview_save_and_refusal(self):
        result, _ = self.predict()
        with tempfile.TemporaryDirectory() as folder, app.test_client() as client, \
                patch.object(research, 'Records', return_value=research.Records(Path(folder))), \
                patch.object(research, 'Research') as study:
            url = '/predictions/racing-forms'
            self.assertIn(b'Check prediction readiness', client.get(url).data)
            with client.session_transaction() as session:
                token = session['_csrf']

            def post(action):
                return client.post(url, data={'_csrf': token, 'card': (io.BytesIO(xml()), NAME),
                                   'model': 'catboost_37', 'compare': '', 'field': 'starters',
                                   'number': '1', 'action': action})

            study.return_value.predict.return_value = result
            response = post('preview')
            self.assertIn(b'Validated actual-starter probabilities', response.data)
            self.assertIn(b'probability withheld', response.data)
            self.assertNotIn(b'id="form-outcome"', response.data)
            saved = post('save')
            self.assertEqual(saved.status_code, 303)
            self.assertIn(b'Saved research record', client.get(saved.location).data)
            study.return_value.predict.side_effect = research.Refused('Invalid archive receipt')
            response = post('preview')
            self.assertEqual(response.status_code, 422)
            self.assertIn(b'Invalid archive receipt', response.data)
            self.assertNotIn(b'id="form-ranking"', response.data)


if __name__ == '__main__':
    unittest.main()
