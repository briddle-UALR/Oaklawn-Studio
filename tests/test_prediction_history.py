"""Immutable predictions, separate verified outcomes, and cohort filters."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'tools')]
from app import app
import form_research as legacy
import prediction_history as history
import unified_import_v1 as imports
from test_unified_import_v1 import chart_xml


def record(field='starters', fmt=None):
    arm = 'catboost_37'
    value = dict(freeze_sha256=legacy.FREEZE_SHA, contract=legacy.form.CONTRACT, version=legacy.FREEZE,
                 race_date='2023-05-04', track='OP', number=1, race='OP:2023-05-04:1', fold=1,
                 field=field, models=[arm], card_sha256='a' * 64, scored_programs=['1', '2', '3'],
                 artifacts={arm: {'input_sha256': 'b' * 64}}, rows=[
                     {'program': str(i), 'scores': {arm: {'rank': i, 'probability': p}}}
                     for i, p in enumerate((.6, .3, .1), 1)])
    if fmt:
        value.update(document_format=fmt, evaluation_mode='retrospective')
    return value


class HistoryTests(unittest.TestCase):
    def test_status_and_scoring_change_without_mutating_predictions(self):
        predictions = record()
        labels = {'1': 2, '2': 1, '3': 3}
        result = {'rows': [{'program': p, 'finish': finish} for p, finish in labels.items()],
                  'job_id': 25, 'sha256': 'c' * 64}
        with TemporaryDirectory() as tmp:
            records = legacy.Records(Path(tmp))
            rid = records.save(predictions)
            same = records.save(predictions)
            self.assertEqual(rid, same)
            criteria = history.filters({'track': 'op', 'model': 'catboost_37', 'format': history.XML,
                                       'from_date': '2023-05-04', 'to_date': '2023-05-04'})
            with patch.object(legacy, 'imported_result', return_value=None):
                rows, summary = history.history(records, None, criteria)
            self.assertEqual(rows[0]['status'], 'Pending')
            self.assertEqual(summary, [])
            records.save(record(fmt=history.XML))  # another saved comparison of the same race and arm
            records.save(record(field='printed', fmt=history.XML))
            with patch.object(legacy, 'imported_result', return_value=result):
                rows, summary = history.history(records, None, criteria, load_labels=lambda _: {predictions['race']: labels})
                selected, selected_summary = history.history(
                    records, None, criteria | {'race': predictions['race'], 'field': 'printed', 'status': 'Completed'},
                    load_labels=lambda _: {predictions['race']: labels})
                pending, pending_summary = history.history(
                    records, None, criteria | {'status': 'Pending'},
                    load_labels=lambda _: {predictions['race']: labels})
            self.assertEqual((len(selected), len(selected_summary)), (1, 1))
            self.assertEqual((pending, pending_summary), ([], []))
            self.assertEqual(history.choices(records.history()), {'tracks': ['OP'], 'races': [predictions['race']]})
            self.assertTrue(all(row['status'] == 'Completed' for row in rows))
            self.assertEqual({row['field']: row['races'] for row in summary}, {'starters': 1, 'printed': 1})
            self.assertEqual(rows[0]['metrics']['winner'], 0)
            self.assertEqual(rows[0]['metrics']['top2'], 1)
            self.assertEqual(rows[0]['metrics']['top3'], 1)
            self.assertAlmostEqual(rows[0]['metrics']['log_loss'], -math.log(.3))
            self.assertAlmostEqual(rows[0]['metrics']['brier'], .86)
            self.assertEqual(records.get(rid), predictions)
            self.assertEqual(history.history(records, None, history.filters({'mode': 'prospective'})), ([], []))

    def test_incomplete_field_is_never_renormalized(self):
        with self.assertRaisesRegex(ValueError, 'entire verified starter field'):
            history.calculate({'1': .6, '2': .3, '3': .1}, {'1': 1, '2': 2, '3': 3}, {'1': 1, '2': 2})

    def test_chart_outside_pinned_outcomes_is_ineligible(self):
        prediction = record()
        imported = {'rows': [{'program': '1', 'finish': 1}, {'program': '2', 'finish': 2}],
                    'job_id': 2, 'sha256': 'c' * 64}
        with patch.object(legacy, 'imported_result', return_value=imported):
            status = history._outcome(None, prediction, None,
                                      lambda _: {prediction['race']: {'1': 2, '2': 1, '3': 3}})
        self.assertEqual(status['status'], 'Ineligible')
        self.assertNotIn('finishes', status)

    def test_separate_import_enables_metrics_for_existing_record(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            store = imports.ImportStore(base / 'imports')
            records = legacy.Records(base)
            prediction = record()
            prediction['scored_programs'] = ['1', '2']
            arm = prediction['models'][0]
            prediction['rows'] = [
                {'program': '1', 'name': 'Synthetic Echo', 'registration': None,
                 'scores': {arm: {'probability': .7, 'rank': 1}}},
                {'program': '2', 'name': 'Synthetic Foxtrot', 'registration': None,
                 'scores': {arm: {'probability': .3, 'rank': 2}}},
            ]
            records.save(prediction)
            criteria = history.filters({})
            self.assertEqual(history.history(records, store, criteria)[0][0]['status'], 'Pending')
            result = store.preview(chart_xml().replace(b'2023-03-10', b'2023-05-04'), 'chart.xml')
            store.save(result['job_id'], {}, reviewer='Fixture')
            rows, _ = history.history(records, store, criteria,
                                      load_labels=lambda _: {prediction['race']: {'1': 1, '2': 2}})
            self.assertEqual(rows[0]['status'], 'Completed')
            self.assertEqual(rows[0]['result_job'], result['job_id'])
            self.assertEqual(rows[0]['metrics']['winner'], 1)

    def test_empty_history_route_has_filters_and_does_not_score(self):
        with TemporaryDirectory() as tmp, patch.object(legacy, 'Records', return_value=legacy.Records(Path(tmp))):
            with app.test_client() as client:
                page = client.get('/predictions/history?format=DRF+PDF&track=OP')
                reversed_dates = client.get('/predictions/history?from_date=2023-05-06&to_date=2023-05-04')
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers['Cache-Control'], 'no-store')
        self.assertIn(b'No saved predictions match', page.data)
        self.assertIn(b'Prospective', page.data)
        self.assertIn(b'The end date must be on or after the start date.', reversed_dates.data)
        self.assertIn(b'value="2023-05-06"', reversed_dates.data)
