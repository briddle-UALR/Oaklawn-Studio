"""The prospective flow calculates only printed-odds baselines."""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'tools')]
from app import app
import form_research
import race_day
import unified_import_v1 as imports
from test_v212_form_inference import xml


def race(number=1, odds=('1-1', '3-1', '7-1')):
    return {'race_number': number, 'post_time_raw': '12:30 PM CT',
            'entries': [{'horse_name': f'Runner {i}', 'program_number': str(i), 'morning_line': line}
                        for i, line in enumerate(odds, 1)]}


class RaceDayTests(unittest.TestCase):
    def test_baseline_has_deterministic_ranks_and_full_roster(self):
        result = race_day._market_race(race(odds=('3-1', '1-1', '3-1')))
        self.assertEqual([row['program'] for row in result['rows']], ['2', '1', '3'])
        self.assertEqual([row['rank'] for row in result['rows']], [1, 2, 3])
        self.assertAlmostEqual(sum(row['probability'] for row in result['rows']), 1)
        incomplete = race_day._market_race(race(odds=('3-1', None, '1-1')))
        self.assertEqual(len(incomplete['rows']), 3)
        self.assertIn('program 2', incomplete['blocked'])
        self.assertTrue(all('probability' not in row for row in incomplete['rows']))

    def test_prospective_cutoff_and_separate_record_store(self):
        card = {'track': 'OP', 'race_date': '2026-12-04', 'adapter': 'DRF_PP_PDF_TEXT', 'races': [race()]}
        job = {'file_sha256': 'a' * 64, 'original_name': 'card.pdf'}
        early = datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc)
        late = datetime(2026, 12, 4, 18, 30, tzinfo=timezone.utc)
        prepared = race_day.report(card, job, now=early)
        with self.assertRaisesRegex(form_research.Refused, 'pre-race cutoff'):
            race_day.report(card, job, now=late)
        card['races'][0]['post_time_raw'] = '12:30 CT'
        with self.assertRaisesRegex(form_research.Refused, 'date-only'):
            race_day.report(card, job, now=early)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            daily = race_day.BaselineRecords(base)
            key = daily.save(prepared)
            self.assertEqual(daily.get(key), prepared)
            self.assertEqual(form_research.Records(base).history(), [])

    def test_xml_upload_preview_select_save_and_download_avoid_model_scoring(self):
        horizon = xml().replace(b'2023-05-10', b'2099-12-04')
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            store = imports.ImportStore(directory / 'imports')
            records = race_day.BaselineRecords(directory)
            with (patch.object(imports, 'ImportStore', return_value=store),
                  patch.object(race_day, 'BaselineRecords', return_value=records),
                  patch.object(form_research.Research, 'predict', side_effect=AssertionError('Model route accessed')),
                  app.test_client() as client):
                url = '/predictions/race-day'
                self.assertEqual(client.get(url).status_code, 200)
                with client.session_transaction() as session:
                    csrf = session['_csrf']
                uploaded = client.post(url, data={'_csrf': csrf, 'action': 'upload',
                                                  'file': (BytesIO(horizon), 'card.xml')})
                self.assertEqual(uploaded.status_code, 303)
                duplicate = client.post(url, data={'_csrf': csrf, 'action': 'upload',
                                                    'file': (BytesIO(horizon), 'renamed.xml')})
                self.assertEqual(duplicate.location, uploaded.location + '&duplicate=1')
                self.assertIn(b'Existing import', client.get(duplicate.location).data)
                with store.reading() as database:
                    self.assertEqual(database.execute('SELECT status FROM import_jobs').fetchone()[0], 'SAVED')
                    self.assertEqual(database.execute('SELECT COUNT(*) FROM import_jobs').fetchone()[0], 1)
                page = client.get(uploaded.location + '&baseline=1&race=1')
                self.assertEqual(page.status_code, 200)
                self.assertIn(b'Generate Predictions', page.data)
                self.assertIn(b'id="race-day-race-1"', page.data)
                job_id = uploaded.location.split('job=')[1]
                saved = client.post(url, data={'_csrf': csrf, 'action': 'save', 'job': job_id})
                self.assertEqual(saved.status_code, 303)
                report = client.get(saved.location + '&download=1')
                self.assertEqual(report.status_code, 200)
                self.assertIn('text/csv', report.headers['Content-Type'])
                self.assertIn(b'published-morning-line-v1', report.data)
