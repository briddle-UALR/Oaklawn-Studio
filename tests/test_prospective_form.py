"""Complete fields and immutable pre-race experimental reports."""
import csv
from datetime import datetime, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'tools')]
from app import app
import form_research as research
from prediction_history import evaluate_prospective, filters, prospective_history
import prospective_form as prospective
import race_day
import unified_import_v1 as imports
from test_unified_import_v1 import chart_xml
from test_v212_form_inference import xml


def preview(parsed, job, _blob, arm, selected):
    races = [race for race in race_day.race_roster(parsed) if not selected or race['number'] == selected]
    for race in races:
        race['input_sha256'] = 'a' * 64
        count = len(race['rows'])
        for rank, row in enumerate(race['rows'], 1):
            probability = 2 * (count + 1 - rank) / (count * (count + 1))
            row.update(probability=probability, rank=rank, baseline_probability=None, effects=[], missing=[])
    return {'kind': prospective.MODE, 'method': prospective.MODELS[arm], 'arm': arm,
            'evaluation_mode': 'prospective', 'contract': prospective.CONTRACT,
            'freeze_sha256': prospective.FREEZE_SHA, 'model_sha256': 'b' * 64,
            'source_sha256': job['file_sha256'], 'input_sha256': 'c' * 64,
            'authorization_sha256': prospective.DECLARATION_SHA, 'model_version': 'fixture',
            'track': parsed['track'], 'race_date': parsed['race_date'], 'document_format': 'Equibase XML',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'pre_race_cutoff': race_day._cutoff(parsed).isoformat(), 'races': races}


class ProspectiveTests(unittest.TestCase):
    def test_complete_roster_and_supported_joint_missingness(self):
        race = {'rows': [{'program': '1'}, {'program': '2'}]}
        ranges = {'a': [0, 1], 'b': [0, 1]}
        self.assertIn('complete published roster', prospective._eligible(race, {'1': {}}, tuple(ranges), ranges, {()}))
        values = {'1': {'a': .5, 'b': .75}, '2': {'a': .25, 'b': None}}
        self.assertIn('Program 2', prospective._eligible(race, values, tuple(ranges), ranges, {()}))
        self.assertEqual(race['rows'][1]['missing'], ['b'])
        self.assertIsNone(prospective._eligible(race, values, tuple(ranges), ranges, {(), ('b',)}))

    def test_friday_xml_checks_original_bytes_and_cutoff(self):
        root = ElementTree.fromstring(xml().replace(b'2023-05-10', prospective.FRIDAY.encode()))
        root.find('NumberOfRaces').text = '10'
        first = root.find('Race')
        for number in range(2, 11):
            race = ElementTree.fromstring(ElementTree.tostring(first))
            race.find('RaceNumber').text = str(number)
            root.append(race)
        blob = ElementTree.tostring(root)
        name = 'SIMD20261204OP_USA.xml'
        parsed = race_day._parse_source(blob, name)
        job = {'original_name': name, 'file_sha256': research.eq.sha256(blob)}
        manifest = {'code_sha256': {},
                    'configs': dict.fromkeys(prospective.MODELS, ['printed_field_size']),
                    'published_feature_ranges': {'printed_field_size': [2, 20]},
                    'training_missingness_by_model': dict.fromkeys(prospective.FILENAMES.values(),
                                                                  [{'missing_columns': []}])}
        with TemporaryDirectory() as directory:
            base = Path(directory)
            with (patch.object(prospective, '_freeze', return_value=(base, manifest)),
                  patch.object(prospective, 'datetime') as clock):
                clock.now.return_value = datetime(2026, 12, 4, 17, tzinfo=timezone.utc)
                eligibility = prospective.availability(parsed, job, base, blob=blob)
                self.assertIsNone(eligibility['reason'])
                self.assertEqual(eligibility['options'], list(prospective.MODELS))
                self.assertEqual(prospective._cutoff(parsed).isoformat(), '2026-12-04T12:30:00-06:00')
                early = parsed | {'races': [parsed['races'][0] | {'post_time_raw': '11:30 AM CT'}, *parsed['races'][1:]]}
                self.assertEqual(prospective._cutoff(early).hour, 11)
                altered = job | {'file_sha256': '0' * 64}
                self.assertEqual(prospective.availability(parsed, altered, base, blob=blob)['reason'],
                                 'The projected inputs differ from the authenticated pre-race card.')
                clock.now.return_value = datetime(2026, 12, 4, 19, tzinfo=timezone.utc)
                self.assertIn('cutoff has passed', prospective.availability(parsed, job, base, blob=blob)['reason'])

    def test_http_generate_autosaves_and_exports_without_a_registry(self):
        url = '/predictions/race-day'
        horizon = xml().replace(b'2023-05-10', b'2099-12-04')
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            store, records = imports.ImportStore(base / 'imports'), prospective.Records(base)
            with (patch.object(imports, 'ImportStore', return_value=store),
                  patch.object(prospective, 'Records', return_value=records),
                  patch.object(prospective, 'generate', side_effect=preview),
                  app.test_client() as client):
                self.assertEqual(client.get('/settings/permissions').status_code, 404)
                client.get(url)
                with client.session_transaction() as session:
                    csrf = session['_csrf']
                upload = client.post(url, data={'_csrf': csrf, 'action': 'upload',
                                               'file': (BytesIO(horizon), 'card.xml')})
                job = upload.location.split('job=')[1]
                save = client.post(url, data={'_csrf': csrf, 'action': 'generate', 'job': job,
                                              'model': 'with_morning_line'})
                self.assertEqual(save.status_code, 303)
                shown = client.get(save.location)
                self.assertIn(b'CatBoost 17 experimental predictions', shown.data)
                self.assertIn(b'Print / Save as PDF', shown.data)
                self.assertIn(b'Pending', shown.data)
                self.assertEqual(len(records.history()), 1)
                manifest = records.history()[0]['record']
                self.assertNotIn('provider_grant_sha256', manifest)
                self.assertFalse((base / 'evidence').exists())
                download = client.get(save.location + '&download=1')
                rows = list(csv.DictReader(StringIO(download.get_data(as_text=True))))
                self.assertAlmostEqual(sum(float(row['model_probability']) for row in rows), 1)
                self.assertEqual(rows[0]['source_notice'], race_day.SOURCE_NOTICES['Equibase XML'])
                self.assertFalse({'horse', 'listed_status', 'morning_line', 'baseline_probability'} & rows[0].keys())

                legacy = manifest | {'authorization_sha256': prospective.OWNER_SHA,
                                     'provider_grant_sha256': 'd' * 64, 'academic_export_allowed': False}
                old = records.save(legacy)
                self.assertNotIn(b'Print / Save as PDF', client.get(url, query_string={'academic': old}).data)
                self.assertEqual(client.get(url, query_string={'academic': old, 'download': 1}).status_code, 422)
            key = records.history()[0]['id']
            reopened = prospective.Records(base).get(key)
            self.assertEqual(reopened['model_sha256'], 'b' * 64)
            self.assertEqual(reopened, records.history()[0]['record'])
            with self.assertRaisesRegex(research.Refused, 'integrity'):
                prospective.Records._validated_record(key, json.dumps(reopened | {'model_sha256': 'c' * 64}))

    def test_official_result_import_updates_metrics_without_changing_saved_forecast(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            store, records = imports.ImportStore(base / 'imports'), prospective.Records(base)
            forecast = preview({'track': 'OP', 'race_date': '2099-12-04', 'adapter': 'DRF_PP_PDF_TEXT',
                                'races': [{'race_number': 1, 'entries': [
                                    {'horse_name': name, 'program_number': p, 'morning_line': '2-1'}
                                    for p, name in [('1', 'Synthetic Echo'), ('2', 'Synthetic Foxtrot'),
                                                    ('3', 'Synthetic Hotel')]]}]},
                               {'file_sha256': 'e' * 64}, b'', 'odds_free', None)
            # Exercise the archive against the existing historical chart fixture after its pre-race cutoff.
            forecast.update(race_date='2023-03-10', created_utc='2023-03-09T00:00:00+00:00',
                            pre_race_cutoff='2023-03-10T00:00:00+00:00', model_version='test-fold')
            key = research.digest_json(forecast)
            with patch.object(prospective, 'datetime') as clock:
                clock.now.return_value = datetime(2023, 3, 9, tzinfo=timezone.utc)
                clock.fromisoformat.side_effect = datetime.fromisoformat
                self.assertEqual(records.save(forecast), key)
            self.assertEqual(evaluate_prospective(store, forecast)['races'][1]['status'], 'Pending')
            chart = store.preview(chart_xml(), 'chart.xml')
            store.save(chart['job_id'], {}, reviewer='Fixture')
            summary = evaluate_prospective(store, forecast)
            self.assertEqual(summary['races'][1]['status'], 'Completed')
            self.assertEqual(summary['races'][1]['predicted_name'], 'Synthetic Echo')
            self.assertEqual(summary['races'][1]['winner_name'], 'Synthetic Echo')
            self.assertEqual(summary['summary']['winner'], 1)
            self.assertEqual(len(summary['calibration']), 2)
            saved = records.history()
            criteria = filters({'track': 'Oaklawn', 'model': 'odds_free', 'mode': 'prospective'})
            history, groups = prospective_history(saved, store, criteria)
            self.assertEqual([(row['race'], row['status'], row['winner_name']) for row in history],
                             [('OP:2023-03-10:1', 'Completed', 'Synthetic Echo')])
            self.assertEqual(groups[0]['metrics']['winner'], 1)
            self.assertEqual(prospective_history(saved, store, filters({'mode': 'retrospective'})), ([], []))
            self.assertEqual(records.get(key), forecast)
