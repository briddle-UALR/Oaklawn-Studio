"""Readiness routing and separate result intake without model scoring."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'web'), str(ROOT / 'tools')]
from app import app
import form_model_review as review
import form_research as legacy
import unified_import_v1 as imports
from test_v212_form_inference import NAME, receipt, xml
from test_unified_import_v1 import chart_xml, pp_xml
from test_racing_form_features_v1 import entry


class ModelReviewTests(unittest.TestCase):
    def test_pdf_candidates_and_exact_source_missing_pattern(self):
        data = dict.fromkeys(review.shared.CONFIGS['with_morning_line'], .5)
        pattern = ['last_printed_finish_score', 'printed_finish_trend_last3']
        card = {'race_date': '2026-11-28', 'source_sha256': 'known', 'refused': {},
                'races': {1: [{'program_number': '1', 'features': data}],
                          2: [{'program_number': '2', 'features': data | {'morning_line_implied': None}}],
                          7: [{'program_number': '3', 'features': data | dict.fromkeys(pattern)}]}}
        audit = {'documents': {'2026-11-28': {'sha256': 'known'}},
                 'fold_missingness': {'3': {'catboost_19': {
                     'sample_unseen_signatures': [pattern],
                     'per_race_unseen_signature_runners': {'2026-11-28:7': 1}}}}}
        one, two, seven = review._pdf_rows(card, audit, True)
        self.assertEqual((one['candidate'], two['candidate'], seven['candidate']),
                         ('catboost_24', 'catboost_19', None))
        self.assertEqual(seven['unsupported'][0]['program'], '3')
        self.assertFalse(any(row['eligible'] for row in (one, two, seven)))
        other = review._pdf_rows(card | {'source_sha256': 'different'}, audit, True)[-1]
        self.assertFalse(other['unsupported'])
        self.assertFalse(other['audit_known'])

    def test_xml_uses_verified_receipt_and_keeps_rosters_distinct(self):
        blob = xml()
        job = {'original_name': NAME, 'file_sha256': sha256(blob).hexdigest()}
        study = legacy.Research()
        study.manifest = {'files': {f'fold_1_catboost_{n}.{ext}': 'hash' for n in (37, 42)
                                    for ext in ('json', 'cbm')}}
        with (patch.object(study, 'provenance', return_value=receipt(blob)),
              patch.object(legacy, '_checked_bytes'), patch.object(study, 'score') as scorer):
            _, rows = review._legacy_card(blob, job, study)
        scorer.assert_not_called()
        self.assertEqual((rows[0]['printed_model'], rows[0]['starter_model']), ('catboost_42', 'catboost_42'))
        self.assertEqual((rows[0]['published'], rows[0]['actual']), (3, 2))
        partial = xml([entry('1', 1), entry('2', 2), entry('3', 3, odds='')])
        with (patch.object(study, 'provenance', return_value=receipt(partial)),
              patch.object(legacy, '_checked_bytes')):
            _, fallback = review._legacy_card(partial, job | {'file_sha256': sha256(partial).hexdigest()}, study)
        self.assertEqual((fallback[0]['printed_model'], fallback[0]['starter_model']),
                         ('catboost_37', 'catboost_42'))
        with patch.object(study, 'provenance', return_value=receipt(blob + b' ')):
            _, rows = review._legacy_card(blob, job, study)
        self.assertFalse(rows[0]['eligible'])
        self.assertIn('archive receipt', rows[0]['reason'])

    def test_match_requires_distinct_starters_and_keeps_unmatched_printed_programs(self):
        entries = [{'entry_id': i, 'program_number': str(i), 'horse_name': f'Horse {i}',
                    'registration_id': None} for i in (1, 2, 3)]
        chart = [row | {'entry_id': row['entry_id'] + 20, 'job_id': 7, 'completeness': 'COMPLETE',
                         'finish_position': i, 'scratch_indicator': None}
                 for i, row in enumerate(entries[:2], 1)]
        result = review._result_status(entries, chart)
        self.assertEqual((result['starters'], result['unaccounted'], result['provisional']), (2, 1, 2))
        chart[0]['horse_name'] = 'Wrong horse'
        self.assertIn('requires review', review._result_status(entries, chart)['status'])

    def test_import_page_links_to_read_only_compatibility(self):
        with TemporaryDirectory() as folder:
            store = imports.ImportStore(Path(folder))
            job = store.preview(xml(), NAME)
            with (patch.object(imports, 'ImportStore', return_value=store), app.test_client() as client,
                  patch.object(legacy.Research, 'provenance', side_effect=legacy.Refused('No matching archive race')),
                  patch.object(review, 'model_catalog', return_value=([], {}, []))):
                base = f'/collector/racing-form/{job["job_id"]}'
                self.assertIn(b'Review model compatibility', client.get(base).data)
                response = client.get(base + '/model-review')
                self.assertEqual(response.status_code, 200)
                self.assertIn(b'No matching archive race', response.data)
                self.assertIn(b'No compatible recommendation', response.data)
                self.assertNotIn(b'id="form-ranking"', response.data)
                self.assertEqual(response.headers['Cache-Control'], 'no-store')

    def test_requested_race_missing_from_import_requires_explicit_reselection(self):
        with TemporaryDirectory() as folder:
            store = imports.ImportStore(Path(folder))
            job = store.preview(xml(), NAME)
            with patch.object(imports, 'ImportStore', return_value=store), app.test_client() as client:
                response = client.get(f'/predictions/racing-forms?job={job["job_id"]}&number=99')
        self.assertEqual(response.status_code, 422)
        self.assertIn(b'The requested race is absent from this import.', response.data)
        self.assertIn(b'<option value="" disabled selected>Choose a race</option>', response.data)
        self.assertNotIn(b'<option value="1" selected>', response.data)

    def test_saved_results_are_read_from_the_separate_chart(self):
        with TemporaryDirectory() as folder:
            store = imports.ImportStore(Path(folder))
            preview = store.preview(pp_xml(), 'card.xml')
            store.save(preview['job_id'], {}, reviewer='Fixture')
            job = store.job(preview['job_id'])
            card = {'track': 'OP', 'race_date': '2023-03-10',
                    'races': {1: [{'program_number': '1'}, {'program_number': '2'}],
                              2: [{'program_number': '1'}]}}
            self.assertEqual(review.historical_results(store, job, card)[1]['status'], 'Awaiting separate results')
            result = store.preview(chart_xml(), 'chart.xml')
            store.save(result['job_id'], {}, reviewer='Fixture')
            matched = review.historical_results(store, job, card)
            self.assertEqual(matched[1]['status'], 'Matched for outcome review')
            self.assertEqual(matched[1]['jobs'], [result['job_id']])
            self.assertEqual(matched[1]['starters'], 2)
            self.assertEqual(matched[2]['status'], 'Awaiting separate results')
