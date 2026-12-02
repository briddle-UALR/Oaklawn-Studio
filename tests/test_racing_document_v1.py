"""V2.11 classification, race matching and prediction readiness with synthetic imports."""
import hashlib
import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, pp_xml

import app as studio
import racing_document_v1 as rd
import v2_research as research


class DocumentTests(DevStoreCase):
    def test_content_labels_and_separate_saved_records(self):
        card, _ = self.saved(pp_xml(), 'pretend-results.xml')
        auto = rd.classify(self.store.job(card['job_id']))
        self.assertEqual(auto['label'], 'PRE_RACE_FORM')
        self.assertGreater(auto['history_wins'], 0)
        self.assertEqual(auto['results'], 0)

        chart, _ = self.saved(chart_xml(), 'pretend-card.xml')
        self.assertEqual(rd.classify(self.store.job(chart['job_id']))['label'], 'POST_RACE_RESULTS')
        combined_csv = (b'race_date,track,race_number,horse,program_number,morning_line,finish_position\n'
                        b'2023-03-10,OP,2,Synthetic Golf,1,4-1,1\n'
                        b'2023-03-10,OP,2,Synthetic Hotel,2,6-1,2\n')
        combined = self.store.preview(combined_csv, 'combined.csv')
        self.assertEqual(rd.classify(self.store.job(combined['job_id']))['label'], 'COMBINED')
        self.store.save(combined['job_id'], reviewer='Reviewer')
        incomplete = self.store.preview(b'invalid data', 'incomplete.csv')
        self.assertEqual(rd.classify(self.store.job(incomplete['job_id']))['label'], 'UNKNOWN_INCOMPLETE')

        first, second = rd.race_board(self.store.path)
        self.assertEqual(first['status'], 'Awaiting verification')
        self.assertEqual(first['result_entries'], 2)
        self.assertEqual(len(first['scratched']), 1)
        self.assertEqual(first['match']['unverified'], 2)
        for pair in first['match']['pairs']:
            self.assertNotIn('finish_position', pair['card'])
            self.assertNotIn('morning_line', pair['result'])
        self.assertEqual(second['status'], 'Incomplete')
        self.assertIn('Combined document', [doc['label'] for doc in second['documents']])
        self.assertEqual(self.count('results'), 4)
        self.assertFalse(rd.DocumentLabels(self.dir).path.exists())

    def test_classification_review_requires_csrf_and_keeps_import_bytes(self):
        job, _ = self.saved(pp_xml(), 'original.xml')
        jid = job['job_id']
        client = studio.app.test_client()
        url = f'/collector/racing-form/{jid}'
        action = url + '/classify'
        page = client.get(url).get_data(as_text=True)
        self.assertIn('Correct document type', page)
        self.assertIn('earlier-race win', page)
        with client.session_transaction() as session:
            form = {'_csrf': session['_csrf'], 'classification_reviewer': '  Jane   Reviewer  ', 'reason': 'Page is missing'}
        original, _ = self.store.source_file(jid)
        before = (self.store.path.read_bytes(), original.read_bytes())
        labels = rd.DocumentLabels(self.dir)

        self.assertEqual(client.post(action, data={'document_type': 'UNKNOWN_INCOMPLETE'}).status_code, 400)
        for label, reviewer in (('POST_RACE_RESULTS', form['classification_reviewer']),
                                ('typo', form['classification_reviewer']), ('UNKNOWN_INCOMPLETE', '')):
            response = client.post(action, data=form | {'document_type': label, 'classification_reviewer': reviewer})
            self.assertEqual(response.status_code, 302)
        self.assertFalse(labels.path.exists())

        response = client.post(action, data=form | {'document_type': 'UNKNOWN_INCOMPLETE'}, follow_redirects=True)
        body = response.get_data(as_text=True)
        self.assertIn('Automatic classification · Pre-race form', body)
        self.assertIn('Unknown or incomplete recorded by Jane Reviewer', body)
        self.assertIn('Unknown or incomplete', client.get('/collector').get_data(as_text=True))
        board = client.get('/results/imported').get_data(as_text=True)
        self.assertIn('Unknown or incomplete', board)
        self.assertIn('Card · 2 entries', board)

        client.post(action, data=form | {'document_type': 'PRE_RACE_FORM'})
        current = self.store.job(jid)
        self.assertEqual(rd.effective(current, labels)['label'], 'PRE_RACE_FORM')
        self.assertIsNone(labels.latest(jid, 'different file'))
        with closing(sqlite3.connect(labels.path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM labels').fetchone()[0], 2)
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("UPDATE labels SET reviewer = 'Someone else'")
        self.assertEqual((self.store.path.read_bytes(), original.read_bytes()), before)

    def test_matching_prefers_registration_ids_and_refuses_ambiguous_fallback(self):
        def runner(i, program, name, registration=None):
            return dict(entry_id=i, program_number=program, horse_name=name, registration_id=registration)

        card = [runner(1, '1', 'Same Name'), runner(2, '2', 'Known', 'REG2'),
                runner(3, None, 'No Program'), runner(4, '4', 'ID Conflict', 'REG4'),
                runner(5, '5', 'Ambiguous')]
        chart = [runner(6, '1', 'Same Name', 'REG2'), runner(7, None, 'No Program'),
                 runner(8, '4', 'ID Conflict', 'OTHER'),
                 runner(9, '5', 'Ambiguous'), runner(10, '5', 'Ambiguous')]
        matched = rd.match_entries(card, chart)
        self.assertEqual([(p['card']['entry_id'], p['result']['entry_id']) for p in matched['pairs']], [(2, 6)])
        self.assertEqual((matched['verified'], matched['unverified']), (1, 0))

    def test_race_board_uses_current_entry_versions(self):
        job, _ = self.saved(pp_xml(), 'card.xml')
        self.saved(chart_xml(), 'chart.xml')
        jid = job['job_id']
        self.store.correct(jid, {'entry-0-0-horse_name': 'Corrected Echo'}, reviewer='Jane', reason='Checked spelling',
                           base_token=self.store.current_version(jid)['token'])
        first = rd.race_board(self.store.path)[0]
        self.assertEqual(first['card_entries'], 2)
        self.assertEqual(first['match']['unverified'], 1)
        self.assertEqual(first['match']['card_only'][0]['horse_name'], 'Corrected Echo')
        self.assertEqual(self.count('entries'), 9)

    def test_navigation_status_filters_and_empty_view(self):
        client = studio.app.test_client()
        self.assertIn('No imported races yet', client.get('/results/imported').get_data(as_text=True))
        self.assertFalse(self.store.path.exists())
        self.assertIn('href="/results/imported"', client.get('/results').get_data(as_text=True))
        self.saved(card_csv(), 'cards.csv')
        self.saved(chart_xml(), 'chart.xml')
        pre = client.get('/results/imported?kind=pre-race&status=Awaiting+results').get_data(as_text=True)
        self.assertIn('aria-current="page">Imported races', pre)
        self.assertIn('cards.csv', pre)
        self.assertNotIn('chart.xml', pre)
        self.assertIn('Missing card fields', pre)
        post = client.get('/results/imported?kind=completed&status=Results+received').get_data(as_text=True)
        self.assertIn('chart.xml', post)
        self.assertIn('Race card required', post)
        self.assertNotIn('cards.csv', post)

    def test_readiness_uses_verified_feature_metadata_and_fails_closed(self):
        self.dir.mkdir()
        keys = ('primary', 'secondary_no_market', 'academic_logistic_full')
        columns = ['post_position', 'jockey_90d_starts']
        contents = json.dumps(columns).encode()
        files = {}
        for key in keys:
            name = f'{key}_features.json'
            (self.dir / name).write_bytes(contents)
            files[name] = hashlib.sha256(contents).hexdigest()
        (self.dir / 'FROZEN.json').write_text(json.dumps({'files': files, 'models': {key: {'features': columns} for key in keys}}),
                                              encoding='utf-8')
        client = studio.app.test_client()
        with patch.object(research, 'frozen_dir', return_value=self.dir):
            body = client.get('/results/imported').get_data(as_text=True)
            self.assertIn('jockey_90d_starts', body)
            self.assertIn('Features requiring additional sources', body)
            self.assertNotIn('Generate Predictions', body)
            (self.dir / 'primary_features.json').write_text('[]', encoding='utf-8')
            body = client.get('/results/imported').get_data(as_text=True)
            self.assertIn('Model feature lists unavailable', body)
            self.assertIn('changed since the models were frozen', body)
