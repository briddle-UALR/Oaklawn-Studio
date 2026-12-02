import io
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
import verification_data
import racing_verification_v1 as rv
from app import app
from test_racing_verification_v1 import RUNNERS, KEY, seed_results, chart_csv

REAL_PDF = sorted((ROOT / 'data' / 'oaklawn_public' / 'chart_imports_v1' / 'pdf').glob('2026-05-01_R01__*.pdf'))


class VerificationPageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.db = self.dir / 'public.sqlite3'
        with closing(sqlite3.connect(self.db)) as c, c:
            seed_results(c)
        self.patches = [patch.object(verification_data, 'DB', self.db),
                        patch.object(verification_data, 'BACKUPS', self.dir / 'backups'),
                        patch.object(rv, 'ROOT', self.dir), patch.object(rv, 'STORE', self.dir / 'store')]
        for p in self.patches:
            p.start()
        app.config['TESTING'] = True
        self.client = app.test_client()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def csrf(self):
        self.client.get('/verification')
        with self.client.session_transaction() as s:
            return s['_csrf']

    def upload(self, data, name='chart.csv', attest='yes'):
        form = {'_csrf': self.csrf(), 'source_type': 'EQUIBASE_CHART', 'description': 'Equibase chart saved manually',
                'reviewer': 'Reviewer', 'file': (io.BytesIO(data), name)}
        if attest:
            form['attest'] = attest
        return self.client.post('/verification/upload', data=form, content_type='multipart/form-data', follow_redirects=True)

    def review(self, action, **extra):
        form = {'_csrf': self.csrf(), 'race_key': KEY, 'action': action, 'reviewer': 'Reviewer', **extra}
        return self.client.post('/verification/review', data=form, follow_redirects=True)

    def status(self):
        with closing(sqlite3.connect(self.db)) as c:
            return rv.statuses(c)[KEY]

    def test_page_starts_unverified(self):
        r = self.client.get('/verification')
        self.assertEqual(r.status_code, 200)
        for text in (b'Chart <em>verification</em>', b'No charts uploaded', KEY.encode(), b'UNVERIFIED'):
            self.assertIn(text, r.data)

    def test_upload_requires_attestation_and_csrf(self):
        r = self.upload(chart_csv(), attest=None)
        self.assertIn(b'Confirm that you obtained', r.data)
        self.assertEqual(self.status(), 'UNVERIFIED')
        bad = self.client.post('/verification/upload', data={'_csrf': 'wrong'}, content_type='multipart/form-data')
        self.assertEqual(bad.status_code, 400)

    def test_upload_compare_approve_flow(self):
        r = self.upload(chart_csv())
        self.assertIn(b'RESULTS_TEMPLATE_CSV stored: 1 race(s): 1 match.', r.data)
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        self.assertTrue(list((self.dir / 'backups').glob('*_before_chart_upload_*.sqlite3')))
        r = self.review('approve')
        self.assertIn(b'approval must be confirmed explicitly', r.data)
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        r = self.review('approve', confirm='yes', note='checked against chart')
        self.assertIn(b'approve recorded by Reviewer', r.data)
        self.assertEqual(self.status(), 'APPROVED')
        page = self.client.get('/verification').data
        self.assertIn(b'checked against chart', page)          # audit history
        self.assertIn(b'Equibase chart saved manually', page)  # provenance
        with closing(sqlite3.connect(self.db)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM results_entries').fetchone()[0], len(RUNNERS))

    def test_conflicting_upload_and_reject(self):
        r = self.upload(chart_csv([('Synthetic Runner 11', 'STARTER', 2, 0), ('Synthetic Runner 18', 'STARTER', 1, 0)] + RUNNERS[2:]))
        self.assertIn(b'1 conflict', r.data)
        self.assertIn(b'finish mismatch: Synthetic Runner 11', r.data)
        self.assertIn(b'reviewer name and a reason are required', self.review('reject').data)
        self.review('reject', note='chart and stored results disagree on winner')
        self.assertEqual(self.status(), 'REJECTED')

    def test_bad_file_is_refused_cleanly(self):
        r = self.upload(b'not a chart', name='chart.docx')
        self.assertIn(b'Chart not accepted', r.data)
        with closing(sqlite3.connect(self.db)) as c:
            self.assertFalse(rv.has_table(c, 'verification_sources'))

    def test_template_download(self):
        r = self.client.get('/verification/template.csv')
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.data.lstrip(b'\xef\xbb\xbf').startswith(b'race_date,track,race_number,horse'))

    def test_chart_checklist_and_manifest_downloads(self):
        page = self.client.get('/verification').data
        self.assertIn(b'Charts still needed', page)
        self.assertIn(b'DT=12%2F28%2F2025&amp;RN=4&amp;TRK=OP', page)
        r = self.client.get('/verification/checklist.csv')
        self.assertEqual(r.status_code, 200)
        text = r.data.decode('utf-8-sig')
        self.assertTrue(text.startswith('race_date,track,race_number,post_time_local'))
        self.assertIn('2025-12-28,OP,4,13:55', text)
        self.assertIn('NEEDED', self.client.get('/verification/manifest.csv').data.decode('utf-8-sig'))
        self.assertEqual(self.client.get('/verification/other.csv').status_code, 404)
        self.upload(chart_csv())
        self.review('approve', confirm='yes')
        self.assertNotIn('2025-12-28,OP,4', self.client.get('/verification/checklist.csv').data.decode('utf-8-sig'))

    def batch_upload(self, files, attest='yes'):
        form = {'_csrf': self.csrf(), 'source_type': 'EQUIBASE_CHART', 'description': 'Equibase charts saved by hand',
                'reviewer': 'Reviewer', 'files': [(io.BytesIO(d), n) for n, d in files]}
        if attest:
            form['attest'] = attest
        return self.client.post('/verification/batch', data=form, content_type='multipart/form-data', follow_redirects=True)

    def test_batch_upload_zip_report_and_bulk_approval(self):
        import zipfile
        z = io.BytesIO()
        with zipfile.ZipFile(z, 'w') as zf:
            zf.writestr('charts/r4.csv', chart_csv())
            zf.writestr('../escape.csv', chart_csv())
        r = self.batch_upload([('charts.zip', z.getvalue()), ('copy.csv', chart_csv()), ('fake.pdf', b'nope')])
        self.assertIn(b'Batch 1:', r.data)
        self.assertIn(b'Nothing was approved.', r.data)
        self.assertIn(b'BATCH 1 RESULTS', r.data)
        self.assertIn(b'unsafe path in ZIP', r.data)          # the whole unsafe ZIP is rejected
        self.assertIn(b'Bulk review', r.data)
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        csv_text = self.client.get('/verification/batch/1.csv').data.decode('utf-8-sig')
        self.assertTrue(csv_text.startswith('batch_id,seq,filename'))
        self.assertIn('copy.csv', csv_text)
        self.assertEqual(self.client.get('/verification/batch/99.csv').status_code, 404)
        approve = {'_csrf': self.csrf(), 'race_keys': [KEY], 'reviewer': 'Reviewer'}
        r = self.client.post('/verification/bulk-approve', data=approve, follow_redirects=True)
        self.assertIn(b'needs your name and the confirmation box', r.data)
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        r = self.client.post('/verification/bulk-approve', data=dict(approve, _csrf=self.csrf(), confirm='yes'), follow_redirects=True)
        self.assertIn(b'1 race(s) approved by Reviewer', r.data)
        self.assertEqual(self.status(), 'APPROVED')
        report = self.client.get('/verification/report.csv').data.decode('utf-8-sig')
        self.assertIn(f'{KEY},2025-12-28,OP,4,IMPORT,APPROVED,MATCH', report)

    def test_batch_requires_files_attestation_and_csrf(self):
        self.assertIn(b'Choose or drop one or more chart files', self.batch_upload([]).data)
        self.assertIn(b'Confirm that you obtained these charts', self.batch_upload([('r.csv', chart_csv())], attest=None).data)
        self.assertEqual(self.client.post('/verification/batch', data={'_csrf': 'x'}).status_code, 400)
        self.assertEqual(self.status(), 'UNVERIFIED')


    @unittest.skipUnless(REAL_PDF, 'saved Equibase chart PDF not present')
    def test_real_equibase_pdf_through_existing_importer(self):
        r = self.upload(REAL_PDF[0].read_bytes(), name='chart.pdf')
        self.assertIn(b'EQUIBASE_GPS_PDF stored', r.data)
        self.assertIn(b'not in archive', r.data)
        self.assertIn(b'OP:2026-05-01:1', r.data)   # reported as a missing record
        self.assertEqual(self.status(), 'UNVERIFIED')


if __name__ == '__main__':
    unittest.main()
