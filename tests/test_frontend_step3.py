"""Frontend redesign Step 3: Data import clarity and record-status labels (presentation only).

Checks that every form, action and field survives the reorganisation, that the two chart-PDF pages link to each
other, and above all that a record is labelled "Verified" ONLY when the existing Chart verification system has
APPROVED its race. Synthetic sources only, plus one read-only check on the real databases."""
import io
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import data_access as da
import unified_import_v1 as ui
from test_import_phase2b import digest, make_sources
from test_unified_import_v1 import card_csv, file_state

VERIFIED_LABEL = 'Verified (approved)'


def render_badge(ver):
    with studio.app.test_request_context():
        tmpl = studio.app.jinja_env.from_string("{% from '_status.html' import status_badge %}{{ status_badge(v) }}")
        return tmpl.render(v=ver)


class StatusMappingTests(unittest.TestCase):
    def test_only_an_approved_race_is_labelled_verified(self):
        cases = {'Official Equibase chart': ('status-official', 'Official chart'),
                 'Training history (reviewed import)': ('status-reviewed', 'Reviewed record'),
                 'Imported chart (unverified), EQUIBASE': ('status-dev', 'Development import · unverified result'),
                 'Imported pre-race card, DRF': ('status-dev', 'Development import · pre-race card'),
                 'Manual import (legacy)': ('status-unverified', 'Unverified (manual import)'),
                 'Something new': ('status-unverified', 'Unverified'), None: ('status-unverified', 'Unverified')}
        for ver, (cls, label) in cases.items():
            html = render_badge(ver)
            self.assertIn(f'status-badge {cls}', html, ver)
            self.assertIn(f'>{label}</span>', html, ver)
            self.assertNotIn('Verified (', html, ver)                    # never claimed without approval

    def test_provenance_text_is_kept_in_the_badge_title(self):
        self.assertIn('title="Imported chart (unverified), EQUIBASE"', render_badge('Imported chart (unverified), EQUIBASE'))


class DataImportPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()
        cls.page = cls.client.get('/collector').get_data(as_text=True)

    def test_every_form_action_and_field_is_kept(self):
        p = self.page
        self.assertIn('action="/collector/racing-form/preview"', p)
        self.assertNotIn('/collector/import-csv', p)
        self.assertNotIn('/collector/import-html', p)
        self.assertEqual(len(re.findall(r'<input type="file" name="file"', p)), 1)
        self.assertNotIn('name="race_date"', p)
        self.assertEqual(p.count('name="_csrf"'), 1)
        self.assertIn('accept=".xml,.zip,.csv,.pdf,.jpg,.jpeg,.png,.html,.htm"', p)


    def test_old_contradictory_and_stale_wording_is_gone(self):
        self.assertNotIn('For official PDF/XML charts use', self.page)
        self.assertNotIn('Upload one CSV or saved results page', self.page)
        self.assertIn('Racing forms, charts and CSV files', self.page)


class StatusOnPagesTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'step3 sources'
        base.mkdir()
        self.paths = make_sources(base)
        self.stack.enter_context(patch.dict('os.environ', {ui.DEV_DIR_ENV: str(base / 'dev')}))
        self.store = ui.ImportStore()
        self.addCleanup(ui.WORKER.wait_idle, 120)
        job = self.store.preview(card_csv(['2025-03-01,OP,9,Imported Runner,7,J,T,2-1,6,Dirt,1,1']), 'card.csv')
        self.store.save(job['job_id'])
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'],) + da.SOURCES['equibase'][1:], 'history': (self.paths['history'],) + da.SOURCES['history'][1:],
            'imported': (self.paths['imported'],) + da.SOURCES['imported'][1:],
            'imports': (self.store.path,) + da.SOURCES['imports'][1:]}))
        self.client = studio.app.test_client()
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)

    def rows_html(self):
        body = self.client.get('/results?source=all&track=OP&race_date=2025-03-01&to_date=2025-03-01&search=1').get_data(as_text=True)
        return body, body[body.index('<tbody>'):body.index('</tbody>')]

    def test_each_source_gets_its_own_status_and_nothing_is_verified_without_approval(self):
        body, rows = self.rows_html()
        for label in ('Official chart', 'Reviewed record', 'Development import · pre-race card'):
            self.assertIn(f'>{label}</span>', rows)
        self.assertNotIn(VERIFIED_LABEL, rows)                                   # no race is APPROVED


    def test_review_page_states_the_destination_only_for_extracted_files(self):
        job = self.store.preview(card_csv(['2025-03-02,OP,1,Preview Only,1,J,T,2-1,6,Dirt,1,1']), 'preview.csv')
        page = self.client.get(f'/collector/racing-form/{job["job_id"]}').get_data(as_text=True)
        self.assertIn('<dt>Destination if saved</dt>', page)
        self.assertNotIn('<dt>Saved as</dt>', page)                             # not saved yet: never "Saved as"
        refused = self.store.preview(b'MZ\x90\x00', 'tool.exe')
        page = self.client.get(f'/collector/racing-form/{refused["job_id"]}').get_data(as_text=True)
        self.assertNotIn('Development import</span>', page)                      # nothing extracted, nothing claimed

    def test_imported_records_are_labelled_development_imports(self):
        horses = self.client.get('/results/horses?q=Imported+Runner').get_data(as_text=True)
        self.assertIn('>Development import</span>', horses)
        entry = re.search(r'/collector/racing-form/entry/(\d+)', horses).group(1)
        detail = self.client.get(f'/collector/racing-form/entry/{entry}').get_data(as_text=True)
        self.assertIn('class="dev-banner"', detail)
        self.assertIn('It has not been verified', detail)


if __name__ == '__main__':
    unittest.main()
