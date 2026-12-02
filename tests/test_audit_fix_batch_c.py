"""Audit remediation batch C (docs/FRONTEND_POST_STEP6_AUDIT.md M8 follow-up, M1, M3, M4 and a misleading message).

1. Review page: the five race-level labels are real <label for> labels; clicking one focuses its input.
2. Verify charts: a POST sent from a tab redirects back to that tab; without one, the redirect is exactly as before.
3. Horse History: a name search with no registration-ID identity offers the same name in Race results (navigation only).
4. Messages: a saved results page (HTML) no longer points to the disabled saved-page import, and the export's 250-row
   limit is stated beside the button instead of being flashed onto the next page.
Synthetic data only; every database is a temporary file."""
import io
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import data_access as da
import horse_history as hh
import phase2b_fixtures as fx
import test_web_verification as tv
from test_audit_fix_batch_a import form_values
from test_import_phase2b import FormFields
from test_racing_verification_v1 import chart_csv
from test_unified_import_v1 import DevStoreCase, card_csv, file_state
from test_web_horse_history import build_fixture

FIELDS = {'race_number': 'Race number', 'distance_furlongs': 'Distance (furlongs)', 'surface': 'Surface',
          'race_type': 'Race type', 'purse_usd': 'Purse (USD)'}


def shown(value):
    """How the review page prints an extracted value (the template's val macro)."""
    return '' if value is None else '%g' % value if isinstance(value, float) else str(value)


# --- 1. review-field labels ------------------------------------------------------------------------------------------
class RaceFieldLabelForTests(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.client = studio.app.test_client()
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)             # production databases untouched

    def page(self, data, name):
        job = self.store.preview(data, name)
        self.assertEqual(job['status'], 'PREVIEWED', job.get('message'))
        url = f'/collector/racing-form/{job["job_id"]}'
        return job, url, self.client.get(url).get_data(as_text=True)

    def test_each_label_focuses_its_own_input_in_every_race(self):
        for data, name in ((fx.drf_pdf(), 'drf.pdf'), (card_csv(), 'card.csv')):
            job, _url, body = self.page(data, name)
            fields, races = FormFields(body), job['parsed']['races']
            for i, race in enumerate(races):
                for field, label in FIELDS.items():
                    control = fields.control(f'race-{i}-{field}')
                    # A click on the visible label focuses exactly this input (label for -> one element with that id).
                    self.assertIs(fields.labelled(label.upper(), nth=i), control, (name, i, field))
                    self.assertEqual(control['tag'], 'input')
                    self.assertEqual(control['div'], next(lb for lb in fields.labels if lb['for'] == control['id'])['div'])
                    # The accessible name stays the batch B one: the visible text plus the race.
                    self.assertEqual(control['aria-label'], f'{label}, race {i + 1}')
                    self.assertEqual(control['value'], shown(race.get(field)), (name, i, field))   # value unchanged
            self.assertGreaterEqual(len(races), 1)
            ids = fields.ids
            self.assertEqual(len(ids), len(set(ids)), name)          # every id on the page is unique
            self.assertTrue(all(c.get('id') for c in fields.controls if re.fullmatch(r'race-\d+-\w+', c.get('name', ''))))
            if name == 'card.csv':
                self.assertGreaterEqual(len(races), 2)                # labels never point at another race's input

    def test_only_the_label_and_id_attributes_were_added(self):
        _job, _url, body = self.page(fx.drf_pdf(), 'drf.pdf')
        stripped = re.sub(r' (?:for|id)="race-\d+-(?:race_number|distance_furlongs|surface|race_type|purse_usd)"', '', body)
        for label in FIELDS.values():
            self.assertIn(f'<label>{label.upper()}</label>', stripped)            # the batch B markup, plus for/id only
            self.assertRegex(stripped, rf'<input aria-label="{re.escape(label)}, race 1" name="race-0-')
        self.assertEqual(len(re.findall(r'<label for="race-0-', body)), 7)     # 5 race fields + track and race date

    def test_validation_and_saving_are_unchanged(self):
        job, url, body = self.page(card_csv(), 'card.csv')
        token = re.search(r'name="_csrf" value="([^"]+)"', body).group(1)
        form = form_values(body)
        refused = self.client.post(url + '/save', data=dict(form, _csrf=token, **{'race-0-surface': 'Mud'}))
        self.assertEqual(refused.status_code, 422)
        page = refused.get_data(as_text=True)
        self.assertIn("surface &#39;Mud&#39; must be Dirt, Turf or Synthetic", page)
        self.assertEqual(FormFields(page).labelled('SURFACE', nth=0)['value'], 'Mud')   # kept, and still labelled
        self.assertEqual(self.store.job(job['job_id'])['status'], 'PREVIEWED')
        saved = self.client.post(url + '/save', data=dict(form, _csrf=token, **{'race-0-surface': 'Turf',
                                                                                 'race-1-race_type': 'Allowance'}))
        self.assertEqual(saved.status_code, 302)
        changed = {(c['record'].split()[0], c['field'], c['new_value']) for c in self.store.job(job['job_id'])['corrections']}
        self.assertTrue({('surface', 'Turf'), ('race_type', 'Allowance')} <= {(f, v) for _r, f, v in changed}, changed)


# --- 2. Verify charts: back to the tab after a POST -----------------------------------------------------------------
class VerifyTabRedirectTests(unittest.TestCase):
    setUp = tv.VerificationPageTests.setUp
    tearDown = tv.VerificationPageTests.tearDown
    csrf = tv.VerificationPageTests.csrf
    status = tv.VerificationPageTests.status

    def post(self, url, **form):
        r = self.client.post(url, data={'_csrf': self.csrf(), **form}, content_type='multipart/form-data')
        self.assertEqual(r.status_code, 302, (url, r.status_code))
        return r.headers['Location']

    def chart(self, **form):
        return self.post('/verification/upload', source_type='EQUIBASE_CHART', description='Equibase chart saved manually',
                         reviewer='Reviewer', attest='yes', file=(io.BytesIO(chart_csv()), 'chart.csv'), **form)

    def batch(self, **form):
        return self.post('/verification/batch', attest='yes', source_type='EQUIBASE_CHART', reviewer='Reviewer',
                         description='Equibase charts saved by hand', files=(io.BytesIO(chart_csv()), 'c.csv'), **form)

    def review(self, action, **form):
        return self.post('/verification/review', race_key=tv.KEY, action=action, reviewer='Reviewer', **form)

    def test_tab_pages_carry_back_tab_and_the_whole_page_does_not(self):
        self.chart()
        whole = self.client.get('/verification').get_data(as_text=True)
        self.assertNotIn('back_tab', whole)                              # no tab: byte-identical to before (Step 6 test)
        for tab, count in (('upload', 1), ('review', 2), ('coverage', 0), ('history', 0)):
            body = self.client.get(f'/verification?tab={tab}').get_data(as_text=True)
            self.assertEqual(body.count(f'<input type="hidden" name="back_tab" value="{tab}">'), count, tab)
            self.assertEqual(body.count('name="back_tab"'), count, tab)

    def test_without_a_tab_every_redirect_is_exactly_as_before(self):
        self.assertEqual(self.post('/verification/upload', attest='yes'), '/verification')            # no file
        self.assertEqual(self.chart(), '/verification')
        self.assertEqual(self.review('approve'), '/verification?status=')                             # refused
        self.assertEqual(self.review('approve', confirm='yes', back_status='MATCHED_PENDING_APPROVAL'),
                         '/verification?status=MATCHED_PENDING_APPROVAL')
        self.assertEqual(self.post('/verification/batch', attest='yes'), '/verification')             # no file
        self.assertEqual(self.post('/verification/batch', files=(io.BytesIO(chart_csv()), 'c.csv')), '/verification')
        self.assertEqual(self.batch(), '/verification?batch=1')
        self.assertEqual(self.post('/verification/bulk-approve', reviewer='R'), '/verification')

    def test_unknown_tabs_are_ignored(self):
        for bad in ('', 'bogus', 'UPLOAD', 'upload ', '<script>', 'https://example.com'):
            self.assertEqual(self.post('/verification/upload', attest='yes', back_tab=bad), '/verification', bad)
            self.assertEqual(self.review('approve', back_tab=bad), '/verification?status=', bad)

    def test_each_action_returns_to_its_tab(self):
        self.assertEqual(self.post('/verification/batch', attest='yes', back_tab='upload'), '/verification?tab=upload')
        self.assertEqual(self.post('/verification/batch', back_tab='upload', files=(io.BytesIO(b'x'), 'c.csv')),
                         '/verification?tab=upload')                                                     # not attested
        self.assertEqual(self.post('/verification/upload', back_tab='upload'), '/verification?tab=upload')
        self.assertEqual(self.chart(back_tab='upload'), '/verification?tab=upload')
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        self.assertEqual(self.review('approve', back_tab='review', back_status='MATCHED_PENDING_APPROVAL'),
                         '/verification?status=MATCHED_PENDING_APPROVAL&tab=review')       # status filter kept as well
        self.assertEqual(self.post('/verification/bulk-approve', back_tab='review', reviewer='R'), '/verification?tab=review')

    def test_a_tabbed_batch_upload_lands_where_its_results_are_listed(self):
        loc = self.batch(back_tab='upload')
        self.assertEqual(loc, '/verification?batch=1&tab=review')
        body = self.client.get(loc).get_data(as_text=True)
        self.assertIn('BATCH 1 RESULTS', body)                       # the Upload tab would hide them
        self.assertIn('Nothing was approved.', body)

    def test_approval_rules_reviewer_and_records_are_unchanged(self):
        self.chart(back_tab='upload')
        self.review('approve', back_tab='review')                                    # not confirmed
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        page = self.client.get('/verification?tab=review').get_data(as_text=True)
        self.assertIn('approval must be confirmed explicitly', page)                 # the flash shows on the tab
        self.review('approve', back_tab='review', confirm='yes', note='checked on a tab')
        self.assertEqual(self.status(), 'APPROVED')
        self.assertIn('approve recorded by Reviewer', self.client.get('/verification?tab=review').get_data(as_text=True))
        history = self.client.get('/verification?tab=history').get_data(as_text=True)
        self.assertIn('checked on a tab', history)
        self.assertIn('Reviewer', history)
        self.review('reject', back_tab='review')                                      # no reason: refused as before
        self.assertEqual(self.status(), 'APPROVED')

    def test_csrf_is_still_required(self):
        self.client.get('/verification')
        for url in ('/verification/review', '/verification/batch', '/verification/bulk-approve', '/verification/upload'):
            r = self.client.post(url, data={'_csrf': 'wrong', 'back_tab': 'review', 'race_key': tv.KEY,
                                            'action': 'approve', 'confirm': 'yes', 'reviewer': 'R'})
            self.assertEqual(r.status_code, 400, url)
        self.assertEqual(self.status(), 'UNVERIFIED')

    def test_too_large_upload_returns_to_the_tab_it_came_from(self):
        self.csrf()
        with patch.object(studio, 'BATCH_UPLOAD_LIMIT', 1024):
            def oversized(**headers):
                r = self.client.post('/verification/batch', data={'files': (io.BytesIO(b'x' * 4096), 'big.csv')},
                                     content_type='multipart/form-data', headers=headers)
                self.assertEqual(r.status_code, 302)
                return r.headers['Location']
            self.assertEqual(oversized(), '/verification')                                                # as before
            self.assertEqual(oversized(Referer='http://localhost/verification?tab=upload'), '/verification?tab=upload')
            self.assertEqual(oversized(Referer='http://localhost/verification'), '/verification')
            self.assertEqual(oversized(Referer='http://localhost/verification?tab=bogus'), '/verification')
            self.assertEqual(oversized(Referer='http://elsewhere.test/verification?tab=upload'), '/verification')
            self.assertEqual(oversized(Referer='http://localhost/collector?tab=upload'), '/verification')
        self.assertIn('batch limit', self.client.get('/verification?tab=upload').get_data(as_text=True))


# --- 3. Horse History: no registration-ID match -> Race results -----------------------------------------------------
class HorseHistoryResultsLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths = build_fixture(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        studio.app.config['TESTING'] = True
        self.client = studio.app.test_client()
        self.store = hh.HorseHistory(self.paths)
        patcher = patch.object(hh, 'STORE', self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def get(self, url):
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200, url)
        return r.get_data(as_text=True)

    def test_no_identity_offers_race_results_for_the_same_name(self):
        for q, href in (('zzzz', '/results?horse=zzzz&amp;search=1'),
                        ('Synthetic Runner 28', '/results?horse=Synthetic+Runner+28&amp;search=1'),
                        ('Mystery', '/results?horse=Mystery&amp;search=1')):     # only a chart entry without an ID
            body = self.get('/results/horses?q=' + q.replace(' ', '+'))
            self.assertIn('data-results-link', body, q)
            self.assertIn(f'href="{href}"', body, q)
            self.assertIn('No horse with a registration ID matches', body)
            self.assertIn('Records that share a name are not joined', body)
        self.assertIn('NO REGISTRATION ID', self.get('/results/horses?q=Mystery'))   # the unresolved row is still listed

    def test_no_link_when_an_identity_matches_or_for_an_id_search(self):
        for q in ('Test+Runner', 'T001', 'runner', 'Twin+Name', '12345', '', '+'):
            self.assertNotIn('data-results-link', self.get('/results/horses?q=' + q), q)
        self.assertNotIn('data-results-link', self.get('/results/horses'))           # no search yet

    def test_the_link_is_navigation_only(self):
        body = self.get('/results/horses?q=zzzz')
        href = re.search(r'<a class="text-link" href="([^"]+)">Search Race results', body).group(1).replace('&amp;', '&')
        results = self.get(href)
        self.assertNotIn('No search yet', results)                                     # it runs the search
        self.assertIn('value="zzzz"', results)
        self.assertNotIn('/results/horses/id/', body)                                  # no identity is offered or made
        self.assertEqual(self.store.search('Twin Name')['total'], 2)                    # twins stay separate
        self.assertIn('Twin', self.get('/results/horses/id/T002'))                     # profiles unchanged
        self.assertIn('EXACT ID', self.get('/results/horses?q=T001'))


# --- 4. messages -------------------------------------------------------------------------------------------------
class SavedHtmlMessageTests(DevStoreCase):
    # Phase 2D S4 changed what this message describes: saved Oaklawn results pages ARE now read (into an existing v5
    # development store, with a reviewer-entered race date); the older import into the protected database stays
    # refused. The message must still be accurate, and nothing may be guessed.
    def test_saved_results_page_message_is_accurate(self):
        with closing(self.store.connect()):                                          # an existing v5 development store
            pass
        job = self.store.preview(b'<html><body><p>No race results here</p></body></html>', 'saved.html')
        self.assertEqual((job['status'], job['provider']), ('UNSUPPORTED', 'SAVED_HTML'))
        self.assertNotIn('form on this page', job['message'])
        self.assertIn('not a saved Oaklawn results page', job['message'])
        self.assertIn('Nothing is guessed', job['message'])
        body = studio.app.test_client().get(f'/collector/racing-form/{job["job_id"]}').get_data(as_text=True)
        self.assertIn('is not a saved Oaklawn results page', body)
        undated = self.store.preview(b'<html><body><h3>Race 1</h3></body></html>', 'dated.html')
        self.assertEqual(undated['status'], 'REJECTED')
        self.assertIn('needs its official race date', undated['message'])                     # the race date is never guessed


class ExportLimitTests(unittest.TestCase):
    ROWS = 251

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / 'history.sqlite3'
        with closing(sqlite3.connect(cls.db)) as c, c:
            c.execute('CREATE TABLE race_results (race_date TEXT, track TEXT, race_number INTEGER, horse TEXT, '
                      'finish_position INTEGER, won INTEGER, jockey TEXT, trainer TEXT, distance_furlongs REAL, surface TEXT)')
            c.executemany('INSERT INTO race_results VALUES (?,?,?,?,?,?,?,?,?,?)',
                          (((date(2000, 1, 1) + timedelta(days=n // 10)).isoformat(), 'OP', n % 10 + 1,
                            f'Synthetic Horse {n}' if n else 'Lonely Synthetic', 1, 1, 'J', 'T', 6.0, 'Dirt')
                           for n in range(cls.ROWS)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(da.SOURCES, {'history': (self.db,) + da.SOURCES['history'][1:]}))
        self.client = studio.app.test_client()

    def test_limit_is_stated_beside_the_button(self):
        body = self.client.get('/results?source=history&search=1').get_data(as_text=True)
        note = re.search(r'<p class="muted-note" id="export-note">([^<]+)</p>', body)
        self.assertEqual(note.group(1), 'Export downloads the first 250 of these 251 runner records. '
                                        'Narrow the search (horse, track or dates) to export the rest.')
        self.assertIn('aria-describedby="export-note"><svg class="ico"><use href="#i-download"/></svg> Export first 250', body)
        small = self.client.get('/results?source=history&horse=Lonely').get_data(as_text=True)
        self.assertIn('Export first 250', small)                                       # 1 row: button, no note
        self.assertNotIn('export-note', small)

    def test_export_data_unchanged_and_no_warning_on_the_next_page(self):
        r = self.client.get('/results/export?source=history')
        self.assertEqual(r.status_code, 200)
        content, truncated = da.export_csv('history', {k: '' for k in ('horse', 'track', 'race_date', 'to_date')})
        self.assertTrue(truncated)
        self.assertEqual(r.data, content.encode('utf-8-sig'))                           # same 250 rows, same bytes
        self.assertEqual(len(r.data.decode('utf-8-sig').splitlines()), 251)              # header + 250
        self.assertEqual(r.headers['Content-Disposition'], 'attachment; filename=oaklawn_history_results.csv')
        with self.client.session_transaction() as s:
            self.assertFalse(s.get('_flashes'))                                          # nothing queued
        self.assertNotIn('limited to the first 250', self.client.get('/results').get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
