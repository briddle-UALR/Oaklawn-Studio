"""Audit remediation batch A (docs/FRONTEND_POST_STEP6_AUDIT.md H1, H2, H3).

H1: a refused review save re-renders the page with every submitted value, so one invalid field never discards the
    other corrections; nothing is written, the original upload is untouched and nothing is kept in the session.
H2: "verified" is reserved for races APPROVED in Verify charts (or a plain negation of it).
H3: the two older imports that write the protected data/horse_results.sqlite are refused server-side, fail-closed,
    with no request-controlled bypass; tested against disposable copies. Synthetic data only."""
import hashlib
import html
import io
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import unified_import_v1 as ui
import phase2b_fixtures as fx
from test_unified_import_v1 import DevStoreCase, card_csv, file_state

PROTECTED_LEGACY_DB = ROOT / 'data' / 'horse_results.sqlite'
INPUT_RE = re.compile(r'<input\b[^>]*>')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def form_values(page):
    """What a browser would submit from the review form: text inputs with their values, checked boxes only."""
    form = page[page.index('action="/collector/racing-form/'):]
    out = {}
    for tag in INPUT_RE.findall(form):
        name = re.search(r'\bname="([^"]+)"', tag)
        if not name:
            continue
        if 'type="checkbox"' in tag:
            if ' checked' in tag:
                out[name.group(1)] = '1'
            continue
        value = re.search(r'\bvalue="([^"]*)"', tag)
        out[name.group(1)] = html.unescape(value.group(1)) if value else ''
    return out


def input_value(page, name):
    tag = re.search(rf'<input\b[^>]*\bname="{re.escape(name)}"[^>]*>', page).group(0)
    value = re.search(r'\bvalue="([^"]*)"', tag)
    return html.unescape(value.group(1)) if value else None


class RefusedSaveKeepsCorrectionsTests(DevStoreCase):
    def setUp(self):
        super().setUp()
        studio.app.config['TESTING'] = True
        self.client = studio.app.test_client()
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)              # production databases untouched

    def open_job(self, data, name):
        job = self.store.preview(data, name)
        self.assertEqual(job['status'], 'PREVIEWED', job.get('message'))
        url = f'/collector/racing-form/{job["job_id"]}'
        page = self.client.get(url).get_data(as_text=True)
        return job, url, page, form_values(page)

    def token(self, page):
        return re.search(r'name="_csrf" value="([^"]+)"', page).group(1)

    def test_one_invalid_field_keeps_every_other_correction(self):
        job, url, page, form = self.open_job(card_csv(), 'card.csv')
        original = self.store.source_file(job['job_id'])[0]
        original_sha = sha(original)
        form.update({'entry-0-0-jockey_name': 'Corrected Jockey', 'entry-0-1-trainer_name': 'Corrected Trainer',
                     'race-0-race_type': 'Allowance', 'entry-1-0-morning_line': 'abc'})       # the last one is invalid
        r = self.client.post(url + '/save', data=dict(form, _csrf=self.token(page), reviewer='Reviewer One'))
        self.assertEqual(r.status_code, 422)                    # rendered, not redirected
        body = r.get_data(as_text=True)
        self.assertIn('role="alert"', body)
        self.assertIn("morning line &#39;abc&#39; must look like 5-2", body)          # the specific error
        self.assertIn('Nothing was written', body)
        for name, value in (('entry-0-0-jockey_name', 'Corrected Jockey'), ('entry-0-1-trainer_name', 'Corrected Trainer'),
                            ('race-0-race_type', 'Allowance'), ('entry-1-0-morning_line', 'abc'), ('reviewer', 'Reviewer One')):
            self.assertEqual(input_value(body, name), value, name)
        self.assertEqual(form_values(body), dict(form, reviewer='Reviewer One'))     # every field exactly as submitted
        self.assertEqual(self.store.job(job['job_id'])['status'], 'PREVIEWED')
        self.assertEqual(self.store.stats()['entries'], 0)                           # nothing saved
        self.assertEqual(sha(original), original_sha)                                # upload untouched
        with self.client.session_transaction() as s:                                 # nothing kept in the session
            self.assertNotIn('Corrected Jockey', repr(dict(s)))
            self.assertNotIn('abc', repr(s.get('_flashes', [])))

    def test_running_lines_removals_and_fix_then_save(self):
        job, url, page, form = self.open_job(fx.drf_pdf(), 'drf.pdf')
        figs = sorted(k for k in form if k.endswith('-speed_figure'))
        self.assertGreaterEqual(len(figs), 2)
        form.update({figs[0]: '151', figs[1]: '77', 'entry-0-0-jockey_name': 'Line Jockey'})
        removal = figs[1].replace('speed_figure', 'remove')
        form[removal] = '1'
        r = self.client.post(url + '/save', data=dict(form, _csrf=self.token(page), reviewer='Reviewer Two'))
        self.assertEqual(r.status_code, 422)
        body = r.get_data(as_text=True)
        self.assertIn("speed figure &#39;151&#39; must be a whole number 0-150", body)
        kept = form_values(body)
        self.assertEqual(kept[figs[1]], '77')
        self.assertEqual(kept['entry-0-0-jockey_name'], 'Line Jockey')
        self.assertEqual(kept[removal], '1')                                          # the misread box stays ticked
        self.assertEqual(kept['reviewer'], 'Reviewer Two')
        # Fix only the invalid value and save what the page now holds: every other correction is stored.
        kept[figs[0]] = '88'
        saved = self.client.post(url + '/save', data=dict(kept, _csrf=self.token(body)))
        self.assertEqual(saved.status_code, 302)
        stored = self.store.job(job['job_id'])
        self.assertEqual(stored['status'], 'SAVED')
        changed = {(c['field'], c['new_value']) for c in stored['corrections']}
        self.assertIn(('jockey_name', 'Line Jockey'), changed)
        self.assertIn(('speed_figure', '88'), changed)

    def test_refusals_without_a_value_error_also_keep_input(self):
        job, url, page, form = self.open_job(card_csv(), 'card.csv')
        form['entry-0-0-jockey_name'] = 'Kept Jockey'
        r = self.client.post(url + '/save', data=dict(form, _csrf=self.token(page), reviewer='x' * 61))
        self.assertEqual(r.status_code, 422)
        body = r.get_data(as_text=True)
        self.assertIn('the reviewer name must be 1-60 printable characters', body)
        self.assertEqual(input_value(body, 'entry-0-0-jockey_name'), 'Kept Jockey')
        self.assertEqual(self.store.stats()['entries'], 0)

    def test_csrf_still_required_and_nothing_written(self):
        job, url, page, form = self.open_job(card_csv(), 'card.csv')
        r = self.client.post(url + '/save', data=dict(form, _csrf='wrong'))
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.store.job(job['job_id'])['status'], 'PREVIEWED')

    def test_valid_save_behaviour_unchanged(self):
        job, url, page, form = self.open_job(card_csv(), 'card.csv')
        form['entry-0-0-jockey_name'] = 'Jockey Bee'
        r = self.client.post(url + '/save', data=dict(form, _csrf=self.token(page)))
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers['Location'].endswith(url))
        after = self.client.get(url).get_data(as_text=True)
        self.assertIn('Saved 2 race(s), 4 horse(s)', after)
        self.assertNotIn('role="alert"', after)
        self.assertEqual(self.store.stats()['entries'], 4)

    def test_plain_get_has_no_error_notice(self):
        _job, _url, page, _form = self.open_job(card_csv(), 'card.csv')
        self.assertNotIn('save-error', page)
        self.assertNotIn('checked', ''.join(t for t in INPUT_RE.findall(page) if 'type="checkbox"' in t))


class LegacyImportGuardTests(unittest.TestCase):
    """The two older imports, against a disposable copy of the protected database and a scratch project root."""
    CSV = 'race_date,track,race_number,horse,finish_position\n2099-01-01,OP,1,Guard Alpha,1\n2099-01-01,OP,1,Guard Beta,2\n'
    HTML_PAGE = '<html><body><h2>Race 1</h2><table><tr><td>1</td><td>Guard Alpha</td></tr></table></body></html>'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'data').mkdir()
        self.copy = self.root / 'data' / 'horse_results.sqlite'
        if PROTECTED_LEGACY_DB.exists():
            shutil.copy2(PROTECTED_LEGACY_DB, self.copy)                # read-only use of the protected original
        self.protected_before = sha(PROTECTED_LEGACY_DB)
        self.copy_before = sha(self.copy)
        self.patches = [patch.object(studio, 'ROOT', self.root)]
        for p in self.patches:
            p.start()
        studio.app.config['TESTING'] = True
        self.client = studio.app.test_client()
        page = self.client.get('/collector').get_data(as_text=True)
        self.token = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.assertEqual(sha(PROTECTED_LEGACY_DB), self.protected_before)   # the real file never changes
        self.tmp.cleanup()

    def post(self, url, query='', **form):
        files = {'csv': (io.BytesIO(self.CSV.encode()), 'guard.csv'), 'html': (io.BytesIO(self.HTML_PAGE.encode()), 'guard.html')}
        data = {'_csrf': self.token, 'race_date': '2099-01-01', 'file': files['csv' if 'csv' in url else 'html'], **form}
        return self.client.post(url + query, data=data, content_type='multipart/form-data')

    def assert_nothing_written(self):
        self.assertEqual(sha(self.copy), self.copy_before)
        self.assertFalse((self.root / 'data' / 'downloads').exists())

    def test_retired_routes_cannot_write(self):
        for url in ('/collector/import-csv', '/collector/import-html'):
            self.assertEqual(self.post(url, query='?approved=1', force='1').status_code, 404)
        self.assert_nothing_written()

    def test_unified_form_replaces_both_legacy_forms(self):
        page = self.client.get('/collector').get_data(as_text=True)
        self.assertEqual(page.count('type="file"'), 1)
        self.assertIn('action="/collector/racing-form/preview"', page)
        self.assertNotIn('Temporarily unavailable', page)
        self.assertNotIn('data/horse_results.sqlite', page)

    def test_racing_form_import_is_unaffected(self):
        with tempfile.TemporaryDirectory() as dev, patch.dict('os.environ', {ui.DEV_DIR_ENV: dev}):
            r = self.client.post('/collector/racing-form/preview', data={'_csrf': self.token,
                                 'file': (io.BytesIO(card_csv()), 'card.csv')}, content_type='multipart/form-data')
            self.assertEqual(r.status_code, 302)
            self.assertIn('/collector/racing-form/', r.headers['Location'])
            ui.WORKER.wait_idle(60)
        self.assert_nothing_written()


class VerifiedWordingTests(unittest.TestCase):
    """'Verified' only for APPROVED races (or a plain negation); data fields and statuses are untouched."""
    ALLOWED = re.compile(r'Verified \(approved\)|[Nn]ever verified|not (?:been )?verified|counts? as verified'
                         r'|means verified|makes a race verified|\bverified\|Verified \(approved\)')
    # Text that is NOT presentation-layer and was deliberately left for a separate approval (batch A report §4):
    # training-gate check titles (models/training_gate.py).
    OUTSIDE_SCOPE = ('Source provenance and build identity verified', 'Verified horse identities',
                     'Race results independently verified', 'independently verified results', 'no horse identity can be verified',
                     'No verified post positions', 'model or audit evidence could not be verified')

    def unexplained_uses(self, text, outside_scope=()):
        """Each visible 'verified' (not 'unverified') that lies in no allowed phrase: returned with its context."""
        text = re.sub(r'\{#.*?#\}|\{%.*?%\}|\{\{.*?\}\}', ' ', text, flags=re.S)
        text = re.sub(r'<[^>]+>', ' ', text)                                  # tags and class names are not wording
        text = re.sub(r'\s+', ' ', html.unescape(text))
        spans = [m.span() for m in self.ALLOWED.finditer(text)]
        for phrase in outside_scope:
            spans += [m.span() for m in re.finditer(re.escape(phrase), text)]
        return [text[max(0, m.start() - 40):m.end() + 12] for m in re.finditer(r'(?i)(?<![a-z])verified\b', text)
                if not any(a <= m.start() and m.end() <= b for a, b in spans)]

    def test_templates_use_verified_only_for_approval(self):
        bad = []
        for path in sorted((ROOT / 'web' / 'templates').glob('*.html')):
            bad += [(path.name, use) for use in self.unexplained_uses(path.read_text(encoding='utf-8'))]
        self.assertEqual(bad, [])

    def test_retired_wordings_are_gone(self):
        sources = ''.join(p.read_text(encoding='utf-8') for p in (ROOT / 'web' / 'templates').glob('*.html'))
        for gone in ('VERIFIED RACING CALENDAR', 'RACES VERIFIED', '<th>VERIFIED</th>', 'entries verified', 'VERIFIED ENTRIES',
                     'small verified', 'how much of it is verified', 'enough verified data', 'project-verified',
                     'verified outcomes', 'verified historical results', 'Verified overnight entry'):
            self.assertNotIn(gone, sources)

    def test_rendered_pages(self):
        client = studio.app.test_client()
        for url, expected in (('/', 'Historical races'), ('/models', 'Racing-form models'),
                              ('/results?source=history&search=1', 'runner record')):
            body = client.get(url).get_data(as_text=True)
            self.assertIn(expected, body, url)
            self.assertEqual(self.unexplained_uses(body, self.OUTSIDE_SCOPE), [], url)

    def test_status_values_and_fields_unchanged(self):
        import racing_verification_v1 as rv
        self.assertEqual(list(rv.STATUSES), ['UNVERIFIED', 'MATCHED_PENDING_APPROVAL', 'APPROVED', 'CONFLICT', 'REJECTED'])
        verification = (ROOT / 'web' / 'templates' / 'verification.html').read_text(encoding='utf-8')
        self.assertIn('MATCHED_PENDING_APPROVAL', verification)
        self.assertIn('reviewer', verification)


if __name__ == '__main__':
    unittest.main()
