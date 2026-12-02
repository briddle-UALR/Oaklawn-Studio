"""Audit remediation batch B (docs/FRONTEND_POST_STEP6_AUDIT.md M5, M6, M2, M8).

1. Race results pagination: no 9,999-page cap; every page reachable; out-of-range pages show the real last page.
2. Original-file action: a link only when /original can serve the file (PDF, photos); CSV, XML and ZIP described.
3. Phone menu: the closed menu is hidden from the tab order; focus handling in app.js.
4. The five race-level correction inputs have labels; names, values and saving unchanged.
Synthetic data only; every source database is a temporary file."""
import io
import re
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from contextlib import ExitStack, closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import data_access as da
import unified_import_v1 as ui
import phase2b_fixtures as fx
from test_import_phase2b import FormFields, make_sources
from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, file_state

ROWS = 300_031                    # 10,002 pages of 30: more than the old 9,999-page cap
LAST = (ROWS + 29) // 30
ROW_RE = re.compile(r'<tr><td>(\d{4}-\d{2}-\d{2})</td><td><span class="track-badge">[^<]*\(([A-Z]+)\)</span></td><td>(\d+)</td>'
                    r'<td><strong>([^<]+)</strong>')


def page_rows(body):
    table = re.search(r'<table class="results-table">.*?</table>', body, re.S)
    return ROW_RE.findall(table.group(0)) if table else []


def pager(body):
    m = re.search(r'Page (\d+) of (\d+)', body)
    return (int(m.group(1)), int(m.group(2))) if m else None


class PaginationTests(unittest.TestCase):
    """A synthetic training-history source of 300,031 runners (one temporary SQLite file, built once)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / 'history.sqlite3'
        start = date(2000, 1, 1)
        with closing(sqlite3.connect(cls.db)) as c, c:
            c.execute('CREATE TABLE race_results (race_date TEXT, track TEXT, race_number INTEGER, horse TEXT, '
                      'finish_position INTEGER, won INTEGER, jockey TEXT, trainer TEXT, distance_furlongs REAL, surface TEXT)')
            c.executemany('INSERT INTO race_results VALUES (?,?,?,?,?,?,?,?,?,?)',
                          (((start + timedelta(days=n // 100)).isoformat(), 'OP', n // 10 % 10 + 1, f'Synthetic Horse {n}',
                            n % 10 + 1, int(n % 10 == 0), 'J', 'T', 6.0, 'Dirt') for n in range(ROWS)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(da.SOURCES, {'history': (self.db,) + da.SOURCES['history'][1:]}))
        self.client = studio.app.test_client()

    def get(self, query):
        r = self.client.get('/results?source=history&search=1' + query)
        self.assertEqual(r.status_code, 200, query)
        return r.get_data(as_text=True)

    def direct(self, offset, limit=30, **filters):
        rows, _total = da.query_results('history', filters, limit=limit, offset=offset)
        return [(r['race_date'], r['track'], str(r['race_number']), r['horse']) for r in rows]

    def test_first_middle_old_cap_and_final_pages(self):
        for page in (1, 2, 5001, 9999, 10000, 10001, LAST):
            body = self.get(f'&page={page}')
            self.assertEqual(pager(body), (page, LAST), page)
            self.assertIn(f'{ROWS:,} runner records', body)
            self.assertEqual(page_rows(body), self.direct((page - 1) * 30), page)     # same rows, same order
        self.assertEqual(len(page_rows(self.get(f'&page={LAST}'))), ROWS - (LAST - 1) * 30)   # 1 row

    def test_pages_join_without_gaps_or_repeats_across_the_old_cap(self):
        joined = []
        for page in range(9998, LAST + 1):
            joined += page_rows(self.get(f'&page={page}'))
        self.assertEqual(joined, self.direct(9997 * 30, limit=250)[:len(joined)])
        self.assertEqual(len(joined), ROWS - 9997 * 30)
        self.assertEqual(len(set(joined)), len(joined))

    def test_next_and_previous_links_reach_every_page(self):
        body = self.get('&page=9999')
        self.assertIn('href="/results?search=1&amp;page=10000&amp;source=history', body)       # Next works past 9,999
        self.assertIn('href="/results?search=1&amp;page=9998&amp;source=history', body)
        last = self.get(f'&page={LAST}')
        self.assertNotIn('Next →', last)
        self.assertIn(f'page={LAST - 1}&amp;', last)

    def test_out_of_range_shows_the_last_page(self):
        expected = page_rows(self.get(f'&page={LAST}'))
        for page in (LAST + 1, 99_999, 10**12, '9' * 40):
            body = self.get(f'&page={page}')
            self.assertEqual(pager(body), (LAST, LAST), page)
            self.assertEqual(page_rows(body), expected, page)

    def test_invalid_pages_show_page_one(self):
        first = page_rows(self.get('&page=1'))
        for page in ('0', '-5', 'abc', '', '1e9', '1.5', '%20'):
            body = self.get(f'&page={page}')
            self.assertEqual(pager(body), (1, LAST), page)
            self.assertEqual(page_rows(body), first, page)

    def test_filtered_out_of_range_shows_rows_instead_of_an_empty_table(self):
        body = self.get('&horse=Synthetic+Horse+30003&page=50')            # matches 30003 and 300030
        self.assertEqual(pager(body), (1, 1))
        self.assertEqual(page_rows(body), self.direct(0, horse='Synthetic Horse 30003'))
        self.assertEqual(sorted(r[3] for r in page_rows(body)), ['Synthetic Horse 30003', 'Synthetic Horse 300030'])
        self.assertRegex(self.get('&horse=Synthetic+Horse&page=2'),                         # filters kept in links
                         r'href="/results\?search=1&amp;page=3&amp;source=history&amp;horse=Synthetic\+Horse')

    def test_no_rows_before_search_and_clear_unchanged(self):
        body = self.client.get('/results?source=history&page=10001').get_data(as_text=True)
        self.assertIn('No search yet', body)
        self.assertEqual(page_rows(body), [])
        self.assertIn('href="/results?source=history">Clear</a>', self.get('&page=10001&horse=Synthetic'))

    def test_page_bound_keeps_sqlite_offsets_valid(self):
        self.assertLess((studio.RESULTS_PAGE_BOUND - 1) * 30, 2**63)
        self.assertGreater(studio.RESULTS_PAGE_BOUND, 10**6)


class AllSourcesPaginationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        paths = make_sources(base)
        self.stack.enter_context(patch.dict(da.SOURCES, {k: (paths[k],) + da.SOURCES[k][1:]
                                                         for k in ('equibase', 'history', 'imported')}))
        self.stack.enter_context(patch.dict(da.SOURCES, {'imports': (base / 'missing.sqlite3',) + da.SOURCES['imports'][1:]}))
        self.client = studio.app.test_client()

    def test_out_of_range_all_sources_page_equals_the_last_page(self):
        first = self.client.get('/results?search=1').get_data(as_text=True)
        far = self.client.get('/results?search=1&page=99999').get_data(as_text=True)
        self.assertEqual(pager(far), pager(first))
        table = lambda b: re.search(r'<table class="results-table">.*?</table>', b, re.S).group(0)
        self.assertEqual(table(far), table(first))                         # same rows, sources and conflicts
        self.assertIn('Conflict', table(far))


class OriginalFileActionTests(DevStoreCase):
    def setUp(self):
        super().setUp()
        studio.app.config['TESTING'] = True
        self.client = studio.app.test_client()
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)

    def page(self, data, name):
        job = self.store.preview(data, name)
        url = f'/collector/racing-form/{job["job_id"]}'
        return job, url, self.client.get(url).get_data(as_text=True)

    def test_pdf_and_photo_have_working_links(self):
        job, url, body = self.page(fx.drf_pdf(), 'drf.pdf')
        self.assertIn(f'<a class="text-link" href="{url}/original" target="_blank" rel="noopener">Open the uploaded PDF</a>', body)
        r = self.client.get(url + '/original')
        self.assertEqual((r.status_code, r.mimetype), (200, 'application/pdf'))
        r.close()
        job, url, body = self.page(fx.render_png(fx.drf_pdf(), dpi=40), 'page.png')
        if f'{url}/original' in body:                     # an image job shows the page itself
            self.assertIn(f'<img src="{url}/original"', body)
            r = self.client.get(url + '/original')
            self.assertEqual((r.status_code, r.mimetype), (200, 'image/png'))
            r.close()

    def test_csv_xml_and_zip_are_described_without_a_dead_link(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('card.xml', chart_xml())
        for data, name, label in ((card_csv(), 'card.csv', 'The uploaded CSV file'),
                                  (chart_xml(), 'chart.xml', 'The uploaded XML file'),
                                  (archive.getvalue(), 'chart.zip', 'The uploaded ZIP file')):
            job, url, body = self.page(data, name)
            self.assertEqual(job['status'], 'PREVIEWED', (name, job.get('message')))
            self.assertNotIn(f'{url}/original', body, name)                        # no link offered
            self.assertNotIn('Open the uploaded PDF', body, name)
            self.assertRegex(body, rf'{re.escape(label)}[^<]* <code>{re.escape(name)}</code>')
            self.assertIn(f'SHA-256 <code>{job["file_sha256"][:12]}…</code>', body)
            self.assertIn('ORIGINAL FILE', body)
            self.assertEqual(self.client.get(url + '/original').status_code, 404, name)   # route rule unchanged
            self.assertNotIn(str(self.store.dir), body)                                  # no filesystem path
            self.assertNotIn('sources/', body)

    def test_missing_original_offers_nothing(self):
        job, url, _body = self.page(fx.drf_pdf(), 'drf.pdf')
        path, _media = self.store.source_file(job['job_id'])
        path.unlink()                                                    # temporary store only
        body = self.client.get(url).get_data(as_text=True)
        self.assertNotIn(f'{url}/original', body)
        self.assertNotIn('ORIGINAL', body)
        self.assertEqual(self.client.get(url + '/original').status_code, 404)

    def test_originals_never_change(self):
        job, url, _body = self.page(card_csv(), 'card.csv')
        path, _media = self.store.source_file(job['job_id'])
        before = path.read_bytes()
        self.client.get(url)
        self.client.get(url + '/original')
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(before, card_csv())


class RaceFieldLabelTests(DevStoreCase):
    FIELDS = {'race_number': 'Race number', 'distance_furlongs': 'Distance (furlongs)', 'surface': 'Surface',
              'race_type': 'Race type', 'purse_usd': 'Purse (USD)'}

    def setUp(self):
        super().setUp()
        self.client = studio.app.test_client()

    def test_each_race_input_has_an_accessible_name_and_keeps_its_name(self):
        job = self.store.preview(fx.drf_pdf(), 'drf.pdf')
        body = self.client.get(f'/collector/racing-form/{job["job_id"]}').get_data(as_text=True)
        fields = FormFields(body)
        for field, label in self.FIELDS.items():
            key = f'race-0-{field}'
            control = fields.control(key)                                  # name kept
            self.assertEqual(control['aria-label'], f'{label}, race 1')     # visible label text in the name
            # Batch C replaced "visible label markup unchanged" (<label>SURFACE</label>): the label now targets its input.
            self.assertIs(fields.labelled(label.upper()), control)
        ids = re.findall(r'\bid="([^"]+)"', body)
        self.assertEqual(len(ids), len(set(ids)))

    def test_race_field_correction_saves_as_before(self):
        job = self.store.preview(card_csv(), 'card.csv')
        url = f'/collector/racing-form/{job["job_id"]}'
        page = self.client.get(url).get_data(as_text=True)
        token = re.search(r'name="_csrf" value="([^"]+)"', page).group(1)
        r = self.client.post(url + '/save', data={'_csrf': token, 'race-0-race_type': 'Maiden Special Weight'})
        self.assertEqual(r.status_code, 302)
        changed = {(c['field'], c['new_value']) for c in self.store.job(job['job_id'])['corrections']}
        self.assertIn(('race_type', 'Maiden Special Weight'), changed)


class PhoneMenuTests(unittest.TestCase):
    def test_closed_menu_hidden_only_on_phones(self):
        css = (ROOT / 'web' / 'static' / 'style.css').read_text(encoding='utf-8')
        block = css[css.index('/* Audit batch B'):]
        self.assertIn('@media(max-width:870px){.sidebar{visibility:hidden}.sidebar.mobile-open{visibility:visible}}', block)
        self.assertNotIn('visibility 0s', block)            # hidden at once: never waits for an animation
        outside = css[:css.index('/* Audit batch B')]
        self.assertNotRegex(outside, r'\.sidebar\{[^}]*visibility:hidden')                 # desktop untouched

    def test_focus_handling(self):
        js = (ROOT / 'web' / 'static' / 'app.js').read_text(encoding='utf-8')
        self.assertIn("toggle.setAttribute('aria-expanded', String(open))", js)
        self.assertIn("sidebar.querySelector('a[href]')", js)            # opening moves focus into the menu
        self.assertIn('!open && wasOpen && focusInside', js)             # closing never strands focus
        self.assertIn("event.key === 'Escape'", js)


if __name__ == '__main__':
    unittest.main()
