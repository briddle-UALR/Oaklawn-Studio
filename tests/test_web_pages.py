"""Page-level regression tests for Oaklawn Studio: routes, navigation, forms and buttons.

Runs against the real local databases through the Flask test client, GET-only (read-only),
so it guards the frontend redesign: every page renders, every internal link resolves,
every working form keeps its action, method, CSRF token and submit button.
"""
import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
import app as studio

PUBLIC_DB = ROOT / 'data' / 'oaklawn_public.sqlite3'
EQUIBASE_DB = ROOT / 'data' / 'equibase_2023.sqlite3'

PAGES = ['/', '/results', '/results/horses', '/collector',
         '/verification', '/models', '/predictions']

# page -> forms that must stay: (action, method, submit-button text that must appear in the page)
FORMS = {
    '/results': [('/results', 'get', 'Search')],
    '/results/horses': [('/results/horses', 'get', 'Search')],
    '/collector': [('/collector/racing-form/preview', 'post', 'Import file')],
    '/verification': [('/verification/batch', 'post', 'Upload and compare')],
}

# Every working POST endpoint must keep existing (URLs are preserved by the redesign).
POST_ROUTES = {'/collector/racing-form/preview',
               '/verification/batch', '/verification/bulk-approve', '/verification/upload', '/verification/review',
               }
RETIRED_ROUTES = {'/collector/fetch', '/collector/import-csv', '/collector/import-html', '/historical',
                  '/historical/refresh', '/collection', '/collection/control', '/models/train', '/training-readiness'}


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.forms, self.buttons, self.nav = [], [], [], []
        self._form = None
        self._in_nav = 0
        self._button = None
        self._nav_link = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'nav' and 'navlist' in (a.get('class') or ''):
            self._in_nav += 1
        if tag == 'a' and a.get('href'):
            self.links.append(a['href'])
            if self._in_nav:
                self._nav_link = [a['href'], '', 'active' in (a.get('class') or '')]
        if tag == 'form':
            self._form = {'action': a.get('action', ''), 'method': (a.get('method') or 'get').lower(), 'inputs': {}}
            self.forms.append(self._form)
        if tag == 'input' and self._form is not None and a.get('name'):
            self._form['inputs'][a['name']] = a.get('value')
        if tag == 'button':
            self._button = ''

    def handle_endtag(self, tag):
        if tag == 'nav' and self._in_nav:
            self._in_nav -= 1
        if tag == 'a' and self._nav_link is not None:
            self._nav_link[1] = ' '.join(self._nav_link[1].split())
            self.nav.append(tuple(self._nav_link))
            self._nav_link = None
        if tag == 'form':
            self._form = None
        if tag == 'button' and self._button is not None:
            self.buttons.append(' '.join(self._button.split()))
            self._button = None

    def handle_data(self, data):
        if self._nav_link is not None:
            self._nav_link[1] += data
        if self._button is not None:
            self._button += data


def parse(body: str) -> PageParser:
    p = PageParser()
    p.feed(body)
    return p


@unittest.skipUnless(PUBLIC_DB.is_file() and EQUIBASE_DB.is_file(), 'local databases not present')
class StudioPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()
        cls.bodies = {}
        for url in PAGES:
            r = cls.client.get(url)
            cls.bodies[url] = (r.status_code, r.get_data(as_text=True))

    def test_every_page_renders(self):
        for url, (status, body) in self.bodies.items():
            with self.subTest(url=url):
                self.assertEqual(status, 200)
                self.assertIn('</html>', body)
                # (Collection legitimately shows a stored error trace from a failed queue item.)
                for marker in ('Internal Server Error', 'jinja2.exceptions', 'UndefinedError'):
                    self.assertNotIn(marker, body)

    def test_sidebar_links_reach_every_section(self):
        # V2.10: six primary sections; a section's secondary pages are listed under it while it is open.
        primary = [h for h, _, _ in parse(self.bodies['/'][1]).nav]
        self.assertEqual(primary, ['/', '/collector', '/results', '/data-quality', '/models', '/predictions'])
        for section, subs in {'/collector': (), '/results': ('/results/horses',),
                              '/data-quality': ('/verification',), '/predictions': ('/ai-demo/research',)}.items():
            hrefs = [h for h, _, _ in parse(self.client.get(section).get_data(as_text=True)).nav]
            for url in subs:
                self.assertIn(url, hrefs, section)
            self.assertEqual(len(set(hrefs)), len(hrefs), 'duplicate sidebar links')

    def test_sidebar_marks_exactly_one_active_item(self):
        for url in PAGES:
            with self.subTest(url=url):
                side = re.search(r'<nav class="navlist".*?</nav>', self.bodies[url][1], re.S).group(0)
                self.assertEqual(len(re.findall(r'class="nav-item active"', side)), 1)
                self.assertLessEqual(side.count('aria-current="page"'), 1)

    def test_working_forms_keep_action_method_csrf_and_button(self):
        for url, forms in FORMS.items():
            page = parse(self.bodies[url][1])
            found = {(f['action'], f['method']): f for f in page.forms}
            for action, method, button in forms:
                with self.subTest(url=url, action=action):
                    self.assertIn((action, method), found)
                    if method == 'post':
                        self.assertTrue(found[(action, method)]['inputs'].get('_csrf'))
                    self.assertTrue(any(button in b for b in page.buttons), (button, page.buttons))

    def test_every_post_form_carries_csrf(self):
        for url, (_, body) in self.bodies.items():
            for form in parse(body).forms:
                if form['method'] == 'post':
                    with self.subTest(url=url, action=form['action']):
                        self.assertTrue(form['inputs'].get('_csrf'))

    def test_post_routes_preserved_and_retired_routes_gone(self):
        rules = {r.rule for r in studio.app.url_map.iter_rules()}
        self.assertEqual(POST_ROUTES - rules, set())
        self.assertEqual(RETIRED_ROUTES & rules, set())

    def test_every_internal_link_resolves(self):
        seen = set()
        for url, (_, body) in self.bodies.items():
            for href in parse(body).links:
                if not href.startswith('/') or href.startswith('//') or href in seen:
                    continue
                seen.add(href)
                with self.subTest(page=url, href=href):
                    self.assertLess(self.client.get(href).status_code, 400)
        self.assertGreater(len(seen), 20)

    def test_horse_history_search_and_clear(self):
        body = self.bodies['/results/horses'][1]
        self.assertIn('No search yet', body)
        self.assertNotIn('/results/horses/id/', body)
        found = self.client.get('/results/horses?q=sweetie').get_data(as_text=True)
        self.assertIn('href="/results/horses">Clear', found)
        self.assertIn('/results/horses/id/', found)

    # --- preserved before frontend phase 2 -------------------------------------------
    def test_chart_upload_form_keeps_every_safeguard(self):
        body = self.bodies['/verification'][1]
        form = re.search(r'<form[^>]*action="/verification/batch".*?</form>', body, re.S).group(0)
        self.assertRegex(form, r'enctype="multipart/form-data"')
        self.assertRegex(form, r'<input[^>]*type="file"[^>]*name="files"[^>]*multiple|<input[^>]*name="files"[^>]*type="file"[^>]*multiple')
        for field in ('name="attest"', 'name="source_type"', 'name="description"', 'name="reviewer"', 'name="_csrf"'):
            self.assertIn(field, form)
        self.assertNotIn('approve', form.lower().replace('approved', ''))  # uploading never approves


    # --- preserved before frontend phase 3 -------------------------------------------


    def test_predictions_lists_only_existing_exports(self):
        import data_access
        body = self.client.get('/predictions').get_data(as_text=True)
        for item in data_access.available_outputs():
            self.assertIn(item['name'], body)


    # --- frontend phase 1 -------------------------------------------------------------
    def test_sidebar_groups_and_labels(self):
        page = parse(self.bodies['/'][1])
        labels = [text for _, text, _ in page.nav]
        # redesign Step 4: task names for the four import pages (same URLs)
        # V2.10: six primary sections (secondary pages appear under the open section)
        self.assertEqual(labels, ['Overview', 'Import Data', 'Race Database', 'Data Quality', 'Model Lab', 'Predictions'])
        self.assertNotIn('class="nav-group"', self.bodies['/'][1])

    def test_horse_history_is_a_sidebar_item_and_active_on_horse_pages(self):
        for url in ('/results/horses', '/results/horses?q=sweetie', '/results/horses/id/90000005'):
            with self.subTest(url=url):
                active = [(h, t) for h, t, on in parse(self.client.get(url).get_data(as_text=True)).nav if on]
                self.assertEqual(active, [('/results', 'Race Database'), ('/results/horses', 'Horse history')])

    def test_profile_keeps_races_past_performances_and_workouts_with_jump_links(self):
        body = self.client.get('/results/horses/id/90000005').get_data(as_text=True)
        for text in ('id="races"', 'id="workouts"', 'id="identity"', 'href="#races"', 'href="#workouts"',
                     'Races &amp; past performances', '1:12.48', '49.98'):
            self.assertIn(text, body)

    def test_race_results_shows_no_rows_until_search(self):
        body = self.bodies['/results'][1]
        self.assertIn('No search yet', body)
        self.assertNotIn('class="results-table"', body)
        self.assertNotIn('Export first 250', body)
        # switching source alone is not a search either



    def test_race_results_search_returns_real_equibase_rows_linked_to_horse_history(self):
        body = self.client.get('/results?source=equibase&horse=sweetie&search=1').get_data(as_text=True)
        self.assertIn('class="results-table"', body)
        self.assertIn('SEARCH RESULTS / EQUIBASE 2023 OFFICIAL CHARTS', body)
        self.assertIn('href="/results/horses/id/90000001"', body)  # Sweetie, by registration ID
        count = int(re.search(r'<h3>([\d,]+) runner record', body).group(1).replace(',', ''))
        self.assertGreater(count, 0)
        self.assertIn('href="/results?source=equibase">Clear', body)
        self.assertIn('Export first 250', body)
        export = self.client.get('/results/export?source=equibase&horse=sweetie')
        self.assertEqual(export.status_code, 200)
        self.assertIn('Sweetie', export.get_data(as_text=True))

    def test_race_results_search_button_alone_lists_and_paginates(self):
        body = self.client.get('/results?source=equibase&search=1').get_data(as_text=True)
        self.assertIn('class="results-table"', body)
        nxt = re.search(r'href="([^"]+)">Next', body).group(1).replace('&amp;', '&')
        self.assertIn('search=1', nxt)
        self.assertIn('page=2', nxt)
        self.assertIn('class="results-table"', self.client.get(nxt).get_data(as_text=True))


    # --- frontend phase 2 -------------------------------------------------------------


    def test_import_pages_share_one_tab_bar_with_the_right_active_tab(self):
        tabs = {'/collector': '/collector', '/verification': '/verification'}
        for url, active in tabs.items():
            with self.subTest(url=url):
                body = self.client.get(url).get_data(as_text=True)
                bar = re.search(r'<nav class="import-tabs".*?</nav>', body, re.S).group(0)
                self.assertEqual(re.findall(r'href="([^"]+)"', bar), ['/collector', '/verification'])
                self.assertEqual(re.findall(r'class="import-tab active" href="([^"]+)"', bar), [active])
        for url in ('/', '/results', '/results/horses', '/models'):
            self.assertNotIn('class="import-tabs"', self.client.get(url).get_data(as_text=True))


    def test_verification_is_grouped_in_steps_and_keeps_every_safeguard(self):
        body = self.bodies['/verification'][1]
        for anchor in ('upload', 'review', 'coverage', 'archive', 'audit'):
            self.assertIn(f'id="{anchor}"', body)
            self.assertIn(f'href="#{anchor}"', body)
        self.assertIn('Upload a single chart or many at once', body)
        self.assertIn('nothing is approved', body)
        # independent-source and approval rules are untouched: no approve button without a pending match
        self.assertNotIn('value="approve"', body.replace('verification/bulk-approve', ''))

    # --- frontend phase 3 -------------------------------------------------------------


    def test_wide_tables_get_mobile_treatment_on_the_three_pages(self):
        for url, expected in (('/results/horses/id/90000005', 3), ('/verification', 3)):
            body = self.client.get(url).get_data(as_text=True)
            self.assertGreaterEqual(body.count('<div class="table-scroll wide">'), expected, url)
            self.assertEqual(body.count('class="scroll-hint"'), body.count('<div class="table-scroll wide">'), url)

    def test_inline_styles_only_for_data_driven_widths(self):
        for url in ('/', '/results', '/results/horses/id/90000005', '/collector', '/verification', '/models', '/predictions'):
            body = self.client.get(url).get_data(as_text=True)
            for style in re.findall(r'style="([^"]*)"', body):
                self.assertRegex(style, r'^width:\d+%$', (url, style))


class OverviewCacheTests(unittest.TestCase):
    def test_summary_is_recomputed_only_when_the_database_file_changes(self):
        import os
        import tempfile
        import time
        import data_access
        calls = []
        with tempfile.TemporaryDirectory() as t:
            db = Path(t) / 'x.sqlite3'
            db.write_bytes(b'one')
            compute = lambda: calls.append(1) or len(calls)
            self.assertEqual(data_access._cached('t', db, compute), 1)
            self.assertEqual(data_access._cached('t', db, compute), 1)
            db.write_bytes(b'two-changed')
            os.utime(db, (time.time() + 5, time.time() + 5))
            self.assertEqual(data_access._cached('t', db, compute), 2)


class EquibaseSourceJoinTests(unittest.TestCase):
    """The Equibase source is a read-only join inside equibase_2023.sqlite3 (no copy, no cross-database join)."""

    def test_join_maps_columns_and_winner_without_writing(self):
        import sqlite3
        import tempfile
        from contextlib import closing
        from unittest.mock import patch
        import data_access
        with tempfile.TemporaryDirectory() as t:
            db = Path(t) / 'eq.sqlite3'
            with closing(sqlite3.connect(db)) as c, c:
                c.executescript('''CREATE TABLE results_races(race_key TEXT PRIMARY KEY, track_code TEXT, race_date TEXT,
                    race_number INT, distance_furlongs REAL, surface TEXT);
                    CREATE TABLE results_entries(race_key TEXT, horse TEXT, finish_position INT, program_number TEXT,
                    post_position TEXT, jockey TEXT, trainer TEXT, runner_status TEXT, registration_id TEXT);
                    INSERT INTO results_races VALUES('OP:2023-02-04:5','OP','2023-02-04',5,6.0,'Dirt');
                    INSERT INTO results_entries VALUES('OP:2023-02-04:5','Alpha',1,'1','1','J','T','STARTER','R1'),
                                                     ('OP:2023-02-04:5','Beta',2,'2','2','K','U','STARTER','R2');''')
            before = db.read_bytes()
            entry = (db, 'equibase_results', 'Equibase 2023 official charts')
            with patch.dict(data_access.SOURCES, {'equibase': entry}):
                rows, total = data_access.query_results('equibase', {'track': 'op'})
            self.assertEqual(total, 2)
            self.assertEqual([(r['horse'], r['won'], r['track'], r['surface'], r['registration_id']) for r in rows],
                             [('Alpha', 1, 'OP', 'Dirt', 'R1'), ('Beta', 0, 'OP', 'Dirt', 'R2')])
            self.assertEqual(db.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
