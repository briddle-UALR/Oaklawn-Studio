"""Frontend redesign Step 4: navigation (presentation only).

Task names for the four import pages with the same URLs, an "Only one source" disclosure on Race results that keeps
the `source` parameter, Search and Clear, and a jump index on the racing-form review page whose every link lands on
an element that exists, with the inline notes kept beside their fields. Synthetic data only."""
import re
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import unified_import_v1 as ui
import phase2b_fixtures as fx
from test_import_phase2b import drf_job

TASK_TABS = [('/collector', 'Import files'), ('/verification', 'Verify charts')]
SINGLE = ('equibase', 'history', 'imported', 'imports')


class TaskNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()

    def test_import_tabs_and_sidebar_use_task_names_with_the_same_urls(self):
        for url, _ in TASK_TABS:
            with self.subTest(url=url):
                body = self.client.get(url).get_data(as_text=True)
                bar = re.search(r'<nav class="import-tabs".*?</nav>', body, re.S).group(0)
                self.assertEqual(re.findall(r'href="([^"]+)"(?: aria-current="page")?><strong>([^<]+)</strong>', bar), TASK_TABS)
                side = re.search(r'<nav class="navlist".*?</nav>', body, re.S).group(0)
                section = 'Data Quality' if url == '/verification' else 'Import Data'
                self.assertRegex(side, rf'class="nav-item active" href="[^"]+"[^>]*><svg class="ico">.*?</svg>{section}</a>')
                if url != '/collector':
                    self.assertIn(f'class="nav-subitem active" href="{url}" aria-current="page">{dict(TASK_TABS)[url]}</a>', side)
                self.assertIn(f'aria-current="page"><strong>{dict(TASK_TABS)[url]}</strong>', bar)

    def test_old_urls_and_bookmarks_still_work(self):
        for url in ('/collector', '/verification', '/results',
                    '/results?source=equibase', '/results?source=all&horse=x&search=1', '/results/horses'):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 200)

    def test_breadcrumbs_and_back_links_follow_the_task_names(self):
        for url, label in TASK_TABS:
            body = self.client.get(url).get_data(as_text=True)
            section = 'DATA QUALITY' if url == '/verification' else 'IMPORT DATA'     # V2.10 sections
            self.assertRegex(body, rf'<span class="breadcrumb">{section} <b>/</b> {label}</span>', url)
        collector = self.client.get('/collector').get_data(as_text=True)
        self.assertIn('<strong>Verify charts</strong>', collector)


class SourceDisclosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()

    def form(self, url):
        body = self.client.get(url).get_data(as_text=True)
        return body, re.search(r'<form action="/results".*?</form>', body, re.S).group(0)


    def test_default_search_has_no_provider_selector(self):
        body, form = self.form('/results')
        self.assertNotIn('name="source"', form)
        self.assertIn('No search yet', body)
        self.assertIn('list="results-tracks"', form)

    def test_filters_search_and_clear_are_preserved(self):
        body, form = self.form('/results?source=equibase&horse=sweetie&track=OP&race_date=2023-01-01&to_date=2023-12-31&search=1')
        for name, value in (('horse', 'sweetie'), ('track', 'OP'), ('race_date', '2023-01-01'), ('to_date', '2023-12-31')):
            self.assertRegex(form, rf'name="{name}"[^>]*value="{value}"')
        self.assertIn('type="submit" name="search" value="1"', form)
        self.assertIn('method="GET"', form)
        self.assertIn('href="/results?source=equibase">Clear</a>', form)


class ReviewJumpIndexTests(unittest.TestCase):
    """Rendered with a synthetic job so every kind of flag key is covered, including ones the page has no field for."""
    FLAGS = [('race', 'surface', 'race-0-surface', 'UNKNOWN'), ('race', 'track', 'race-0-track', 'NEEDS_REVIEW'),
             ('race', 'race_date', 'race-1-race_date', 'NEEDS_REVIEW'),                    # no field in race 1
             ('horse A', 'jockey_name', 'entry-0-0-jockey_name', 'NEEDS_REVIEW'),
             ('horse A', 'dam', 'entry-0-0-dam', 'UNKNOWN'), ('horse A', 'running_lines', 'entry-0-0-running_lines', 'NEEDS_REVIEW'),
             ('horse A', 'program_number', 'entry-0-0-program_number', 'NEEDS_REVIEW'),
             ('horse A / line 2011-04-01', 'speed_figure', 'line-0-0-0-speed_figure', 'NEEDS_REVIEW'),
             ('horse A / line 2011-04-01', 'past_date', 'line-0-0-0-past_date', 'NEEDS_REVIEW'),
             ('horse A / line 2011-04-01', 'track_condition', 'line-0-0-0-track_condition', 'NEEDS_REVIEW'),  # no input
             ('horse B', 'scratch', 'entry-1-0-scratch', 'UNKNOWN'), ('page', 'footer', None, 'NEEDS_REVIEW')]

    def render(self, status):
        line = {'past_date': '2011-04-01', 'past_track': 'Aqu', 'past_race_number': 3, 'distance_text': '6f',
                'track_condition': 'ft', 'speed_figure': 92, 'odds_raw': '3.20', 'official_finish': None}
        entry = lambda name, lines: {'horse_name': name, 'program_number': '1', 'pp_lines': lines, 'workouts': []}
        flags = [{'record': r, 'field': fld, 'key': k, 'status': s, 'raw_value': None, 'note': f'note for {fld}'}
                 for r, fld, k, s in self.FLAGS]
        parsed = {'track': 'OP', 'race_date': '2011-05-06', 'completeness': 'PARTIAL', 'flags': flags,
                  'races': [{'race_number': 8, 'entries': [entry('horse A', [line])]},
                            {'race_number': 9, 'entries': [entry('horse B', [])]}]}
        job = {'job_id': 1, 'original_name': 'synthetic.pdf', 'status': status, 'parsed': parsed, 'counts': {},
               'provider': 'DRF', 'document_class': 'PRE_RACE_CARD', 'adapter': 'DRF_PP_TEXT', 'warnings': [],
               'corrections': [], 'reviewer': None, 'message': ''}
        flag_map = {}
        for f in flags:
            if f['key']:
                flag_map.setdefault(f['key'], []).append(f)
        with studio.app.test_request_context():
            return studio.render_template('racing_form_job.html', nav='collector', job=job, race_fields=ui.RACE_FIELDS,
                                          ocr_job=False, other_sources=[], original_media=None, flag_map=flag_map,
                                          csrf_token='t')

    def index(self, page):
        return re.search(r'<details class="flag-index".*?</details>', page, re.S).group(0)

    def test_every_jump_link_lands_on_an_element_that_exists(self):
        for status in ('PREVIEWED', 'SAVED'):
            with self.subTest(status=status):
                page = self.render(status)
                links = re.findall(r'href="#([^"]+)"', self.index(page))
                self.assertEqual(len(links), len(self.FLAGS) - 1)                 # the keyless flag is listed, not linked
                for target in links:
                    self.assertEqual(page.count(f'id="{target}"'), 1, target)
                self.assertIn('footer', self.index(page))

    def test_links_reach_the_field_itself_when_it_is_editable(self):
        links = re.findall(r'href="#([^"]+)"', self.index(self.render('PREVIEWED')))
        expected = ['flag-race-0-surface', 'flag-race-0-track', 'race-1', 'flag-entry-0-0-jockey_name', 'flag-entry-0-0-dam',
                    'flag-entry-0-0-running_lines', 'flag-entry-0-0-program_number', 'flag-line-0-0-0-speed_figure',
                    'flag-line-0-0-0-past_date', 'line-0-0-0', 'entry-1-0']
        self.assertCountEqual(links, expected)                                 # "Check" flags first, then "Missing"
        page = self.render('PREVIEWED')
        for key in ('race-0-surface', 'entry-0-0-jockey_name', 'entry-0-0-dam', 'line-0-0-0-speed_figure'):
            self.assertRegex(page, rf'id="flag-{key}"></span><input [^>]*name="{key}"')   # anchor sits just before its input

    def test_inline_notes_and_every_correction_field_are_kept(self):
        page = self.render('PREVIEWED')
        form = page[page.index('<form method="POST"'):]
        for key in ('race-0-surface', 'race-0-track', 'entry-0-0-jockey_name', 'entry-0-0-dam',
                    'entry-0-0-program_number', 'line-0-0-0-speed_figure', 'line-0-0-0-past_date'):
            note = re.search(rf'name="{key}"[^>]*>(?:<span class="flag-anchor"[^>]*></span><input[^>]*>)?<span class="flag-note">([^<]+)', form)
            self.assertIsNotNone(note, key)
        self.assertIn('Check: note for running_lines', form)
        for name in ('race-0-track', 'race-0-race_date', 'race-1-surface', 'entry-1-0-horse_name', 'entry-0-0-sire',
                     'line-0-0-0-official_finish', 'line-0-0-0-remove', 'reviewer'):
            self.assertIn(f'name="{name}"', form)

    def test_the_index_is_a_labelled_navigation_list(self):
        index = self.index(self.render('PREVIEWED'))
        self.assertIn('<details class="flag-index" open><summary><strong>Fields to check (12)</strong>', index)
        self.assertIn('<nav aria-label="Fields to check"><ol class="flag-jump">', index)
        self.assertEqual(index.count('<li class="is-missing">'), 3)


class RealReviewPageTests(unittest.TestCase):
    """The DRF text-PDF fixture through the real route: its flag links land on the page."""
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'step4 dev'
        self.stack.enter_context(patch.dict('os.environ', {ui.DEV_DIR_ENV: str(base)}))
        self.store = ui.ImportStore()
        self.addCleanup(ui.WORKER.wait_idle, 120)

    def test_drf_review_page_jump_links_resolve(self):
        job = drf_job(self.store, fx.drf_pdf())
        page = studio.app.test_client().get(f'/collector/racing-form/{job["job_id"]}').get_data(as_text=True)
        index = re.search(r'<details class="flag-index".*?</details>', page, re.S).group(0)
        links = re.findall(r'href="#([^"]+)"', index)
        self.assertIn('flag-race-0-surface', links)
        for target in links:
            self.assertEqual(page.count(f'id="{target}"'), 1, target)
        self.assertIn('Missing: the DRF header states the distance but not the surface', page)


if __name__ == '__main__':
    unittest.main()
