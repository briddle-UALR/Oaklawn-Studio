"""Frontend redesign Step 5: phone layout for the racing-form review and Race results (presentation only).

On phones the review tables become labelled cards, so every cell carries a `data-label` and every correction input an
accessible name; the input names and values are untouched, which a full round trip through the save route proves.
Race results keeps each row's sources (and conflicts) in a tap-to-expand line that repeats the SOURCE cell exactly.
Synthetic data only."""
import html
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
import data_access as da
import unified_import_v1 as ui
import phase2b_fixtures as fx
from test_import_phase2b import drf_job, make_sources
from test_unified_import_v1 import card_csv, file_state

TABLE_RE = re.compile(r'<table class="review-table stack-sm">(.*?)</table>', re.S)


def inputs(form_html):
    """(name, type, value, has accessible name) for every input in a form."""
    out = []
    for attrs in re.findall(r'<input ([^>]*)>', form_html):
        get = lambda a: (re.search(rf'\b{a}="([^"]*)"', attrs) or [None, None])[1]
        out.append((get('name'), get('type') or 'text', html.unescape(get('value') or ''), bool(get('aria-label') or get('id'))))
    return out


def synthetic_page(status, document_class='PRE_RACE_CARD'):
    line = {'past_date': '2011-04-01', 'past_track': 'Aqu', 'past_race_number': 3, 'distance_text': '6f',
            'track_condition': 'ft', 'speed_figure': 92, 'odds_raw': '3.20', 'official_finish': None}
    work = {'work_date': '2011-03-04', 'work_track': 'Aqu', 'distance_text': '4f', 'timing_raw': ':49', 'workout_type': 'B', 'ranking': '9/30'}
    entry = {'horse_name': 'Synthetic A', 'program_number': '1', 'pp_lines': [line], 'workouts': [work],
             'result': {'finish_position': 2, 'dq_flag': 0}}
    parsed = {'track': 'OP', 'race_date': '2011-05-06', 'completeness': 'PARTIAL', 'flags': [],
              'races': [{'race_number': 8, 'entries': [entry]}]}
    job = {'job_id': 1, 'original_name': 'synthetic.pdf', 'status': status, 'parsed': parsed, 'counts': {},
           'provider': 'DRF', 'document_class': document_class, 'adapter': 'DRF_PP_TEXT', 'warnings': [],
           'corrections': [], 'reviewer': None, 'message': ''}
    with studio.app.test_request_context():
        return studio.render_template('racing_form_job.html', nav='collector', job=job, race_fields=ui.RACE_FIELDS,
                                      ocr_job=False, other_sources=[], original_media=None, flag_map={}, csrf_token='t')


class ReviewCardTests(unittest.TestCase):
    def test_every_review_cell_has_a_label_in_every_state(self):
        for status, kind in (('PREVIEWED', 'PRE_RACE_CARD'), ('SAVED', 'PRE_RACE_CARD'), ('SAVED', 'RESULT_CHART')):
            with self.subTest(status=status, kind=kind):
                tables = TABLE_RE.findall(synthetic_page(status, kind))
                self.assertEqual(len(tables), 3)                                  # horses, running lines, workouts
                for table in tables:
                    head = re.findall(r'<th>([^<]+)</th>', table)
                    cells = re.findall(r'<td\b([^>]*)>', table)
                    self.assertTrue(cells)
                    self.assertTrue(all('data-label="' in c for c in cells), table[:200])
                    self.assertEqual(len(cells), len(head))                       # one labelled cell per column
                    labels = [re.search(r'data-label="([^"]+)"', c).group(1).upper() for c in cells]
                    self.assertEqual(labels, head)                                     # label = column header

    def test_every_correction_input_keeps_its_name_and_gets_an_accessible_name(self):
        page = synthetic_page('PREVIEWED')
        form = page[page.index('<form method="POST"'):page.index('</form>')]
        fields = inputs(form)
        names = {n for n, *_ in fields}
        expected = {'race-0-track', 'race-0-race_date', 'race-0-race_number', 'race-0-distance_furlongs', 'race-0-surface',
                    'race-0-race_type', 'race-0-purse_usd', 'reviewer', '_csrf', 'line-0-0-0-remove', 'work-0-0-0-remove'}
        expected |= {f'entry-0-0-{f}' for f in ui.ENTRY_FIELDS} | {f'line-0-0-0-{f}' for f in ui.LINE_FIELDS}
        self.assertEqual(names, expected)
        for name, kind, _value, named in fields:
            if name.startswith(('entry-', 'line-')) and kind != 'checkbox':
                self.assertTrue(named, name)
        self.assertIn('aria-label="Jockey, Synthetic A" name="entry-0-0-jockey_name"', form)
        self.assertIn('aria-label="Speed fig, Synthetic A running line 1" name="line-0-0-0-speed_figure" value="92"', form)


class ReviewRoundTripTests(unittest.TestCase):
    """The rendered review form, submitted back unchanged except for one correction, stores exactly that correction."""
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'step5 dev'
        self.stack.enter_context(patch.dict('os.environ', {ui.DEV_DIR_ENV: str(base)}))
        self.store = ui.ImportStore()
        self.addCleanup(ui.WORKER.wait_idle, 120)

    def test_unchanged_form_plus_one_correction_saves_only_that_correction(self):
        job = drf_job(self.store, fx.drf_pdf())
        client = studio.app.test_client()
        url = f'/collector/racing-form/{job["job_id"]}'
        page = client.get(url).get_data(as_text=True)
        form = page[page.index('<form method="POST"'):page.index('</form>')]
        data = {name: value for name, kind, value, _ in inputs(form) if name and kind != 'checkbox'}
        self.assertEqual(data['line-0-0-0-speed_figure'], '92')
        data.update({'line-0-0-0-speed_figure': '91', 'reviewer': 'Step Five Reviewer'})
        saved = client.post(url + '/save', data=data, follow_redirects=True).get_data(as_text=True)
        self.assertIn('data-job-status="SAVED"', saved)
        stored = self.store.job(job['job_id'])
        self.assertEqual([(c['key'], c['raw_value'], c['new_value']) for c in stored['corrections']],
                         [('line-0-0-0-speed_figure', '92', '91')])


class ResultsSourcesLineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'step5 sources'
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

    def test_each_row_repeats_its_sources_and_conflicts_in_the_phone_line(self):
        body = self.client.get('/results?source=all&track=OP&race_date=2025-03-01&to_date=2025-03-01&search=1').get_data(as_text=True)
        self.assertIn('class="row-sources"', body)
        rows = re.findall(r'<tr>(.*?)</tr>', body[body.index('<tbody>'):body.index('</tbody>')], re.S)
        self.assertTrue(rows)
        saw_conflict = False
        for row in rows:
            line = re.search(r'<details class="row-sources"><summary>Sources \((\d+)\)(.*?)</summary>(.*?)</details>', row, re.S)
            self.assertIsNotNone(line)
            badges = re.findall(r'<span class="status-badge [^"]+"[^>]*>[^<]+</span>', line.group(3))
            conflicts = re.findall(r'>Conflict · ([^<]+)</span>', line.group(3))
            self.assertEqual(int(line.group(1)), len(badges))
            self.assertEqual('conflict-flag' in line.group(2), bool(conflicts))
            saw_conflict |= bool(conflicts)
        self.assertTrue(saw_conflict)                                              # the fixture has a finish conflict

    def test_single_source_pages_have_no_sources_line(self):
        body = self.client.get('/results?source=equibase&track=OP&search=1').get_data(as_text=True)
        self.assertIn('class="results-table"', body)
        self.assertNotIn('row-sources', body)


if __name__ == '__main__':
    unittest.main()
