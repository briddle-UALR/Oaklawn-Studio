"""Phase 2B: PDF and image racing forms, review and correction, reviewer attribution, the v2 schema migration,
and the unified "All sources" search.

Synthetic fixtures only (tests/phase2b_fixtures.py: invented names, DRF-like and chart-like LAYOUTS). Every
test uses its own temporary development directory and temporary source databases; the production databases
are checked unchanged. The OCR tests run the real RapidOCR engine on a rendered synthetic page (about a
minute per page) and are skipped when the OCR dependency is not installed.
"""
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import phase2b_fixtures as fx
import unified_import_v1 as ui
from test_unified_import_v1 import DevStoreCase, card_csv, file_state, pdf_with_text

OCR = ui.ocr_available()


def drf_job(store, data=None, name='drf_page.pdf'):
    job = store.preview(data or fx.drf_pdf(), name)
    assert job['status'] == 'PREVIEWED', job.get('message')
    return job


def entry_index(job, horse):
    return next(j for j, e in enumerate(job['parsed']['races'][0]['entries']) if e['horse_name'] == horse)


class FormFields(HTMLParser):
    """A page's labels and form controls, resolved the way a browser does (label `for` -> the element with that `id`),
    so tests check what a label does rather than its exact markup. `wrapper` is the class of the enclosing <div> and
    `div` its position in the page, so two elements in the same wrapper share `div`."""

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.ids, self.controls, self.labels, self._divs, self._label, self._count = [], [], [], [], None, 0
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = {k: v or '' for k, v in attrs}
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        div, wrapper = self._divs[-1] if self._divs else (0, '')
        if tag == 'div':
            self._count += 1
            self._divs.append((self._count, attrs.get('class', '')))
        elif tag == 'label':
            self._label = {'for': attrs.get('for'), 'text': '', 'wrapper': wrapper, 'div': div}
        elif tag in ('input', 'select', 'textarea', 'button'):
            self.controls.append({**attrs, 'tag': tag, 'wrapper': wrapper, 'div': div})

    def handle_endtag(self, tag):
        if tag == 'div' and self._divs:
            self._divs.pop()
        elif tag == 'label' and self._label is not None:
            self.labels.append(self._label)
            self._label = None

    def handle_data(self, data):
        if self._label is not None:
            self._label['text'] += data

    def control(self, name):
        found = [c for c in self.controls if c.get('name') == name]
        assert len(found) == 1, (name, len(found))
        return found[0]

    def labelled(self, label, nth=None):
        """The control a click on the label with this visible text focuses (None if the label targets nothing). With
        `nth`, the nth label with that text (one per race); without it the text must be unique on the page."""
        found = [lb for lb in self.labels if lb['text'].strip() == label]
        assert (len(found) == 1) if nth is None else (len(found) > nth), (label, len(found))
        target = found[nth or 0]['for']
        if not target or self.ids.count(target) != 1:
            return None
        return next((c for c in self.controls if c.get('id') == target and c['tag'] != 'button' and c.get('type') != 'hidden'), None)


# --- DRF text-layer PDF ----------------------------------------------------------------------------------
class DrfTextPdfTests(DevStoreCase):
    def test_text_pdf_is_extracted_as_a_partial_pre_race_card(self):
        job = drf_job(self.store)
        p, t = job['parsed'], fx.DRF_TRUTH
        race = p['races'][0]
        self.assertEqual((job['adapter'], job['provider'], job['document_class'], p['completeness']),
                         ('DRF_PP_PDF_TEXT', 'DRF', 'PRE_RACE_CARD', 'PARTIAL'))
        self.assertEqual((p['track'], p['race_date'], race['race_number'], race['distance_furlongs'], race['purse_usd'],
                          race['race_type']), (t['track'], t['race_date'], t['race_number'], t['distance_furlongs'],
                                               t['purse_usd'], t['race_type']))
        self.assertEqual(race['extra'], {'track_name': 'Belmont Park', 'class_code': 'OC35k/N3L', 'claiming_price_usd': 35000})
        self.assertEqual([e['horse_name'] for e in race['entries']], t['names'])
        for e in race['entries']:
            self.assertEqual([ln['speed_figure'] for ln in e['pp_lines']], t['speed'][e['horse_name']])
            self.assertEqual(len(e['workouts']), t['workouts'][e['horse_name']])
            self.assertEqual(e['weight_lbs'], t['weights'][e['horse_name']])
            self.assertIsNone(e['result'])                              # a pre-race card never carries a result
            # Phase 2C: past finishes come from the finish column; the superscript (smaller font) is not the position
            self.assertEqual([ln['official_finish'] for ln in e['pp_lines']], t['finish'][e['horse_name']])
        first = race['entries'][0]
        self.assertEqual((first['jockey_name'], first['trainer_name'], first['sire'], first['dam']),
                         ('RIDER A', 'Trainer Alpha', 'Imaginary Sire', 'Pretend Dam'))
        self.assertEqual([ln['odds_raw'] for ln in first['pp_lines']], ['3.75', '2.90'])
        self.assertEqual(job['counts']['results'], 0)
        # the surface is not printed in a DRF header: unknown and flagged, never inferred
        self.assertIsNone(race['surface'])
        self.assertIn(('race-0-surface', 'UNKNOWN'), [(f.get('key'), f['status']) for f in p['flags']])
        # a running line dated on/after the card date is dropped and reported, not stored, not "unreadable"
        self.assertTrue(any('2011-05-07 is not before the card date' in w for w in job['warnings']))
        self.assertFalse(any('could not be read' in w for w in job['warnings']))

    def test_drf_pdf_without_horse_blocks_is_explained_not_guessed(self):
        job = self.store.preview(pdf_with_text('Daily Racing Form  Belmont Park (5/6/2011)  Synthetic Horse'), 'drf.pdf')
        self.assertEqual((job['status'], job['provider']), ('UNSUPPORTED', 'DRF'))
        self.assertIn('no horse blocks', job['message'])
        self.assertIsNone(job['parsed'])

    def test_save_search_and_horse_history_after_corrections(self):
        job = drf_job(self.store)
        j = entry_index(job, 'Synthetic Starlight')
        form = {'race-0-surface': 'Dirt', f'line-0-{j}-0-speed_figure': '93', f'line-0-{j}-1-remove': '1',
                f'work-0-{j}-1-remove': '1', f'entry-0-{j}-jockey_name': 'Rider A'}
        out = self.store.save(job['job_id'], form, reviewer='Test Reviewer')
        self.assertEqual(out['status'], 'SAVED')
        self.assertEqual((out['counts']['pp_lines'], out['counts']['workouts']), (2, 2))   # 3 - 1 removed; 3 - 1 removed
        entry_id = self.store.search_entries('Synthetic Starlight')[0]['entry_id']
        d = self.store.entry_detail(entry_id)
        self.assertEqual(([ln['speed_figure'] for ln in d['pp_lines']], d['jockey_name'], d['surface']), ([93], 'Rider A', 'Dirt'))
        self.assertEqual(d['reviewer'], 'Test Reviewer')
        corrected = {(f['field'], f['raw_value'], f['new_value'], f['reviewer']) for f in d['flags'] if f['status'] == 'CORRECTED'}
        self.assertIn(('speed_figure', '92', '93', 'Test Reviewer'), corrected)
        self.assertIn(('jockey_name', 'RIDER A', 'Rider A', 'Test Reviewer'), corrected)
        self.assertTrue(any(f[0] == 'removed' and f[1].startswith('2010-10-28') for f in corrected))
        self.assertEqual(d['race_extra']['class_code'], 'OC35k/N3L')

    def test_text_pdf_needs_no_reviewer_but_ocr_does(self):
        job = drf_job(self.store)
        self.assertEqual(self.store.save(job['job_id'])['status'], 'SAVED')
        self.assertNotIn('DRF_PP_PDF_TEXT', ui.OCR_ADAPTERS)
        self.assertIn('DRF_PP_OCR', ui.OCR_ADAPTERS)

    def test_saved_drf_record_survives_a_restart(self):
        self.store.save(drf_job(self.store)['job_id'])
        code = ('import sys, json; sys.path.insert(0, sys.argv[1]); import unified_import_v1 as ui; s = ui.ImportStore(); '
                'e = s.entry_detail(s.search_entries("Another Example")[0]["entry_id"]); '
                'print(json.dumps([e["provider"], len(e["pp_lines"]), len(e["workouts"]), e["result"]]))')
        out = subprocess.run([sys.executable, '-c', code, str(ROOT / 'tools')], capture_output=True, text=True, check=True,
                             env={**os.environ, ui.DEV_DIR_ENV: str(self.dir)}).stdout
        self.assertEqual(json.loads(out.strip().splitlines()[-1]), ['DRF', 1, 1, None])


# --- corrections ---------------------------------------------------------------------------------------
class LineCorrectionTests(DevStoreCase):
    def test_line_corrections_are_validated_and_nothing_is_written_on_error(self):
        job = drf_job(self.store)
        for form, text in (({'line-0-0-0-speed_figure': '200'}, 'speed figure'),
                           ({'line-0-0-0-past_date': '2011-05-06'}, 'not before the card date'),
                           ({'line-0-0-0-odds_raw': 'abc'}, 'odds'),
                           ({'line-0-0-0-past_track': 'B3L1'}, 'past track'),
                           ({'reviewer': None, 'line-0-0-0-past_race_number': '40'}, 'past race number')):
            form.pop('reviewer', None)
            with self.assertRaisesRegex(ui.ImportRefused, text):
                self.store.save(job['job_id'], form)
        self.assertEqual(self.store.stats()['entries'], 0)
        self.assertEqual(self.store.job(job['job_id'])['status'], 'PREVIEWED')   # still reviewable

    def test_empty_speed_figure_means_unknown(self):
        job = drf_job(self.store)
        parsed, flags = ui.apply_corrections(job['parsed'], {'line-0-0-0-speed_figure': ''})
        self.assertIsNone(parsed['races'][0]['entries'][0]['pp_lines'][0]['speed_figure'])
        self.assertEqual(flags[0]['raw_value'], '92')

    def test_removals_use_the_reviewed_indices(self):
        job = drf_job(self.store)
        parsed, flags = ui.apply_corrections(job['parsed'], {'line-0-0-0-remove': '1', 'line-0-0-1-remove': '1',
                                                             'line-0-0-1-speed_figure': '77', 'line-0-0-9-remove': '1'})
        self.assertEqual(parsed['races'][0]['entries'][0]['pp_lines'], [])          # both removed; index 9 ignored
        self.assertEqual(sorted(f['field'] for f in flags), ['removed', 'removed', 'speed_figure'])

    def test_reviewer_name_is_validated(self):
        job = drf_job(self.store)
        with self.assertRaisesRegex(ui.ImportRefused, 'reviewer'):
            self.store.save(job['job_id'], reviewer='x' * 61)
        with self.assertRaisesRegex(ui.ImportRefused, 'reviewer'):
            self.store.save(job['job_id'], reviewer='bad\x00name')


# --- OCR: image and scanned PDF ---------------------------------------------------------------------
@unittest.skipUnless(OCR, 'OCR dependency (rapidocr-onnxruntime) is not installed')
class OcrFormTests(unittest.TestCase):
    """One OCR run per document type (about a minute each), shared by the assertions below."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = patch.dict(os.environ, {ui.DEV_DIR_ENV: str(Path(cls.tmp.name) / 'dev')})
        cls.env.start()
        cls.store = ui.ImportStore()
        pdf = fx.drf_pdf()
        cls.png = fx.render_png(pdf)
        cls.png_job = cls.store.preview(cls.png, 'drf_page.png')
        cls.scan_job = cls.store.preview(fx.scanned_pdf(pdf), 'drf_scan.pdf')

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def check_ocr_parse(self, job):
        self.assertEqual((job['status'], job['adapter'], job['provider'], job['document_class']),
                         ('PREVIEWED', 'DRF_PP_OCR', 'DRF', 'PRE_RACE_CARD'), job.get('message'))
        p = job['parsed']
        self.assertEqual((p['track'], p['race_date'], p['completeness']), ('BEL', '2011-05-06', 'PARTIAL'))
        names = [e['horse_name'] for e in p['races'][0]['entries']]
        squash = lambda s: re.sub(r'[^a-z]', '', s.lower())
        self.assertTrue(names)
        self.assertTrue(all(squash(n) in {squash(t) for t in fx.DRF_TRUTH['names']} for n in names), names)   # none invented
        self.assertEqual(job['counts']['results'], 0)
        self.assertTrue(any('values were read by OCR' in w for w in job['warnings']))
        # a joined OCR name is never accepted silently
        for j, n in enumerate(names):
            if n not in fx.DRF_TRUTH['names']:
                self.assertIn(f'entry-0-{j}-horse_name', [f.get('key') for f in p['flags']], n)
        # every speed figure that was read is one printed on the page
        for e in p['races'][0]['entries']:
            truth = fx.DRF_TRUTH['speed'][next(t for t in fx.DRF_TRUTH['names'] if squash(t) == squash(e['horse_name']))]
            self.assertTrue(set(ln['speed_figure'] for ln in e['pp_lines'] if ln['speed_figure'] is not None) <= set(truth))

    def test_png_page_is_read_by_ocr_and_marked_for_review(self):
        self.check_ocr_parse(self.png_job)

    def test_scanned_pdf_page_is_read_by_ocr(self):
        self.check_ocr_parse(self.scan_job)

    def test_ocr_import_needs_a_named_reviewer_and_records_it(self):
        with self.assertRaisesRegex(ui.ImportRefused, 'reviewer'):
            self.store.save(self.png_job['job_id'], {})
        self.assertEqual(self.store.job(self.png_job['job_id'])['status'], 'PREVIEWED')
        out = self.store.save(self.png_job['job_id'], {}, reviewer='  Test   Reviewer ')
        self.assertEqual(out['status'], 'SAVED')
        self.assertIn('remain marked for review', out['message'])
        self.assertEqual(self.store.job(self.png_job['job_id'])['reviewer'], 'Test Reviewer')
        with closing(sqlite3.connect(self.store.path)) as c:
            open_flags = c.execute("SELECT COUNT(*) FROM field_flags WHERE job_id = ? AND status IN ('NEEDS_REVIEW','UNKNOWN') "
                                   "AND entry_id IS NOT NULL", (self.png_job['job_id'],)).fetchone()[0]
        self.assertGreater(open_flags, 0)                 # unresolved flags are stored with the record they concern

    def test_jpeg_that_is_not_a_drf_page_is_explained(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (1000, 400), 'white').save(buf, 'JPEG')
        job = self.store.preview(buf.getvalue(), 'blank.jpg')
        self.assertEqual((job['status'], job['provider']), ('UNSUPPORTED', 'UNKNOWN_IMAGE'))
        self.assertIn('not recognised as a Daily Racing Form', job['message'])


class ImageSafetyTests(DevStoreCase):
    def test_oversized_and_corrupt_images_are_refused_before_ocr(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new('1', (9000, 6000)).save(buf, 'PNG')              # 54 megapixels, tiny file
        with patch.object(ui, '_drf', side_effect=AssertionError('OCR must not run')):
            job = self.store.preview(buf.getvalue(), 'huge.png')
            self.assertEqual(job['status'], 'REJECTED')
            self.assertIn('megapixels', job['message'])
            job = self.store.preview(b'\xff\xd8\xff' + b'\x00' * 64, 'broken.jpg')
            self.assertEqual(job['status'], 'REJECTED')

    def test_without_ocr_installed_images_and_scans_are_explained(self):
        with patch.object(ui, 'ocr_available', return_value=False):
            png = self.store.preview(fx.render_png(fx.drf_pdf(), dpi=60), 'p.png')
            scan = self.store.preview(pdf_with_text(''), 's.pdf')
        self.assertEqual((png['status'], png['provider']), ('UNSUPPORTED', 'UNKNOWN_IMAGE'))
        self.assertIn('not installed', png['message'])
        self.assertEqual((scan['status'], scan['provider']), ('UNSUPPORTED', 'UNKNOWN_SCANNED_PDF'))

    def test_an_extractor_crash_is_reported_not_raised(self):
        with patch.object(ui, '_parse_drf_pdf', side_effect=KeyError('boom')):
            job = self.store.preview(fx.drf_pdf(), 'drf.pdf')
        self.assertEqual(job['status'], 'REJECTED')
        self.assertIn('extractor failed', job['message'])


# --- Equibase result-chart PDF (existing results_parser) ---------------------------------------------
class ChartPdfTests(DevStoreCase):
    def test_chart_pdf_results_are_unverified_and_scratches_are_non_runners(self):
        job, out = self.saved(fx.chart_pdf(), 'chart.pdf')
        self.assertEqual((job['adapter'], job['document_class'], job['parsed']['completeness']),
                         ('EQUIBASE_CHART_PDF', 'RESULT_CHART', 'PARTIAL'))
        self.assertEqual(out['counts']['results'], 3)
        with closing(sqlite3.connect(self.store.path)) as c:
            rows = c.execute('SELECT e.horse_name, e.program_number, res.finish_position, res.verification_status, '
                             'res.final_odds_raw, e.trainer_name, e.scratch_indicator FROM entries e LEFT JOIN results res '
                             'ON res.entry_id = e.entry_id ORDER BY e.entry_id').fetchall()
        self.assertEqual(rows, [('Synthetic Winner', '3', 1, 'UNVERIFIED', '2.50', 'Trainer One', None),
                                ('Synthetic Second', '1', 2, 'UNVERIFIED', '1.20', 'Trainer Two', None),
                                ('Synthetic Third', '2', 3, 'UNVERIFIED', '8.40', 'Trainer Three', None),
                                ('Synthetic Scratch', None, None, None, None, None, 'NON_RUNNER')])

    def test_reuses_the_existing_chart_parser(self):
        import results_parser
        with patch.object(results_parser, 'extract_results', wraps=results_parser.extract_results) as spy:
            self.store.preview(fx.chart_pdf(), 'chart.pdf')
        spy.assert_called_once()

    def test_finish_that_disagrees_with_its_call_is_unknown_not_guessed(self):
        rows = [fx.CHART_ROWS[0], fx.CHART_ROWS[2][:11] + ('5',) + fx.CHART_ROWS[2][12:], fx.CHART_ROWS[1]]
        job = self.store.preview(fx.chart_pdf(rows, footnote='SYNTHETIC SECOND was disqualified and placed third.'), 'dq.pdf')
        entries = job['parsed']['races'][0]['entries']
        self.assertIsNone(next(e for e in entries if e['horse_name'] == 'Synthetic Third')['result']['finish_position'])
        flags = {(f['field'], f['status']) for f in job['parsed']['flags']}
        self.assertIn(('finish_position', 'UNKNOWN'), flags)
        self.assertIn(('finish_position', 'NEEDS_REVIEW'), flags)                 # the DQ footnote

    def test_unreadable_chart_layout_is_explained(self):
        job = self.store.preview(pdf_with_text('Last Raced  Pgm Horse Name  Fin  Final Time: 1:10'), 'chart.pdf')
        self.assertEqual((job['status'], job['provider'], job['document_class']), ('UNSUPPORTED', 'EQUIBASE', 'RESULT_CHART'))


# --- duplicates, identity, rollback, migration ----------------------------------------------------
class DuplicateAndIdentityTests(DevStoreCase):
    def test_same_form_from_another_file_is_flagged_and_linked_never_merged(self):
        original = fx.drf_pdf()
        first = drf_job(self.store, original)
        self.store.save(first['job_id'])
        second = self.store.preview(fx.drf_pdf(extra_text='rescanned copy'), 'drf_again.pdf')   # other bytes, same race
        self.assertTrue(any(w.startswith('possible duplicate: race 8 at BEL on 2011-05-06') for w in second['warnings']))
        out = self.store.save(second['job_id'])
        self.assertEqual(out['counts']['possible_duplicates'], 2)
        self.assertIn('possible duplicate', out['message'])
        self.assertEqual(self.count('entries'), 4)                                # both kept
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM entries WHERE duplicate_of IS NULL').fetchone()[0], 4)
            self.assertEqual({r[0] for r in c.execute('SELECT link_type FROM entry_links')}, {'POSSIBLE_DUPLICATE'})
        detail = self.store.entry_detail(self.store.search_entries('Another Example')[0]['entry_id'])
        self.assertEqual(len(detail['links']), 1)
        # identical bytes are still idempotent
        self.assertEqual(self.store.preview(original, 'drf.pdf')['status'], 'DUPLICATE')

    def test_same_name_in_different_races_is_never_linked(self):
        self.store.save(drf_job(self.store)['job_id'])
        other = fx.drf_pdf(header_date='(6/1/2011)')                             # a different race day, same names
        self.store.save(drf_job(self.store, other, 'other_day.pdf')['job_id'])
        found = self.store.search_entries('Synthetic Starlight')
        self.assertEqual(len(found), 2)
        self.assertEqual(len({f['identity_key'] for f in found}), 2)              # two source-scoped identities
        self.assertEqual(self.count('entry_links'), 0)

    def test_chart_and_card_of_one_race_are_linked_as_the_same_runner(self):
        self.store.save(self.store.preview(card_csv(['2025-03-01,OP,9,Synthetic Winner,3,J,T,2-1,6,Dirt,1,1']),
                                           'card.csv')['job_id'])
        self.saved(fx.chart_pdf(), 'chart.pdf')
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT link_type FROM entry_links').fetchall(), [('SAME_RUNNER_OTHER_DOCUMENT',)])

    def test_failed_save_rolls_back_every_v2_table(self):
        job = drf_job(self.store)
        with patch.object(ui.ImportStore, '_name_links', side_effect=sqlite3.OperationalError('disk I/O error')):
            with self.assertRaises(ui.ImportFailed):
                self.store.save(job['job_id'])
        for table in ('cards', 'races', 'entries', 'pp_lines', 'workouts', 'field_flags', 'entry_links', 'conflicts'):
            self.assertEqual(self.count(table), 0, table)
        self.assertEqual(self.store.job(job['job_id'])['status'], 'FAILED')
        retry = self.store.preview(fx.drf_pdf(), 'drf.pdf')                       # the same file can be retried
        self.assertEqual(self.store.save(retry['job_id'])['status'], 'SAVED')


class MigrationTests(unittest.TestCase):
    def test_v1_database_is_migrated_additively_and_once(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / ui.DB_NAME
            with closing(sqlite3.connect(path)) as c:                             # a Phase 2A (v1) database
                c.executescript(ui.SCHEMA)
                c.execute("INSERT INTO meta VALUES ('schema_version', '1'), ('purpose', 'DEVELOPMENT import database')")
                c.execute("INSERT INTO source_files VALUES ('a', 'old.csv', 1, 'text', 'CSV_CARD', 'PRE_RACE_CARD', 'x', 't')")
                c.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc) "
                          "VALUES ('a', 'old.csv', 'CSV_CARD', 'PRE_RACE_CARD', 'SAVED', 't')")
                c.commit()
                before = c.execute('SELECT * FROM import_jobs').fetchall()
            store = ui.ImportStore(Path(t))
            with closing(store.connect()) as c:
                self.assertEqual(c.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0],
                                 str(ui.SCHEMA_VERSION))
                self.assertEqual([r[0] for r in c.execute('SELECT version FROM schema_migrations ORDER BY version')],
                                 list(range(2, ui.SCHEMA_VERSION + 1)))
                self.assertEqual([tuple(r)[:len(before[0])] for r in c.execute('SELECT * FROM import_jobs')], before)
                cols = {r[1] for r in c.execute('PRAGMA table_info(field_flags)')}
                self.assertTrue({'reviewer', 'field_key', 'entry_id'} <= cols)
            with closing(store.connect()) as c:                                   # idempotent
                self.assertEqual(c.execute('SELECT COUNT(*) FROM schema_migrations').fetchone()[0], ui.SCHEMA_VERSION - 1)


# --- unified "All sources" search over separate, read-only databases -----------------------------------
def make_sources(base: Path) -> dict:
    """Small source databases with the same tables as the real ones (synthetic rows)."""
    paths = {k: base / f'{k}.sqlite3' for k in ('equibase', 'history', 'imported')}
    with closing(sqlite3.connect(paths['equibase'])) as c:
        c.executescript('''CREATE TABLE results_races (race_key TEXT PRIMARY KEY, race_date TEXT, track_code TEXT, race_number INTEGER,
                distance_furlongs REAL, surface TEXT);
            CREATE TABLE results_entries (race_key TEXT, entry_key TEXT, horse TEXT, program_number TEXT, post_position INTEGER,
                finish_position INTEGER, jockey TEXT, trainer TEXT, runner_status TEXT, registration_id TEXT);
            CREATE TABLE horse_entry_links (source_table TEXT, race_key TEXT, entry_key TEXT, status TEXT);
            INSERT INTO results_races VALUES ('OP1', '2025-03-01', 'OP', 9, 6, 'Dirt'), ('OP2', '2024-02-01', 'OP', 2, 6, 'Dirt');
            INSERT INTO results_entries VALUES ('OP1', 'e1', 'Synthetic Winner', '3', 3, 1, 'J', 'T', 'STARTER', 'REG1'),
                ('OP1', 'e2', 'Synthetic Second', '1', 1, 2, 'J', 'T', 'STARTER', 'REG2'),
                ('OP2', 'e3', 'Synthetic Winner', '4', 4, 5, 'J', 'T', 'STARTER', 'REG9');
            INSERT INTO horse_entry_links VALUES ('results_entries', 'OP1', 'e1', 'LINKED'), ('results_entries', 'OP2', 'e3', 'LINKED');''')
    with closing(sqlite3.connect(paths['history'])) as c:
        c.executescript('''CREATE TABLE race_results (race_date TEXT, track TEXT, race_number INTEGER, horse TEXT, program_number INTEGER,
                post_position INTEGER, finish_position INTEGER, jockey TEXT, trainer TEXT, distance_furlongs REAL, surface TEXT);
            INSERT INTO race_results VALUES ('2025-03-01', 'OP', 9, 'Synthetic  winner', 3, 3, 2, 'J', 'T', 6, 'Dirt'),
                ('2025-03-01', 'OP', 9, 'Different Horse', 1, 1, 3, 'J', 'T', 6, 'Dirt');''')
    with closing(sqlite3.connect(paths['imported'])) as c:
        c.executescript('''CREATE TABLE imported_horse_results (race_date TEXT, track TEXT, race_number INTEGER, horse TEXT,
            program_number INTEGER, post_position INTEGER, finish_position INTEGER, jockey TEXT, trainer TEXT,
            distance_furlongs REAL, surface TEXT);
            INSERT INTO imported_horse_results VALUES ('2025-03-01', 'OP', 9, 'Synthetic Second', 1, 1, 2, 'J', 'T', NULL, NULL),
                ('2025-03-02', 'OP', 4, 'Coupled One', 1, 1, 3, 'J', 'T', NULL, NULL),
                ('2025-03-02', 'OP', 4, 'Coupled Two', 1, 2, 5, 'J', 'T', NULL, NULL);''')
    return paths


def digest(paths) -> dict:
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in paths.items() if Path(p).exists()}


class UnifiedSearchTests(DevStoreCase):
    def setUp(self):
        super().setUp()
        import data_access as da
        self.da = da
        self.paths = make_sources(self.dir.parent)
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'], 'equibase_results', 'Equibase'), 'history': (self.paths['history'], 'race_results', 'History'),
            'imported': (self.paths['imported'], 'imported_horse_results', 'Imported'),
            'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}))
        self.saved(fx.chart_pdf(), 'chart.pdf')                                  # OP 2025-03-01 race 9, imported chart
        self.before = digest(self.paths)

    def tearDown(self):
        self.assertEqual(digest(self.paths), self.before)                        # sources never written

    def rows(self, **filters):
        return self.da.query_all_sources(filters, limit=250)

    def test_one_runner_in_several_sources_is_one_row_with_every_source_and_conflicts(self):
        rows, total, races = self.rows(track='OP', race_date='2025-03-01', to_date='2025-03-01')
        winner = [r for r in rows if r['horse'].lower().startswith('synthetic') and 'winner' in r['horse'].lower()]
        self.assertEqual(len(winner), 1)                                          # Equibase + history + import
        w = winner[0]
        self.assertEqual(w['source'], 'EQUIBASE')                                  # highest priority represents it
        self.assertEqual({s for s, _v in w['sources']}, {'EQUIBASE', 'HISTORY', 'IMPORT'})
        self.assertIn('finish: 1 vs 2', w['conflicts'])                            # history disagrees; both kept
        self.assertEqual(w['registration_id'], 'REG1')
        second = next(r for r in rows if r['horse'] == 'Synthetic Second')
        self.assertEqual({s for s, _v in second['sources']}, {'EQUIBASE', 'LEGACY_IMPORT', 'IMPORT'})
        self.assertEqual(second['conflicts'], ['program 1 names a different horse in another source'])  # history's pgm 1

    def test_one_program_number_naming_two_horses_stays_two_rows_both_flagged(self):
        rows, _t, _r = self.rows(track='OP', race_date='2025-03-01', to_date='2025-03-01')
        pgm1 = [r for r in rows if (r['program_number'] or '').strip() == '1']
        self.assertEqual(sorted(r['horse'] for r in pgm1), ['Different Horse', 'Synthetic Second'])
        for r in pgm1:
            self.assertIn('program 1 names a different horse in another source', r['conflicts'])

    def test_coupled_entry_inside_one_source_is_not_a_cross_source_conflict(self):
        rows, _t, _r = self.rows(race_date='2025-03-02', to_date='2025-03-02')
        self.assertEqual(sorted((r['horse'], tuple(r['conflicts'])) for r in rows), [('Coupled One', ()), ('Coupled Two', ())])

    def test_same_name_in_another_race_is_a_different_row(self):
        rows, total, races = self.rows(horse='synthetic winner')
        self.assertEqual(sorted((r['race_date'], r['registration_id']) for r in rows), [('2024-02-01', 'REG9'), ('2025-03-01', 'REG1')])
        self.assertEqual((total, races), (2, 2))

    def test_pre_race_cards_show_no_finish_and_import_rows_link_to_their_record(self):
        self.store.save(drf_job(self.store)['job_id'])
        rows, _t, _r = self.rows(horse='Another Example')
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]['finish_position'])
        self.assertEqual(rows[0]['runner_status'], 'CARD_ENTRY')
        self.assertIsNotNone(rows[0]['import_entry_id'])
        self.assertEqual(rows[0]['sources'], [('IMPORT', 'Imported pre-race card, DRF')])

    def test_pagination_and_totals(self):
        rows, total, races = self.rows()
        page1, t1, _ = self.da.query_all_sources({}, limit=2, offset=0)
        page2, t2, _ = self.da.query_all_sources({}, limit=2, offset=2)
        self.assertEqual((t1, t2), (total, total))
        self.assertEqual([r['horse'] for r in page1 + page2], [r['horse'] for r in rows[:4]])
        self.assertEqual(len(rows), total)

    def test_missing_source_databases_are_skipped_and_never_created(self):
        gone = self.dir.parent / 'absent'
        with patch.dict(self.da.SOURCES, {k: (gone / f'{k}.sqlite3',) + self.da.SOURCES[k][1:] for k in ('equibase', 'imported')}):
            rows, total, _ = self.rows(track='OP')
            status = {s['key']: s['available'] for s in self.da.unified_status()}
        self.assertEqual(status, {'equibase': False, 'history': True, 'imports': True, 'imported': False})
        self.assertEqual({s for r in rows for s, _v in r['sources']}, {'HISTORY', 'IMPORT'})
        self.assertFalse(gone.exists())

    def test_attached_sources_refuse_writes(self):
        conn, used = self.da._unified_connection()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("INSERT INTO hist.race_results (horse) VALUES ('x')")
        finally:
            conn.close()

    def test_studio_all_sources_search_and_clear(self):
        import app as studio
        client = studio.app.test_client()
        before = file_state()
        empty = client.get('/results').get_data(as_text=True)
        self.assertIn('No search yet', empty)
        self.assertNotIn('class="results-table"', empty)
        body = client.get('/results?source=all&track=OP&race_date=2025-03-01&to_date=2025-03-01&search=1').get_data(as_text=True)
        self.assertIn('class="results-table"', body)
        self.assertIn('class="row-sources"', body)
        self.assertIn('Conflict \u00b7 finish: 1 vs 2', body)
        self.assertIn('Imported chart (unverified), EQUIBASE', body)
        self.assertIn('href="/results/horses/id/REG1"', body)
        self.assertIn('href="/results?source=all">Clear', body)
        export = client.get('/results/export?source=all&track=OP').get_data(as_text=True)
        self.assertIn('Synthetic Winner', export)
        self.assertEqual(file_state(), before)


# --- Studio: review page messages, original file, cross-source notice --------------------------------
class StudioReviewTests(DevStoreCase):
    @classmethod
    def setUpClass(cls):
        import app as studio
        cls.client = studio.app.test_client()

    def setUp(self):
        super().setUp()
        import data_access as da
        self.paths = make_sources(self.dir.parent)
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'], 'equibase_results', 'Equibase'), 'history': (self.paths['history'], 'race_results', 'History'),
            'imported': (self.paths['imported'], 'imported_horse_results', 'Imported'),
            'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}))
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)

    def token(self):
        return re.search(r'name="_csrf" value="([^"]+)"', self.client.get('/collector').get_data(as_text=True)).group(1)

    def upload(self, data, name):
        r = self.client.post('/collector/racing-form/preview', data={'_csrf': self.token(), 'file': (io.BytesIO(data), name)},
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 302)
        return r.headers['Location']

    def test_drf_review_page_shows_flags_beside_inputs_lines_and_saves(self):
        page = self.client.get('/collector').get_data(as_text=True)
        self.assertIn('DRF', page)
        self.assertIn('data-batch-form', page)                                   # busy note while OCR runs
        url = self.upload(fx.drf_pdf(), 'drf.pdf')
        body = self.client.get(url).get_data(as_text=True)
        self.assertIn('data-job-status="PREVIEWED"', body)
        # Batch C: was an exact-markup regex (`class="field is-flagged"><label>SURFACE`). Same protection, by behaviour:
        # the flagged input is highlighted, and its visible SURFACE label belongs to it and focuses it when clicked.
        fields = FormFields(body)
        surface = fields.control('race-0-surface')
        self.assertIn('is-flagged', surface['wrapper'].split())                  # flagged input is highlighted
        self.assertIs(fields.labelled('SURFACE'), surface)
        self.assertEqual(next(lb for lb in fields.labels if lb['text'] == 'SURFACE')['div'], surface['div'])
        self.assertIn('Missing: the DRF header states the distance but not the surface', body)
        self.assertIn('name="line-0-0-0-speed_figure" value="92"', body)
        self.assertIn('name="work-0-0-1-remove"', body)
        self.assertIn('Open the uploaded PDF', body)
        self.assertNotIn('required', fields.control('reviewer'))                 # text PDF: import reviewer is optional
        saved = self.client.post(url + '/save', data={'_csrf': self.token(), 'reviewer': 'Studio Reviewer',
                                                      'race-0-surface': 'Dirt', 'line-0-0-0-speed_figure': '91'},
                                 follow_redirects=True).get_data(as_text=True)
        self.assertIn('data-job-status="SAVED"', saved)
        self.assertIn('reviewed by Studio Reviewer', saved)
        horses = self.client.get('/results/horses?q=Synthetic+Starlight').get_data(as_text=True)
        self.assertIn('IMPORTED RACING FORMS', horses)
        entry = re.search(r'/collector/racing-form/entry/(\d+)', horses).group(1)
        detail = self.client.get(f'/collector/racing-form/entry/{entry}').get_data(as_text=True)
        self.assertIn('saved by reviewer Studio Reviewer', detail)
        self.assertIn('92 \u2192 91 (corrected by Studio Reviewer)', detail)
        self.assertIn('Daily Racing Form; rights separate', detail)
        found = self.client.get('/results?horse=Synthetic+Starlight&search=1').get_data(as_text=True)   # default: all sources
        self.assertIn(f'/collector/racing-form/entry/{entry}', found)
        self.assertIn('Pre-race card', found)

    def test_ocr_job_requires_reviewer_in_the_form_and_the_store(self):
        job = drf_job(self.store)
        with closing(sqlite3.connect(self.store.path)) as c:                      # same page, as if read by OCR
            c.execute("UPDATE import_jobs SET adapter = 'DRF_PP_OCR' WHERE job_id = ?", (job['job_id'],))
            c.commit()
        url = f'/collector/racing-form/{job["job_id"]}'
        body = self.client.get(url).get_data(as_text=True)
        self.assertIn('Read by OCR: check before saving', body)
        self.assertIn('placeholder="Your name" required>', body)
        refused = self.client.post(url + '/save', data={'_csrf': self.token()}, follow_redirects=True).get_data(as_text=True)
        self.assertIn('enter your name as reviewer', refused)
        self.assertEqual(self.store.stats()['entries'], 0)

    def test_chart_preview_warns_about_existing_records_and_conflicting_finishes(self):
        body = self.client.get(self.upload(fx.chart_pdf(), 'chart.pdf')).get_data(as_text=True)
        self.assertIn('This race already exists in other sources', body)
        self.assertIn('Synthetic Winner: this file #1, Training history (reviewed import) #2', body)
        self.assertIn('Automatic classification · Post-race results', body)

    def test_original_file_is_served_for_review_safely(self):
        png_job = self.store.preview(fx.render_png(fx.drf_pdf(), dpi=40), 'tiny.png')   # any image job
        r = self.client.get(f'/collector/racing-form/{png_job["job_id"]}/original')
        self.assertEqual((r.status_code, r.mimetype), (200, 'image/png'))
        self.assertEqual(r.headers['X-Content-Type-Options'], 'nosniff')
        r.close()
        csv_job = self.store.preview(card_csv(), 'card.csv')
        self.assertEqual(self.client.get(f'/collector/racing-form/{csv_job["job_id"]}/original').status_code, 404)
        self.assertEqual(self.client.get('/collector/racing-form/9999/original').status_code, 404)

    def test_duplicate_upload_and_unsupported_pdf_messages(self):
        chart = fx.chart_pdf()
        url = self.upload(chart, 'chart.pdf')
        self.client.post(url + '/save', data={'_csrf': self.token()})
        dup = self.client.get(self.upload(chart, 'chart.pdf')).get_data(as_text=True)
        self.assertIn('already imported', dup)
        other = self.client.get(self.upload(pdf_with_text('Some other provider entries'), 'x.pdf')).get_data(as_text=True)
        self.assertIn('PDF provider not recognised', other)


# --- Git exclusion safeguards ------------------------------------------------------------------------
class GitExclusionTests(unittest.TestCase):
    def test_import_data_and_private_fixtures_live_outside_the_repository(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ui.DEV_DIR_ENV, None)
            dev = ui.dev_dir().resolve()
        self.assertNotIn(ROOT.resolve(), [dev, *dev.parents])
        self.assertFalse(any(ROOT.glob('**/unified_import_dev.sqlite3')))
        self.assertFalse(any(p for p in ROOT.rglob('*') if 'private_fixtures' in p.parts))

    def test_no_racing_form_images_or_import_databases_are_tracked(self):
        try:
            out = subprocess.run(['git', 'ls-files'], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('git is not available')
        tracked = out.splitlines()
        # The V2.10 captures show empty states or aggregate metrics. Approve those exact bytes, including in the index.
        v210 = {
            'database.png': '3fbf9a2eb780252c873a68ce3535e8b2649b3517fcae1646e8d365eaaee9d7e5',
            'import.png': 'fccd58c5d6cbbbfe52334d62c4440ee1e840ff35d802e9a09620fecc27a57f42',
            'import_phone.png': '85768d2d145aa0ab402533ebb95d39f4f6334ff73d7deff0eb3f20d5fd22d7a0',
            'model_lab.png': 'af34669be8d9cb01e1bdd15d7344415aab0fe4a39a9e8dfa7277743fcd42186e',
            'overview.png': 'fdef6c829377676ee8915560bdababe5cad45965d05db0fe01ba3ce08ed7c4a3',
            'quality.png': 'f1afb982dc5d6cfebff18baa5ee21d3b83ea22ae8992ed9ea71efd72b8f3fa2a',
        }
        reviewed = {f'docs/screenshots/{name}.png' for name in ('ai-demo-prediction', 'ai-demo-results', 'ai-demo-research-results', 'ai-demo-full-history')}
        for name, digest in v210.items():
            path = f'docs/screenshots/v2/{name}'
            if path in tracked:
                indexed = subprocess.run(['git', 'show', f':{path}'], cwd=ROOT, capture_output=True, check=True).stdout
                self.assertEqual(hashlib.sha256(indexed).hexdigest(), digest, path)
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)
                reviewed.add(path)
        self.assertEqual([p for p in tracked if re.search(r'\.(jpe?g|png|sqlite3?|db)$', p, re.I) and p not in reviewed], [])
        self.assertEqual([p for p in tracked if 'private_fixtures' in p or 'unified_import' in p and p.endswith('.sqlite3')], [])


if __name__ == '__main__':
    unittest.main()
