"""Racing-form import (tools/unified_import_v1.py) and its Studio workflow: upload -> preview -> review -> save -> search.

Synthetic fixtures only (the XML builders of test_equibase_dataset_v1, a CSV written here, PDFs/images generated
here); no Equibase, DRF or other licensed material. Every test uses its own temporary development directory
(OAKLAWN_IMPORT_DEV_DIR); production databases are never written and are checked unchanged.
"""
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import unified_import_v1 as ui
from test_equibase_dataset_v1 import chart, entry, pp_card, race, starter

CSV_HEADER = ('race_date,track,race_number,horse,post_position,jockey,trainer,morning_line,distance_furlongs,surface,'
              'days_since_last,last_speed_figure\n')


def card_csv(rows=None, header=CSV_HEADER) -> bytes:
    rows = rows if rows is not None else [
        '2026-10-08,OP,5,Synthetic Alpha,1,Jockey A,Trainer A,4-1,6,Dirt,28,87',
        '2026-10-08,OP,5,Synthetic Bravo,2,Jockey B,Trainer B,5-2,6,Dirt,35,90',
        '2026-10-08,OP,6,Synthetic Charlie,1,Jockey C,Trainer C,3-1,8.5,Dirt,30,88',
        '2026-10-08,OP,6,Synthetic Delta,2,Jockey D,Trainer D,2-1,8.5,Dirt,45,91']
    return (header + '\n'.join(rows) + '\n').encode('utf-8')


def pp_xml(d='2023-03-10') -> bytes:
    return pp_card('OP', d, races=[
        ('1', [starter('Synthetic Echo', 'SYN0001', '1', lines=[('OP', '2023-02-10', 3, '2'), ('OP', '2023-03-20', 1, '1')]),
               starter('Synthetic Foxtrot', 'SYN0002', '2', lines=[('OP', '2023-01-15', 5, '1')])]),
        ('2', [starter('Synthetic Golf', '', '1')])])


def chart_xml() -> bytes:
    return chart('OP', '2023-03-10', races=[race(1, [entry('Synthetic Echo', 1, '1'), entry('Synthetic Foxtrot', 2, '2')],
                                                   scratches=['Synthetic Hotel'])])


def pdf_with_text(text: str) -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    return doc.tobytes()


PNG_1PX = (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00'
           b'\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa75\x81\x84\x00\x00\x00\x00IEND\xaeB`\x82')  # PNG magic, corrupt body


def page_png(text: str = '', size=(1000, 300)) -> bytes:
    """A valid PNG page (white, optionally with plain text): an image form that is NOT a DRF page."""
    from PIL import Image, ImageDraw
    img = Image.new('RGB', size, 'white')
    if text:
        ImageDraw.Draw(img).text((20, 20), text, fill='black')
    buf = io.BytesIO()
    img.save(buf, 'PNG')
    return buf.getvalue()


class DevStoreCase(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.dir = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'oaklawn dev import'
        self.stack.enter_context(patch.dict(os.environ, {ui.DEV_DIR_ENV: str(self.dir)}))
        self.store = ui.ImportStore()
        self.addCleanup(ui.WORKER.wait_idle, 300)        # no background reader may hold the temp folder (runs first)

    def count(self, table):
        with closing(sqlite3.connect(self.store.path)) as c:
            return c.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]

    def saved(self, data, name, form=None):
        job = self.store.preview(data, name)
        self.assertEqual(job['status'], 'PREVIEWED', job.get('message'))
        return job, self.store.save(job['job_id'], form or {})


# --- detection and refusal ------------------------------------------------------------------------
class DetectionTests(DevStoreCase):
    def refused(self, data, name, text):
        job = self.store.preview(data, name)
        self.assertEqual(job['status'], 'REJECTED')
        self.assertIn(text, job['message'])
        return job

    def unsupported(self, data, name, provider):
        job = self.store.preview(data, name)
        self.assertEqual((job['status'], job['provider']), ('UNSUPPORTED', provider))
        self.assertIsNone(job['parsed'])
        return job

    def test_unsafe_or_invalid_uploads_are_refused(self):
        self.refused(b'', 'empty.csv', 'empty')
        self.refused(b'x' * (ui.MAX_UPLOAD_BYTES + 1), 'big.csv', 'larger than')
        self.refused(b'MZ\x90\x00', 'tool.exe', 'not supported')
        self.refused(b'<?xml version="1.0"?><EntryRaceCard><Race>', 'broken.xml', '')
        self.refused(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "boom">]><EntryRaceCard/>', 'entity.xml', '')
        self.refused(b'race_date,track\n\xff\xfe\n', 'latin.csv', 'UTF-8')
        self.refused(card_csv(header='track,horse\n', rows=['OP,X']), 'nohead.csv', 'missing column')

    def test_zip_must_hold_one_safe_card(self):
        def zbytes(members):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as z:
                for n, d in members:
                    z.writestr(n, d)
            return buf.getvalue()
        self.refused(zbytes([('../escape.xml', pp_xml())]), 'evil.zip', 'unsafe path')
        self.refused(zbytes([('a.xml', pp_xml()), ('b.xml', pp_xml())]), 'two.zip', 'one card per ZIP')
        job = self.store.preview(zbytes([('SIMD20230310OP_USA.xml', pp_xml())]), 'card.zip')
        self.assertEqual((job['status'], job['adapter']), ('PREVIEWED', 'EQUIBASE_PP_XML'))

    def test_content_decides_the_type_not_the_name(self):
        job = self.store.preview(card_csv(), 'looks_like.xml')
        self.assertEqual(job['adapter'], 'CARD_CSV_V1')
        self.assertTrue(any('content is text' in w for w in job['warnings']))

    def test_card_csv_with_result_columns_is_refused(self):
        # Phase 2D S4: a CSV with won / finish_position is a results file (tests/test_phase2d_s4_legacy_import.py). It is
        # read only into an EXISTING schema-v5 store, so here, with no store, it is refused and nothing is created.
        with self.assertRaises(ui.DestinationUnavailable):
            self.store.preview(card_csv(header='race_date,track,race_number,horse,finish_position\n',
                                        rows=['2026-10-08,OP,5,X,1']), 'res.csv')
        self.assertFalse(self.store.dir.exists())
        self.refused(card_csv(header='race_date,track,race_number,horse,final_odds\n', rows=['2026-10-08,OP,5,X,4-1']),
                     'odds.csv', 'pre-race card cannot carry results')     # other result columns: still refused

    def test_card_csv_must_be_one_card(self):
        self.refused(card_csv(rows=['2026-10-08,OP,5,A,1,J,T,4-1,6,Dirt,1,1', '2026-10-09,OP,5,B,2,J,T,4-1,6,Dirt,1,1']),
                     'two.csv', 'one card per file')

    def test_forms_that_cannot_be_extracted_are_identified_not_guessed(self):
        self.unsupported(pdf_with_text('Daily Racing Form  Belmont Park  Race 8'), 'drf.pdf', 'DRF')
        self.unsupported(pdf_with_text('Last Raced  Pgm Horse Name  Fin  Final Time: 1:10'), 'chart.pdf', 'EQUIBASE')
        self.unsupported(pdf_with_text(''), 'scan.pdf', 'UNKNOWN_SCANNED_PDF')
        self.unsupported(page_png(), 'form.png', 'UNKNOWN_IMAGE')
        self.refused(PNG_1PX, 'broken.png', 'image could not be read')  # a corrupt image is refused, not guessed
        # Phase 2D S4: a page that is not a saved results layout is still identified, never guessed; a results page is
        # read only with its reviewer-entered race date (tests/test_phase2d_s4_legacy_import.py)
        self.unsupported(b'<html><body><p>Not a results page</p></body></html>', 'page.html', 'SAVED_HTML')
        self.refused(b'<html><body><h3>Race 1</h3></body></html>', 'saved.html', 'race date')
        self.assertEqual(self.count('cards'), 0)                     # nothing extracted or saved
        self.assertTrue(any((self.dir / 'sources').glob('*.png')))   # the original upload is kept


# --- save, search, idempotency, rollback ---------------------------------------------------------
class StoreTests(DevStoreCase):
    def test_card_csv_preview_and_save(self):
        job = self.store.preview(card_csv(), 'card.csv')
        self.assertEqual((job['adapter'], job['document_class'], job['parsed']['completeness']),
                         ('CARD_CSV_V1', 'PRE_RACE_CARD', 'PARTIAL'))
        self.assertEqual({k: job['counts'][k] for k in ('races', 'horses', 'pp_lines', 'workouts', 'results')},
                         {'races': 2, 'horses': 4, 'pp_lines': 0, 'workouts': 0, 'results': 0})
        self.assertEqual({f['field'] for f in job['parsed']['flags'] if f['status'] == 'INFO'}, {'days_since_last', 'last_speed_figure'})
        self.assertEqual(self.count('entries'), 0)                    # preview writes no racing rows
        out = self.store.save(job['job_id'])
        self.assertEqual((out['status'], out['counts']['horses']), ('SAVED', 4))
        self.assertEqual((self.count('cards'), self.count('races'), self.count('entries'), self.count('results')), (1, 2, 4, 0))

    def test_saved_records_survive_a_restart(self):
        self.saved(card_csv(), 'card.csv')
        fresh = ui.ImportStore()
        self.assertEqual(fresh.stats()['entries'], 4)
        code = ('import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);'
                'print(c.execute("select count(*) from entries").fetchone()[0])')
        out = subprocess.run([sys.executable, '-c', code, str(self.store.path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), '4')

    def test_search_finds_saved_records_without_inventing_results(self):
        import data_access
        self.saved(card_csv(), 'card.csv')
        with patch.dict(data_access.SOURCES, {'imports': (self.store.path, 'import_results', 'x')}):
            rows, total = data_access.query_results('imports', {'horse': 'Synthetic'})
        self.assertEqual(total, 4)
        for r in rows:
            self.assertIsNone(r['finish_position'])
            self.assertIsNone(r['won'])
            self.assertEqual(r['runner_status'], 'CARD_ENTRY')
        self.assertEqual(len(self.store.search_entries('synthetic alpha')), 1)

    def test_reupload_is_idempotent(self):
        job, out = self.saved(card_csv(), 'card.csv')
        before = [self.count(t) for t in ('cards', 'races', 'entries')]
        again = self.store.preview(card_csv(), 'renamed.csv')
        self.assertEqual(again['status'], 'DUPLICATE')
        self.assertEqual(self.store.save(job['job_id'])['status'], 'ALREADY_SAVED')
        with self.assertRaises(ui.ImportRefused):
            self.store.save(again['job_id'])
        self.assertEqual([self.count(t) for t in ('cards', 'races', 'entries')], before)

    def test_a_second_preview_of_an_unsaved_file_saves_once(self):
        a, b = self.store.preview(card_csv(), 'a.csv'), self.store.preview(card_csv(), 'b.csv')
        self.assertEqual(self.store.save(a['job_id'])['status'], 'SAVED')
        self.assertEqual(self.store.save(b['job_id'])['status'], 'DUPLICATE')
        self.assertEqual(self.count('cards'), 1)

    def test_failed_save_rolls_back_completely(self):
        job = self.store.preview(card_csv(), 'card.csv')
        real = ui.ImportStore._write

        def write_then_fail(store, conn, *args):
            real(store, conn, *args)                                # every insert happens, then the save fails
            raise RuntimeError('disk full (simulated)')
        with patch.object(ui.ImportStore, '_write', write_then_fail), self.assertRaises(ui.ImportFailed):
            self.store.save(job['job_id'])
        self.assertEqual([self.count(t) for t in ('cards', 'races', 'entries', 'field_flags')], [0, 0, 0, 0])
        self.assertEqual(self.store.job(job['job_id'])['status'], 'FAILED')
        retry = self.store.preview(card_csv(), 'card.csv')           # the file can be imported again after a failure
        self.assertEqual(self.store.save(retry['job_id'])['status'], 'SAVED')
        self.assertEqual(self.count('entries'), 4)

    def test_corrections_are_validated_and_recorded(self):
        job = self.store.preview(card_csv(), 'card.csv')
        with self.assertRaises(ui.ImportRefused):
            self.store.save(job['job_id'], {'race-0-race_number': 'abc'})
        self.assertEqual((self.count('entries'), self.store.job(job['job_id'])['status']), (0, 'PREVIEWED'))
        out = self.store.save(job['job_id'], {'entry-0-0-horse_name': 'Synthetic Alpha II', 'race-1-surface': 'turf',
                                              'race-0-race_number': '5', 'unrelated': 'ignored'})
        self.assertEqual(out['status'], 'SAVED')
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT horse_name FROM entries ORDER BY entry_id LIMIT 1').fetchone()[0], 'Synthetic Alpha II')
            self.assertEqual(c.execute('SELECT surface FROM races WHERE race_number = 6').fetchone()[0], 'Turf')
            flags = c.execute("SELECT field, raw_value, new_value FROM field_flags WHERE status = 'CORRECTED' ORDER BY field").fetchall()
        self.assertEqual(flags, [('horse_name', 'Synthetic Alpha', 'Synthetic Alpha II'), ('surface', 'Dirt', 'Turf')])

    def test_equibase_pp_card_keeps_only_pre_race_history(self):
        job = self.store.preview(pp_xml(), 'SIMD20230310OP_USA.xml')
        self.assertEqual((job['adapter'], job['document_class']), ('EQUIBASE_PP_XML', 'PRE_RACE_CARD'))
        self.assertEqual({k: job['counts'][k] for k in ('races', 'horses', 'pp_lines', 'workouts', 'results')},
                         {'races': 2, 'horses': 3, 'pp_lines': 2, 'workouts': 2, 'results': 0})
        self.assertTrue(any('dated on or after the card date were dropped' in w for w in job['warnings']))
        self.store.save(job['job_id'])
        with closing(sqlite3.connect(self.store.path)) as c:
            ids = dict(c.execute('SELECT horse_name, identity_key || "|" || identity_source FROM entries'))
            self.assertEqual(ids['Synthetic Echo'], 'REG:SYN0001|SOURCE_FILE_REGISTRATION_ID')
            self.assertTrue(ids['Synthetic Golf'].startswith('SRC:'))
            self.assertEqual(c.execute('SELECT COUNT(*) FROM pp_lines WHERE past_date >= known_as_of').fetchone()[0], 0)
            with self.assertRaises(sqlite3.IntegrityError):         # the schema itself refuses a future line
                c.execute("INSERT INTO pp_lines (entry_id, past_date, known_as_of) VALUES (1, '2023-03-11', '2023-03-10')")

    def test_renamed_pp_card_uses_content_with_a_warning(self):
        job = self.store.preview(pp_xml(), 'my card.xml')
        self.assertEqual(job['status'], 'PREVIEWED')
        self.assertTrue(any('not an Equibase SIMD name' in w for w in job['warnings']))

    def test_result_chart_results_are_stored_unverified(self):
        import data_access
        job, out = self.saved(chart_xml(), 'op20230310tch.xml')
        self.assertEqual((job['document_class'], out['counts']['results']), ('RESULT_CHART', 2))
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual({r[0] for r in c.execute('SELECT verification_status FROM results')}, {'UNVERIFIED'})
            self.assertEqual(c.execute("SELECT COUNT(*) FROM entries WHERE scratch_indicator = 'NON_RUNNER'").fetchone()[0], 1)
        with patch.dict(data_access.SOURCES, {'imports': (self.store.path, 'import_results', 'x')}):
            rows, _ = data_access.query_results('imports', {'horse': 'Synthetic'})
        got = {r['horse']: (r['finish_position'], r['won'], r['runner_status']) for r in rows}
        self.assertEqual(got['Synthetic Echo'], (1, 1, 'STARTER'))
        self.assertEqual(got['Synthetic Hotel'], (None, None, 'NON_RUNNER'))

    def test_a_pre_race_card_can_never_save_results(self):
        job = self.store.preview(card_csv(), 'card.csv')
        with closing(sqlite3.connect(self.store.path)) as c, c:     # simulate a tampered preview
            parsed = json.loads(c.execute('SELECT parsed_json FROM import_jobs WHERE job_id = ?', (job['job_id'],)).fetchone()[0])
            parsed['races'][0]['entries'][0]['result'] = {'finish_position': 1, 'dead_heat': 0, 'dq_flag': 0,
                                                          'final_odds_raw': None, 'comment': None}
            c.execute('UPDATE import_jobs SET parsed_json = ? WHERE job_id = ?', (json.dumps(parsed), job['job_id']))
        with self.assertRaises(ui.ImportFailed):
            self.store.save(job['job_id'])
        self.assertEqual(self.count('results'), 0)

    def test_same_name_in_different_files_is_never_merged(self):
        self.saved(card_csv(), 'a.csv')
        self.saved(card_csv(rows=['2026-10-15,OP,3,Synthetic Alpha,4,Jockey Z,Trainer Z,6-1,6,Dirt,7,80']), 'b.csv')
        found = self.store.search_entries('Synthetic Alpha')
        self.assertEqual(len(found), 2)
        self.assertEqual(len({f['identity_key'] for f in found}), 2)

    def test_same_race_slot_from_two_files_is_linked_with_conflicts_not_overwritten(self):
        import data_access
        self.saved(card_csv(), 'a.csv')
        self.saved(card_csv(rows=['2026-10-08,OP,5,Synthetic Alfa,1,Jockey A,Trainer A,9-2,6,Dirt,28,87']), 'b.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            dup = c.execute('SELECT horse_name, duplicate_of FROM entries WHERE duplicate_of IS NOT NULL').fetchall()
            conflicts = c.execute('SELECT field, value, other_value FROM conflicts ORDER BY field').fetchall()
            first = c.execute('SELECT horse_name, morning_line FROM entries WHERE entry_id = 1').fetchone()
        self.assertEqual(dup, [('Synthetic Alfa', 1)])
        self.assertEqual(conflicts, [('horse_name', 'Synthetic Alfa', 'Synthetic Alpha'), ('morning_line', '9-2', '4-1')])
        self.assertEqual(first, ('Synthetic Alpha', '4-1'))             # the first record is not overwritten
        with patch.dict(data_access.SOURCES, {'imports': (self.store.path, 'import_results', 'x')}):
            _, total = data_access.query_results('imports', {'race_date': '2026-10-08'})
        self.assertEqual(total, 4)                                      # the duplicate is not listed twice

    def test_partial_cards_stay_partial(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT completeness FROM cards').fetchone()[0], 'PARTIAL')

    def test_imported_races_can_never_be_training_eligible(self):
        import training_gate as tg
        self.saved(card_csv(), 'card.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute('UPDATE races SET training_eligible = 1')
            reasons = json.loads(c.execute('SELECT training_block_reasons FROM races LIMIT 1').fetchone()[0])
        self.assertIn('DATASET_RIGHTS_UNCONFIRMED', reasons)
        self.assertNotEqual(Path(tg.trainer_dataset()).resolve(), self.store.path.resolve())
        self.assertFalse(tg.evaluate_trainer_dataset()['allowed'])

    def test_development_store_refuses_the_project_data_folder(self):
        for target in (ROOT / 'data', ROOT / 'data' / 'imports_dev'):
            with self.subTest(target=target), self.assertRaises(ui.ImportRefused):
                ui.ImportStore(target)
        self.assertFalse(ui.PRODUCTION_WRITES_APPROVED)


# --- Studio workflow ---------------------------------------------------------------------------
PRODUCTION_FILES = ['data/horse_results.sqlite', 'data/race_history.sqlite3', 'data/oaklawn_public.sqlite3',
                    'data/equibase_2023.sqlite3']


def file_state():
    return {f: ((ROOT / f).stat().st_size, (ROOT / f).stat().st_mtime_ns) if (ROOT / f).exists() else None
            for f in PRODUCTION_FILES}


class StudioWorkflowTests(DevStoreCase):
    @classmethod
    def setUpClass(cls):
        import app as studio
        cls.studio = studio

    def setUp(self):
        super().setUp()
        import data_access
        self.stack.enter_context(patch.dict(data_access.SOURCES, {'imports': (self.store.path, 'import_results',
                                                                               'Racing-form imports (development)')}))
        self.client = self.studio.app.test_client()
        self.before = file_state()

    def tearDown(self):
        self.assertEqual(file_state(), self.before)                     # production databases untouched

    def token(self):
        import re
        return re.search(r'name="_csrf" value="([^"]+)"', self.client.get('/collector').get_data(as_text=True)).group(1)

    def upload(self, data, name, token=None):
        return self.client.post('/collector/racing-form/preview', data={'_csrf': token or self.token(),
                                'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')

    def test_upload_preview_review_save_search(self):
        page = self.client.get('/collector').get_data(as_text=True)
        self.assertIn('Drop a race card or results file here', page)
        self.assertNotIn('/collector/import-csv', page)                     # the existing forms remain
        r = self.upload(card_csv(), 'card.csv')
        self.assertEqual(r.status_code, 302)
        job_url = r.headers['Location']
        preview = self.client.get(job_url).get_data(as_text=True)
        self.assertIn('data-job-status="PREVIEWED"', preview)
        self.assertIn('Synthetic Alpha', preview)
        self.assertIn('Automatic classification · Pre-race form', preview)
        self.assertRegex(preview, r'data-count="horses">\s*2 / 4')
        saved = self.client.post(job_url + '/save', data={'_csrf': self.token(), 'entry-0-1-jockey_name': 'Jockey Bee'},
                                 follow_redirects=True).get_data(as_text=True)
        self.assertIn('Saved 2 race(s), 4 horse(s)', saved)
        self.assertIn('data-job-status="SAVED"', saved)
        results = self.client.get('/results?source=imports&horse=Synthetic&search=1').get_data(as_text=True)
        self.assertIn('Synthetic Bravo', results)
        self.assertIn('Jockey Bee', results)
        self.assertIn('Pre-race card', results)
        horses = self.client.get('/results/horses?q=Synthetic+Charlie').get_data(as_text=True)
        self.assertIn('IMPORTED RACING FORMS', horses)
        entry_id = self.store.search_entries('Synthetic Charlie')[0]['entry_id']
        detail = self.client.get(f'/collector/racing-form/entry/{entry_id}').get_data(as_text=True)
        self.assertIn('A pre-race card has no result', detail)
        self.assertIn('Source-scoped', detail)
        history = self.client.get('/collector').get_data(as_text=True)
        self.assertIn('Recent imports', history)

    def test_pp_card_upload_shows_running_lines_and_workouts(self):
        r = self.upload(pp_xml(), 'SIMD20230310OP_USA.xml')
        self.client.post(r.headers['Location'] + '/save', data={'_csrf': self.token()})
        entry_id = self.store.search_entries('Synthetic Echo')[0]['entry_id']
        detail = self.client.get(f'/collector/racing-form/entry/{entry_id}').get_data(as_text=True)
        self.assertIn('1 running line', detail)
        self.assertIn('2023-02-10', detail)
        self.assertNotIn('2023-03-20', detail)                           # the future-dated line was dropped
        self.assertIn('1 workout', detail)

    def test_duplicate_unsupported_and_invalid_uploads_are_explained(self):
        first = self.upload(card_csv(), 'card.csv').headers['Location']
        self.client.post(first + '/save', data={'_csrf': self.token()})
        dup = self.client.get(self.upload(card_csv(), 'card.csv').headers['Location']).get_data(as_text=True)
        self.assertIn('already imported', dup)
        png_url = self.upload(page_png(), 'form.png').headers['Location']
        if ui.ocr_available():                       # read by OCR in the background, then explained
            self.assertIn('/collector/racing-form/task/', png_url)
            self.assertTrue(ui.WORKER.wait_idle(300))
            expected = 'not recognised as a Daily Racing Form'
        else:                                        # optional OCR not installed: explained at once, nothing extracted
            self.assertNotIn('/task/', png_url)
            expected = 'need OCR, which is not installed'
        png = self.client.get(png_url, follow_redirects=True).get_data(as_text=True)
        self.assertIn(expected, png)
        bad = self.client.post(first.replace('/collector/racing-form/1', '/collector/racing-form/1') + '/save',
                               data={'_csrf': self.token()}, follow_redirects=True).get_data(as_text=True)
        self.assertIn('already saved', bad)
        self.assertEqual(self.upload(card_csv(), 'x.csv', token='wrong').status_code, 400)   # CSRF still enforced
        self.assertEqual(self.client.get('/collector/racing-form/999').status_code, 404)

    def test_invalid_correction_saves_nothing(self):
        url = self.upload(card_csv(), 'card.csv').headers['Location']
        page = self.client.post(url + '/save', data={'_csrf': self.token(), 'race-0-race_date': '2026-13-45'},
                                follow_redirects=True).get_data(as_text=True)
        self.assertIn('Nothing was written', page)
        self.assertEqual(self.store.stats()['entries'], 0)


# --- clean environment -------------------------------------------------------------------------
class CleanEnvironmentTests(DevStoreCase):
    """Studio with an EMPTY data folder (no Equibase, history or verification databases) and an import
    database under a non-personal temporary path: pages render and the import workflow works end to end."""

    def test_studio_runs_and_imports_with_no_existing_data(self):
        import app as studio
        import data_access as da
        import horse_history as hh
        import results_store
        import training_gate as tg
        import verification_data
        empty = self.dir.parent / 'empty data'
        empty.mkdir()
        p = lambda name: empty / name
        for target, attr, value in [(da, 'EQUIBASE_DB', p('equibase_2023.sqlite3')),
                                    (da, 'HISTORY_DB', p('race_history.sqlite3')), (da, 'IMPORT_DB', p('horse_results.sqlite')),
                                    (verification_data, 'DB', p('oaklawn_public.sqlite3')), (tg, 'VERIFICATION_DB', p('oaklawn_public.sqlite3')),
                                    (results_store, 'DEFAULT_DB', p('race_history.sqlite3')),
                                    (hh, 'STORE', hh.HorseHistory({k: p(f'{k}.sqlite3') for k in hh.DEFAULT_PATHS}))]:
            self.stack.enter_context(patch.object(target, attr, value))
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (p('equibase_2023.sqlite3'), 'equibase_results', 'Equibase'),
            'history': (p('race_history.sqlite3'), 'race_results', 'History'), 'imported': (p('horse_results.sqlite'), 'imported_horse_results', 'Imported'),
            'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}))
        da._CACHE.clear() if hasattr(da, '_CACHE') else None
        client = studio.app.test_client()
        failures = {}
        for url in ('/', '/results', '/results?source=imports&search=1', '/results/horses', '/results/horses?q=x',
                    '/collector', '/models', '/predictions'):
            status = client.get(url).status_code
            if status != 200:
                failures[url] = status
        self.assertEqual(failures, {})
        import re
        token = re.search(r'name="_csrf" value="([^"]+)"', client.get('/collector').get_data(as_text=True)).group(1)
        loc = client.post('/collector/racing-form/preview', data={'_csrf': token, 'file': (io.BytesIO(card_csv()), 'card.csv')},
                          content_type='multipart/form-data').headers['Location']
        client.post(loc + '/save', data={'_csrf': token})
        self.assertIn('Synthetic Delta', client.get('/results?source=imports&horse=Delta&search=1').get_data(as_text=True))
        self.assertIn('Synthetic Delta', client.get('/results/horses?q=Delta').get_data(as_text=True))
        self.assertEqual(list(empty.iterdir()), [])                     # nothing was created in the empty data folder
        self.assertFalse(tg.evaluate_trainer_dataset()['allowed'])


# --- the Daily Racing Form sample (private; opt-in) ---------------------------------------------
# Page 1 of DRF past performances (Belmont Park, race 8): a PARTIAL pre-race card, NOT a result chart, so no
# winner may be extracted. The values a person read from the copyrighted page are NOT kept in the repository:
# they live in the private truth file (OAKLAWN_DRF_TRUTH, default %LOCALAPPDATA%/OaklawnTabNet/dev/
# private_fixtures/drf_bel_20110506_r8.truth.json) next to the image (OAKLAWN_DRF_SAMPLE).
DRF_SAMPLE_EXPECTATIONS = {'provider': 'DRF', 'document_class': 'PRE_RACE_CARD', 'completeness': 'PARTIAL', 'results': 0}
DRF_TRUTH = Path(os.environ.get('OAKLAWN_DRF_TRUTH') or Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet'
                 / 'dev' / 'private_fixtures' / 'drf_bel_20110506_r8.truth.json')


class DrfSampleTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('OAKLAWN_DRF_SAMPLE') and DRF_TRUTH.is_file(),
                         'needs the private DRF sample (OAKLAWN_DRF_SAMPLE) and its private truth file')
    def test_drf_sample_page_matches_reviewed_expectations(self):
        parsed = ui.parse_drf_image(Path(os.environ['OAKLAWN_DRF_SAMPLE']).read_bytes())
        exp = DRF_SAMPLE_EXPECTATIONS
        self.assertEqual((parsed['provider'], parsed['document_class'], parsed['completeness']),
                         (exp['provider'], exp['document_class'], exp['completeness']))
        truth = json.loads(DRF_TRUTH.read_text(encoding='utf-8'))
        self.assertEqual(sorted(e['horse_name'] for r in parsed['races'] for e in r['entries']),
                         sorted(h['name'] for h in truth['horses']))

    def test_drf_pdf_is_detected_and_never_guessed(self):
        with tempfile.TemporaryDirectory() as t, patch.dict(os.environ, {ui.DEV_DIR_ENV: t}):
            job = ui.ImportStore().preview(pdf_with_text('Daily Racing Form  Belmont Park (5/6/2011)  Synthetic Horse'), 'drf.pdf')
        self.assertEqual((job['status'], job['provider'], job['document_class']), ('UNSUPPORTED', 'DRF', 'PRE_RACE_CARD'))
        self.assertIsNone(job['parsed'])                                 # no horses, no results invented


if __name__ == '__main__':
    unittest.main()
