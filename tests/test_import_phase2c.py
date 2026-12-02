"""Phase 2C: OCR call columns and past finishes, multi-page DRF forms, background extraction, append-only storage
and the production-candidate layout, and the All-sources deduplication audit.

Synthetic fixtures only (tests/phase2b_fixtures.py). Temporary development directories; production databases
are checked unchanged. OCR tests run the real engine and are skipped without the optional dependency.
"""
import hashlib
import io
import os
import re
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import drf_pp_adapter_v1 as drf
import phase2b_fixtures as fx
import unified_import_v1 as ui
from test_import_phase2b import digest, make_sources
from test_unified_import_v1 import DevStoreCase, card_csv, file_state, page_png

OCR = ui.ocr_available()


def chars(text, x, *, width=6.0, gap=0.0, sup=()):
    """Synthetic character boxes: `text` starting at x, `sup` = indexes drawn as superscripts."""
    out = []
    for i, c in enumerate(text):
        out.append((c, x, x + width, i in sup))
        x += width + gap
    return out


COLS = [419, 440, 454, 474, 496, 518, 541]          # the measured column starts of the reference page


# --- call columns and finishes ---------------------------------------------------------------------------
class CallColumnTests(unittest.TestCase):
    def groups(self, *parts):
        return [chars(text, x) for text, x in parts]

    def test_a_position_that_does_not_start_on_its_column_is_unknown(self):
        # measured case: OCR lost the finish digit; the superscript left behind starts 6 units right
        g = self.groups(('100', 414), ('1', 440), ('3', 454), ('46', 474), ('43', 498), ('3', 520), ('3', 547))
        cols = drf._assign_columns(g, COLS)
        self.assertIsNotNone(cols[5])
        self.assertIsNone(cols[6])                                     # finish unknown, nothing shifted
        self.assertEqual(''.join(c[0] for c in cols[0]), '100')        # right-aligned speed figure kept

    def test_columns_in_place_are_mapped(self):
        g = self.groups(('92', 419), ('1', 440), ('6', 454), ('612', 474), ('661', 496), ('64', 518), ('2244', 541))
        cols = drf._assign_columns(g, COLS)
        self.assertEqual([''.join(c[0] for c in grp) for grp in cols], ['92', '1', '6', '612', '661', '64', '2244'])

    def test_without_page_columns_only_exactly_seven_groups_map(self):
        seven = self.groups(*[(str(i), 400 + 25 * i) for i in range(7)])
        self.assertEqual(len(drf._assign_columns(seven, None)), 7)
        self.assertIsNone(drf._assign_columns(seven[:6], None))

    def test_ocr_finish_rules(self):
        one = lambda t: chars(t, 541)
        self.assertEqual(drf._finish(one('2244'), 6, False), (2, ''))
        self.assertEqual(drf._finish(one('31'), 5, False)[0], 3)
        self.assertIsNone(drf._finish(one('12'), 11, False)[0])        # 10+ runners: "12" may be twelfth
        self.assertEqual(drf._finish(one('1'), 11, False)[0], 1)       # a lone 1 is first
        self.assertIsNone(drf._finish(one('31'), None, False)[0])      # field size unknown
        self.assertIsNone(drf._finish(one('71'), 6, False)[0])         # outside the field
        self.assertIsNone(drf._finish(one('hd'), 6, False)[0])         # not a position

    def test_text_pdf_finish_uses_font_size(self):
        self.assertEqual(drf._finish(chars('12', 541, sup={1}), 12, True)[0], 1)    # 1st by 2
        self.assertEqual(drf._finish(chars('112', 541, sup={2}), 12, True)[0], 11)  # 11th by 2
        self.assertIsNone(drf._finish(chars('12', 541), 12, True)[0])                # no superscript marked: ambiguous

    def test_groups_split_on_gaps_and_stop_at_the_jockey(self):
        row = chars('92', 419) + chars('1', 440) + chars('hd', 447, sup={0, 1}) + chars('HillC', 600)
        g = drf._call_groups(row)
        self.assertEqual([''.join(c[0] for c in grp) for grp in g], ['92', '1hd'])


# --- multi-page DRF PDFs --------------------------------------------------------------------------------
H = fx.DRF_HORSES


class MultiPageTests(DevStoreCase):
    def parse(self, pages):
        return ui.detect_and_parse(fx.drf_multipage_pdf(pages), 'multi.pdf')

    def test_continuation_page_joins_its_race_and_stays_partial(self):
        p = self.parse([{'horses': H[:1], 'footer': (8, 1)},
                        {'horses': [H[1], fx.horse('Third Example')], 'header': False, 'footer': (8, 2)}])
        self.assertEqual(p['status'], 'PREVIEWED', p.get('message'))
        self.assertEqual(len(p['races']), 1)
        race = p['races'][0]
        self.assertEqual([e['horse_name'] for e in race['entries']], ['Synthetic Starlight', 'Another Example', 'Third Example'])
        self.assertEqual((race['extra']['pages'], p['completeness']), ('1, 2', 'PARTIAL'))
        third = race['entries'][2]
        self.assertEqual(len(third['workouts']), 1)                    # dated from the race header of page 1
        self.assertEqual(third['pp_lines'][0]['official_finish'], 2)
        self.assertTrue(any('2011-05-07 is not before the card date' in w for w in p['warnings']))

    def test_a_new_header_starts_the_next_race_of_the_same_card(self):
        p = self.parse([{'horses': H, 'footer': (8, 1)}, {'horses': [fx.horse('Race Nine Runner')], 'race': 9, 'footer': (9, 1)}])
        self.assertEqual([(r['race_number'], len(r['entries'])) for r in p['races']], [(8, 2), (9, 1)])
        job = self.store.preview(fx.drf_multipage_pdf([{'horses': H, 'footer': (8, 1)},
                                                       {'horses': [fx.horse('Race Nine Runner')], 'race': 9, 'footer': (9, 1)}]),
                                 'two_races.pdf')
        out = self.store.save(job['job_id'], {'race-1-surface': 'Dirt'})
        self.assertEqual((out['counts']['races'], out['counts']['horses']), (2, 3))
        nine = self.store.entry_detail(self.store.search_entries('Race Nine Runner')[0]['entry_id'])
        self.assertEqual((nine['race_number'], nine['surface']), (9, 'Dirt'))           # the correction hit race 9 only
        eight = self.store.entry_detail(self.store.search_entries('Another Example')[0]['entry_id'])
        self.assertIsNone(eight['surface'])

    def test_lines_at_the_top_of_a_continuation_page_are_reported_not_attached(self):
        orphan = [('02Feb11-1Aqu fst 6f', '70 1 1 2^1 2^1 2^1 2^1 RiderZ', 'L120 4.00', 'orphaned 6')]
        p = self.parse([{'horses': H[:1], 'footer': (8, 1)},
                        {'horses': [fx.horse('Third Example')], 'header': False, 'footer': (8, 2), 'orphan_lines': orphan}])
        race = p['races'][0]
        self.assertEqual(sum(len(e['pp_lines']) for e in race['entries']), 3)          # 2 + 1, the orphan not attached
        self.assertTrue(any('belong to a horse on an earlier page and were NOT saved' in w for w in p['warnings']))
        self.assertIn(('running_lines', 'NEEDS_REVIEW'), [(f['field'], f['status']) for f in p['flags']])

    def test_a_page_belonging_to_no_race_is_skipped_and_flagged(self):
        p = self.parse([{'horses': H[:1], 'footer': (8, 1)},
                        {'horses': [fx.horse('Stray Horse')], 'header': False, 'footer': (5, 2)}])
        self.assertEqual([e['horse_name'] for e in p['races'][0]['entries']], ['Synthetic Starlight'])
        self.assertTrue(any('NOTHING was extracted from it' in w for w in p['warnings']))
        self.assertIn('page 2', [f['record'] for f in p['flags']])

    def test_pages_of_two_dates_are_refused(self):
        p = self.parse([{'horses': H[:1]}, {'horses': [fx.horse('Other Day')], 'race': 9, 'header_date': '(5/7/2011)',
                                              'footer': (9, 1)}])
        self.assertEqual((p['status'], p['provider']), ('UNSUPPORTED', 'DRF'))
        self.assertIn('more than one track or date', p['message'])

    def test_a_horse_repeated_on_a_later_page_is_not_saved_twice(self):
        p = self.parse([{'horses': H[:1], 'footer': (8, 1)}, {'horses': H[:1], 'header': False, 'footer': (8, 2)}])
        self.assertEqual(len(p['races'][0]['entries']), 1)
        self.assertTrue(any('this second section was NOT saved' in w for w in p['warnings']))

    def test_a_repeated_header_continues_the_race(self):
        p = self.parse([{'horses': H[:1], 'footer': (8, 1)}, {'horses': H[1:], 'footer': (8, 2)}])
        self.assertEqual((len(p['races']), len(p['races'][0]['entries'])), (1, 2))
        self.assertTrue(any('read as a continuation' in w for w in p['warnings']))

    def test_page_limit_and_progress(self):
        steps = []
        ui.detect_and_parse(fx.drf_multipage_pdf([{'horses': H[:1]}, {'horses': H[1:], 'header': False, 'footer': (8, 2)}]),
                            'm.pdf', progress=lambda stage, step=None, steps_=None: steps.append(stage))
        self.assertEqual(steps, ['reading page 1 of 2', 'reading page 2 of 2', 'assembling races'])
        with patch.object(drf, 'MAX_PDF_PAGES', 1):
            p = self.parse([{'horses': H[:1]}, {'horses': H[1:], 'header': False, 'footer': (8, 2)}])
        self.assertIn('split it into files of at most 1 pages', p['message'])


# --- background extraction -------------------------------------------------------------------------------
class BackgroundTests(DevStoreCase):
    def test_worker_reads_a_queued_upload_with_progress(self):
        seen = []
        real = ui.detect_and_parse

        def slow(data, name, progress=None):
            progress('reading page 1 of 1', 0, 1)
            seen.append(self.store.task(task_id)['progress'])
            return real(data, name, progress)
        q = self.store.queue(card_csv(), 'card.csv')
        task_id = q['task']['task_id']
        self.assertEqual((q['existing'], q['task']['status']), (False, 'QUEUED'))
        with patch.object(ui, 'detect_and_parse', side_effect=slow):
            ui.WORKER.submit(self.store.dir, task_id)
            self.assertTrue(ui.WORKER.wait_idle(60))
        task = self.store.task(task_id)
        self.assertEqual((task['status'], seen), ('DONE', ['reading page 1 of 1']))
        self.assertEqual(self.store.job(task['job_id'])['status'], 'PREVIEWED')

    def test_one_task_per_file_and_one_claim_per_task(self):
        first = self.store.queue(card_csv(), 'card.csv')
        again = self.store.queue(card_csv(), 'again.csv')
        self.assertEqual((again['existing'], again['task']['task_id']), (True, first['task']['task_id']))
        results = []
        gate = threading.Barrier(2)

        def claim():
            gate.wait()
            results.append(self.store.run_task(first['task']['task_id']))
        threads = [threading.Thread(target=claim) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(r is None for r in results), [False, True])          # exactly one ran it
        self.assertEqual(self.count('import_jobs'), 1)

    def test_already_saved_bytes_need_no_task(self):
        self.saved(card_csv(), 'card.csv')
        q = self.store.queue(card_csv(), 'card.csv')
        self.assertEqual(q['job']['status'], 'DUPLICATE')
        self.assertEqual(self.store.tasks(), [])

    def test_nothing_runs_unless_submitted_and_interrupted_tasks_wait_for_retry(self):
        import app as studio
        client = studio.app.test_client()
        q = self.store.queue(card_csv(), 'card.csv')                    # queued, never submitted (as after a restart)
        other = self.store.queue(card_csv(['2026-10-09,OP,1,Synthetic X,1,J,T,2-1,6,Dirt,1,1']), 'other.csv')
        ui.WORKER.submit(self.store.dir, other['task']['task_id'])
        self.assertTrue(ui.WORKER.wait_idle(60))
        self.assertEqual(self.store.task(q['task']['task_id'])['status'], 'QUEUED')   # the worker never scans for work
        page = client.get(f'/collector/racing-form/task/{q["task"]["task_id"]}').get_data(as_text=True)
        self.assertIn('data-task-status="INTERRUPTED"', page)
        self.assertNotIn('http-equiv="refresh"', page)
        token = re.search(r'name="_csrf" value="([^"]+)"', client.get('/collector').get_data(as_text=True)).group(1)
        client.post(f'/collector/racing-form/task/{q["task"]["task_id"]}/retry', data={'_csrf': token})
        self.assertTrue(ui.WORKER.wait_idle(60))
        done = client.get(f'/collector/racing-form/task/{q["task"]["task_id"]}')
        self.assertIn('/collector/racing-form/', done.headers['Location'])                # redirected to the review

    def test_studio_upload_goes_to_the_background_and_ends_in_review(self):
        import app as studio
        client = studio.app.test_client()
        token = re.search(r'name="_csrf" value="([^"]+)"', client.get('/collector').get_data(as_text=True)).group(1)
        real_submit = ui.WORKER.submit
        with patch.object(ui, 'needs_background', return_value=True), patch.object(ui.WORKER, 'submit') as held:
            r = client.post('/collector/racing-form/preview', data={'_csrf': token, 'file': (io.BytesIO(card_csv()), 'c.csv')},
                            content_type='multipart/form-data')
            again = client.post('/collector/racing-form/preview', data={'_csrf': token, 'file': (io.BytesIO(card_csv()), 'c.csv')},
                                content_type='multipart/form-data', follow_redirects=False)
        self.assertIn('/collector/racing-form/task/', r.headers['Location'])
        self.assertEqual(again.headers['Location'], r.headers['Location'])              # same file while queued: same task
        task_id = int(r.headers['Location'].rstrip('/').split('/')[-1])
        self.assertEqual({c.args[1] for c in held.call_args_list}, {task_id})
        real_submit(self.store.dir, task_id)
        self.assertTrue(ui.WORKER.wait_idle(60))
        review = client.get(r.headers['Location'], follow_redirects=True).get_data(as_text=True)
        self.assertIn('data-job-status="PREVIEWED"', review)

    def test_needs_background_only_for_ocr_work(self):
        self.assertFalse(ui.needs_background(card_csv(), 'c.csv'))
        self.assertFalse(ui.needs_background(fx.drf_pdf(), 'd.pdf'))                    # text PDF: fast, in request
        with patch.object(ui, 'ocr_available', return_value=True):
            self.assertTrue(ui.needs_background(page_png(), 'p.png'))
            self.assertTrue(ui.needs_background(fx.scanned_pdf(fx.drf_pdf(), dpi=40), 's.pdf'))
        with patch.object(ui, 'ocr_available', return_value=False):
            self.assertFalse(ui.needs_background(page_png(), 'p.png'))


# --- append-only storage, backup, audit, production-candidate layout ---------------------------------
class AppendOnlyTests(DevStoreCase):
    def test_saved_records_cannot_be_changed_or_deleted(self):
        job, _out = self.saved(card_csv(), 'card.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            for sql in ("UPDATE entries SET horse_name = 'X'", 'DELETE FROM entries', "UPDATE races SET track = 'ZZ'",
                        'DELETE FROM field_flags', "UPDATE source_files SET stored_path = 'x'", 'DELETE FROM import_jobs',
                        f"UPDATE import_jobs SET status = 'FAILED' WHERE job_id = {job['job_id']}",
                        f"UPDATE import_jobs SET original_name = 'renamed' WHERE job_id = {job['job_id']}"):
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'append-only', msg=sql):
                    c.execute(sql)

    def test_training_flag_check_still_holds_on_insert(self):
        self.saved(card_csv(), 'card.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("INSERT INTO races (card_id, race_key, track, race_date, race_number, training_eligible, "
                          "training_block_reasons) VALUES (1, 'k', 'OP', '2026-01-01', 9, 1, '[]')")

    def test_backup_and_verify(self):
        self.saved(card_csv(), 'card.csv')
        self.assertTrue(self.store.verify()['ok'], self.store.verify())
        target = self.store.backup(self.dir.parent / 'backups')
        with closing(sqlite3.connect(target)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM entries').fetchone()[0], 4)
        with self.assertRaisesRegex(ui.ImportRefused, 'inside the project'):
            self.store.backup(ROOT / 'automation')
        original = next((self.dir / 'sources').glob('*'))
        original.write_bytes(b'tampered')
        report = self.store.verify()
        self.assertFalse(report['ok'])
        self.assertEqual(len(report['original_mismatches']), 1)

    def test_production_candidate_layout_is_searchable_without_touching_protected_data(self):
        """The recommended layout: one dedicated append-only DB in an imports folder outside the project, attached
        read-only by All-sources search. Exercised here in temporary storage only."""
        import data_access as da
        candidate = Path(tempfile.mkdtemp(prefix='oaklawn imports ')) / 'imports'
        self.addCleanup(__import__('shutil').rmtree, candidate.parent, True)
        store = ui.ImportStore(candidate)
        job = store.preview(card_csv(), 'card.csv')
        store.save(job['job_id'], reviewer='Layout Test')
        sources = make_sources(candidate.parent)
        before_protected, before_sources = file_state(), digest(sources)
        with patch.dict(da.SOURCES, {'imports': (store.path, 'import_results', 'Racing-form imports'),
                                     'equibase': (sources['equibase'],) + da.SOURCES['equibase'][1:],
                                     'history': (sources['history'],) + da.SOURCES['history'][1:],
                                     'imported': (sources['imported'],) + da.SOURCES['imported'][1:]}):
            rows, total, _ = da.query_all_sources({'horse': 'Synthetic Alpha'})
        self.assertEqual((total, rows[0]['sources']), (1, [('IMPORT', 'Imported pre-race card, CSV_CARD')]))
        self.assertTrue(store.verify()['ok'])
        self.assertEqual((file_state(), digest(sources)), (before_protected, before_sources))
        self.assertFalse(ui.PRODUCTION_WRITES_APPROVED)
        with self.assertRaises(ui.ImportRefused):
            ui.ImportStore(ROOT / 'data' / 'imports')                       # the data/ folder stays refused


# --- All-sources deduplication audit ----------------------------------------------------------------
class DedupAuditTests(DevStoreCase):
    def setUp(self):
        super().setUp()
        import data_access as da
        self.da = da
        base = self.dir.parent
        self.paths = make_sources(base)
        with closing(sqlite3.connect(self.paths['equibase'])) as c:     # same name, same race, a DIFFERENT horse ID
            c.executescript("""INSERT INTO results_races VALUES ('OP5', '2025-04-04', 'OP', 5, 6, 'Dirt');
                INSERT INTO results_entries VALUES ('OP5', 'x1', 'Twin Name', '2', 2, 1, 'J', 'T', 'STARTER', 'REGA'),
                    ('OP5', 'x2', 'Shared Pgm', '1', 1, 3, 'J', 'T', 'STARTER', 'REGC');
                INSERT INTO horse_entry_links VALUES ('results_entries', 'OP5', 'x1', 'LINKED'),
                    ('results_entries', 'OP5', 'x2', 'LINKED');""")
            c.commit()
        with closing(sqlite3.connect(self.paths['imported'])) as c:
            c.executescript("""INSERT INTO imported_horse_results VALUES ('2025-04-04', 'OP', 5, 'Twin Name', '2', 2, 1, 'J', 'T', NULL, NULL),
                    ('2025-04-04', 'OP', 5, 'Listed Twice', '4', 4, 2, 'J', 'T', NULL, NULL), ('2025-04-04', 'OP', 5, 'Listed Twice', '4', 4, 2, 'J', 'T', NULL, NULL),
                    ('2025-04-04', 'OP', 5, 'Shared Pgm', '1', 1, 3, 'J', 'T', NULL, NULL), ('2025-04-04', 'OP', 5, 'Coupled Mate', '1', 1, 6, 'J', 'T', NULL, NULL);""")
            c.commit()
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'], 'equibase_results', 'Equibase'), 'history': (self.paths['history'], 'race_results', 'History'),
            'imported': (self.paths['imported'], 'imported_horse_results', 'Imported'),
            'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}))
        self.before = digest(self.paths)

    def tearDown(self):
        self.assertEqual(digest(self.paths), self.before)

    def rows(self, **f):
        return self.da.query_all_sources(f, limit=250)

    def test_different_registration_ids_are_never_combined(self):
        part = ("SELECT r.race_date, r.track_code, r.race_number, e.horse, CAST(e.program_number AS TEXT), e.post_position, "
                "e.finish_position, e.jockey, e.trainer, r.distance_furlongs, r.surface, e.runner_status, "
                "CASE WHEN l.status = 'LINKED' THEN e.registration_id END, 'EQUIBASE', 'Official Equibase chart', 1, NULL, 'RESULT_CHART' "
                "FROM eq.results_entries e JOIN eq.results_races r ON r.race_key = e.race_key LEFT JOIN eq.horse_entry_links l "
                "ON l.source_table = 'results_entries' AND l.race_key = e.race_key AND l.entry_key = e.entry_key")
        second = ("SELECT r.race_date, r.track_code, r.race_number, e.horse, CAST(e.program_number AS TEXT), e.post_position, "
                  "e.finish_position, e.jockey, e.trainer, r.distance_furlongs, r.surface, e.runner_status, 'REGB', 'HISTORY', "
                  "'Second source with its own ID', 2, NULL, 'RESULT_RECORD' FROM eq.results_entries e JOIN eq.results_races r "
                  "ON r.race_key = e.race_key WHERE e.horse = 'Twin Name'")
        with patch.dict(self.da.UNIFIED_PARTS, {'equibase': ('eq', 'A', part + ' UNION ALL ' + second)}):
            rows, total, _ = self.rows(horse='Twin Name')
        self.assertEqual(total, len(rows))
        regs = sorted((r['registration_id'] or '', tuple(sorted(s for s, _v in r['sources']))) for r in rows)
        self.assertEqual(regs, [('', ('LEGACY_IMPORT',)), ('REGA', ('EQUIBASE',)), ('REGB', ('HISTORY',))])
        for r in rows:
            self.assertIn('same printed name with different registration IDs (REGA, REGB): not combined', r['conflicts'])

    def test_unnamed_runners_are_never_merged(self):
        with patch.dict(self.da.UNIFIED_PARTS, {'history': ('hist', 'B', """SELECT '2025-04-04', 'OP', 5, '(name not printed)', '7', 7,
                NULL, NULL, NULL, NULL, NULL, 'STARTER', NULL, 'HISTORY', 'h', 2, NULL, 'RESULT_RECORD' UNION ALL SELECT '2025-04-04', 'OP', 5,
                '', '8', 8, NULL, NULL, NULL, NULL, NULL, 'STARTER', NULL, 'HISTORY', 'h', 2, NULL, 'RESULT_RECORD'""")}):
            rows, total, _ = self.rows(race_date='2025-04-04', to_date='2025-04-04')
        unnamed = [r for r in rows if not r['horse'] or r['horse'].startswith('(')]
        self.assertEqual(len(unnamed), 2)
        self.assertEqual(total, len(rows))

    def test_same_source_listed_twice_is_flagged(self):
        rows, _t, _r = self.rows(horse='Listed Twice')
        self.assertEqual(len(rows), 1)
        self.assertIn('listed 2 times in LEGACY_IMPORT', rows[0]['conflicts'])

    def test_display_match_is_labelled_and_identity_is_only_a_sources_own_id(self):
        rows, _t, _r = self.rows(horse='Shared Pgm')
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r['match_basis'], self.da.MATCH_BASIS)
        self.assertEqual(r['registration_id'], 'REGC')                   # Equibase's own linked ID
        self.assertEqual({(b['source'], b['registration_id']) for b in r['by_source']}, {('EQUIBASE', 'REGC'), ('LEGACY_IMPORT', None)})

    def test_coupled_mates_and_program_numbers_are_preserved(self):
        rows, _t, _r = self.rows(race_date='2025-04-04', to_date='2025-04-04')
        mate = next(r for r in rows if r['horse'] == 'Coupled Mate')
        shared = next(r for r in rows if r['horse'] == 'Shared Pgm')
        self.assertEqual(mate['sources'], [('LEGACY_IMPORT', 'Manual import (legacy)')])
        self.assertIn('program 1 names a different horse in another source', mate['conflicts'])   # Equibase's 1 is Shared Pgm
        self.assertNotIn('program 1 names a different horse in another source', shared['conflicts'])
        self.assertEqual({b['program_number'] for b in shared['by_source']}, {'1'})

    def test_totals_match_the_rows_on_every_page(self):
        rows, total, _ = self.rows()
        paged, off = [], 0
        while True:
            page, t, _ = self.da.query_all_sources({}, limit=3, offset=off)
            if not page:
                break
            paged += page
            off += 3
        self.assertEqual(len(rows), total)
        self.assertEqual(sorted((r['race_date'], r['horse']) for r in paged), sorted((r['race_date'], r['horse']) for r in rows))


# --- OCR: real engine on rendered synthetic pages ----------------------------------------------------
@unittest.skipUnless(OCR, 'OCR dependency (rapidocr-onnxruntime) is not installed')
class OcrPhase2cTests(DevStoreCase):
    def test_scanned_two_page_form_is_read_page_by_page(self):
        pdf = fx.drf_multipage_pdf([{'horses': H[:1], 'footer': (8, 1)},
                                    {'horses': [fx.horse('Third Example')], 'header': False, 'footer': (8, 2)}])
        steps = []
        p = ui.detect_and_parse(fx.scanned_pdf(pdf, dpi=120), 'scan.pdf', progress=lambda s, a=None, b=None: steps.append(s))
        self.assertEqual((p['status'], p['adapter']), ('PREVIEWED', 'DRF_PP_OCR'), p.get('message'))
        squash = lambda s: re.sub(r'[^a-z]', '', s.lower())
        names = [squash(e['horse_name']) for r in p['races'] for e in r['entries']]
        self.assertTrue(set(names) <= {'syntheticstarlight', 'thirdexample'} and names, names)
        self.assertEqual(len(p['races']), 1)
        self.assertIn('reading page 2 of 2', steps)
        for e in p['races'][0]['entries']:
            truth = {'syntheticstarlight': [1, 2], 'thirdexample': [2]}[squash(e['horse_name'])]
            got = [ln['official_finish'] for ln in e['pp_lines']]
            self.assertTrue(all(g is None or g == w for g, w in zip(got, truth)), (e['horse_name'], got))   # never wrong
        self.assertEqual(sum(1 for e in p['races'][0]['entries'] if e['result']), 0)


if __name__ == '__main__':
    unittest.main()
