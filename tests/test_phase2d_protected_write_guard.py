"""Phase 2D protected-write guard (tools/protected_write_guard_v1.py) and every W1-W17 entry point it covers.

Never executes a real writer against real protected data. Each entry point is exercised against DISPOSABLE stand-ins
in a temporary folder that the test registers as protected (EXTRA_PROTECTED only ADDS protection); that the real
defaults are covered is shown by pure classification (no file is opened for writing). Every test checks that the
stand-ins are byte-identical afterwards, that nothing was created, and that the real protected files are unchanged."""
import ast
import hashlib
import io
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'scrapers'), str(ROOT / 'tests'),
                str(ROOT / 'automation' / 'project_cleanup' / 'stage1'), str(ROOT / 'automation' / 'project_cleanup' / 'final')]
import protected_write_guard_v1 as pwg
from test_unified_import_v1 import file_state

PY = sys.executable
REAL_SMALL = [ROOT / 'data' / 'oaklawn_public.sqlite3', ROOT / 'data' / 'horse_results.sqlite', ROOT / 'data' / 'race_history.sqlite3',
              ROOT / 'automation' / 'collection_state.sqlite3']
UNC = '\\\\guard-test-no-such-host\\share\\x.sqlite3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def tree(path):
    path = Path(path)
    return sorted((p.relative_to(path).as_posix(), sha(p)) for p in path.rglob('*') if p.is_file()) if path.exists() else None


class GuardCase(unittest.TestCase):
    """A temporary folder 'protected' (registered as protected) holding stand-in databases, and 'free' (allowed)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='pwg_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.prot = self.tmp / 'protected'
        self.free = self.tmp / 'free'
        self.prot.mkdir()
        self.free.mkdir()
        p = patch.object(pwg, 'EXTRA_PROTECTED', [self.prot])
        p.start()
        self.addCleanup(p.stop)
        self.db = self.prot / 'standin.sqlite3'
        with closing(sqlite3.connect(self.db)) as c:
            c.execute('CREATE TABLE t (x)')
            c.execute("INSERT INTO t VALUES ('original')")
            c.commit()
        self.before_prot = tree(self.prot)
        self.before_real = {p: sha(p) for p in REAL_SMALL}
        self.before_files = file_state()

    def tearDown(self):
        self.assertEqual(tree(self.prot), self.before_prot, 'a protected stand-in changed or a file was created')
        self.assertEqual({p: sha(p) for p in REAL_SMALL}, self.before_real, 'a real protected database changed')
        self.assertEqual(file_state(), self.before_files)

    def denied(self, fn, *a, **k):
        with self.assertRaises(pwg.ProtectedWriteDenied) as cm:
            fn(*a, **k)
        self.assertIn('is blocked', str(cm.exception))
        self.assertIn('Nothing was opened, created or changed', str(cm.exception))
        return cm.exception


# --- the guard itself ---------------------------------------------------------------------------------------------
class ResolutionTests(GuardCase):
    def test_every_real_protected_store_and_default_target_is_classified_protected(self):
        """Pure classification of the real defaults of W1-W17 (nothing is opened)."""
        import oaklawn_results_page_evidence_v1 as pe
        import equibase_dataset_v1 as ed
        import equibase_2023_enrichment_v1 as en
        import equibase_2023_workouts_v1 as wk
        import equibase_2023_time_audit_v1 as ta
        import horse_results as hr
        import results_store
        import verification_data
        import racing_verification_v1 as rv
        targets = {
            'W1 verification database': verification_data.DB, 'W1 chart store': rv.STORE,
            'W5/W6 legacy results db': ROOT / hr.DB_DEFAULT, 'W7 race history': ROOT / 'data' / 'race_history.sqlite3',
            'W7 results_store default': results_store.DEFAULT_DB,
            'Historical collection state': ROOT / 'automation' / 'collection_state.sqlite3',
            'Archived Equibase source': pwg.ARCHIVED_DATA / 'equibase_2023.sqlite3',
            'W11 page evidence db': pe.PUBLIC.parent / 'oaklawn_public.sqlite3', 'W14 Equibase dataset': ed.TARGET_DB,
            'W15 enrichment': en.STAGING_DB, 'W15 workouts': wk.STAGING_DB, 'W15 time audit': ta.DB,
            'HK CC0 store': ROOT / 'data' / 'external_free' / 'hong_kong_racing_cc0.sqlite3',
            'protected original code file': ROOT / 'models' / 'results_store.py'}
        for label, target in targets.items():
            self.assertTrue(pwg.is_protected(target), label)
        for store in REAL_SMALL:
            for side in ('', '-journal', '-wal', '-shm'):
                self.assertTrue(pwg.is_protected(str(store) + side), (store, side))

    def test_aliases_and_sqlite_uri_forms_resolve_to_the_same_protected_file(self):
        rel_db = os.path.relpath(self.db)
        uri = self.db.resolve().as_uri()
        for alias in (str(self.db), rel_db, str(self.db).upper() if os.name == 'nt' else str(self.db),
                      str(self.prot / 'x' / '..' / 'standin.sqlite3'), str(self.db).replace('\\', '/'),
                      'file:' + str(self.db).replace('\\', '/'), uri, uri + '?mode=rw', uri.replace('standin', 'stand%69n'),
                      'file://localhost/' + str(self.db.resolve()).replace('\\', '/'), Path(rel_db),
                      str(self.prot / 'new_database.sqlite3'), str(self.db) + '-wal'):
            self.assertTrue(pwg.is_protected(alias), alias)
        self.assertFalse(pwg.is_protected(self.free / 'ok.sqlite3'))
        self.assertFalse(pwg.is_protected(':memory:'))
        self.assertFalse(pwg.is_protected('file::memory:?cache=shared'))
        self.assertFalse(pwg.is_protected('file:x?mode=memory'))

    def test_links_to_a_protected_file_are_protected(self):
        target = self.free / 'hardlink.sqlite3'
        try:
            os.link(self.db, target)
        except OSError:
            self.skipTest('hard links are not available here')
        self.addCleanup(target.unlink)
        self.assertTrue(pwg.is_protected(target))
        link = self.free / 'symlink.sqlite3'
        try:
            os.symlink(self.db, link)
        except (OSError, NotImplementedError):
            return                                        # symbolic links need a privilege on Windows
        self.addCleanup(link.unlink)
        self.assertTrue(pwg.is_protected(link))

    def test_windows_short_names_resolve_to_the_protected_folder(self):
        if os.name != 'nt':
            self.skipTest('Windows only')
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if not ctypes.windll.kernel32.GetShortPathNameW(str(self.db), buf, 1024) or buf.value == str(self.db):
            self.skipTest('8.3 short names are disabled on this volume')
        self.assertTrue(pwg.is_protected(buf.value))

    def test_unresolvable_destinations_fail_closed(self):
        for target in (None, '', '   ', 'a\x00b', b'bytes', 42, UNC, '//host/share/x.db', '\\\\?\\C:\\x.db', '\\\\.\\PhysicalDrive0',
                       'file://remote-host/share/x.db'):
            message = pwg.refusal('test', target)
            self.assertIsNotNone(message, repr(target))
            self.assertIn('cannot be resolved safely', message)
        with patch.object(pwg, 'PROTECTED_LIST', self.tmp / 'missing_list.txt'):   # the originals list cannot be read
            pwg._listed.cache_clear()
            try:
                self.assertTrue(pwg.is_protected(ROOT / 'tools' / 'anything.py'))   # every project file: refused
                self.assertFalse(pwg.is_protected(self.free / 'x.sqlite3'))         # outside the project: unaffected
            finally:
                pwg._listed.cache_clear()

    def test_there_is_no_override(self):
        source = (ROOT / 'tools' / 'protected_write_guard_v1.py').read_text(encoding='utf-8')
        code = ast.parse(source)
        names = {n.attr for n in ast.walk(code) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(code) if isinstance(n, ast.Name)}
        self.assertNotIn('getenv', names)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Attribute):
                if node.func.value.attr == 'environ':
                    self.assertEqual((node.func.attr, node.args[0].value), ('get', 'OneDrive'))
        self.assertNotIn('getenv', names)
        for word in ('override', 'bypass', 'allow_protected', 'AUTHORIZED', 'force'):
            self.assertNotIn(word, source.replace('No override', '').replace('no override', ''), word)
        self.assertEqual(list(ast.parse(source).body[0:1])[0].__class__.__name__, 'Expr')   # documented
        import inspect
        self.assertEqual(list(inspect.signature(pwg.assert_writable).parameters), ['target', 'action'])

    def test_read_only_access_still_works(self):
        with closing(sqlite3.connect(self.db.resolve().as_uri() + '?mode=ro', uri=True)) as c:
            self.assertEqual(c.execute('SELECT x FROM t').fetchone()[0], 'original')


# --- W1: Verify charts (routes, writer, chart store, batch CLI) ---------------------------------------------------
class VerificationTests(GuardCase):
    def setUp(self):
        super().setUp()
        import app as studio
        import verification_data
        import racing_verification_v1 as rv
        self.studio, self.vd, self.rv = studio, verification_data, rv
        for p in (patch.object(verification_data, 'DB', self.db), patch.object(verification_data, 'BACKUPS', self.free / 'backups'),
                  patch.object(rv, 'STORE', self.prot / 'store')):
            p.start()
            self.addCleanup(p.stop)
        self.client = studio.app.test_client()

    def post(self, url, data):
        self.client.get('/verification')
        with self.client.session_transaction() as s:
            data = dict(data, _csrf=s['_csrf'])
        return self.client.post(url, data=data, content_type='multipart/form-data', follow_redirects=True)

    def test_the_four_verify_charts_actions_are_refused_with_a_clear_message(self):
        chart = (io.BytesIO(b'race_date,track,race_number,horse,runner_status,finish_position\n'), 'c.csv')
        for url, data in (('/verification/upload', {'file': chart, 'attest': 'yes', 'source_type': 'TRACK_OFFICIAL', 'reviewer': 'R',
                                                    'description': 'd'}),
                          ('/verification/batch', {'files': (io.BytesIO(b'x'), 'c.csv'), 'attest': 'yes'}),
                          ('/verification/review', {'action': 'approve', 'race_key': 'OP:2026-01-01:1', 'reviewer': 'R',
                                                    'confirm': 'yes'}),
                          ('/verification/bulk-approve', {'race_keys': ['OP:2026-01-01:1'], 'reviewer': 'R', 'confirm': 'yes'})):
            body = self.post(url, data).get_data(as_text=True)
            self.assertIn('is blocked', body, url)
            self.assertIn('separate, explicitly authorized task', body, url)
        self.assertFalse((self.free / 'backups').exists())                   # not even a backup was made
        self.assertEqual(self.client.post('/verification/upload', data={'_csrf': 'wrong'}).status_code, 400)   # CSRF kept

    def test_the_writer_and_the_chart_store_refuse_on_their_own(self):
        def use():
            with self.vd.writer('test'):
                pass
        self.denied(use)
        self.assertFalse((self.free / 'backups').exists())
        free_db = self.free / 'free.sqlite3'
        sqlite3.connect(free_db).close()
        with closing(sqlite3.connect(free_db)) as conn:                     # an allowed database, a protected chart store
            with patch.object(self.rv, 'read_chart', return_value=('CSV', [])):
                self.denied(self.rv.submit_chart, conn, b'chart bytes', 'c.csv', source_type='TRACK_OFFICIAL',
                            description='d', uploaded_by='R', root=self.tmp, store=self.prot / 'store')
        self.assertFalse((self.prot / 'store').exists())

    def test_the_batch_command_line_refuses(self):
        import racing_verification_batch_v1 as vb
        chart = self.free / 'c.csv'
        chart.write_bytes(b'x')
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(vb.main([str(chart), '--db', str(self.db), '--reviewer', 'R']), 2)
        self.assertIn('is blocked', out.getvalue())
        self.assertFalse((self.free / 'backups').exists())

    def test_read_only_verification_pages_still_render(self):
        for url in ('/verification', '/verification?tab=review', '/verification?tab=coverage'):
            self.assertEqual(self.client.get(url).status_code, 200, url)


# --- W2/W3: collection controller (routes, worker launch, run, state, status, CLI) -------------------------------




# --- W5/W6: legacy results (library and command line guarded) --------------------------------
class LegacyResultsTests(GuardCase):
    def test_library_and_command_line_refuse_and_statistics_stay_read_only(self):
        import app as studio
        import horse_results as hr
        csv_file = self.free / 'licensed.csv'
        csv_file.write_text('race_date,track,race_number,horse,won\n2026-10-01,OP,1,A,1\n2026-10-01,OP,1,B,0\n', encoding='utf-8')
        target = self.prot / 'horse_results.sqlite'
        self.denied(hr.import_licensed_csv, str(csv_file), str(target))
        self.denied(hr.save_results, [object()], str(target))
        self.denied(hr.export_results, str(self.db), str(self.prot / 'export.csv'))
        with self.assertRaises(SystemExit) as cm, redirect_stdout(io.StringIO()), patch('sys.stderr', io.StringIO()) as err:
            hr.main(['--import-licensed-csv', str(csv_file), '--db', str(target)])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn('is blocked', err.getvalue())
        self.assertEqual(hr.diagnostics(str(target))['horses'], 0)          # missing: reported, never created
        self.assertEqual(hr.diagnostics(str(self.db))['horses'], 0)         # existing, no results table: read only
        self.assertFalse(target.exists())


# --- W7: chart batch -> race_history.sqlite3; results_store helper ------------------------------------------------
class RaceHistoryTests(GuardCase):
    def test_chart_batch_refuses_the_training_history_database(self):
        import chart_batch_processor as cbp
        project = self.prot / 'project'
        (project / 'data').mkdir(parents=True)
        sqlite3.connect(project / 'data' / 'race_history.sqlite3').close()
        self.before_prot = tree(self.prot)
        self.denied(cbp.run, project, None)
        self.assertFalse((project / 'data' / 'official_race_charts').exists())

    def test_results_store_save_results_has_no_caller(self):
        """models/results_store.py is itself a protected original, so it is not edited; no code may call its writer."""
        callers = []
        for folder in ('tools', 'web', 'scrapers', 'models', 'automation'):
            for path in (ROOT / folder).rglob('*.py'):
                if '__pycache__' in path.parts or path.name == 'results_store.py':
                    continue
                text = path.read_text(encoding='utf-8', errors='replace')
                if re.search(r'results_store\s*\.\s*save_results|from\s+results_store\s+import[^\n]*save_results', text):
                    callers.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(callers, [])


# --- W8-W14: manual importers --------------------------------------------------------------------------------------
class ImporterTests(GuardCase):
    def run_main(self, module, argv):
        with redirect_stdout(io.StringIO()) as out:
            code = module.main(argv)
        self.assertEqual(code, 2, out.getvalue())
        self.assertIn('is blocked', out.getvalue())

    def test_committing_importers_refuse_before_any_backup_or_open(self):
        import oaklawn_results_page_evidence_v1 as pe
        import racing_multitrack_v1 as mt
        import equibase_dataset_v1 as ed
        with patch.object(pe, 'PUBLIC', self.prot / 'oaklawn_public'), \
                patch.object(pe, 'regenerated_labels', side_effect=AssertionError('read before the guard')):
            self.run_main(pe, ['--commit'])                                                             # W11
        self.denied(mt.init_database, self.db, backups=self.free / 'mt_backups')                         # W13
        self.assertFalse((self.free / 'mt_backups').exists())
        missing = self.prot / 'equibase_2023.sqlite3'
        self.run_main(ed, ['import', '--commit', '--db', str(missing)])                                 # W14
        self.assertFalse(missing.exists())                                    # never created

    def test_dry_runs_remain_possible_on_an_allowed_copy(self):
        import racing_multitrack_v1 as mt
        free_db = self.free / 'copy.sqlite3'
        shutil.copy(self.db, free_db)
        self.assertEqual(pwg.refusal('init', free_db), None)                 # an allowed copy is not refused
        self.assertTrue(callable(mt.init_database))


# --- W15: Equibase staging tools --------------------------------------------------------------------------------
class StagingTests(GuardCase):
    def test_the_three_staging_tools_refuse_protected_staging_databases(self):
        import equibase_2023_enrichment_v1 as en
        import equibase_2023_workouts_v1 as wk
        import equibase_2023_time_audit_v1 as ta
        target = self.prot / 'staging_enrichment.sqlite3'
        self.denied(en.open_staging, target)
        self.denied(wk.extract, self.prot / 'staging_workouts.sqlite3', None)
        with patch.object(ta, 'DB', self.prot / 'staging_time_audit.sqlite3'):
            self.denied(ta.open_db)
        self.assertFalse(target.exists())


# --- W16: inbox importer files; W17: cleanup movers ---------------------------------------------------------------
class FileWriterTests(GuardCase):

    def test_the_cleanup_movers_refuse_protected_sources_and_destinations(self):
        if not (ROOT / 'automation' / 'project_cleanup' / 'stage1' / 'stage1_move.py').is_file():
            self.skipTest('the cleanup movers are private workspace scripts, not part of the public code')
        import stage1_move
        import consolidate_move
        for module in (stage1_move, consolidate_move):
            self.denied(module._assert_movable, self.prot / 'a.sqlite3', self.free / 'a.sqlite3')
            self.denied(module._assert_movable, self.free / 'b.txt', self.prot / 'b.txt')


# --- command lines in separate processes (a UNC destination the guard refuses before any resolution) ---------------
class SubprocessTests(GuardCase):
    def run_cli(self, *args):
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        return subprocess.run([PY, *map(str, args)], cwd=self.free, capture_output=True, text=True, timeout=180, env=env)

    def test_command_lines_refuse_in_their_own_process(self):
        csv_file = self.free / 'licensed.csv'
        csv_file.write_text('race_date,track,race_number,horse,won\n', encoding='utf-8')
        r = self.run_cli(ROOT / 'scrapers' / 'horse_results.py', '--import-licensed-csv', csv_file, '--db', UNC)
        self.assertEqual(r.returncode, 2, r.stderr + r.stdout)
        self.assertIn('cannot be resolved safely', r.stderr + r.stdout)
        r = self.run_cli(ROOT / 'tools' / 'racing_verification_batch_v1.py', csv_file, '--db', UNC, '--reviewer', 'R')
        self.assertEqual(r.returncode, 2, r.stderr + r.stdout)
        self.assertIn('cannot be resolved safely', r.stdout)
        self.assertEqual(r.returncode, 2, r.stderr + r.stdout)
        self.assertEqual(sorted(p.name for p in self.free.iterdir()), ['licensed.csv'])   # nothing else was written


# --- AUTORUN and the static coverage of W1-W17 ----------------------------------------------------------------------
class CoverageTests(unittest.TestCase):

    def test_every_inventoried_entry_point_calls_the_guard(self):
        """Static coverage of the W1-W17 inventory (docs/PHASE2D_D3_SAFETY_ADDENDUM.md): each function names the guard."""
        entry_points = {
            'web/verification_data.py': ['writer'], 'tools/racing_verification_v1.py': ['submit_chart'],
            'tools/racing_verification_batch_v1.py': ['main'],
            'web/app.py': ['verification_batch', 'verification_bulk_approve', 'verification_upload', 'verification_review'],
            'tools/chart_batch_processor.py': ['run'],
            'scrapers/horse_results.py': ['save_results', 'export_results', 'import_licensed_csv'],
            'tools/oaklawn_results_page_evidence_v1.py': ['main'], 'tools/racing_multitrack_v1.py': ['init_database'],
            'tools/equibase_dataset_v1.py': ['main'], 'tools/equibase_2023_enrichment_v1.py': ['open_staging'],
            'tools/equibase_2023_workouts_v1.py': ['extract'], 'tools/equibase_2023_time_audit_v1.py': ['open_db'],
            'automation/project_cleanup/stage1/stage1_move.py': ['move', 'do_restore'],
            'automation/project_cleanup/final/consolidate_move.py': ['move_tree', 'do_restore'],
            'tools/verification_store_v1.py': ['_refuse_location', 'create', '_write'],   # D3 ledger (synthetic stores only)
            'tools/academic_dataset_v1.py': ['check_output_location'],                    # academic dataset writer
            'tools/hk_cc0_import_v1.py': ['check_destination'],                           # CC0 source rebuild
        }
        missing = []
        private_movers = ('automation/project_cleanup/',)               # private scripts absent from a public copy
        entry_points = {k: v for k, v in entry_points.items() if (ROOT / k).is_file() or not k.startswith(private_movers)}
        for rel, functions in entry_points.items():
            source = (ROOT / rel).read_text(encoding='utf-8-sig')
            defs = {n.name: ast.get_source_segment(source, n) for n in ast.walk(ast.parse(source))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            for fn in functions:
                body = defs.get(fn) or ''
                if not re.search(r'protected_write_guard_v1|_protected_refusal|_assert_writable|_assert_movable|_pwg\.|_refuse_location\(', body):
                    missing.append(f'{rel}:{fn}')
        self.assertEqual(missing, [])


if __name__ == '__main__':
    unittest.main()
