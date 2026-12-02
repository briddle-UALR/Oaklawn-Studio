"""Phase 2D S3: the read-only integrity audit (tools/import_integrity_v1.py).

Every store is a temporary folder with synthetic records. Defects are injected ONLY into those disposable stores
(triggers dropped there first); the audit itself must never write: every test compares the store folder byte for
byte before and after auditing. Production databases and the persistent development store are checked unchanged."""
import hashlib
import json
import os
import sqlite3
import sys
import threading
import unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import import_integrity_v1 as integ
import unified_import_v1 as ui
from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, file_state, pp_xml

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'


def second_file():
    return card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]])


def legacy_replace(store, old_entry_id, new_entry_id, *, reviewer='Reviewer Two', reason='file B is legible'):
    """TEST-ONLY: the write of the S2 replace() that F1 retired (decision F1-2), reproduced exactly, so tests can build
    the historical REPLACED_BY_OTHER_FILE links a v4 store may hold. Only for stores at v4 (v5 refuses new links)."""
    with closing(store.connect()) as conn:
        root_job = conn.execute('SELECT c.job_id FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c '
                                'ON c.card_id = r.card_id WHERE e.entry_id = ?', (old_entry_id,)).fetchone()[0]
        doc = conn.execute('SELECT document_class FROM import_jobs WHERE job_id = ?', (root_job,)).fetchone()[0]
    store.backup(store.dir / 'backups')
    conn = store.connect()
    try:
        conn.execute('BEGIN IMMEDIATE')
        created = ui.now()
        cj, kid, _sha = store._correction_record(conn, root_job, doc, {
            'schema': 'oaklawn.replacement.v1', 'corrects_job_id': root_job, 'replace': [old_entry_id, new_entry_id],
            'reviewer': reviewer, 'reason': reason, 'created_utc': created})
        conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                     "VALUES ('entry', ?, ?, 'REPLACED_BY_OTHER_FILE', ?, ?)", (old_entry_id, new_entry_id, kid, created))
        conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, counts_json = ?, message = ?, reviewer = ? "
                     "WHERE job_id = ?", (ui.precise_now(), json.dumps({'races': 0, 'horses': 0}),
                                          f'entry {old_entry_id} replaced by entry {new_entry_id} from another file', reviewer, cj))
        conn.execute('COMMIT')
    except BaseException:
        conn.execute('ROLLBACK')
        raise
    finally:
        conn.close()
    return kid


def folder_state(path: Path):
    """Every file under the store folder: relative path, size, mtime and SHA-256 (the audit must change none)."""
    if not path.exists():
        return None
    return sorted((p.relative_to(path).as_posix(), p.stat().st_size, p.stat().st_mtime_ns,
                   hashlib.sha256(p.read_bytes()).hexdigest()) for p in path.rglob('*') if p.is_file())


class S3Case(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.before_files = file_state()
        self.persistent_existed = PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_existed)

    def audit(self, **kw):
        """Audit twice: identical results, and no byte of the store folder changed."""
        before = folder_state(self.store.dir)
        first = integ.audit(self.store.dir, **kw)
        second = integ.audit(self.store.dir, **kw)
        self.assertEqual(folder_state(self.store.dir), before)
        self.assertEqual(first, second)
        return first

    def rules(self, report, severity=None):
        return {(f['rule'], f['message']) for f in report['findings'] if severity is None or f['severity'] == severity}

    def has(self, report, rule, fragment, severity=None):
        hits = [f for f in report['findings'] if f['rule'] == rule and fragment in f['message']
                and (severity is None or f['severity'] == severity)]
        self.assertTrue(hits, (rule, fragment, report['findings']))
        return hits[0]

    def inject(self, *statements, drop=()):
        """Fault injection inside the disposable store only: drop the named triggers, then run the statements."""
        with closing(sqlite3.connect(self.store.path)) as c:
            for name in drop:
                c.execute(f'DROP TRIGGER IF EXISTS {name}')
            for sql in statements:
                c.execute(*sql) if isinstance(sql, tuple) else c.execute(sql)
            c.commit()

    def correct(self, job_id, form, reviewer='Reviewer One', reason='jockey misread'):
        return self.store.correct(job_id, form, reviewer=reviewer, reason=reason,
                                  base_token=self.store.current_version(job_id)['token'])

    def healthy_store(self):
        self.a, _ = self.saved(card_csv(), 'a.csv')
        self.b, _ = self.saved(second_file(), 'b.csv')
        self.saved(pp_xml(), 'card.xml')
        self.saved(chart_xml(), 'chart.xml')
        # A file choice (F1 slot selection; replace() is retired) and two chained corrections. Since F1 the order no
        # longer matters (FindingF1Tests); since the F2 fix every change keeps its own pre-change backup (FindingF2Tests).
        v = self.store.current_version(self.b['job_id'])
        bravo_b = next(e['entry_id'] for e in v['races'][0]['entries'] if e['program_number'] == '2')
        shown = next(e['entry_id'] for e in self.store.current_version(self.a['job_id'])['races'][0]['entries']
                     if e['program_number'] == '2')
        self.sel = self.select(shown, bravo_b)
        self.c1 = self.correct(self.a['job_id'], {'entry-0-0-jockey_name': 'Second'})
        self.c2 = self.correct(self.a['job_id'], {'entry-0-0-jockey_name': 'Third'}, reason='looked again')

    def select(self, shown, chosen, reviewer='Reviewer Two', reason='file B is legible'):
        return self.store.select(shown, chosen, reviewer=reviewer, reason=reason,
                                 base_token=self.store.selection_state(chosen)['token'])


# --- healthy stores, the missing store, repeatability -----------------------------------------------------------
class HealthyTests(S3Case):
    def test_healthy_store_with_chained_corrections_and_a_replacement(self):
        self.healthy_store()
        report = self.audit()
        self.assertEqual(report['status'], 'AUDITED')
        self.assertEqual((report['schema_version'], report['v4'], report['v5']), (5, True, True))
        self.assertTrue(report['healthy'], report['findings'])
        self.assertEqual(report['summary']['CRITICAL'] + report['summary']['HIGH'] + report['summary']['MEDIUM'], 0)
        self.has(report, 'R11', 'all on the same disk', 'INFO')
        self.assertNotIn('Synthetic', json.dumps(report))                     # ids only, never horse names
        self.assertTrue(self.store.verify()['ok'])

    def test_no_store_is_reported_and_never_created(self):
        report = self.audit()
        self.assertEqual(report['status'], 'NO_STORE')
        self.has(report, 'R01', 'NO PERSISTENT DEVELOPMENT STORE', 'INFO')
        self.assertFalse(self.store.dir.exists())

    def test_two_competing_reviewers_leave_a_healthy_store(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        token = self.store.current_version(job['job_id'])['token']
        barrier, out = threading.Barrier(2), []

        def attempt(name):
            barrier.wait()
            try:
                out.append(self.store.correct(job['job_id'], {'entry-0-0-jockey_name': name}, reviewer=name, reason='r',
                                              base_token=token))
            except ui.ImportConflict as exc:
                out.append(exc)
        threads = [threading.Thread(target=attempt, args=(n,)) for n in ('A', 'B')]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        self.assertEqual(sum(isinstance(o, dict) for o in out), 1)
        self.assertTrue(self.audit()['healthy'])

    def test_a_v3_store_is_audited_read_only(self):
        with patch.object(ui, 'SCHEMA_VERSION', 3):
            self.saved(card_csv(), 'card.csv')
        report = self.audit()
        self.assertEqual((report['schema_version'], report['v4']), (3, False))
        self.assertTrue(report['healthy'], report['findings'])
        self.has(report, 'R01', 'schema v3', 'INFO')
        self.assertEqual(self.store.schema_version(), 3)                     # never upgraded

    def test_cli_report_and_refusal_inside_the_store(self):
        self.healthy_store()
        out = self.store.dir.parent / 'report.json'
        with patch('builtins.print'):
            self.assertEqual(integ.main(['--store', str(self.store.dir), '--json', str(out)]), 0)
            self.assertEqual(integ.main(['--store', str(self.store.dir), '--json', str(self.store.dir / 'r.json')]), 2)
        self.assertTrue(json.loads(out.read_text(encoding='utf-8'))['healthy'])
        self.assertFalse((self.store.dir / 'r.json').exists())


# --- synthetic defects: each is detected, reported with its severity, and left in place -------------------------
class DefectTests(S3Case):
    def setUp(self):
        super().setUp()
        self.healthy_store()
        self.assertTrue(integ.audit(self.store.dir)['healthy'])

    def test_missing_and_tampered_originals(self):
        original = self.store.source_file(self.a['job_id'])[0]
        original.write_bytes(b'tampered')
        self.has(self.audit(), 'R03', 'does not match its SHA-256', 'CRITICAL')
        original.unlink()
        self.has(self.audit(), 'R03', 'stored original is missing', 'CRITICAL')
        self.assertFalse(original.exists())                                  # reported, never recreated

    def test_orphan_manifest_and_part_leftover_are_reported_and_kept(self):
        with closing(sqlite3.connect(self.store.path)) as c:              # a correction that fails at its last step
            c.execute("CREATE TRIGGER fail BEFORE INSERT ON field_flags WHEN NEW.status = 'CORRECTED' "
                      "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END")
        with self.assertRaises(ui.ImportFailed):
            self.correct(self.a['job_id'], {'entry-0-0-jockey_name': 'Never'})
        (self.store.dir / 'sources' / ('0' * 64 + '.json.part')).write_bytes(b'{}')
        report = self.audit()
        self.has(report, 'R04', 'referenced by no record', 'LOW')
        self.has(report, 'R04', '.part', 'LOW')
        self.assertTrue(report['healthy'])                                   # leftovers are LOW: nothing is current
        self.assertEqual(len(list((self.store.dir / 'sources').glob('*.part'))), 1)

    def test_invalid_lineage_and_multiple_current_versions(self):
        with closing(sqlite3.connect(self.store.path)) as c:
            sid = c.execute("SELECT supersession_id FROM supersessions WHERE record_type = 'entry' AND kind = 'CORRECTED' "
                            'ORDER BY supersession_id DESC LIMIT 1').fetchone()[0]
        self.inject(f'DELETE FROM supersessions WHERE supersession_id = {sid}', drop=['supersessions_append_only_d'])
        report = self.audit()                                    # the entry lost its successor; its race did not
        self.has(report, 'R07', 'left behind by their corrected race', 'HIGH')
        self.assertFalse(report['healthy'])
        with closing(sqlite3.connect(self.store.path)) as c:    # also drop the race link: two versions become current
            race_sid = c.execute("SELECT supersession_id FROM supersessions WHERE record_type = 'race' "
                                 'ORDER BY supersession_id DESC LIMIT 1').fetchone()[0]
        self.inject(f'DELETE FROM supersessions WHERE supersession_id = {race_sid}')
        report = self.audit()
        self.has(report, 'R08', 'more than one current version', 'HIGH')
        self.has(report, 'R08', 'current records from more than one file', 'HIGH')

    def test_a_correction_set_back_to_unsaved_is_an_incorrect_current_version(self):
        self.inject(f"UPDATE import_jobs SET status = 'PREVIEWED' WHERE job_id = {self.c2['correction_job_id']}",
                    drop=['jobs_saved_final'])
        report = self.audit()
        self.has(report, 'R07', 'not SAVED', 'HIGH')
        self.has(report, 'R05', 'not SAVED (a partial save was committed)', 'HIGH')

    def test_a_partial_save_is_reported(self):
        preview = self.store.preview(card_csv(['2026-10-09,OP,1,Synthetic Kilo,1,J,T,2-1,6,Dirt,10,70']), 'p.csv')
        self.inject(("INSERT INTO cards (job_id, file_sha256, provider, document_class, track, race_date, completeness) "
                     "VALUES (?, ?, 'CSV_CARD', 'PRE_RACE_CARD', 'OP', '2026-10-09', 'PARTIAL')",
                     (preview['job_id'], preview['file_sha256'])),)
        self.has(self.audit(), 'R05', 'partial save', 'HIGH')

    def test_backup_gaps_and_growth(self):
        backups = self.store.dir / 'backups'
        files = sorted(backups.glob('*.sqlite3'))
        files[0].unlink()                                                    # fewer backups than corrections
        self.has(self.audit(), 'R11', 'backup evidence is missing', 'MEDIUM')
        (backups / 'extra.sqlite3').write_bytes(b'x' * 10 * self.store.path.stat().st_size)
        self.has(self.audit(growth_factor=2), 'R11', 'more than 2x the store', 'LOW')

    def test_point_in_time_violation(self):
        self.inject(f"UPDATE import_jobs SET saved_utc = '2000-01-01T00:00:00+00:00' WHERE job_id = {self.c1['correction_job_id']}",
                    drop=['jobs_saved_final'])
        self.has(self.audit(), 'R10', 'saved before the import it corrects', 'HIGH')

    def test_history_rows_known_too_late(self):
        self.inject('DROP TRIGGER IF EXISTS pp_lines_append_only_u')
        with closing(sqlite3.connect(self.store.path)) as c:              # CHECK constraints cannot be bypassed: the
            sql = c.execute("SELECT sql FROM sqlite_master WHERE name = 'pp_lines'").fetchone()[0]   # rule is SQLite's
        self.assertIn('CHECK (past_date < known_as_of)', sql)

    def test_path_traversal_and_symlinks(self):
        sha = self.a['file_sha256']
        self.inject(f"UPDATE source_files SET stored_path = '../outside.csv' WHERE file_sha256 = '{sha}'",
                    drop=['source_files_append_only_u'])
        self.has(self.audit(), 'R03', 'path-safety', 'CRITICAL')
        target = self.store.dir.parent / 'elsewhere.txt'
        target.write_text('x')
        try:
            os.symlink(target, self.store.dir / 'sources' / 'link.json')
        except (OSError, NotImplementedError):
            self.skipTest('this Windows account cannot create symbolic links (path rule above was tested)')
        self.has(self.audit(), 'R13', 'symbolic link', 'HIGH')

    def test_provenance_and_attribution_discrepancies(self):
        self.inject(f"UPDATE corrections SET reviewer = 'Somebody Else' WHERE correction_id = {self.c1['correction_id']}",
                    drop=['corrections_append_only_u'])
        report = self.audit()
        self.has(report, 'R06', 'differs from its manifest', 'HIGH')
        self.has(report, 'R12', 'different reviewer', 'MEDIUM')

    def test_selection_across_slots_and_merged_identities(self):
        # was test_replacement_across_slots_and_merged_identities (S3); the file choice is a slot selection since F1,
        # and the legacy replacement form of this test is LegacyReplacementTests below
        with closing(sqlite3.connect(self.store.path)) as c:
            new = c.execute('SELECT chosen_root_entry_id FROM slot_selections').fetchone()[0]
            other_race = c.execute('SELECT race_id FROM races WHERE race_number <> (SELECT r.race_number FROM entries e JOIN races r '
                                   'ON r.race_id = e.race_id WHERE e.entry_id = ?) LIMIT 1', (new,)).fetchone()[0]
            corrected = c.execute("SELECT new_id FROM supersessions WHERE kind = 'CORRECTED' AND record_type = 'entry' LIMIT 1").fetchone()[0]
        self.inject(f'UPDATE entries SET race_id = {other_race} WHERE entry_id = {new}',
                    f"UPDATE entries SET identity_key = 'REG:INVENTED', registration_id = 'INVENTED' WHERE entry_id = {corrected}",
                    drop=['entries_append_only_u'])
        report = self.audit()
        self.has(report, 'R14', 'chosen record is in another race slot', 'HIGH')
        self.has(report, 'R07', 'registration identity', 'CRITICAL')

    def test_selection_file_provenance_and_manifest(self):
        with closing(sqlite3.connect(self.store.path)) as c:
            sid = c.execute('SELECT selection_id FROM slot_selections').fetchone()[0]
            sha = c.execute("SELECT file_sha256 FROM cards WHERE provider <> 'CSV_CARD' LIMIT 1").fetchone()[0]   # a third file
        self.inject(f"UPDATE slot_selections SET chosen_file_sha256 = '{sha}' WHERE selection_id = {sid}",
                    drop=['slot_selections_append_only_u'])
        report = self.audit()
        self.has(report, 'R14', 'chosen file SHA-256', 'CRITICAL')
        self.has(report, 'R06', 'slot selection differs from its manifest', 'HIGH')

    def test_selection_unsaved_and_known_too_early(self):
        self.inject(f"UPDATE import_jobs SET saved_utc = '2000-01-01T00:00:00+00:00' WHERE job_id = {self.sel['correction_job_id']}",
                    drop=['jobs_saved_final'])
        self.has(self.audit(), 'R14', 'saved before its chosen file was imported', 'HIGH')
        self.inject(f"UPDATE import_jobs SET status = 'PREVIEWED' WHERE job_id = {self.sel['correction_job_id']}")
        report = self.audit()
        self.has(report, 'R14', 'not SAVED', 'HIGH')
        self.assertFalse(report['healthy'])

    def test_two_active_selections_for_one_slot(self):
        with closing(sqlite3.connect(self.store.path)) as c:
            c.row_factory = sqlite3.Row
            s = dict(c.execute('SELECT * FROM slot_selections').fetchone())
        # a forged second FIRST selection for the same slot (the unique index and validation trigger dropped first)
        self.inject('DROP INDEX slot_selections_one_first',
                    ('INSERT INTO slot_selections (track, race_date, race_number, document_class, program_number, '
                     'chosen_root_entry_id, chosen_file_sha256, replaces_root_entry_id, replaces_file_sha256, '
                     'supersedes_selection_id, correction_id, created_utc) VALUES (?,?,?,?,?,?,?,?,?,NULL,?,?)',
                     (s['track'], s['race_date'], s['race_number'], s['document_class'], s['program_number'],
                      s['replaces_root_entry_id'], s['replaces_file_sha256'], s['chosen_root_entry_id'], s['chosen_file_sha256'],
                      self.c1['correction_id'], s['created_utc'])),
                    drop=['slot_selections_valid'])
        report = self.audit()
        self.has(report, 'R14', 'more than one active selection', 'HIGH')
        self.has(report, 'R14', 'more than one first selection', 'HIGH')

    def test_audit_never_repairs_or_hides(self):
        original = self.store.source_file(self.a['job_id'])[0]
        original.write_bytes(b'tampered')
        self.inject(f"UPDATE import_jobs SET status = 'PREVIEWED' WHERE job_id = {self.c2['correction_job_id']}",
                    drop=['jobs_saved_final'])
        before = folder_state(self.store.dir)
        for _ in range(3):
            report = integ.audit(self.store.dir)
        self.assertEqual(folder_state(self.store.dir), before)               # nothing repaired, moved or deleted
        self.assertEqual(original.read_bytes(), b'tampered')
        self.assertGreaterEqual(report['summary']['CRITICAL'], 1)
        self.assertGreaterEqual(report['summary']['HIGH'], 1)


class FindingF1Tests(S3Case):
    """S3 finding F1, FIXED by OAKLAWN-PHASE2D-F1-SLOT-SELECTION-V1. This test reproduced the defect (after a record was
    corrected, a record saved EARLIER from another file could no longer replace it: supersessions point forward). It now
    asserts the fix: the file choice is a slot selection of lineage roots, so it succeeds and the audit is healthy. The
    S1 forward-only rule itself is unchanged (tests/test_phase2d_s1_schema.py)."""
    def test_choosing_an_earlier_file_after_a_correction_succeeds(self):
        a, _ = self.saved(card_csv(), 'a.csv')
        b, _ = self.saved(second_file(), 'b.csv')
        self.correct(a['job_id'], {'entry-0-0-jockey_name': 'Fixed'})
        shown = self.store.current_version(a['job_id'])['races'][0]['entries'][0]['entry_id']
        earlier = self.store.current_version(b['job_id'])['races'][0]['entries'][0]['entry_id']
        self.assertLess(earlier, shown)
        self.store.select(shown, earlier, reviewer='R', reason='file B is legible',
                          base_token=self.store.selection_state(earlier)['token'])
        current = self.store.current_entry_ids()
        self.assertIn(earlier, current)
        self.assertNotIn(shown, current)
        with closing(sqlite3.connect(self.store.path)) as c:              # still no backward supersession exists
            self.assertEqual(c.execute('SELECT COUNT(*) FROM supersessions WHERE new_id <= old_id').fetchone()[0], 0)
        self.assertTrue(self.audit()['healthy'])


class LegacyReplacementTests(S3Case):
    """Decision F1-2: replacement links written by S2 before F1 stay valid, readable and audited after the v5 upgrade."""
    def test_a_legacy_v4_replacement_survives_the_upgrade_and_is_still_audited(self):
        with patch.object(ui, 'SCHEMA_VERSION', 4):
            a, _ = self.saved(card_csv(), 'a.csv')
            b, _ = self.saved(second_file(), 'b.csv')
            old = self.store.current_version(a['job_id'])['races'][0]['entries'][0]['entry_id']
            new = self.store.current_version(b['job_id'])['races'][0]['entries'][0]['entry_id']
            legacy_replace(self.store, old, new)
            current_v4 = self.store.current_entry_ids()
            report = self.audit()
            self.assertEqual((report['schema_version'], report['v5']), (4, False))
            self.assertTrue(report['healthy'], report['findings'])
        self.assertIn(new, current_v4)
        self.assertEqual(self.store.schema_version(), 4)                    # reading never upgrades
        with closing(self.store.connect()):                                 # the next normal open does (additive)
            pass
        self.assertEqual(self.store.schema_version(), 5)
        self.assertEqual(self.store.current_entry_ids(), current_v4)        # the legacy choice is still the one shown
        report = self.audit()
        self.assertTrue(report['healthy'], report['findings'])
        with closing(sqlite3.connect(self.store.path)) as c:
            other_race = c.execute('SELECT race_id FROM races WHERE race_number <> (SELECT r.race_number FROM entries e JOIN races r '
                                   'ON r.race_id = e.race_id WHERE e.entry_id = ?) LIMIT 1', (new,)).fetchone()[0]
        self.inject(f'UPDATE entries SET race_id = {other_race} WHERE entry_id = {new}', drop=['entries_append_only_u'])
        self.has(self.audit(), 'R07', 'replacement across race slots', 'HIGH')


class FindingF2Tests(S3Case):
    """S3 finding F2, FIXED by OAKLAWN-PHASE2D-F2-BACKUP-COLLISION-FIX-V1. This test reproduced the defect (two
    corrections in one frozen second left ONE backup, and R11 reported missing evidence). It now asserts the fix: the
    same scenario keeps TWO distinct backups and the audit is healthy. Missing evidence is still detected by
    DefectTests.test_backup_gaps_and_growth."""
    def test_two_corrections_in_one_second_keep_two_backups(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        # one frozen second, AFTER the import (an earlier frozen time would rightly trip R10's point-in-time rule)
        fixed = (ui.datetime.now(ui.timezone.utc) + timedelta(hours=1)).replace(microsecond=0)

        class Frozen(ui.datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed
        with patch.object(ui, 'datetime', Frozen):
            self.correct(job['job_id'], {'entry-0-0-jockey_name': 'One'})
            self.correct(job['job_id'], {'entry-0-0-jockey_name': 'Two'})
        backups = sorted((self.store.dir / 'backups').glob('*.sqlite3'))
        self.assertEqual(len(backups), 2)
        self.assertEqual(len({hashlib.sha256(b.read_bytes()).hexdigest() for b in backups}), 2)   # two different snapshots
        jockeys = []                                    # each backup holds the store as it was before its correction
        for b in backups:
            with closing(sqlite3.connect(b.resolve().as_uri() + '?mode=ro', uri=True)) as c:
                current = ui.current_entry_ids(c)
                jockeys.append(c.execute("SELECT jockey_name FROM entries WHERE horse_name = 'Synthetic Alpha' AND entry_id IN "
                                         f"({','.join(map(str, current))})").fetchone()[0])
        self.assertEqual(jockeys, ['Jockey A', 'One'])
        report = self.audit()
        self.assertTrue(report['healthy'], report['findings'])


class ModuleSafetyTests(unittest.TestCase):
    def test_the_auditor_has_no_write_path(self):
        source = (ROOT / 'tools' / 'import_integrity_v1.py').read_text(encoding='utf-8')
        for forbidden in ('INSERT ', 'UPDATE ', 'DELETE ', 'DROP ', 'ALTER ', '.unlink(', 'rmtree', '.rename(', '.replace(',
                          'write_bytes', 'ImportStore(', '.connect()', 'migrate('):
            self.assertNotIn(forbidden, source.replace('PRAGMA query_only', ''), forbidden)
        self.assertIn("'?mode=ro'", source)
        self.assertIn('PRAGMA query_only = ON', source)


if __name__ == '__main__':
    unittest.main()
