"""Phase 2D F1: versioned slot selection (schema v5), docs/PHASE2D_F1_REPLACEMENT_DECISION.md Option B.

A reviewer explicitly chooses which imported FILE's record is shown for one race slot, document class and program
number. The choice names lineage roots, so it works before or after either file is corrected (findings F1 and F1b),
and the shown version is always the chosen file's latest correction. Selections are append-only, chained, attributed,
time-stamped and taken after a verified pre-change backup. Synthetic fixtures only; every store is a temporary folder;
the production databases and the persistent development store are checked unchanged."""
import hashlib
import json
import os
import sqlite3
import sys
import threading
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import data_access as da
import import_integrity_v1 as integ
import unified_import_v1 as ui
from test_equibase_dataset_v1 import pp_card, starter
from test_import_phase2b import make_sources
from test_phase2d_s3_integrity import legacy_replace
from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, file_state, pp_xml

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'
OLD_TABLES = ('source_files', 'import_jobs', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results', 'field_flags',
              'conflicts', 'entry_links', 'corrections', 'supersessions', 'conflict_resolutions')


def renamed_file():
    """File B: the same races, slots and program numbers as card_csv(), one horse printed under another name."""
    return card_csv([r.replace('Synthetic Alpha', 'Renamed In B') for r in card_csv().decode().splitlines()[1:]])


def third_file():
    return card_csv([r.replace('Jockey A', 'Jockey C3') for r in card_csv().decode().splitlines()[1:]])


def rows(path, tables=OLD_TABLES):
    with closing(sqlite3.connect(path)) as c:
        return {t: c.execute(f'SELECT * FROM {t} ORDER BY rowid').fetchall() for t in tables}


def count(path, table):
    with closing(sqlite3.connect(path)) as c:
        return c.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]


def sources_state(store_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (store_dir / 'sources').iterdir()}


class F1Case(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.before_files = file_state()
        self.persistent_existed = PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)                     # protected / legacy databases untouched
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_existed)    # no persistent development store created

    def roots(self, job):
        """{(race_number, program_number): original record id} of one import."""
        with closing(sqlite3.connect(self.store.path)) as c:
            return {(r[0], r[1]): r[2] for r in c.execute(
                'SELECT r.race_number, e.program_number, e.entry_id FROM entries e JOIN races r ON r.race_id = e.race_id '
                'JOIN cards c ON c.card_id = r.card_id WHERE c.job_id = ? AND e.lineage_root_id IS NULL', (job['job_id'],))}

    def head(self, entry_id):
        return self.store.selection_state(entry_id)['this']['head']

    def shown(self, entry_id):
        return self.store.selection_state(entry_id)['shown']['head']

    def choose(self, chosen, shown=None, *, reviewer='Reviewer One', reason='this file is the legible scan', token=None):
        state = self.store.selection_state(chosen)
        return self.store.select(state['shown']['head'] if shown is None else shown, chosen, reviewer=reviewer,
                                 reason=reason, base_token=state['token'] if token is None else token)

    def correct(self, job, form, reviewer='Reviewer One', reason='jockey misread'):
        return self.store.correct(job['job_id'], form, reviewer=reviewer, reason=reason,
                                  base_token=self.store.current_version(job['job_id'])['token'])

    def slot_current(self, root):
        """Every current record of the slot of `root` (its race, class and program): exactly one is expected."""
        state = self.store.selection_state(root)
        current = self.store.current_entry_ids()
        with closing(sqlite3.connect(self.store.path)) as c:
            return [r[0] for r in c.execute(
                'SELECT e.entry_id FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                'WHERE r.track = ? AND r.race_date = ? AND r.race_number = ? AND c.document_class = ? AND e.program_number = ?',
                tuple(state['slot'].values())) if r[0] in current]

    def healthy(self):
        report = integ.audit(self.store.dir)
        self.assertTrue(report['healthy'], report['findings'])
        self.assertTrue(self.store.verify()['ok'], self.store.verify())
        return report


# --- the two findings, and corrections before and after a choice ---------------------------------------------------
class SelectionTests(F1Case):
    def setUp(self):
        super().setUp()
        self.a, _ = self.saved(card_csv(), 'a.csv')
        self.b, _ = self.saved(renamed_file(), 'b.csv')
        self.ra, self.rb = self.roots(self.a), self.roots(self.b)
        self.a1, self.b1 = self.ra[(5, '1')], self.rb[(5, '1')]

    def test_f1_choose_an_earlier_saved_file_after_the_shown_one_was_corrected(self):
        self.correct(self.a, {'entry-0-0-jockey_name': 'Fixed'})
        a_head = self.head(self.a1)
        self.assertGreater(a_head, self.b1)                                   # the S1 forward rule would refuse a link
        self.assertEqual(self.shown(self.b1), a_head)
        result = self.choose(self.b1)
        self.assertEqual(result['status'], 'SAVED')
        self.assertEqual(self.slot_current(self.a1), [self.b1])                # exactly one current record for the slot
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM supersessions WHERE new_id <= old_id').fetchone()[0], 0)
            self.assertEqual({r[0] for r in c.execute('SELECT DISTINCT kind FROM supersessions')}, {'CORRECTED'})
        self.assertIn(self.head(self.ra[(5, '2')]), self.store.current_entry_ids())   # nothing else in the race moved
        self.healthy()

    def test_f1b_choose_a_file_that_was_corrected_before_it_was_shown(self):
        self.correct(self.b, {'entry-0-0-jockey_name': 'B Fixed'})
        b_head = self.head(self.b1)
        self.assertNotEqual(b_head, self.b1)
        self.assertEqual(self.slot_current(self.a1), [self.a1])               # still hidden: A is shown
        self.choose(self.b1)
        self.assertEqual(self.slot_current(self.a1), [b_head])                # B's LATEST version, never its original
        self.healthy()

    def test_a_correction_after_the_choice_follows_the_chosen_file(self):
        self.choose(self.b1)
        self.correct(self.b, {'entry-0-0-jockey_name': 'B Later'})
        b_head = self.head(self.b1)
        self.assertEqual(self.slot_current(self.a1), [b_head])
        self.correct(self.a, {'entry-0-0-jockey_name': 'A Later'})            # A's history grows; B stays shown
        self.assertEqual(self.slot_current(self.a1), [b_head])
        self.assertEqual(len(self.store.lineage(self.a1)), 2)
        self.healthy()

    def test_switch_a_to_b_and_back_keeps_every_choice(self):
        self.choose(self.b1, reviewer='Reviewer One')
        self.choose(self.a1, reviewer='Reviewer Two', reason='file A was right after all')
        self.assertEqual(self.slot_current(self.a1), [self.a1])
        self.choose(self.b1, reviewer='Reviewer Three')
        state = self.store.selection_state(self.a1)
        self.assertEqual([h['chosen_root_entry_id'] for h in state['history']], [self.b1, self.a1, self.b1])
        self.assertEqual([h['supersedes_selection_id'] for h in state['history']],
                         [None, state['history'][0]['selection_id'], state['history'][1]['selection_id']])
        self.assertEqual([h['reviewer'] for h in state['history']], ['Reviewer One', 'Reviewer Two', 'Reviewer Three'])
        self.assertEqual(self.slot_current(self.a1), [self.b1])
        self.assertEqual(len(list((self.store.dir / 'backups').glob('*.sqlite3'))), 3)   # one pre-change backup each
        self.healthy()

    def test_selection_aware_point_in_time(self):
        self.choose(self.b1)
        saved = self.store.selection_state(self.a1)['history'][0]['saved_utc']
        self.assertIn(self.a1, self.store.current_entry_ids(as_of=saved))     # before the choice: A (strictly before)
        self.assertNotIn(self.b1, self.store.current_entry_ids(as_of=saved))
        later = '2999-01-01'                       # (a clock reading right after the save may equal its timestamp)
        self.assertIn(self.b1, self.store.current_entry_ids(as_of=later))
        self.assertNotIn(self.a1, self.store.current_entry_ids(as_of=later))
        self.choose(self.a1)
        second = self.store.selection_state(self.a1)['history'][1]['saved_utc']
        self.assertGreater(second, saved)                                    # choices are strictly ordered in time
        self.assertIn(self.b1, self.store.current_entry_ids(as_of=second))    # as of then: the earlier selection
        self.assertIn(self.a1, self.store.current_entry_ids())
        self.assertEqual(self.store.current_entry_ids(as_of='2026-10-08'), set())   # the race date: nothing known yet

    def test_the_choice_is_recorded_with_provenance_and_nothing_old_changes(self):
        before, sources = rows(self.store.path), sources_state(self.store.dir)
        result = self.choose(self.b1, reviewer='Reviewer One', reason='file B is the legible scan')
        after = rows(self.store.path)
        for table in OLD_TABLES:                                              # appended to, never changed
            self.assertEqual(after[table][:len(before[table])], before[table], table)
        self.assertEqual(len(after['supersessions']), len(before['supersessions']))
        new_sources = sources_state(self.store.dir)
        self.assertEqual({k: new_sources[k] for k in sources}, sources)       # originals byte-identical
        self.assertEqual(len(new_sources), len(sources) + 1)                  # plus the selection manifest
        with closing(sqlite3.connect(self.store.path)) as c:
            c.row_factory = sqlite3.Row
            s = dict(c.execute('SELECT * FROM slot_selections').fetchone())
            k = dict(c.execute('SELECT * FROM corrections WHERE correction_id = ?', (s['correction_id'],)).fetchone())
            j = dict(c.execute('SELECT * FROM import_jobs WHERE job_id = ?', (k['job_id'],)).fetchone())
        self.assertEqual((s['track'], s['race_date'], s['race_number'], s['document_class'], s['program_number']),
                         ('OP', '2026-10-08', 5, 'PRE_RACE_CARD', '1'))
        self.assertEqual((s['chosen_root_entry_id'], s['replaces_root_entry_id']), (self.b1, self.a1))
        self.assertEqual((s['chosen_file_sha256'], s['replaces_file_sha256']), (self.b['file_sha256'], self.a['file_sha256']))
        self.assertEqual((j['job_kind'], j['status'], j['corrects_job_id'], j['reviewer']),
                         ('CORRECTION', 'SAVED', self.a['job_id'], 'Reviewer One'))
        self.assertEqual((k['reviewer'], k['reason']), ('Reviewer One', 'file B is the legible scan'))
        manifest = (self.store.dir / 'sources' / f"{k['manifest_sha256']}.json").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), k['manifest_sha256'])
        body = json.loads(manifest)
        self.assertEqual((body['schema'], body['selection']['chosen_root'], body['selection']['replaces_root']),
                         ('oaklawn.selection.v1', self.b1, self.a1))
        self.assertEqual(result['correction_id'], k['correction_id'])
        with closing(sqlite3.connect(self.store.path)) as c:                  # append-only
            for sql in ('UPDATE slot_selections SET chosen_root_entry_id = chosen_root_entry_id', 'DELETE FROM slot_selections'):
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'append-only'):
                    c.execute(sql)


# --- refusals: explicit records only, never by name, never across slots, classes, files or registration IDs --------
class RefusalTests(F1Case):
    def setUp(self):
        super().setUp()
        self.a, _ = self.saved(card_csv(), 'a.csv')
        self.b, _ = self.saved(renamed_file(), 'b.csv')
        self.ra, self.rb = self.roots(self.a), self.roots(self.b)

    def nothing_written(self):
        for table in ('slot_selections', 'corrections', 'supersessions'):
            self.assertEqual(count(self.store.path, table), 0, table)

    def test_wrong_slot_class_program_file_and_missing_records(self):
        a1 = self.ra[(5, '1')]
        cases = [(self.rb[(5, '2')], 'same program number'), (self.rb[(6, '1')], 'same race'),
                 (self.ra[(5, '2')], 'different imported file'), (99999, 'must exist')]
        for chosen, message in cases:
            with self.assertRaisesRegex(ui.ImportRefused, message):
                self.store.select(a1, chosen, reviewer='R', reason='r', base_token='x')
        card, _ = self.saved(pp_xml(), 'card.xml')
        chart, _ = self.saved(chart_xml(), 'chart.xml')
        with self.assertRaisesRegex(ui.ImportRefused, 'pre-race card and a result chart'):
            self.store.select(self.roots(card)[(1, '1')], self.roots(chart)[(1, '1')], reviewer='R', reason='r', base_token='x')
        for reviewer, reason in (('', 'r'), ('R', ' '), ('x' * 61, 'r'), ('R', 'x' * 301)):
            with self.assertRaises(ui.ImportRefused):
                self.choose(self.rb[(5, '1')], reviewer=reviewer, reason=reason)
        with self.assertRaisesRegex(ui.ImportRefused, 'already the one shown'):
            self.choose(a1)
        self.nothing_written()

    def test_same_names_different_registration_ids_are_never_combined(self):
        card, _ = self.saved(pp_xml(), 'card.xml')                          # Synthetic Echo, SYN0001, program 1
        other, _ = self.saved(pp_card('OP', '2023-03-10', races=[('1', [starter('Synthetic Echo', 'SYN0099', '1'),
                                                                          starter('Synthetic Foxtrot', 'SYN0002', '2')])]),
                              'b.xml')                                      # the SAME name, another registration ID
        before = rows(self.store.path)
        mine, theirs = self.roots(card)[(1, '1')], self.roots(other)[(1, '1')]
        with self.assertRaisesRegex(ui.ImportRefused, 'registration IDs are never combined'):
            self.choose(theirs, shown=mine)
        self.assertEqual(rows(self.store.path), before)
        self.nothing_written()

    def test_a_missing_or_altered_original_is_refused_before_anything_is_written(self):
        original = self.store.source_file(self.b['job_id'])[0]
        good = original.read_bytes()
        for damage in (lambda: original.write_bytes(b'altered'), original.unlink):
            damage()
            with self.assertRaisesRegex(ui.ImportRefused, 'missing or changed'):
                self.choose(self.rb[(5, '1')])
            self.assertFalse((self.store.dir / 'backups').exists())         # refused before the backup, too
            self.nothing_written()
            original.write_bytes(good)
        self.choose(self.rb[(5, '1')])                                      # repaired: it works

    def test_the_schema_refuses_invalid_selections_written_directly(self):
        """The rules hold even for a writer that bypasses select(): each refused insert leaves nothing."""
        a1, b1 = self.ra[(5, '1')], self.rb[(5, '1')]
        good = dict(track='OP', race_date='2026-10-08', race_number=5, document_class='PRE_RACE_CARD', program_number='1',
                    chosen_root_entry_id=b1, chosen_file_sha256=self.b['file_sha256'], replaces_root_entry_id=a1,
                    replaces_file_sha256=self.a['file_sha256'], supersedes_selection_id=None)
        bad = [({'program_number': '2'}, 'exactly this race slot'), ({'race_number': 6}, 'exactly this race slot'),
               ({'document_class': 'RESULT_CHART'}, 'exactly this race slot'),
               ({'chosen_file_sha256': self.a['file_sha256']}, 'CHECK|exactly'),   # the BEFORE trigger fires first
               ({'chosen_root_entry_id': self.ra[(5, '2')], 'chosen_file_sha256': self.a['file_sha256']}, 'CHECK|exactly'),
               ({'chosen_root_entry_id': self.rb[(5, '2')]}, 'exactly this race slot'),
               ({'replaces_root_entry_id': b1, 'chosen_root_entry_id': a1, 'chosen_file_sha256': self.a['file_sha256'],
                 'replaces_file_sha256': self.b['file_sha256']}, 'belong to the import|not the one shown'),
               ({'supersedes_selection_id': 1}, 'stale|FOREIGN')]
        for change, message in bad:
            conn = self.store.connect()
            try:
                conn.execute('BEGIN IMMEDIATE')
                _cj, kid, _sha = self.store._correction_record(conn, self.a['job_id'], 'PRE_RACE_CARD', {
                    'test': repr(change), 'reviewer': 'R', 'reason': 'r', 'created_utc': ui.precise_now()})
                values = good | change | {'correction_id': kid, 'created_utc': ui.precise_now()}
                with self.assertRaisesRegex(sqlite3.IntegrityError, message, msg=change):
                    conn.execute(f'INSERT INTO slot_selections ({", ".join(values)}) VALUES ({", ".join("?" * len(values))})',
                                 tuple(values.values()))
            finally:
                conn.execute('ROLLBACK')
                conn.close()
        conn = self.store.connect()                                          # decision F1-2: no new legacy links
        try:
            conn.execute('BEGIN IMMEDIATE')
            _cj, kid, _sha = self.store._correction_record(conn, self.a['job_id'], 'PRE_RACE_CARD', {
                'test': 'legacy', 'reviewer': 'R', 'reason': 'r', 'created_utc': ui.precise_now()})
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'retired'):
                conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                             "VALUES ('entry', ?, ?, 'REPLACED_BY_OTHER_FILE', ?, ?)", (a1, b1, kid, ui.now()))
        finally:
            conn.execute('ROLLBACK')
            conn.close()
        self.nothing_written()

    def test_the_schema_rules_never_read_horse_names(self):
        self.assertNotIn('horse_name', '\n'.join(ui.MIGRATIONS[5][1]))
        self.assertNotIn('horse_name', ui.current_entries_sql_v5())
        with self.assertRaisesRegex(ui.ImportRefused, 'retired'):
            self.store.replace(self.ra[(5, '1')], self.rb[(5, '1')], reviewer='R', reason='r')
        self.nothing_written()


# --- concurrency, failures and the F2 backup gate -----------------------------------------------------------------
class ConcurrencyAndFailureTests(F1Case):
    def setUp(self):
        super().setUp()
        self.a, _ = self.saved(card_csv(), 'a.csv')
        self.b, _ = self.saved(renamed_file(), 'b.csv')
        self.c, _ = self.saved(third_file(), 'c.csv')
        self.a1, self.b1, self.c1 = (self.roots(j)[(5, '1')] for j in (self.a, self.b, self.c))

    def test_two_reviewers_at_once_one_wins_and_one_is_told(self):
        tokens = {r: self.store.selection_state(r)['token'] for r in (self.b1, self.c1)}
        barrier, out = threading.Barrier(2), []

        def attempt(chosen, name):
            barrier.wait()
            try:
                out.append(self.store.select(self.a1, chosen, reviewer=name, reason='r', base_token=tokens[chosen]))
            except ui.ImportConflict as exc:
                out.append(exc)
        threads = [threading.Thread(target=attempt, args=a) for a in ((self.b1, 'Reviewer B'), (self.c1, 'Reviewer C'))]
        [t.start() for t in threads]
        [t.join(120) for t in threads]
        self.assertEqual(sum(isinstance(o, dict) for o in out), 1, out)
        self.assertEqual(sum(isinstance(o, ui.ImportConflict) for o in out), 1, out)
        self.assertEqual(count(self.store.path, 'slot_selections'), 1)
        self.assertEqual(len(self.slot_current(self.a1)), 1)
        self.healthy()

    def test_a_stale_token_or_shown_record_is_a_conflict_naming_the_other_reviewer(self):
        token = self.store.selection_state(self.c1)['token']
        self.choose(self.b1, reviewer='Reviewer Early')
        with self.assertRaisesRegex(ui.ImportConflict, 'Reviewer Early'):
            self.store.select(self.b1, self.c1, reviewer='R', reason='r', base_token=token)
        with self.assertRaisesRegex(ui.ImportConflict, 'changed after you opened it'):   # shown record no longer A
            self.choose(self.c1, shown=self.a1)
        self.assertEqual(count(self.store.path, 'slot_selections'), 1)

    def test_a_change_between_the_check_and_the_write_lock_is_caught_under_the_lock(self):
        real_backup, raced = ui.ImportStore.backup, []

        def backup_then_race(store, *a, **k):                               # another reviewer commits meanwhile
            path = real_backup(store, *a, **k)
            if not raced:
                raced.append(1)
                self.choose(self.c1, reviewer='Reviewer Fast')
            return path
        token = self.store.selection_state(self.b1)['token']
        with patch.object(ui.ImportStore, 'backup', backup_then_race):
            with self.assertRaisesRegex(ui.ImportConflict, 'Reviewer Fast|changed after you opened it'):
                self.store.select(self.a1, self.b1, reviewer='Reviewer Slow', reason='r', base_token=token)
        self.assertEqual([h['reviewer'] for h in self.store.selection_state(self.a1)['history']], ['Reviewer Fast'])
        self.assertEqual(self.slot_current(self.a1), [self.c1])

    def test_a_failure_inside_the_transaction_changes_nothing(self):
        real = ui.ImportStore._correction_record

        def fail_after(store, conn, *a, **k):
            real(store, conn, *a, **k)
            raise OSError('simulated disk failure')
        before, current = rows(self.store.path), self.store.current_entry_ids()
        token = self.store.selection_state(self.b1)['token']
        with patch.object(ui.ImportStore, '_correction_record', fail_after):
            with self.assertRaisesRegex(ui.ImportFailed, 'rolled back, nothing was written'):
                self.store.select(self.a1, self.b1, reviewer='R', reason='r', base_token=token)
        self.assertEqual(rows(self.store.path), before)
        self.assertEqual(count(self.store.path, 'slot_selections'), 0)
        self.assertEqual(self.store.current_entry_ids(), current)
        self.assertEqual(self.store.selection_state(self.b1)['token'], token)   # the same review can be saved now
        self.store.select(self.a1, self.b1, reviewer='R', reason='r', base_token=token)
        report = self.healthy()
        self.assertTrue(any(f['rule'] == 'R04' for f in report['findings']))   # the unused manifest: kept, reported LOW

    def test_a_failed_pre_change_backup_changes_nothing(self):
        token = self.store.selection_state(self.b1)['token']
        digest = hashlib.sha256(self.store.path.read_bytes()).hexdigest()
        with patch.object(ui.ImportStore, '_write_verified_backup', side_effect=OSError(5, 'I/O error')):
            with self.assertRaisesRegex(ui.ImportFailed, 'pre-change backup could not be created'):
                self.store.select(self.a1, self.b1, reviewer='R', reason='r', base_token=token)
        self.assertEqual(hashlib.sha256(self.store.path.read_bytes()).hexdigest(), digest)
        self.assertEqual(list((self.store.dir / 'backups').glob('*')), [])
        self.store.select(self.a1, self.b1, reviewer='R', reason='r', base_token=token)
        backups = sorted((self.store.dir / 'backups').glob('*.sqlite3'))
        self.assertEqual(len(backups), 1)
        with closing(sqlite3.connect(backups[0].resolve().as_uri() + '?mode=ro', uri=True)) as c:   # the pre-change state
            self.assertEqual(c.execute('SELECT COUNT(*) FROM slot_selections').fetchone()[0], 0)
            self.assertIn(self.a1, ui.current_entry_ids(c))


# --- schema v5: additive upgrade, unchanged behaviour without selections, idempotence, interruption, legacy links -----
class SchemaTests(F1Case):
    def build_v4(self):
        with patch.object(ui, 'SCHEMA_VERSION', 4):
            self.a, _ = self.saved(card_csv(), 'a.csv')
            self.b, _ = self.saved(renamed_file(), 'b.csv')
            self.saved(chart_xml(), 'chart.xml')
            self.saved(pp_xml(), 'card.xml')
            self.correct(self.a, {'entry-0-0-jockey_name': 'Fixed'})
            self.assertEqual(self.store.schema_version(), 4)

    def observe(self):
        with closing(sqlite3.connect(self.store.path)) as c:
            return {'current': ui.current_entry_ids(c),
                    'as_of': [ui.current_entry_ids(c, d) for d in ('2023-03-10', '2026-10-08', '2999-01-01')],
                    'search': c.execute(f'SELECT * FROM ({ui.SEARCH_SELECT_CURRENT}) ORDER BY entry_id').fetchall(),
                    'view': {r[0] for r in c.execute('SELECT entry_id FROM current_entries')}}

    def test_a_populated_v4_store_upgrades_additively_and_shows_the_same_without_selections(self):
        self.build_v4()
        before, seen = rows(self.store.path), self.observe()
        found = self.store.search_entries('Synthetic Alpha')
        with closing(self.store.connect()) as c:
            self.assertEqual(c.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0], '5')
            self.assertEqual(c.execute('SELECT description FROM schema_migrations WHERE version = 5').fetchone()[0][:12],
                             'Phase 2D F1:')
        self.assertEqual(rows(self.store.path), before)                     # not one existing row changed
        self.assertEqual(self.observe(), seen)                              # v5 with no selection = the v4 rule
        self.assertEqual(self.store.search_entries('Synthetic Alpha'), found)
        report = self.store.verify()
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['append_only_triggers'], 28)
        self.healthy()

    def test_a_v3_store_upgrades_straight_to_v5_with_its_visible_records_unchanged(self):
        with patch.object(ui, 'SCHEMA_VERSION', 3):
            self.saved(card_csv(), 'a.csv')
            self.saved(renamed_file(), 'b.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            visible = {r[0] for r in c.execute('SELECT entry_id FROM entries WHERE duplicate_of IS NULL')}
        self.assertEqual(self.store.current_entry_ids(), visible)            # read only: still v3
        self.assertEqual(self.store.schema_version(), 3)
        with closing(self.store.connect()):
            pass
        self.assertEqual(self.store.schema_version(), 5)
        self.assertEqual(self.store.current_entry_ids(), visible)
        self.healthy()

    def test_repeated_initialization_is_idempotent(self):
        def shape():
            with closing(sqlite3.connect(self.store.path)) as c:
                return (sorted(r[:2] for r in c.execute('SELECT type, name FROM sqlite_master')),
                        c.execute('SELECT COUNT(*) FROM schema_migrations').fetchone()[0],
                        c.execute("SELECT sql FROM sqlite_master WHERE name = 'current_entries'").fetchone()[0])
        self.saved(card_csv(), 'a.csv')
        first = shape()
        for _ in range(3):
            with closing(ui.ImportStore().connect()):
                pass
            self.assertEqual(shape(), first)
        with closing(sqlite3.connect(self.store.path, isolation_level=None)) as c:
            self.assertEqual(ui.migrate(c), 5)
        self.assertEqual(shape(), first)

    def test_an_interrupted_upgrade_leaves_the_v4_store_exactly_as_it_was(self):
        self.build_v4()
        with closing(sqlite3.connect(self.store.path)) as c:
            schema_before = sorted(c.execute('SELECT type, name, sql FROM sqlite_master'))
        before, seen = rows(self.store.path), self.observe()
        description, statements = ui.MIGRATIONS[5]
        broken = (description, [*statements[:-1], 'CREATE TABLE entries (x INTEGER)', statements[-1]])   # fails late
        with patch.dict(ui.MIGRATIONS, {5: broken}):
            with self.assertRaises(sqlite3.OperationalError):
                with closing(self.store.connect()):
                    pass
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(sorted(c.execute('SELECT type, name, sql FROM sqlite_master')), schema_before)
        self.assertEqual(self.store.schema_version(), 4)
        self.assertEqual(rows(self.store.path), before)
        self.assertEqual(self.observe(), seen)
        with closing(self.store.connect()):                                  # the next normal open completes it
            pass
        self.assertEqual(self.store.schema_version(), 5)
        self.assertEqual(self.observe(), seen)

    def test_pages_and_reads_never_create_or_upgrade_a_store(self):
        self.assertIsNone(self.store.selection_state(1))
        self.assertFalse(self.store.dir.exists())
        self.build_v4()
        digest = hashlib.sha256(self.store.path.read_bytes()).hexdigest()
        a1 = self.roots(self.a)[(5, '1')]
        state = self.store.selection_state(a1)
        self.assertFalse(state['v5'])
        with self.assertRaisesRegex(ui.ImportRefused, 'schema v'):          # a v4 store cannot take selections ...
            self.store.select(a1, self.roots(self.b)[(5, '1')], reviewer='R', reason='r', base_token=state['token'])
        client = studio.app.test_client()
        for url in (f'/collector/racing-form/entry/{a1}', f'/collector/racing-form/entry/{a1}/select',
                    '/collector', '/results/horses?q=Synthetic'):
            self.assertEqual(client.get(url).status_code, 200, url)
        self.assertEqual(hashlib.sha256(self.store.path.read_bytes()).hexdigest(), digest)   # ... and reads never write
        self.assertEqual(self.store.schema_version(), 4)

    def test_legacy_replacements_stay_readable_and_the_slot_can_be_chosen_again(self):
        with patch.object(ui, 'SCHEMA_VERSION', 4):
            a, _ = self.saved(card_csv(), 'a.csv')
            b, _ = self.saved(renamed_file(), 'b.csv')
            a1, b1 = self.roots(a)[(5, '1')], self.roots(b)[(5, '1')]
            legacy_replace(self.store, a1, b1)
            legacy_current = self.store.current_entry_ids()
        c, _ = self.saved(third_file(), 'c.csv')                             # this save upgrades the store to v5
        c1 = self.roots(c)[(5, '1')]
        self.assertEqual(self.store.schema_version(), 5)
        self.assertEqual(self.store.current_entry_ids() & legacy_current, legacy_current)
        self.assertEqual(self.slot_current(a1), [b1])                        # the legacy choice is still shown
        history = self.store.lineage(a1)
        self.assertEqual(history[0]['superseded_by']['kind'], 'REPLACED_BY_OTHER_FILE')   # and still readable
        self.choose(c1, reviewer='Reviewer New')                            # a new choice for the slot: C over B
        self.assertEqual(self.slot_current(a1), [c1])
        self.choose(b1)                                                      # and back to B
        self.assertEqual(self.slot_current(a1), [b1])
        # Open decision (reported): the legacy link superseded A's original itself, so A has no current version to
        # choose. Refused, never guessed: nothing is written.
        with self.assertRaisesRegex(ui.ImportRefused, 'no current version'):
            self.choose(a1)
        self.assertEqual(count(self.store.path, 'slot_selections'), 2)
        self.healthy()


# --- search, filters, pagination and the import pages after a choice --------------------------------------------------
class SearchAndPageTests(F1Case):
    def setUp(self):
        super().setUp()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.paths = make_sources(self.dir.parent)
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'], 'equibase_results', 'Equibase'),
            'history': (self.paths['history'], 'race_results', 'History'),
            'imported': (self.paths['imported'], 'imported_horse_results', 'Imported'),
            'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}))
        self.client = studio.app.test_client()
        self.a, _ = self.saved(card_csv(), 'a.csv')
        self.b, _ = self.saved(renamed_file(), 'b.csv')
        self.a1, self.b1 = self.roots(self.a)[(5, '1')], self.roots(self.b)[(5, '1')]

    def test_search_filters_and_pages_show_one_current_record_per_slot(self):
        before, total = da.query_results('imports', {'track': 'OP'})
        self.choose(self.b1)
        after, total_after = da.query_results('imports', {'track': 'OP'})
        self.assertEqual(total_after, total)                                 # one row per slot, before and after
        self.assertEqual({r['horse'] for r in after} - {r['horse'] for r in before}, {'Renamed In B'})
        self.assertNotIn('Synthetic Alpha', {r['horse'] for r in after})
        self.assertEqual(da.query_results('imports', {'horse': 'Synthetic Alpha'})[1], 0)
        self.assertEqual(da.query_results('imports', {'horse': 'Renamed In B'})[1], 1)
        pages = [da.query_results('imports', {'track': 'OP'}, limit=1, offset=i)[0] for i in range(total_after)]
        self.assertEqual(sorted(p[0]['horse'] for p in pages), sorted(r['horse'] for r in after))   # no duplicates
        rows_, all_total, _ = da.query_all_sources({'horse': 'Renamed In B'})
        self.assertEqual(all_total, 1)
        self.assertEqual([e['horse_name'] for e in self.store.search_entries('Renamed')], ['Renamed In B'])
        self.assertEqual(self.store.search_entries('Synthetic Alpha'), [])
        page = self.client.get('/results?source=imports&horse=Renamed+In+B&search=1').get_data(as_text=True)
        self.assertIn('Renamed In B', page)
        page = self.client.get('/results/horses?q=Synthetic+Alpha').get_data(as_text=True)
        self.assertNotIn(f'/collector/racing-form/entry/{self.a1}"', page)   # the hidden record is not a search hit
        for entry in (self.a1, self.b1):                                     # both records keep their pages and history
            page = self.client.get(f'/collector/racing-form/entry/{entry}').get_data(as_text=True)
            self.assertIn('Race slot', page)
            self.assertIn('Reviewer One', page)
        job_page = self.client.get(f"/collector/racing-form/{self.a['job_id']}").get_data(as_text=True)
        self.assertIn('file choice for a race slot', job_page)                # attributed to the replaced import

    # --- the reviewer workflow: review -> confirm, CSRF, 422 with values kept, 409 with the current choice -----------
    def form_of(self, body):
        import re
        field = lambda name: re.search(rf'name="{name}" value="([^"]*)"', body).group(1)
        return {'_csrf': field('_csrf'), 'base_token': field('base_token'), 'shown_entry_id': field('shown_entry_id')}

    def test_the_selection_page_reviews_then_confirms(self):
        url = f'/collector/racing-form/entry/{self.b1}/select'
        entry_page = self.client.get(f'/collector/racing-form/entry/{self.b1}').get_data(as_text=True)
        self.assertIn(url, entry_page)                                       # the entry page offers the choice
        body = self.client.get(url).get_data(as_text=True)
        for text in ('SHOWN NOW (BEFORE)', 'THIS FILE (AFTER)', 'a.csv', 'b.csv', self.a['file_sha256'][:16],
                     self.b['file_sha256'][:16], 'Synthetic Alpha', 'Renamed In B', 'never by horse name'):
            self.assertIn(text, body)
        form = self.form_of(body)
        self.assertEqual(form['shown_entry_id'], str(self.a1))
        before = rows(self.store.path)
        review = self.client.post(url, data=dict(form, reviewer='Reviewer One', reason='B is legible', action='review'))
        self.assertEqual(review.status_code, 200)
        page = review.get_data(as_text=True)
        self.assertIn('Confirm and show this file', page)
        self.assertIn('value="B is legible"', page)
        self.assertEqual(rows(self.store.path), before)                     # review writes nothing
        self.assertEqual(count(self.store.path, 'slot_selections'), 0)
        back = self.client.post(url, data=dict(form, reviewer='Reviewer One', reason='B is legible', action='edit'))
        self.assertIn('value="B is legible"', back.get_data(as_text=True))
        done = self.client.post(url, data=dict(self.form_of(page), reviewer='Reviewer One', reason='B is legible',
                                               action='confirm'))
        self.assertEqual(done.status_code, 302)
        self.assertTrue(done.headers['Location'].endswith(f'/collector/racing-form/entry/{self.b1}'))
        self.assertEqual(self.slot_current(self.a1), [self.b1])
        followed = self.client.get(done.headers['Location']).get_data(as_text=True)
        self.assertIn('Reviewer One', followed)
        self.assertIn('B is legible', followed)
        self.healthy()

    def test_csrf_refusals_and_conflicts_keep_the_values(self):
        url = f'/collector/racing-form/entry/{self.b1}/select'
        form = self.form_of(self.client.get(url).get_data(as_text=True))
        self.assertEqual(self.client.post(url, data=dict(form, _csrf='wrong', reviewer='R', reason='r', action='confirm')
                                          ).status_code, 400)
        missing = self.client.post(url, data=dict(form, reviewer='Reviewer Kept', reason=' ', action='confirm'))
        self.assertEqual(missing.status_code, 422)
        page = missing.get_data(as_text=True)
        self.assertIn('Nothing was written', page)
        self.assertIn('value="Reviewer Kept"', page)
        self.assertIn(f'value="{form["base_token"]}"', page)                # the starting state is kept on a refusal
        self.assertEqual(count(self.store.path, 'slot_selections'), 0)
        self.choose(self.b1, reviewer='Reviewer First')                     # someone else chooses first
        stale = self.client.post(url, data=dict(form, reviewer='Reviewer Late', reason='my reason', action='confirm'))
        self.assertEqual(stale.status_code, 409)
        page = stale.get_data(as_text=True)
        self.assertIn('Reviewer First', page)
        self.assertIn('value="Reviewer Late"', page)
        self.assertIn('value="my reason"', page)
        self.assertEqual(count(self.store.path, 'slot_selections'), 1)
        self.assertIn('already the one shown', page)                         # the current choice is B now
        url_a = f'/collector/racing-form/entry/{self.a1}/select'             # going back to A uses the new state
        form_a = self.form_of(self.client.get(url_a).get_data(as_text=True))
        self.assertEqual(form_a['shown_entry_id'], str(self.b1))
        wrong = self.client.post(url_a, data=dict(form_a, shown_entry_id='abc', reviewer='R', reason='r', action='review'))
        self.assertEqual(wrong.status_code, 422)
        self.assertEqual(self.client.get('/collector/racing-form/entry/99999/select').status_code, 404)
        self.assertEqual(count(self.store.path, 'slot_selections'), 1)


if __name__ == '__main__':
    unittest.main()
