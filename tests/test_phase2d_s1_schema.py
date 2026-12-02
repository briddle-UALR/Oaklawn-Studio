"""Phase 2D S1: the additive v4 schema for correcting saved imports (docs/PHASE2D_DECISIONS_PROPOSAL.md §2).

No correction workflow exists yet (that is S2), so these tests write corrections with a small TEST-ONLY writer that
follows the schema exactly: a correction is its own SHA-256 manifest document with its own CORRECTION job and card;
the corrected race and every entry get new rows and append-only supersessions; nothing old is changed.
Synthetic fixtures only; every store is a temporary folder; the production databases are checked unchanged."""
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import unified_import_v1 as ui
from test_equibase_dataset_v1 import pp_card, starter
from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, file_state, pp_xml

NOW = '2026-10-29T12:00:00+00:00'
V3_TABLES = ('meta', 'source_files', 'import_jobs', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results',
             'field_flags', 'conflicts', 'entry_links', 'extraction_tasks', 'schema_migrations')
PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'


def columns(conn, table):
    return [r[1] for r in conn.execute(f'PRAGMA table_info({table})')]


def snapshot(path, tables=V3_TABLES):
    """Every row of the given tables, restricted to the columns that existed before (for byte-for-byte comparisons)."""
    with closing(sqlite3.connect(path)) as c:
        return {t: c.execute(f'SELECT * FROM {t} ORDER BY rowid').fetchall() for t in tables}


def prefix(rows, width):
    return [tuple(r)[:width] for r in rows]


class Fail(RuntimeError):
    pass


def write_correction(store, corrects_job_id, *, reviewer='Reviewer One', reason='jockey misread on the scan',
                     entry_changes=lambda e: {}, race_changes=lambda r: {}, saved_utc=NOW, finish=True, fail_after=None,
                     identity=lambda e: (e['identity_key'], e['registration_id']), open_txn=False):
    """TEST-ONLY correction writer (the S2 workflow will implement the real one). One transaction: manifest document,
    CORRECTION job, card, corrections row, then for every current race of the import a new race + supersession and for
    every entry a new entry (children copied) + supersession; finally the job is SAVED with its counts (as save() records
    them, so verify() can audit it). Returns the new ids. With open_txn=True it writes the rows WITHOUT supersessions,
    leaves the transaction open and returns (conn, ids): the caller tries supersessions itself and must roll back."""
    conn = store.connect()
    keep_open = False
    steps = [0]

    def step():
        steps[0] += 1
        if fail_after is not None and steps[0] > fail_after:
            raise Fail('simulated failure in the middle of a correction')

    try:
        conn.execute('BEGIN IMMEDIATE')
        job = conn.execute('SELECT * FROM import_jobs WHERE job_id = ?', (corrects_job_id,)).fetchone()
        manifest = json.dumps({'schema': 'oaklawn.correction.v1', 'corrects_job_id': corrects_job_id, 'reviewer': reviewer,
                               'reason': reason, 'nonce': uuid.uuid4().hex}, sort_keys=True).encode('utf-8')
        sha = hashlib.sha256(manifest).hexdigest()
        stored = store.dir / 'sources' / f'{sha}.json'
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(manifest)
        conn.execute('INSERT INTO source_files VALUES (?,?,?,?,?,?,?,?)', (sha, 'correction.json', len(manifest), 'json',
                     'REVIEW_CORRECTION', job['document_class'], f'sources/{sha}.json', NOW))
        cj = conn.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                          "job_kind, corrects_job_id) VALUES (?, 'correction.json', 'REVIEW_CORRECTION', ?, 'PREVIEWED', ?, "
                          "'CORRECTION', ?)", (sha, job['document_class'], NOW, corrects_job_id)).lastrowid
        card = conn.execute('SELECT * FROM cards WHERE job_id = ?', (corrects_job_id,)).fetchone()
        card_id = conn.execute('INSERT INTO cards (job_id, file_sha256, provider, document_class, track, race_date, completeness) '
                               'VALUES (?,?,?,?,?,?,?)', (cj, sha, 'REVIEW_CORRECTION', card['document_class'], card['track'],
                                                          card['race_date'], card['completeness'])).lastrowid
        kid = conn.execute('INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) '
                           'VALUES (?,?,?,?,?,?)', (cj, corrects_job_id, sha, reviewer, reason, NOW)).lastrowid
        step()
        out = {'job_id': cj, 'correction_id': kid, 'manifest_sha256': sha, 'races': {}, 'entries': {}}
        races = conn.execute("SELECT r.* FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id "
                             "WHERE (j.job_id = ? OR (j.corrects_job_id = ? AND j.status = 'SAVED')) AND NOT EXISTS "
                             "(SELECT 1 FROM supersessions s WHERE s.record_type = 'race' AND s.old_id = r.race_id) "
                             "ORDER BY r.race_id", (corrects_job_id, corrects_job_id)).fetchall()
        rcols = [c for c in columns(conn, 'races') if c not in ('race_id', 'card_id', 'lineage_root_id')]
        ecols = [c for c in columns(conn, 'entries') if c not in ('entry_id', 'race_id', 'lineage_root_id')]
        for r in races:
            values = dict(r) | race_changes(dict(r))
            values['race_key'] = f"{values['track']}:{values['race_date']}:{values['race_number']}"
            new_race = conn.execute(f'INSERT INTO races (card_id, lineage_root_id, {", ".join(rcols)}) VALUES '
                                    f'(?, ?, {", ".join("?" * len(rcols))})',
                                    (card_id, r['lineage_root_id'] or r['race_id'], *[values[c] for c in rcols])).lastrowid
            if not open_txn:
                conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                             "VALUES ('race', ?, ?, 'CORRECTED', ?, ?)", (r['race_id'], new_race, kid, NOW))
            out['races'][r['race_id']] = new_race
            step()
            for e in conn.execute('SELECT * FROM entries WHERE race_id = ? ORDER BY entry_id', (r['race_id'],)).fetchall():
                ev = dict(e) | entry_changes(dict(e))
                ev['identity_key'], ev['registration_id'] = identity(ev)
                new_entry = conn.execute(f'INSERT INTO entries (race_id, lineage_root_id, {", ".join(ecols)}) VALUES '
                                         f'(?, ?, {", ".join("?" * len(ecols))})',
                                         (new_race, e['lineage_root_id'] or e['entry_id'], *[ev[c] for c in ecols])).lastrowid
                for table, key in (('pp_lines', 'line_id'), ('workouts', 'workout_id'), ('results', 'result_id')):
                    cols = [c for c in columns(conn, table) if c not in (key, 'entry_id')]
                    for child in conn.execute(f'SELECT * FROM {table} WHERE entry_id = ?', (e['entry_id'],)).fetchall():
                        cv = dict(child)
                        if 'known_as_of' in cv:
                            cv['known_as_of'] = values['race_date']          # known as of the (corrected) race date
                        conn.execute(f'INSERT INTO {table} (entry_id, {", ".join(cols)}) VALUES (?, {", ".join("?" * len(cols))})',
                                     (new_entry, *[cv[c] for c in cols]))
                if not open_txn:
                    conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                                 "VALUES ('entry', ?, ?, 'CORRECTED', ?, ?)", (e['entry_id'], new_entry, kid, NOW))
                out['entries'][e['entry_id']] = new_entry
                step()
        if open_txn:
            keep_open = True
            return conn, out
        if finish:
            conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, counts_json = ? WHERE job_id = ?",
                         (saved_utc, json.dumps({'races': len(out['races']), 'horses': len(out['entries'])}), cj))
        conn.execute('COMMIT')
        return out
    except BaseException:
        conn.execute('ROLLBACK')
        raise
    finally:
        if not keep_open:
            conn.close()


def write_replacement(store, old_entry, new_entry, corrects_job_id, *, reviewer='Reviewer One',
                      reason='the later scan is legible', saved_utc=NOW):
    """TEST-ONLY: a reviewer records that a SAVED entry from another file replaces old_entry (D6)."""
    conn = store.connect()
    try:
        conn.execute('BEGIN IMMEDIATE')
        manifest = json.dumps({'replace': [old_entry, new_entry], 'nonce': uuid.uuid4().hex}).encode('utf-8')
        sha = hashlib.sha256(manifest).hexdigest()
        (store.dir / 'sources').mkdir(parents=True, exist_ok=True)
        (store.dir / 'sources' / f'{sha}.json').write_bytes(manifest)
        doc = conn.execute('SELECT document_class FROM import_jobs WHERE job_id = ?', (corrects_job_id,)).fetchone()[0]
        conn.execute('INSERT INTO source_files VALUES (?,?,?,?,?,?,?,?)', (sha, 'replacement.json', len(manifest), 'json',
                     'REVIEW_CORRECTION', doc, f'sources/{sha}.json', NOW))
        cj = conn.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                          "job_kind, corrects_job_id) VALUES (?, 'replacement.json', 'REVIEW_CORRECTION', ?, 'PREVIEWED', ?, "
                          "'CORRECTION', ?)", (sha, doc, NOW, corrects_job_id)).lastrowid
        kid = conn.execute('INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) '
                           'VALUES (?,?,?,?,?,?)', (cj, corrects_job_id, sha, reviewer, reason, NOW)).lastrowid
        conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                     "VALUES ('entry', ?, ?, 'REPLACED_BY_OTHER_FILE', ?, ?)", (old_entry, new_entry, kid, NOW))
        conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, counts_json = ? WHERE job_id = ?",
                     (saved_utc, json.dumps({'races': 0, 'horses': 0}), cj))
        conn.execute('COMMIT')
        return kid
    except BaseException:
        conn.execute('ROLLBACK')
        raise
    finally:
        conn.close()


class S1Case(DevStoreCase):
    # Phase 2D F1 added schema v5 (slot selections). This suite stays the regression for the v4 rules exactly as S1
    # shipped them, so its stores are built at v4; tests/test_phase2d_f1_slot_selection.py covers v5.
    def setUp(self):
        pin = patch.object(ui, 'SCHEMA_VERSION', 4)
        pin.start()
        self.addCleanup(pin.stop)
        super().setUp()
        self.before_files = file_state()
        self.persistent_dev_existed = PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)                       # protected / legacy databases untouched
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_dev_existed)   # no persistent development store created

    def entries(self, job_id):
        with closing(self.store.connect()) as c:
            return [dict(r) for r in c.execute('SELECT e.* FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c '
                                               'ON c.card_id = r.card_id WHERE c.job_id = ? ORDER BY e.entry_id', (job_id,))]

    def execute(self, sql, params=()):
        with closing(self.store.connect()) as c:
            return c.execute(sql, params)

    def refused(self, sql, params=(), pattern=None):
        with closing(self.store.connect()) as c:
            with self.assertRaises(sqlite3.IntegrityError) as cm:
                c.execute(sql, params)
            if pattern:
                self.assertRegex(str(cm.exception), pattern)


# --- 1, 3: initialization and idempotence ------------------------------------------------------------------------
class InitializationTests(S1Case):
    def test_new_database_is_v4_with_every_structure(self):
        with closing(self.store.connect()) as c:
            self.assertEqual(c.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0], '4')
            self.assertEqual([r[0] for r in c.execute('SELECT version FROM schema_migrations ORDER BY 1')], [2, 3, 4])
            names = {r[0] for r in c.execute("SELECT name FROM sqlite_master")}
            for name in ('corrections', 'supersessions', 'conflict_resolutions', 'current_entries', 'supersessions_valid',
                         'corrections_valid', 'entries_lineage_valid', 'races_lineage_valid', 'jobs_kind_valid',
                         'jobs_kind_fixed', 'conflict_resolutions_valid', 'supersessions_one_predecessor'):
                self.assertIn(name, names)
            self.assertTrue({'job_kind', 'corrects_job_id'} <= set(columns(c, 'import_jobs')))
            self.assertIn('lineage_root_id', columns(c, 'entries'))
            self.assertIn('lineage_root_id', columns(c, 'races'))
        report = self.store.verify()
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['append_only_triggers'], 26)

    def test_repeated_initialization_is_idempotent(self):
        def shape(c):
            return (sorted(r[:2] for r in c.execute('SELECT type, name FROM sqlite_master')),
                    c.execute('SELECT COUNT(*) FROM schema_migrations').fetchone()[0])
        with closing(self.store.connect()) as c:
            first = shape(c)
        for _ in range(3):
            with closing(self.store.connect()) as c:
                self.assertEqual(shape(c), first)
        with closing(sqlite3.connect(self.store.path, isolation_level=None)) as c:
            self.assertEqual(ui.migrate(c), 4)

    def test_frozen_v3_trigger_list(self):
        self.assertEqual(ui.APPEND_ONLY_TABLES, ui.V3_APPEND_ONLY_TABLES + ui.V4_APPEND_ONLY_TABLES + ui.V5_APPEND_ONLY_TABLES)
        self.assertNotIn('corrections', ' '.join(ui.MIGRATIONS[3][1]))   # migration 3 never names v4 tables
        self.assertNotIn('slot_selections', ' '.join(ui.MIGRATIONS[4][1]))   # migration 4 never names v5 tables


# --- 2, 11: additive migration from the existing development schema; import and search unchanged -----------------
class MigrationTests(S1Case):
    def test_populated_v3_store_migrates_without_changing_a_row(self):
        with patch.object(ui, 'SCHEMA_VERSION', 3):                              # build a real v3 store with the v3 code path
            a, _ = self.saved(card_csv(), 'a.csv')
            b, _ = self.saved(card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]]), 'b.csv')
            self.saved(chart_xml(), 'chart.xml')
            self.saved(pp_xml(), 'card.xml')
            with closing(self.store.connect()) as c:
                self.assertEqual(c.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0], '3')
                search_v3 = c.execute(ui.SEARCH_SELECT + ' ORDER BY e.entry_id').fetchall()
                widths = {t: len(columns(c, t)) for t in V3_TABLES}
                visible_v3 = {r[0] for r in c.execute('SELECT entry_id FROM entries WHERE duplicate_of IS NULL')}
        before = snapshot(self.store.path)
        self.assertTrue(any(r for r in before['entries'] if r[-1] is not None))     # duplicates exist (file b)
        with closing(self.store.connect()) as c:                                     # v4 code: migrates once
            self.assertEqual(c.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0], '4')
            self.assertEqual(c.execute('SELECT description FROM schema_migrations WHERE version = 4').fetchone()[0][:12],
                             'Phase 2D S1:')
            self.assertEqual(c.execute(ui.SEARCH_SELECT + ' ORDER BY e.entry_id').fetchall(), search_v3)
            self.assertEqual({r[0] for r in c.execute("SELECT DISTINCT job_kind FROM import_jobs")}, {'IMPORT'})
            self.assertEqual(c.execute('SELECT COUNT(*) FROM entries WHERE lineage_root_id IS NOT NULL').fetchone()[0], 0)
            self.assertEqual(ui.current_entry_ids(c), visible_v3)                  # without supersessions: duplicate_of IS NULL
        after = snapshot(self.store.path)
        for table in V3_TABLES:
            if table == 'meta':
                continue
            if table == 'schema_migrations':
                self.assertEqual(prefix(after[table], 3)[:2], prefix(before[table], 3))
                continue
            self.assertEqual(prefix(after[table], widths[table]), prefix(before[table], widths[table]), table)
        self.assertTrue(self.store.verify()['ok'], self.store.verify())
        self.assertEqual(self.store.search_entries('Synthetic Alpha'), self.store.search_entries('Synthetic Alpha'))
        self.assertEqual(len(self.store.search_entries('Synthetic Alpha')), 1)  # the duplicate stays hidden, as before

    def test_import_paths_never_write_corrections(self):
        a, _ = self.saved(card_csv(), 'a.csv')
        self.saved(card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]]), 'b.csv')
        self.saved(card_csv(['2026-10-08,OP,5,Synthetic Alpha,7,Jockey A,Trainer A,4-1,6,Dirt,28,87']), 'c.csv')
        with closing(self.store.connect()) as c:
            for table in ('corrections', 'supersessions', 'conflict_resolutions'):
                self.assertEqual(c.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0, table)
            self.assertGreater(c.execute('SELECT COUNT(*) FROM entries WHERE duplicate_of IS NOT NULL').fetchone()[0], 0)
        # S2 changed this static check (it was: no production code inserts corrections at all). Same protection, now
        # that the reviewer workflow exists: such INSERTs appear ONLY inside the explicit reviewer methods of
        # ImportStore, never in an import path (preview, save, _write, queue, run_task) or anywhere else.
        import ast
        writers = set()
        for path in [*(ROOT / 'tools').glob('*.py'), *(ROOT / 'web').glob('*.py')]:
            source = path.read_text(encoding='utf-8')
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and re.search(
                        r'INSERT INTO (supersessions|corrections|conflict_resolutions|slot_selections)',
                        ast.get_source_segment(source, node) or ''):
                    writers.add((path.name, node.name))
            if path.name != 'unified_import_v1.py':
                self.assertNotRegex(source, r'INSERT INTO (supersessions|corrections|conflict_resolutions|slot_selections)',
                                    path.name)
        # F1 retired replace() (it writes nothing now); the slot choice select() is the one new reviewer writer.
        self.assertEqual(writers, {('unified_import_v1.py', 'correct'), ('unified_import_v1.py', 'select'),
                                   ('unified_import_v1.py', '_correction_record')})


# --- 4, 5, 8, 9: corrections, immutability, current version, history ------------------------------------------------
class CorrectionTests(S1Case):
    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'card.csv')
        self.original = self.entries(self.job['job_id'])
        self.source = self.store.source_file(self.job['job_id'])[0]
        self.source_bytes = self.source.read_bytes()

    def test_correction_supersedes_without_touching_originals(self):
        before = snapshot(self.store.path, ('source_files', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results'))
        out = write_correction(self.store, self.job['job_id'],
                               entry_changes=lambda e: {'jockey_name': 'Jockey Fixed'} if e['horse_name'] == 'Synthetic Alpha' else {})
        after = snapshot(self.store.path, ('source_files', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results'))
        for table, rows in before.items():                                          # every original row unchanged
            width = len(rows[0]) if rows else 0
            self.assertEqual(prefix(after[table][:len(rows)], width), prefix(rows, width), table)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)              # original upload unchanged
        manifest = self.store.dir / 'sources' / f"{out['manifest_sha256']}.json"
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), out['manifest_sha256'])
        current = self.store.current_entry_ids()
        self.assertEqual(current, set(out['entries'].values()))
        self.assertFalse(current & {e['entry_id'] for e in self.original})
        with closing(self.store.connect()) as c:
            fixed = c.execute("SELECT jockey_name FROM entries WHERE entry_id IN ({}) AND horse_name = 'Synthetic Alpha'".format(
                ','.join(map(str, current)))).fetchone()[0]
            self.assertEqual(fixed, 'Jockey Fixed')
            self.assertEqual(set(ui.current_entry_ids(c)), {r[0] for r in c.execute('SELECT entry_id FROM current_entries')})
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_new_rows_are_append_only_and_kinds_are_fixed(self):
        out = write_correction(self.store, self.job['job_id'])
        for sql in ("UPDATE corrections SET reason = 'x'", 'DELETE FROM corrections', "UPDATE supersessions SET kind = 'RETRACTED'",
                    'DELETE FROM supersessions', f"UPDATE import_jobs SET job_kind = 'IMPORT' WHERE job_id = {out['job_id']}",
                    f"UPDATE import_jobs SET corrects_job_id = NULL WHERE job_id = {out['job_id']}",
                    f"UPDATE entries SET lineage_root_id = NULL WHERE entry_id = {next(iter(out['entries'].values()))}"):
            self.refused(sql, pattern='append-only')

    def test_chained_corrections_select_one_current_version_and_keep_history(self):
        first = write_correction(self.store, self.job['job_id'], entry_changes=lambda e: {'jockey_name': 'Jockey One'})
        second = write_correction(self.store, self.job['job_id'], entry_changes=lambda e: {'jockey_name': 'Jockey Two'},
                                  reason='second look at the page')
        self.assertEqual(self.store.current_entry_ids(), set(second['entries'].values()))
        for original in self.original:
            history = self.store.lineage(original['entry_id'])
            self.assertEqual(len(history), 3)                                      # original + two corrections
            self.assertEqual([h['current'] for h in history], [False, False, True])
            self.assertEqual([h['superseded_by']['kind'] if h['superseded_by'] else None for h in history],
                             ['CORRECTED', 'CORRECTED', None])
            self.assertEqual(history[1]['superseded_by']['reason'], 'second look at the page')
            self.assertEqual(self.store.lineage(history[2]['entry_id']), history)   # same history from any version
            self.assertIsNotNone(self.store.entry_detail(original['entry_id']))     # old versions stay readable
        for _ in range(3):                                                           # deterministic
            self.assertEqual(self.store.current_entry_ids(), set(second['entries'].values()))
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_point_in_time_selection_ignores_later_corrections(self):
        saved_at = self.store.job(self.job['job_id'])['saved_utc']
        out = write_correction(self.store, self.job['job_id'], saved_utc='2099-01-01T00:00:00+00:00',
                               entry_changes=lambda e: {'jockey_name': 'Late Fix'})
        originals = {e['entry_id'] for e in self.original}
        self.assertEqual(self.store.current_entry_ids(as_of='2098-12-31'), originals)       # before the correction
        self.assertEqual(self.store.current_entry_ids(as_of='2099-01-02'), set(out['entries'].values()))
        self.assertEqual(self.store.current_entry_ids(), set(out['entries'].values()))       # now
        self.assertEqual(self.store.current_entry_ids(as_of=saved_at[:10]), set())          # not yet imported that day
        self.assertEqual(self.store.current_entry_ids(as_of=saved_at), set())               # strictly before the save

    def test_corrected_history_dates_still_respect_the_race_date(self):
        job, _ = self.saved(pp_xml(), 'card.xml')
        with self.assertRaises(sqlite3.IntegrityError):                              # pp lines/workouts must predate the race
            write_correction(self.store, job['job_id'], race_changes=lambda r: {'race_date': '2023-01-01'})
        self.assertEqual(self.store.current_entry_ids() & {e['entry_id'] for e in self.entries(job['job_id'])},
                         {e['entry_id'] for e in self.entries(job['job_id'])})          # rolled back: originals current

    def test_corrected_records_stay_training_ineligible_and_unverified(self):
        chart, _ = self.saved(chart_xml(), 'chart.xml')
        out = write_correction(self.store, chart['job_id'])
        with closing(self.store.connect()) as c:
            self.assertEqual(c.execute('SELECT MAX(training_eligible) FROM races').fetchone()[0], 0)
            ids = ','.join(map(str, out['entries'].values()))
            self.assertEqual({r[0] for r in c.execute(f'SELECT verification_status FROM results WHERE entry_id IN ({ids})')},
                             {'UNVERIFIED'})
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("INSERT INTO races (card_id, race_key, track, race_date, race_number, training_eligible, "
                          "training_block_reasons) VALUES (1, 'k', 'OP', '2026-01-01', 9, 1, '[]')")


# --- 6, 7: invalid, duplicate and ambiguous lineage is refused; reviewer and reason are required ----------------------
INSERT_SUP = ('INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) VALUES (?,?,?,?,?,?)')


class RefusalTests(S1Case):
    """Each bad supersession is tried inside an OPEN correction (one savepoint per attempt; everything is rolled back),
    so the rule under test is reached instead of the 'already final' rule."""

    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'a.csv')
        other, _ = self.saved(pp_xml(), 'other.xml')
        self.other_entry = self.entries(other['job_id'])[0]['entry_id']
        self.first = write_correction(self.store, self.job['job_id'])                 # saved: originals -> version 1
        self.orig = sorted(self.first['entries'])
        self.v1 = [self.first['entries'][o] for o in self.orig]
        self.conn, self.open = write_correction(self.store, self.job['job_id'], open_txn=True)   # version 2 rows only
        self.kid = self.open['correction_id']
        self.v2 = [self.open['entries'][v] for v in self.v1]

    def tearDown(self):
        self.conn.execute('ROLLBACK')
        self.conn.close()
        super().tearDown()

    def attempt(self, record_type, old, new, kind='CORRECTED', kid=None, pattern=None):
        self.conn.execute('SAVEPOINT attempt')
        try:
            with self.assertRaises(sqlite3.IntegrityError) as cm:
                self.conn.execute(INSERT_SUP, (record_type, old, new, kind, kid or self.kid, NOW))
            if pattern:
                self.assertRegex(str(cm.exception), pattern)
        finally:
            self.conn.execute('ROLLBACK TO attempt')
            self.conn.execute('RELEASE attempt')

    def supersede_races(self):
        for old, new in self.open['races'].items():
            self.conn.execute(INSERT_SUP, ('race', old, new, 'CORRECTED', self.kid, NOW))

    def test_the_valid_path_is_accepted(self):
        self.supersede_races()
        for old, new in self.open['entries'].items():
            self.conn.execute(INSERT_SUP, ('entry', old, new, 'CORRECTED', self.kid, NOW))
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM supersessions WHERE correction_id = ?', (self.kid,)).fetchone()[0],
                         len(self.open['races']) + len(self.open['entries']))

    def test_a_finished_correction_cannot_be_reused(self):
        self.attempt('entry', self.v1[0], None, 'RETRACTED', kid=self.first['correction_id'], pattern='already final')

    def test_one_successor_per_record(self):
        self.attempt('entry', self.orig[0], None, 'RETRACTED', pattern='UNIQUE')       # the original already has one

    def test_an_entry_moves_only_with_its_race(self):
        self.attempt('entry', self.v1[0], self.v2[0], pattern='moves only with its race')

    def test_a_corrected_entry_keeps_its_lineage(self):
        self.supersede_races()
        self.attempt('entry', self.v1[0], self.v2[1], pattern='lineage')               # no merging of two runners

    def test_a_corrected_record_must_be_written_by_this_correction(self):
        self.attempt('entry', self.orig[0], self.v1[0], pattern='written by this correction')

    def test_kind_shapes(self):
        self.attempt('entry', self.v1[0], self.v2[0], kind='RETRACTED', pattern='CHECK')
        self.attempt('entry', self.v1[0], None, pattern='CHECK|written by this correction')
        race = next(iter(self.open['races']))
        self.attempt('race', race, None, kind='REPLACED_BY_OTHER_FILE', pattern='CHECK|replacement')
        self.attempt('horse', self.v1[0], None, kind='RETRACTED', pattern='CHECK|belong')

    def test_referenced_records_must_exist_and_belong_to_the_corrected_import(self):
        self.attempt('entry', 99999, None, 'RETRACTED', pattern='does not exist')
        self.attempt('entry', self.v1[0], 99999, pattern='does not exist')
        self.attempt('entry', self.other_entry, None, 'RETRACTED', pattern='does not belong')
        self.attempt('entry', self.v1[0], None, 'RETRACTED', kid=99999, pattern='does not belong|FOREIGN KEY')

    def test_rows_cannot_claim_a_lineage_outside_a_correction(self):
        race = self.conn.execute('SELECT r.race_id FROM races r JOIN cards c ON c.card_id = r.card_id WHERE c.job_id = ?',
                                 (self.job['job_id'],)).fetchone()[0]
        for root, pattern in ((self.orig[0], 'only entries written by a CORRECTION'), (self.v1[0], 'existing root entry')):
            self.conn.execute('SAVEPOINT attempt')
            try:
                with self.assertRaisesRegex(sqlite3.IntegrityError, pattern):
                    self.conn.execute("INSERT INTO entries (race_id, horse_name, identity_key, identity_source, lineage_root_id) "
                                      "VALUES (?, 'x', 'SRC:x', 'SOURCE_SCOPED', ?)", (race, root))
            finally:
                self.conn.execute('ROLLBACK TO attempt')
                self.conn.execute('RELEASE attempt')


class CorrectionRecordTests(S1Case):
    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'a.csv')
        self.out = write_correction(self.store, self.job['job_id'])

    def test_correction_records_need_a_correction_job_a_saved_import_and_a_stored_manifest(self):
        self.refused("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, job_kind) "
                     "VALUES (?, 'x', 'REVIEW_CORRECTION', 'PRE_RACE_CARD', 'PREVIEWED', ?, 'CORRECTION')",
                     (self.out['manifest_sha256'], NOW), pattern='must name the job it corrects')
        self.refused("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                     "corrects_job_id) VALUES (?, 'x', 'CSV_CARD', 'PRE_RACE_CARD', 'PREVIEWED', ?, ?)",
                     (self.out['manifest_sha256'], NOW, self.job['job_id']), pattern='only a CORRECTION job')
        self.refused("INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) "
                     "VALUES (?,?,?,?,?,?)", (self.job['job_id'], self.job['job_id'], self.job['file_sha256'], 'R', 'r', NOW),
                     pattern='CORRECTION job')
        preview = self.store.preview(card_csv(['2026-10-09,OP,1,Synthetic Kilo,1,J,T,2-1,6,Dirt,10,70']), 'p.csv')
        with closing(self.store.connect()) as c:                                     # a fresh, otherwise valid CORRECTION job
            c.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                      "job_kind, corrects_job_id) VALUES (?, 'c', 'REVIEW_CORRECTION', 'PRE_RACE_CARD', 'PREVIEWED', ?, "
                      "'CORRECTION', ?)", (preview['file_sha256'], NOW, preview['job_id']))
            cj = c.execute('SELECT MAX(job_id) FROM import_jobs').fetchone()[0]
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'only a SAVED import'):    # the corrected job is not SAVED
                c.execute('INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) '
                          'VALUES (?,?,?,?,?,?)', (cj, preview['job_id'], preview['file_sha256'], 'R', 'r', NOW))
            c.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                      "job_kind, corrects_job_id) VALUES (?, 'c', 'REVIEW_CORRECTION', 'PRE_RACE_CARD', 'PREVIEWED', ?, "
                      "'CORRECTION', ?)", (self.job['file_sha256'], NOW, self.job['job_id']))
            cj = c.execute('SELECT MAX(job_id) FROM import_jobs').fetchone()[0]
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'REVIEW_CORRECTION document'):  # the upload is no manifest
                c.execute('INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) '
                          'VALUES (?,?,?,?,?,?)', (cj, self.job['job_id'], self.job['file_sha256'], 'R', 'r', NOW))

    def test_reviewer_and_reason_are_required(self):
        for reviewer, reason in (('', 'r'), ('   ', 'r'), ('R', ''), ('R', '  '), ('x' * 61, 'r'), ('R', 'x' * 301)):
            with self.assertRaises(sqlite3.IntegrityError, msg=(reviewer, reason)):
                write_correction(self.store, self.job['job_id'], reviewer=reviewer, reason=reason)
        with closing(self.store.connect()) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM corrections').fetchone()[0], 1)   # only the valid one


# --- identity and replacement rules (D5, D6): never by name, never across slots, classes or registration IDs ---------
class IdentityAndReplacementTests(S1Case):
    def test_no_fabricated_or_changed_registration_ids(self):
        job, _ = self.saved(pp_xml(), 'card.xml')
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'identity'):           # changing a printed ID
            write_correction(self.store, job['job_id'],
                             identity=lambda e: ('REG:SYN9999', 'SYN9999') if e['registration_id'] else (e['identity_key'], None))
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'identity'):           # inventing one where none was printed
            write_correction(self.store, job['job_id'],
                             identity=lambda e: (e['identity_key'], e['registration_id']) if e['registration_id']
                             else ('REG:SYN7777', 'SYN7777'))
        dropped = write_correction(self.store, job['job_id'],                       # dropping a misread printed ID is allowed
                                   identity=lambda e: (f"SRC:{job['file_sha256'][:12]}:dropped:{e['program_number']}", None)
                                   if e['registration_id'] else (e['identity_key'], None))
        self.assertEqual(len(self.store.current_entry_ids()), len(dropped['entries']))

    def test_replacement_by_another_file_same_slot_class_and_program_only(self):
        a, _ = self.saved(card_csv(), 'a.csv')
        rows_b = [r.replace('Synthetic Alpha', 'Renamed In File B') for r in card_csv().decode().splitlines()[1:]]
        b, _ = self.saved(card_csv(rows_b), 'b.csv')
        ea = {(e['program_number'], e['horse_name']): e['entry_id'] for e in self.entries(a['job_id'])}
        eb = {(e['program_number'], e['horse_name']): e['entry_id'] for e in self.entries(b['job_id'])}
        a_alpha, a_bravo = ea[('1', 'Synthetic Alpha')], ea[('2', 'Synthetic Bravo')]
        b_renamed = eb[('1', 'Renamed In File B')]
        b_bravo = eb[('2', 'Synthetic Bravo')]
        b_charlie = eb[('1', 'Synthetic Charlie')]                                   # same program, different race slot
        self.assertEqual(self.store.current_entry_ids(), set(ea.values()))           # first file wins, as before
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'same race slot'):       # same NAME, different program: refused
            write_replacement(self.store, a_alpha, b_bravo, a['job_id'])
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'same race slot'):       # other race of the card: refused
            write_replacement(self.store, a_alpha, b_charlie, a['job_id'])
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'CHECK|currently shown'):   # an earlier record cannot replace a later one
            write_replacement(self.store, b_renamed, a_alpha, b['job_id'])
        write_replacement(self.store, a_alpha, b_renamed, a['job_id'])               # different NAME, same program: allowed
        current = self.store.current_entry_ids()
        self.assertIn(b_renamed, current)
        self.assertNotIn(a_alpha, current)
        self.assertIn(a_bravo, current)                                              # nothing else moved
        self.assertNotIn(b_bravo, current)
        self.assertTrue(self.store.verify()['ok'], self.store.verify())
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'UNIQUE|currently shown|same race slot'):   # a replaced record
            write_replacement(self.store, a_alpha, b_bravo, a['job_id'])                                  # is never replaced again
        c, _ = self.saved(card_csv([r.replace('Jockey B', 'Jockey Y') for r in card_csv().decode().splitlines()[1:]]), 'c.csv')
        c_alpha = next(e['entry_id'] for e in self.entries(c['job_id']) if e['program_number'] == '1' and e['race_id'] ==
                       self.entries(c['job_id'])[0]['race_id'])
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'currently shown|does not belong'):   # no merge into b's record
            write_replacement(self.store, c_alpha, b_renamed, c['job_id'])

    def test_replacement_across_document_classes_or_registration_ids_is_refused(self):
        card, _ = self.saved(pp_xml(), 'card.xml')
        chart, _ = self.saved(chart_xml(), 'chart.xml')                             # same slot OP 2023-03-10 race 1, program 1
        other_ids = pp_card('OP', '2023-03-10', races=[('1', [starter('Synthetic Echo', 'SYN0099', '1'),
                                                                 starter('Synthetic Foxtrot', 'SYN0002', '2')])])
        third, _ = self.saved(other_ids, 'card_b.xml')
        card_e1 = next(e['entry_id'] for e in self.entries(card['job_id']) if e['program_number'] == '1')
        chart_e1 = next(e['entry_id'] for e in self.entries(chart['job_id']) if e['program_number'] == '1')
        third_e1 = next(e['entry_id'] for e in self.entries(third['job_id']) if e['program_number'] == '1')
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'document classes'):
            write_replacement(self.store, card_e1, chart_e1, card['job_id'])
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'registration IDs are never combined'):
            write_replacement(self.store, card_e1, third_e1, card['job_id'])

    def test_schema_rules_never_compare_horse_names(self):
        sql = '\n'.join(ui.MIGRATIONS[4][1])
        self.assertNotIn('horse_name', sql)
        self.assertNotIn('horse_name', ui.current_entries_sql())


# --- 10: rollback and interrupted operations ---------------------------------------------------------------------
class RecoveryTests(S1Case):
    def test_a_failure_mid_correction_leaves_nothing(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        tables = ('source_files', 'import_jobs', 'cards', 'races', 'entries', 'corrections', 'supersessions', 'pp_lines')
        before = snapshot(self.store.path, tables)
        current = self.store.current_entry_ids()
        for n in (0, 1, 3):
            with self.assertRaises(Fail):
                write_correction(self.store, job['job_id'], fail_after=n)
            self.assertEqual(snapshot(self.store.path, tables), before, n)
            self.assertEqual(self.store.current_entry_ids(), current)
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_an_unsaved_correction_never_takes_effect_and_is_reported(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        current = self.store.current_entry_ids()
        write_correction(self.store, job['job_id'], finish=False)                  # a broken writer that commits early
        self.assertEqual(self.store.current_entry_ids(), current)                  # its supersessions are ignored
        report = self.store.verify()
        self.assertFalse(report['ok'])
        self.assertTrue(any(p.startswith('unsaved correction') for p in report['lineage_problems']))

    def test_an_uncommitted_transaction_is_discarded_by_sqlite(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        before = snapshot(self.store.path, ('corrections', 'supersessions', 'import_jobs'))
        conn = self.store.connect()
        conn.execute('BEGIN IMMEDIATE')
        conn.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                     "job_kind, corrects_job_id) VALUES (?, 'c', 'REVIEW_CORRECTION', 'PRE_RACE_CARD', 'PREVIEWED', ?, "
                     "'CORRECTION', ?)", (job['file_sha256'], NOW, job['job_id']))
        conn.close()                                                                 # "crash": no COMMIT
        self.assertEqual(snapshot(self.store.path, ('corrections', 'supersessions', 'import_jobs')), before)

    def test_tampered_manifest_is_reported(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        out = write_correction(self.store, job['job_id'])
        (self.store.dir / 'sources' / f"{out['manifest_sha256']}.json").write_bytes(b'{}')
        self.assertEqual(len(self.store.verify()['original_mismatches']), 1)


# --- conflict resolutions record a decision and change nothing --------------------------------------------------
class ConflictResolutionTests(S1Case):
    def test_resolution_rules(self):
        self.saved(card_csv(), 'a.csv')
        self.saved(card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]]), 'b.csv')
        with closing(self.store.connect()) as c:
            conflict, entry, other = c.execute('SELECT conflict_id, entry_id, other_entry_id FROM conflicts').fetchone()
            current = ui.current_entry_ids(c)
            sql = ('INSERT INTO conflict_resolutions (conflict_id, chosen_entry_id, reviewer, reason, created_utc, '
                   'supersedes_resolution_id) VALUES (?,?,?,?,?,?)')
            first = c.execute(sql, (conflict, other, 'R', 'chart agrees with file A', NOW, None)).lastrowid
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'one side of the conflict'):
                c.execute(sql, (conflict, 99999 if entry != 99999 else 1, 'R', 'r', NOW, None))
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute(sql, (conflict, entry, ' ', 'r', NOW, first))
            c.execute(sql, (conflict, entry, 'R', 'reviewed again', NOW, first))
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'UNIQUE'):           # one successor per resolution
                c.execute(sql, (conflict, other, 'R', 'r', NOW, first))
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'append-only'):
                c.execute("UPDATE conflict_resolutions SET reason = 'x'")
            self.assertEqual(ui.current_entry_ids(c), current)                      # a decision changes no record


if __name__ == '__main__':
    unittest.main()
