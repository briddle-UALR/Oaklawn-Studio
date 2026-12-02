"""Phase 2D S2: correcting saved imports as new, attributed versions, and version-aware search.

Synthetic fixtures only; every import store is a temporary folder; the production databases and the persistent
development store are checked unchanged after every test."""
import hashlib
import os
import re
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
import unified_import_v1 as ui
from test_equibase_dataset_v1 import pp_card, starter
from test_import_phase2b import FormFields, make_sources
from test_unified_import_v1 import DevStoreCase, card_csv, chart_xml, file_state, pp_xml

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'
ORIGINAL_TABLES = ('source_files', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results', 'field_flags')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path, tables=ORIGINAL_TABLES, width=None):
    with closing(sqlite3.connect(path)) as c:
        return {t: c.execute(f'SELECT * FROM {t} ORDER BY rowid').fetchall() for t in tables}


def count(path, table):
    with closing(sqlite3.connect(path)) as c:
        return c.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]


def second_file():
    return card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]])


class S2Case(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.before_files = file_state()
        self.persistent_existed = PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)                    # protected / legacy databases untouched
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_existed)   # no persistent development store created

    def version(self, job_id):
        return self.store.current_version(job_id)

    def correct(self, job_id, form, token=None, reviewer='Reviewer One', reason='jockey misread on the scan'):
        return self.store.correct(job_id, form, reviewer=reviewer, reason=reason,
                                  base_token=token or self.version(job_id)['token'])

    def entries_of(self, job_id):
        return [e for rv in self.version(job_id)['races'] for e in rv['entries']]


# --- backend: a correction is a new, attributed version; originals stay byte-identical ------------------------------
class CorrectionTests(S2Case):
    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'card.csv')
        self.jid = self.job['job_id']
        self.original = self.store.source_file(self.jid)[0]
        self.original_sha = sha(self.original)

    def test_correction_saves_a_new_version_and_keeps_the_original(self):
        before = rows(self.store.path)
        first = self.entries_of(self.jid)
        out = self.correct(self.jid, {'entry-0-0-jockey_name': 'Jockey Fixed', 'race-0-surface': 'turf'})
        self.assertEqual(out['changes'], 2)
        after = rows(self.store.path)
        for table, old in before.items():                                    # every original row byte-identical
            self.assertEqual([tuple(r)[:len(old[0])] for r in after[table][:len(old)]] if old else [], [tuple(r) for r in old], table)
        self.assertEqual(sha(self.original), self.original_sha)               # original file unchanged
        now = self.entries_of(self.jid)
        self.assertEqual(len(now), len(first))
        self.assertFalse({e['entry_id'] for e in now} & {e['entry_id'] for e in first})   # all new rows
        self.assertEqual(now[0]['jockey_name'], 'Jockey Fixed')
        self.assertEqual(self.version(self.jid)['races'][0]['race']['surface'], 'Turf')     # normalized like review
        self.assertEqual([e['identity_key'] for e in now], [e['identity_key'] for e in first])   # identities kept
        self.assertEqual(self.store.current_entry_ids() & {e['entry_id'] for e in first}, set())
        history = self.store.corrections_for(self.jid)
        self.assertEqual([(c['reviewer'], c['reason']) for c in history], [('Reviewer One', 'jockey misread on the scan')])
        self.assertEqual({(d['field'], str(d['new'])) for d in history[0]['changes']}, {('jockey_name', 'Jockey Fixed'), ('surface', 'Turf')})
        manifest = self.store.dir / 'sources' / f"{history[0]['manifest_sha256']}.json"
        self.assertEqual(sha(manifest), history[0]['manifest_sha256'])
        with closing(sqlite3.connect(self.store.path)) as c:
            flags = c.execute("SELECT field, raw_value, new_value, reviewer FROM field_flags WHERE status = 'CORRECTED' "
                              "AND job_id = ?", (out['correction_job_id'],)).fetchall()
        self.assertIn(('jockey_name', 'Jockey A', 'Jockey Fixed', 'Reviewer One'), flags)
        self.assertTrue(list((self.store.dir / 'backups').glob('*.sqlite3')))   # pre-change backup taken
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_reviewer_reason_values_and_no_change_are_refused_without_writing(self):
        token = self.version(self.jid)['token']
        cases = [({'entry-0-0-jockey_name': 'X'}, '', 'r', 'reviewer'), ({'entry-0-0-jockey_name': 'X'}, '  ', 'r', 'reviewer'),
                 ({'entry-0-0-jockey_name': 'X'}, 'R', '', 'reason'), ({'entry-0-0-jockey_name': 'X'}, 'x' * 61, 'r', 'reviewer'),
                 ({'race-0-surface': 'Mud'}, 'R', 'r', 'Dirt, Turf or Synthetic'), ({'entry-0-0-weight_lbs': '300'}, 'R', 'r', 'outside'),
                 ({'entry-0-0-horse_name': ''}, 'R', 'r', 'horse name'), ({'entry-0-0-jockey_name': 'Jockey A'}, 'R', 'r', 'nothing was changed'),
                 ({'race-0-track': 'ZZ', 'race-0-race_number': '9', 'entry-0-0-program_number': '7'}, 'R', 'r', 'nothing was changed'),
                 ({'entry-0-0-registration_id': 'SYN9999'}, 'R', 'r', 'nothing was changed')]
        for form, reviewer, reason, message in cases:
            with self.assertRaisesRegex(ui.ImportRefused, message, msg=form):
                self.store.correct(self.jid, form, reviewer=reviewer, reason=reason, base_token=token)
        self.assertEqual(count(self.store.path, 'corrections'), 0)
        self.assertEqual(self.version(self.jid)['token'], token)

    def test_stale_and_repeated_submissions_are_refused(self):
        token = self.version(self.jid)['token']
        self.correct(self.jid, {'entry-0-0-jockey_name': 'First Fix'}, token)
        with self.assertRaisesRegex(ui.ImportConflict, 'corrected by Reviewer One'):          # the same submission again
            self.correct(self.jid, {'entry-0-0-jockey_name': 'First Fix'}, token)
        with self.assertRaises(ui.ImportConflict):                                             # a second reviewer, stale
            self.correct(self.jid, {'entry-0-1-trainer_name': 'Other'}, token, reviewer='Reviewer Two')
        with self.assertRaises(ui.ImportConflict):
            self.correct(self.jid, {'entry-0-1-trainer_name': 'Other'}, 'not-a-token')
        self.assertEqual(count(self.store.path, 'corrections'), 1)

    def test_two_reviewers_at_once_exactly_one_wins(self):
        token = self.version(self.jid)['token']
        barrier, outcomes = threading.Barrier(2), {}

        def attempt(name, value):
            barrier.wait()
            try:
                outcomes[name] = self.store.correct(self.jid, {'entry-0-0-jockey_name': value}, reviewer=name,
                                                    reason='same record', base_token=token)
            except ui.ImportConflict as exc:
                outcomes[name] = exc
        threads = [threading.Thread(target=attempt, args=(n, v)) for n, v in (('Reviewer A', 'From A'), ('Reviewer B', 'From B'))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        wins = [n for n, o in outcomes.items() if isinstance(o, dict)]
        self.assertEqual(len(wins), 1, outcomes)
        self.assertEqual(sum(isinstance(o, ui.ImportConflict) for o in outcomes.values()), 1)
        self.assertEqual(count(self.store.path, 'corrections'), 1)
        self.assertEqual(self.entries_of(self.jid)[0]['jockey_name'], 'From A' if wins == ['Reviewer A'] else 'From B')
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_history_spanning_several_versions_and_point_in_time(self):
        root = self.entries_of(self.jid)[0]['entry_id']
        self.correct(self.jid, {'entry-0-0-jockey_name': 'Second'})
        saved_v2 = self.store.corrections_for(self.jid)[0]['created_utc']
        self.correct(self.jid, {'entry-0-0-jockey_name': 'Third'}, reason='looked again')
        history = self.store.lineage(root)
        self.assertEqual(len(history), 3)
        self.assertEqual([h['current'] for h in history], [False, False, True])
        self.assertEqual([c['reason'] for c in self.store.corrections_for(self.jid)], ['jockey misread on the scan', 'looked again'])
        with closing(sqlite3.connect(self.store.path)) as c:
            jockey = dict(c.execute('SELECT entry_id, jockey_name FROM entries').fetchall())
            saved = [r[0] for r in c.execute("SELECT saved_utc FROM import_jobs WHERE job_kind = 'CORRECTION' ORDER BY job_id")]
        self.assertEqual([jockey[h['entry_id']] for h in history], ['Jockey A', 'Second', 'Third'])
        as_of_v1 = self.store.current_entry_ids(as_of=saved[0])            # strictly before the first correction
        self.assertIn(root, as_of_v1)
        self.assertIn(history[1]['entry_id'], self.store.current_entry_ids(as_of=saved[1]))
        self.assertIn(history[2]['entry_id'], self.store.current_entry_ids())
        self.assertLessEqual(saved_v2, saved[0])

    def test_only_saved_imports_can_be_corrected(self):
        out = self.correct(self.jid, {'entry-0-0-jockey_name': 'Fixed'})
        with self.assertRaisesRegex(ui.ImportRefused, 'not a saved import'):                 # the correction itself
            self.store.correct(out['correction_job_id'], {'entry-0-0-jockey_name': 'X'}, reviewer='R', reason='r', base_token='t')
        preview = self.store.preview(card_csv(['2026-10-09,OP,1,Synthetic Kilo,1,J,T,2-1,6,Dirt,10,70']), 'p.csv')
        with self.assertRaisesRegex(ui.ImportRefused, 'not a saved import'):
            self.store.correct(preview['job_id'], {'entry-0-0-jockey_name': 'X'}, reviewer='R', reason='r', base_token='t')

    def test_registration_ids_and_identities_are_never_added_or_changed(self):
        job, _ = self.saved(pp_xml(), 'card.xml')
        before = [(e['identity_key'], e['registration_id']) for e in self.entries_of(job['job_id'])]
        self.correct(job['job_id'], {'entry-0-0-jockey_name': 'New Rider', 'entry-1-0-registration_id': 'SYN7777',
                                     'entry-1-0-identity_key': 'REG:SYN7777'})
        self.assertEqual([(e['identity_key'], e['registration_id']) for e in self.entries_of(job['job_id'])], before)

    def test_missing_or_changed_original_blocks_corrections(self):
        self.original.write_bytes(b'tampered')
        with self.assertRaisesRegex(ui.ImportRefused, 'original file of this import is missing or changed'):
            self.correct(self.jid, {'entry-0-0-jockey_name': 'X'})
        self.original.unlink()
        with self.assertRaisesRegex(ui.ImportRefused, 'missing or changed'):
            self.correct(self.jid, {'entry-0-0-jockey_name': 'X'})
        self.assertEqual(count(self.store.path, 'corrections'), 0)

    def test_a_failure_inside_the_transaction_leaves_no_current_record(self):
        current = self.store.current_entry_ids()
        token = self.version(self.jid)['token']
        with closing(sqlite3.connect(self.store.path)) as c:                 # make the LAST step of the write fail
            c.execute("CREATE TRIGGER test_fail BEFORE INSERT ON field_flags WHEN NEW.status = 'CORRECTED' "
                      "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END")
        tables = ('source_files', 'import_jobs', 'cards', 'races', 'entries', 'corrections', 'supersessions', 'field_flags')
        before = rows(self.store.path, tables)
        with self.assertRaisesRegex(ui.ImportFailed, 'rolled back'):
            self.correct(self.jid, {'entry-0-0-jockey_name': 'Never'}, token)
        self.assertEqual(rows(self.store.path, tables), before)              # nothing committed
        self.assertEqual(self.store.current_entry_ids(), current)
        with closing(sqlite3.connect(self.store.path)) as c:
            c.execute('DROP TRIGGER test_fail')
        orphans = {p.name for p in (self.store.dir / 'sources').glob('*.json')}
        self.assertEqual(len(orphans), 1)                                    # the manifest file: unreferenced, kept (S3)
        self.assertTrue(self.store.verify()['ok'], self.store.verify())
        self.correct(self.jid, {'entry-0-0-jockey_name': 'Now'}, token)       # the same base works afterwards
        self.assertEqual(self.entries_of(self.jid)[0]['jockey_name'], 'Now')


# --- replacement by another file (D6): reviewer-initiated, never by name ---------------------------------------------
class ReplacementTests(S2Case):
    def setUp(self):
        super().setUp()
        self.a, _ = self.saved(card_csv(), 'a.csv')
        rows_b = [r.replace('Synthetic Alpha', 'Renamed In B') for r in card_csv().decode().splitlines()[1:]]
        self.b, _ = self.saved(card_csv(rows_b), 'b.csv')
        self.ea = {(e['program_number'], e['horse_name']): e['entry_id'] for e in self.entries_of(self.a['job_id'])}
        self.eb = {(e['program_number'], e['horse_name']): e['entry_id'] for e in self.entries_of(self.b['job_id'])}

    # Phase 2D F1 retired replace() (decision F1-2): the reviewer's file choice is now a slot selection (select()).
    # These tests keep every S2 refusal, asserted through the new path; tests/test_phase2d_f1_slot_selection.py adds F1.
    def choose(self, shown, chosen, reviewer='R', reason='file B is the legible scan', token=None):
        state = self.store.selection_state(chosen)
        return self.store.select(shown, chosen, reviewer=reviewer, reason=reason,
                                 base_token=token if token is not None else state['token'])

    def test_replace_is_retired_and_writes_nothing(self):
        old, new = self.ea[('1', 'Synthetic Alpha')], self.eb[('1', 'Renamed In B')]
        with self.assertRaisesRegex(ui.ImportRefused, 'retired'):
            self.store.replace(old, new, reviewer='R', reason='file B is the legible scan')
        for table in ('supersessions', 'corrections', 'slot_selections'):
            self.assertEqual(count(self.store.path, table), 0, table)
        self.assertFalse((self.store.dir / 'backups').exists())                          # not even a backup

    def test_valid_replacement_switches_the_shown_record(self):
        old, new = self.ea[('1', 'Synthetic Alpha')], self.eb[('1', 'Renamed In B')]   # same program, different name
        self.choose(old, new)
        current = self.store.current_entry_ids()
        self.assertIn(new, current)
        self.assertNotIn(old, current)
        self.assertEqual(count(self.store.path, 'supersessions'), 0)                   # a choice is not a version
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_refusals(self):
        alpha = self.ea[('1', 'Synthetic Alpha')]
        cases = [(alpha, self.eb[('2', 'Synthetic Bravo')], 'same program number'),       # different program
                 (alpha, self.eb[('1', 'Synthetic Charlie')], 'same race'),               # other race of the card
                 (alpha, self.ea[('2', 'Synthetic Bravo')], 'different imported file'),   # same file
                 (alpha, 99999, 'must exist')]
        for old, new, message in cases:
            with self.assertRaisesRegex(ui.ImportRefused, message):
                self.choose(old, new, reason='r', token='x')
        with self.assertRaisesRegex(ui.ImportRefused, 'reason'):
            self.choose(alpha, self.eb[('1', 'Renamed In B')], reason=' ')
        dup = self.eb[('1', 'Renamed In B')]
        with self.assertRaisesRegex(ui.ImportRefused, 'already the one shown'):          # A's record is shown already
            self.choose(dup, alpha, reason='r')
        with self.assertRaises(ui.ImportConflict):                                       # a stale token
            self.choose(alpha, dup, reason='r', token='0' * 64)
        for table in ('supersessions', 'corrections', 'slot_selections'):
            self.assertEqual(count(self.store.path, table), 0, table)

    def test_classes_and_registration_ids(self):
        card, _ = self.saved(pp_xml(), 'card.xml')
        chart, _ = self.saved(chart_xml(), 'chart.xml')
        other, _ = self.saved(pp_card('OP', '2023-03-10', races=[('1', [starter('Synthetic Echo', 'SYN0099', '1'),
                                                                          starter('Synthetic Foxtrot', 'SYN0002', '2')])]), 'b.xml')
        first = lambda job: next(e['entry_id'] for e in self.entries_of(job['job_id']) if e['program_number'] == '1')
        with self.assertRaisesRegex(ui.ImportRefused, 'pre-race card and a result chart'):
            self.choose(first(card), first(chart), reason='r')
        with self.assertRaisesRegex(ui.ImportRefused, 'registration IDs are never combined'):
            self.choose(first(card), first(other), reason='r')
        self.assertEqual(count(self.store.path, 'slot_selections'), 0)


# --- version-aware search (v4) and unchanged behaviour (v3) --------------------------------------------------------
class SearchTests(S2Case):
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

    def imports(self, **filters):
        return da.query_results('imports', filters)

    def all_sources(self, **filters):
        rows_, total, _races = da.query_all_sources(filters)
        return [r for r in rows_ if any(s == 'IMPORT' for s, _v in r['sources'])], total

    def test_search_shows_only_the_current_version(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        self.saved(second_file(), 'b.csv')                                    # duplicates of the same slots
        before, total_before = self.imports(track='OP')
        all_before, all_total_before = self.all_sources(horse='Synthetic Alpha')
        self.correct(job['job_id'], {'entry-0-0-jockey_name': 'Jockey Fixed', 'entry-0-0-horse_name': 'Synthetic Alpha'})
        after, total_after = self.imports(track='OP')
        self.assertEqual(total_after, total_before)                          # no outdated version appears as another row
        self.assertEqual(len(after), len(before))
        self.assertEqual({r['jockey'] for r in after if r['horse'] == 'Synthetic Alpha'}, {'Jockey Fixed'})
        all_after, all_total_after = self.all_sources(horse='Synthetic Alpha')
        self.assertEqual(all_total_after, all_total_before)
        self.assertEqual(len(all_after), len(all_before))
        self.assertIn('Jockey Fixed', repr(all_after))
        self.assertNotIn("'Jockey A'", repr([r['jockey'] for r in all_after]))
        found = self.store.search_entries('Synthetic Alpha')
        self.assertEqual(len(found), 1)
        self.assertIn(found[0]['entry_id'], self.store.current_entry_ids())
        page = self.client.get('/results').get_data(as_text=True)
        self.assertIn('No search yet', page)                                   # nothing before Search
        page = self.client.get('/results?source=imports&horse=Synthetic+Alpha&search=1').get_data(as_text=True)
        self.assertIn('Jockey Fixed', page)
        self.assertNotIn('>Jockey A<', page)

    def test_new_imports_link_to_the_current_version(self):
        job, _ = self.saved(card_csv(), 'card.csv')
        self.correct(job['job_id'], {'entry-0-0-jockey_name': 'Jockey Fixed'})
        current = {e['program_number'] + e['horse_name']: e['entry_id'] for e in self.entries_of(job['job_id'])}
        later, _ = self.saved(second_file(), 'later.csv')
        with closing(sqlite3.connect(self.store.path)) as c:
            dup = c.execute("SELECT duplicate_of FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON "
                            "c.card_id = r.card_id WHERE c.job_id = ? AND e.horse_name = 'Synthetic Alpha'", (later['job_id'],)).fetchone()[0]
        self.assertEqual(dup, current['1Synthetic Alpha'])                    # not the superseded original
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_v3_store_keeps_its_behaviour_and_is_never_upgraded_by_reading(self):
        with patch.object(ui, 'SCHEMA_VERSION', 3):
            self.saved(card_csv(), 'card.csv')
            self.saved(second_file(), 'b.csv')
        digest = sha(self.store.path)
        self.assertEqual(self.store.schema_version(), 3)
        imports, total = self.imports(track='OP')
        with closing(sqlite3.connect(self.store.path)) as c:
            expected = c.execute('SELECT COUNT(*) FROM entries WHERE duplicate_of IS NULL').fetchone()[0]
        self.assertEqual(total, expected)
        self.all_sources(horse='Synthetic')
        self.assertEqual(len(self.store.search_entries('Synthetic Alpha')), 1)
        self.assertEqual(self.store.corrections_available()[0], False)
        self.assertIn('schema v3', self.store.corrections_available()[1])
        for url in ('/collector', '/collector/racing-form/1', '/collector/racing-form/1/correct', '/results/horses?q=Synthetic',
                    '/results?source=imports&search=1', '/results?search=1', '/collector/racing-form/entry/1'):
            self.assertIn(self.client.get(url).status_code, (200,), url)
        self.assertEqual(sha(self.store.path), digest)                        # read, rendered, searched: never written
        self.assertEqual(self.store.schema_version(), 3)
        token = 'x'
        with self.assertRaisesRegex(ui.ImportRefused, 'schema v3'):
            self.store.correct(1, {'entry-0-0-jockey_name': 'X'}, reviewer='R', reason='r', base_token=token)
        self.assertEqual(sha(self.store.path), digest)


# --- no store: nothing is created, nothing is written anywhere ---------------------------------------------------
class NoStoreTests(S2Case):
    def test_reading_never_creates_the_store(self):
        self.assertFalse(self.store.exists())
        with self.assertRaises(ui.ImportRefused):
            self.store.job(1)
        self.assertIsNone(self.store.source_file(1))
        self.assertEqual(self.store.jobs(), [])
        self.assertEqual(self.store.search_entries('x'), [])
        self.assertEqual(self.store.current_entry_ids(), set())
        self.assertEqual(self.store.corrections_available()[0], False)
        with self.assertRaisesRegex(ui.ImportRefused, 'No development import database'):
            self.store.correct(1, {}, reviewer='R', reason='r', base_token='t')
        client = studio.app.test_client()
        for url in ('/collector', '/collector/racing-form/1', '/collector/racing-form/1/correct', '/collector/racing-form/1/original',
                    '/collector/racing-form/entry/1'):
            client.get(url)
        token = re.search(r'name="_csrf" value="([^"]+)"', client.get('/collector').get_data(as_text=True)).group(1)
        r = client.post('/collector/racing-form/1/correct', data={'_csrf': token, 'action': 'confirm', 'reviewer': 'R',
                                                                  'reason': 'r', 'base_token': 't'})
        self.assertEqual(r.status_code, 404)
        self.assertFalse(self.store.exists())
        self.assertFalse(self.store.dir.exists())


# --- the Studio workflow ------------------------------------------------------------------------------------------
class StudioCorrectionTests(S2Case):
    def setUp(self):
        super().setUp()
        self.client = studio.app.test_client()
        self.job, _ = self.saved(card_csv(), 'card.csv')
        self.url = f"/collector/racing-form/{self.job['job_id']}/correct"

    def page(self):
        r = self.client.get(self.url)
        self.assertEqual(r.status_code, 200)
        return r.get_data(as_text=True)

    def form_of(self, body):
        token = re.search(r'name="_csrf" value="([^"]+)"', body).group(1)
        base = re.search(r'name="base_token" value="([^"]*)"', body).group(1)
        values = {k: v for k, v in re.findall(r'<input[^>]*name="((?:race|entry)-[^"]+)" value="([^"]*)"', body)}
        return token, base, values

    def test_edit_review_confirm_and_history(self):
        job_page = self.client.get(f"/collector/racing-form/{self.job['job_id']}").get_data(as_text=True)
        self.assertIn(f'href="{self.url}">Correct saved information', job_page)
        body = self.page()
        fields = FormFields(body)
        self.assertEqual(fields.control('entry-0-0-jockey_name')['value'], 'Jockey A')        # current values
        self.assertEqual(fields.labelled('REVIEWER (REQUIRED)')['name'], 'reviewer')
        self.assertEqual(fields.labelled('REASON FOR THE CORRECTION (REQUIRED)')['name'], 'reason')
        self.assertNotIn('name="entry-0-0-program_number"', body)                              # not correctable here
        self.assertNotIn('name="race-0-track"', body)
        token, base, values = self.form_of(body)
        values['entry-0-0-jockey_name'] = 'Jockey Fixed'
        review = self.client.post(self.url, data=dict(values, _csrf=token, base_token=base, reviewer='Reviewer One',
                                                      reason='jockey misread', action='review'))
        self.assertEqual(review.status_code, 200)
        text = review.get_data(as_text=True)
        self.assertIn('1 value will change', text)
        self.assertRegex(text, r'data-label="Saved now">Jockey A</td><td data-label="New value"><strong>Jockey Fixed')
        self.assertEqual(self.store.corrections_for(self.job['job_id']), [])                  # nothing written yet
        hidden = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', text))
        self.assertEqual((hidden['reviewer'], hidden['reason'], hidden['base_token']), ('Reviewer One', 'jockey misread', base))
        back = self.client.post(self.url, data=dict(hidden, action='edit'))
        self.assertEqual(FormFields(back.get_data(as_text=True)).control('entry-0-0-jockey_name')['value'], 'Jockey Fixed')
        done = self.client.post(self.url, data=dict(hidden, action='confirm'), follow_redirects=True)
        page = done.get_data(as_text=True)
        self.assertIn('Correction saved as a new version', page)
        self.assertIn('This import has 1 correction', page)
        self.assertIn('Reviewer One: jockey misread', page)
        self.assertIn('Jockey Fixed', self.page())                                             # the current version
        old = self.store.lineage(self.entries_of(self.job['job_id'])[0]['entry_id'])[0]['entry_id']
        old_page = self.client.get(f'/collector/racing-form/entry/{old}').get_data(as_text=True)
        self.assertIn('An earlier version of this record', old_page)
        self.assertIn('2 versions of this record', old_page)
        self.assertTrue(self.store.verify()['ok'], self.store.verify())

    def test_csrf_refusals_and_preserved_values(self):
        body = self.page()
        token, base, values = self.form_of(body)
        self.assertEqual(self.client.post(self.url, data=dict(values, _csrf='wrong', action='confirm')).status_code, 400)
        values['entry-0-0-jockey_name'] = 'Kept Value'
        values['race-0-surface'] = 'Mud'
        bad = self.client.post(self.url, data=dict(values, _csrf=token, base_token=base, reviewer='R', reason='r', action='review'))
        self.assertEqual(bad.status_code, 422)
        text = bad.get_data(as_text=True)
        self.assertIn('role="alert"', text)
        self.assertIn('Dirt, Turf or Synthetic', text)
        fields = FormFields(text)
        self.assertEqual(fields.control('entry-0-0-jockey_name')['value'], 'Kept Value')        # nothing lost
        self.assertEqual(fields.control('race-0-surface')['value'], 'Mud')
        self.assertEqual(re.search(r'name="base_token" value="([^"]*)"', text).group(1), base)  # still the user's base
        values['race-0-surface'] = 'Dirt'
        missing = self.client.post(self.url, data=dict(values, _csrf=token, base_token=base, reviewer='', reason='r', action='confirm'))
        self.assertEqual(missing.status_code, 422)
        self.assertIn('reviewer name', missing.get_data(as_text=True))
        self.assertEqual(count(self.store.path, 'corrections'), 0)

    def test_a_stale_confirm_shows_the_current_version_and_the_unsaved_changes(self):
        token, base, values = self.form_of(self.page())
        self.correct(self.job['job_id'], {'entry-0-1-trainer_name': 'Saved First'}, base, reviewer='Reviewer Two')
        values['entry-0-0-jockey_name'] = 'Mine'
        r = self.client.post(self.url, data=dict(values, _csrf=token, base_token=base, reviewer='R', reason='r', action='confirm'))
        self.assertEqual(r.status_code, 409)
        text = r.get_data(as_text=True)
        self.assertIn('corrected by Reviewer Two', text)
        self.assertIn('YOUR CHANGES, NOT SAVED', text)
        self.assertIn('Mine', text)
        fields = FormFields(text)
        self.assertEqual(fields.control('entry-0-1-trainer_name')['value'], 'Saved First')     # the current version
        self.assertEqual(fields.control('entry-0-0-jockey_name')['value'], 'Jockey A')
        self.assertNotEqual(re.search(r'name="base_token" value="([^"]*)"', text).group(1), base)
        self.assertEqual(count(self.store.path, 'corrections'), 1)                               # only Reviewer Two's

    def test_not_found_and_unavailable(self):
        self.assertEqual(self.client.get('/collector/racing-form/999/correct').status_code, 404)
        preview = self.store.preview(card_csv(['2026-10-09,OP,1,Synthetic Kilo,1,J,T,2-1,6,Dirt,10,70']), 'p.csv')
        self.assertEqual(self.client.get(f"/collector/racing-form/{preview['job_id']}/correct").status_code, 404)
        with patch.object(ui.ImportStore, 'corrections_available', lambda self: (False, 'Corrections are switched off here.')):
            body = self.page()
            self.assertIn('Corrections are unavailable', body)
            self.assertNotIn('name="base_token"', body)
            job_page = self.client.get(f"/collector/racing-form/{self.job['job_id']}").get_data(as_text=True)
            self.assertNotIn('Correct saved information', job_page)
            self.assertIn('Corrections are switched off here.', job_page)


if __name__ == '__main__':
    unittest.main()
