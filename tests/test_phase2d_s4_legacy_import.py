"""Phase 2D S4: legacy results files (results CSV, saved Oaklawn results page) into the development import store.

The two older imports wrote the protected data/horse_results.sqlite and stay refused there. The same files are now read
by adapters in tools/unified_import_v1.py and saved ONLY into an existing schema-v5 development store (never created or
upgraded on this path), by a named reviewer, after a verified pre-change backup. Results stay UNVERIFIED and never become
training data. Synthetic fixtures only; every store is a temporary folder; protected databases are checked unchanged."""
import hashlib
import io
import os
import re
import socket
import sqlite3
import sys
import unittest
import urllib.request
from contextlib import ExitStack, closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import app as studio
import data_access as da
import import_integrity_v1 as integ
import unified_import_v1 as ui
from test_horse_results import SAVED_HTML
from test_import_phase2b import make_sources
from test_unified_import_v1 import DevStoreCase, card_csv, file_state

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'
LEGACY_DB = ROOT / 'data' / 'horse_results.sqlite'
DAY = '2026-10-01'
HEADER = 'race_date,track,race_number,horse,finish_position,won,program_number,post_position,jockey,trainer\n'
ROWS = [f'{DAY},OP,1,Alpha Star,1,,1,1,J One,T One', f'{DAY},OP,1,Beta Run,2,,2,2,J Two,',
        f'{DAY},OP,1,Synthetic Runner 14,,,3,3,,', f'{DAY},OP,2,Delta Dawn,,1,1,1,J Four,', f'{DAY},OP,2,Echo Bay,3,,2,2,,']


def results_csv(rows=None, header=HEADER) -> bytes:
    return (header + '\n'.join(ROWS if rows is None else rows) + '\n').encode('utf-8')


def page(races) -> bytes:
    """A saved Oaklawn results page: races = [(number, [(program, horse, jockey) x 3], [(program, horse) also-rans])]."""
    out = ['<html><body>']
    for n, top, also in races:
        out.append(f'<h3>Race {n}</h3><ul><li>Distance: 6 Furlongs</li><li>Surface: Dirt</li></ul>'
                   '<table><tr><th>Results</th><th>Win</th><th>Place</th><th>Show</th></tr>')
        out += [f'<tr><td>{p}</td><td>{h}</td><td>{j}</td></tr>' for p, h, j in top]
        out.append('</table><p>Trainer Some Trainer</p><h5>Also Rans</h5><ul>')
        out += [f'<li>{p} - {h}</li>' for p, h in also]
        out.append('</ul>')
    out.append('</body></html>')
    return ''.join(out).encode('utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def rows(path, tables=('source_files', 'import_jobs', 'cards', 'races', 'entries', 'results', 'conflicts', 'field_flags')):
    with closing(sqlite3.connect(path)) as c:
        return {t: c.execute(f'SELECT * FROM {t} ORDER BY rowid').fetchall() for t in tables}


class S4Case(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.before_files, self.legacy_sha = file_state(), sha(LEGACY_DB)
        self.persistent_existed = PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)               # protected databases untouched
        self.assertEqual(sha(LEGACY_DB), self.legacy_sha)                # the older results store never written
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_existed)

    def v5(self):
        """An existing schema-v5 development store (as the established import workflow creates it)."""
        with closing(self.store.connect()):
            pass
        self.assertEqual(self.store.schema_version(), ui.SCHEMA_VERSION)

    def preview_ok(self, data, name, **kw):
        job = self.store.preview(data, name, **kw)
        self.assertEqual(job['status'], 'PREVIEWED', job.get('message'))
        return job

    def save(self, job, reviewer='Reviewer One'):
        return self.store.save(job['job_id'], {}, reviewer=reviewer)

    def entries(self, job):
        with closing(sqlite3.connect(self.store.path)) as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(
                'SELECT e.*, r.race_number, r.training_eligible, r.training_block_reasons, res.finish_position, '
                'res.verification_status FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = '
                'r.card_id LEFT JOIN results res ON res.entry_id = e.entry_id WHERE c.job_id = ? ORDER BY e.entry_id',
                (job['job_id'],))]


# --- the destination: only an existing schema-v5 development store; never created or upgraded on this path ----------
class DestinationTests(S4Case):
    def test_no_store_refuses_and_creates_nothing(self):
        for data, name in ((results_csv(), 'r.csv'), (SAVED_HTML.encode(), 'p.html'), (page([]), 'empty.html')):
            with self.assertRaisesRegex(ui.DestinationUnavailable, 'no development import store exists'):
                self.store.preview(data, name, race_date=DAY)
        self.assertFalse(self.store.dir.exists())
        self.assertEqual(self.store.legacy_destination()[0], False)
        self.assertFalse(self.store.dir.exists())

    def test_a_v4_or_foreign_store_is_refused_and_never_upgraded(self):
        with patch.object(ui, 'SCHEMA_VERSION', 4):
            self.saved(card_csv(), 'card.csv')
        digest = sha(self.store.path)
        with self.assertRaisesRegex(ui.DestinationUnavailable, 'schema v4'):
            self.store.preview(results_csv(), 'r.csv')
        self.assertEqual((sha(self.store.path), self.store.schema_version()), (digest, 4))
        other = ui.ImportStore(self.dir.parent / 'other')
        with closing(other.connect()) as c:
            c.execute("UPDATE meta SET value = 'something else' WHERE key = 'purpose'")
        self.assertIn('not marked as the DEVELOPMENT', other.legacy_destination()[1])
        inside = ui.ImportStore(ROOT / 'never_created_s4_store')
        self.assertIn('inside the project folder', inside.legacy_destination()[1])
        self.assertFalse((ROOT / 'never_created_s4_store').exists())

    def test_a_save_without_a_destination_writes_nothing(self):
        self.v5()
        job = self.preview_ok(results_csv(), 'r.csv')
        before = rows(self.store.path)
        with patch.object(ui.ImportStore, 'legacy_destination', return_value=(False, 'the store is unavailable')):
            with self.assertRaisesRegex(ui.DestinationUnavailable, 'unavailable'):
                self.save(job)
        self.assertEqual(rows(self.store.path), before)
        self.assertFalse((self.store.dir / 'backups').exists())

    def test_other_formats_keep_their_established_behaviour(self):
        job = self.preview_ok(card_csv(), 'card.csv')                    # Phase 2A: unchanged
        self.assertEqual((job['adapter'], job['document_class']), ('CARD_CSV_V1', 'PRE_RACE_CARD'))


# --- the results CSV adapter ----------------------------------------------------------------------------------------
class ResultsCsvTests(S4Case):
    def setUp(self):
        super().setUp()
        self.v5()

    def test_a_valid_results_csv_is_previewed_reviewed_and_saved_unverified(self):
        data = results_csv()
        job = self.preview_ok(data, 'licensed.csv')
        self.assertEqual((job['adapter'], job['provider'], job['document_class'], job['parsed']['completeness']),
                         ('LEGACY_RESULTS_CSV_V1', 'LICENSED_CSV', 'RESULT_CHART', 'PARTIAL'))
        self.assertEqual((job['parsed']['track'], job['parsed']['race_date']), ('OP', DAY))
        self.assertEqual(job['counts']['races'], 2)
        self.assertEqual(job['counts']['results'], 5)
        with self.assertRaisesRegex(ui.ImportRefused, 'enter your name as reviewer'):
            self.save(job, reviewer='')
        self.assertFalse((self.store.dir / 'backups').exists())          # refused before even the backup
        out = self.save(job)
        self.assertEqual(out['status'], 'SAVED')
        es = self.entries(job)
        finish = {e['horse_name']: e['finish_position'] for e in es}
        self.assertEqual(finish, {'Alpha Star': 1, 'Beta Run': 2, 'Synthetic Runner 14': None, 'Delta Dawn': 1, 'Echo Bay': 3})
        self.assertTrue(all(e['verification_status'] == 'UNVERIFIED' for e in es))
        self.assertTrue(all(e['training_eligible'] == 0 and 'IMPORTED_SOURCE_NOT_APPROVED_FOR_TRAINING' in
                            e['training_block_reasons'] for e in es))
        self.assertTrue(all(re.fullmatch(rf'SRC:{job["file_sha256"][:12]}:\d+:\d+', e['identity_key']) for e in es))
        self.assertTrue(all(e['registration_id'] is None for e in es))  # never fabricated
        original, media = self.store.source_file(job['job_id'])
        self.assertEqual((original.read_bytes(), media), (data, 'csv'))
        self.assertEqual(sha(original), job['file_sha256'])
        self.assertEqual(len(list((self.store.dir / 'backups').glob('*.sqlite3'))), 1)   # F2: one pre-change backup
        self.assertTrue(integ.audit(self.store.dir)['healthy'])
        self.assertEqual(self.save(job)['status'], 'ALREADY_SAVED')     # repeated submission changes nothing
        again = self.store.preview(data, 'same_bytes.csv')
        self.assertEqual(again['status'], 'DUPLICATE')

    def test_missing_values_stay_missing_and_are_flagged(self):
        job = self.preview_ok(results_csv([f'{DAY},OP,1,Alpha Star,1,,,,,', f'{DAY},OP,1,Beta Run,,0,,,,']), 'r.csv')
        flags = {(f['record'], f['field']): f['status'] for f in job['parsed']['flags']}
        self.assertEqual(flags[('race 1 / Alpha Star', 'program_number')], 'UNKNOWN')
        self.assertEqual(flags[('race 1 / Beta Run', 'finish_position')], 'INFO')
        self.save(job)
        self.assertEqual([e['finish_position'] for e in self.entries(job)], [1, None])

    def test_refusals_are_explicit_and_write_no_record(self):
        future = (date.today() + timedelta(days=2)).isoformat()
        cases = [
            (results_csv([f'{DAY},OP,1,A,1,,1,,,', f'2026-10-02,OP,1,B,2,,2,,,']), 'one card per file'),
            (results_csv([f'{future},OP,1,A,1,,1,,,', f'{future},OP,1,B,2,,2,,,']), 'in the future'),
            (results_csv([f'{DAY},OAKLAWN,1,A,1,,1,,,', f'{DAY},OAKLAWN,1,B,2,,2,,,']), 'track code'),
            (results_csv([f'{DAY},OP,1,A,1,0,1,,,', f'{DAY},OP,1,B,2,,2,,,']), 'disagree'),
            (results_csv([f'{DAY},OP,1,A,1,,1,,,', f'{DAY},OP,1,B,1,,2,,,']), 'exactly one winner'),
            (results_csv([f'{DAY},OP,1,A,1,,1,,,']), 'exactly one winner'),
            (results_csv([f'{DAY},OP,1,A,1,,1,,,', f'{DAY},OP,1,B,2,,1,,,']), 'appear more than once'),
            (results_csv([f'{DAY},OP,1,A,first,,1,,,', f'{DAY},OP,1,B,2,,2,,,']), 'whole number'),
            (results_csv([f'{DAY},OP,99,A,1,,1,,,', f'{DAY},OP,99,B,2,,2,,,']), 'race_number'),
            (results_csv([f'{DAY},OP,1, ,1,,1,,,', f'{DAY},OP,1,B,2,,2,,,']), 'horse is empty'),
            (results_csv([f'{DAY},OP,1,A,1,,1,,,'] * 401), '1 to 400 rows'),
            (results_csv([], header='race_date,track,race_number,horse,won\n'), '1 to 400 rows'),
            ((HEADER + f'{DAY},OP,1,A,1,,1,,,\n').encode('utf-16'), 'not UTF-8'),
            ((HEADER + f'{DAY},OP,1,"{"A" * 140000}",1,,1,,,\n').encode('utf-8'), 'malformed'),   # csv.Error: field limit
        ]
        for data, message in cases:
            job = self.store.preview(data, 'r.csv')
            self.assertEqual(job['status'], 'REJECTED', (message, job.get('message')))
            self.assertRegex(job['message'], message)
        scratched = results_csv([f'{DAY},OP,1,A,1,,1,,,', f'{DAY},OP,1,B,2,,2,,,'],
                                header=HEADER.replace('trainer\n', 'trainer,scratched\n'))
        self.assertEqual(self.store.preview(scratched.replace(b',2,,,\n', b',2,,,,1\n'), 's.csv')['status'], 'REJECTED')
        big = self.store.preview(b'x' * (ui.MAX_UPLOAD_BYTES + 1), 'big.csv')
        self.assertEqual(big['status'], 'REJECTED')
        empty = self.store.preview(b'', 'empty.csv')
        self.assertEqual(empty['status'], 'REJECTED')
        for table in ('cards', 'races', 'entries', 'results'):
            with closing(sqlite3.connect(self.store.path)) as c:
                self.assertEqual(c.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0, table)

    def test_same_printed_name_twice_in_one_race_stays_two_entries(self):
        job = self.preview_ok(results_csv([f'{DAY},OP,1,Twin Name,1,,1,,,', f'{DAY},OP,1,Twin Name,2,,2,,,']), 't.csv')
        self.save(job)
        es = self.entries(job)
        self.assertEqual([(e['horse_name'], e['program_number']) for e in es], [('Twin Name', '1'), ('Twin Name', '2')])
        self.assertEqual(len({e['identity_key'] for e in es}), 2)

    def test_competing_files_are_both_kept_with_conflicts_and_never_switched(self):
        a = self.preview_ok(results_csv(), 'a.csv')
        self.save(a)
        other = [r.replace('Alpha Star,1,,1', 'Alpha Renamed,2,,1').replace('Beta Run,2,,2', 'Beta Run,1,,2') for r in ROWS]
        b = self.preview_ok(results_csv(other), 'b.csv')
        self.assertTrue(any('possible duplicate' in w for w in b['warnings']))
        self.save(b)
        with closing(sqlite3.connect(self.store.path)) as c:
            fields = sorted(r[0] for r in c.execute('SELECT field FROM conflicts'))
        self.assertIn('finish_position', fields)                         # conflicting finishes recorded
        self.assertIn('horse_name', fields)                              # differing names recorded, never merged
        current = self.store.current_entry_ids()
        self.assertTrue(all(e['entry_id'] in current for e in self.entries(a)))     # the first file stays shown
        self.assertFalse(any(e['entry_id'] in current for e in self.entries(b)))    # until a reviewer chooses
        self.assertEqual(len(self.entries(a)) + len(self.entries(b)), 10)           # every record kept

    def test_a_failed_backup_leaves_no_database_change(self):
        job = self.preview_ok(results_csv(), 'r.csv')
        before = sha(self.store.path)
        with patch.object(ui.ImportStore, '_write_verified_backup', side_effect=OSError(5, 'I/O error')):
            with self.assertRaisesRegex(ui.ImportFailed, 'pre-change backup could not be created'):
                self.save(job)
        self.assertEqual(sha(self.store.path), before)
        self.assertEqual(self.store.job(job['job_id'])['status'], 'PREVIEWED')
        self.assertEqual(self.save(job)['status'], 'SAVED')              # it works once the backup does

    def test_a_failed_transaction_rolls_back_and_a_new_upload_can_be_saved(self):
        job = self.preview_ok(results_csv(), 'r.csv')
        before = rows(self.store.path, ('cards', 'races', 'entries', 'results'))
        with patch.object(ui.ImportStore, '_write', side_effect=sqlite3.OperationalError('simulated disk failure')):
            with self.assertRaisesRegex(ui.ImportFailed, 'rolled back'):
                self.save(job)
        self.assertEqual(rows(self.store.path, ('cards', 'races', 'entries', 'results')), before)
        self.assertEqual(self.store.job(job['job_id'])['status'], 'FAILED')
        with self.assertRaisesRegex(ui.ImportRefused, 'FAILED'):         # a failed job is never retried silently
            self.save(job)
        again = self.preview_ok(results_csv(), 'r.csv')                  # the user uploads it again
        self.assertEqual(self.save(again)['status'], 'SAVED')


# --- the saved Oaklawn results page adapter ---------------------------------------------------------------------------
class SavedHtmlTests(S4Case):
    def setUp(self):
        super().setUp()
        self.v5()

    def test_the_existing_parser_reads_the_page_with_the_reviewed_date(self):
        data = SAVED_HTML.encode()
        job = self.preview_ok(data, 'saved.html', race_date=DAY)
        p = job['parsed']
        self.assertEqual((job['adapter'], job['provider'], job['document_class'], p['track'], p['race_date'], p['completeness']),
                         ('OAKLAWN_SAVED_HTML_V1', 'OAKLAWN_SAVED_HTML', 'RESULT_CHART', 'OP', DAY, 'PARTIAL'))
        race = p['races'][0]
        self.assertEqual([(e['program_number'], e['horse_name'], (e['result'] or {}).get('finish_position')) for e in race['entries']],
                         [('3', 'Lead Horse', 1), ('5', 'Second Horse', 2), ('1', 'Third Horse', 3), ('2', 'Fourth Horse', None)])
        self.assertEqual([e['trainer_name'] for e in race['entries']], ['Some Trainer', None, None, None])
        self.assertEqual((race['distance_furlongs'], race['surface'], race['race_type']), (6.0, 'Dirt', 'Maiden Special Weight'))
        flags = {(f['record'], f['field']): f for f in p['flags']}
        self.assertEqual(flags[('race 2', 'results')]['status'], 'UNKNOWN')   # race 2 listed, never dropped silently
        self.assertIn('entered by the reviewer', flags[('card', 'race_date')]['note'])
        self.assertTrue(any('race(s) 2' in w and 'NOT extracted' in w for w in job['warnings']))
        self.save(job)
        original, media = self.store.source_file(job['job_id'])
        self.assertEqual((original.read_bytes(), media), (data, 'html'))
        self.assertTrue(all(e['verification_status'] == 'UNVERIFIED' for e in self.entries(job)))
        self.assertEqual(studio.app.test_client().get(f'/collector/racing-form/{job["job_id"]}/original').status_code, 404)

    def test_the_race_date_is_never_guessed(self):
        future = (date.today() + timedelta(days=1)).isoformat()
        for race_date, message in ((None, 'needs its official race date'), ('', 'needs its official race date'),
                                   ('10/01/2026', 'not a date'), (future, 'in the future')):
            job = self.store.preview(SAVED_HTML.encode(), 'saved.html', race_date=race_date)
            self.assertEqual(job['status'], 'REJECTED')
            self.assertIn(message, job['message'])

    def test_unreadable_or_ambiguous_pages_are_refused_or_identified(self):
        self.assertEqual(self.store.preview(b'<html><body><p>Hello</p></body></html>', 'x.html', race_date=DAY)['status'],
                         'UNSUPPORTED')
        cases = [
            (page([(1, [('1', 'Same Name', 'J'), ('2', 'Other', 'K')], [('7', 'Same Name')])]), 'same printed name'),
            (page([(1, [('1', 'Solo', 'J')], [])]), 'no race on this page'),
            (page([(1, [('1', 'A', 'J'), ('2', 'B', 'K')], []), (1, [('1', 'C', 'J'), ('2', 'D', 'K')], [])]), 'more than once'),
            (page([(1, [('1', 'A', 'J'), ('1', 'B', 'K')], [])]), 'appear more than once'),
        ]
        for data, message in cases:
            job = self.store.preview(data, 'p.html', race_date=DAY)
            self.assertEqual(job['status'], 'REJECTED', (message, job))
            self.assertIn(message, job['message'])
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM cards').fetchone()[0], 0)

    def test_no_network_access_and_no_script_execution(self):
        hostile = page([(1, [('1', 'A', 'J'), ('2', 'B', 'K')], [])]).replace(
            b'<body>', b'<head><script>document.title="RAN";fetch("http://example.invalid/x")</script>'
                       b'<link rel="stylesheet" href="http://example.invalid/s.css"></head><body>'
                       b'<img src="http://example.invalid/i.png"><iframe src="http://example.invalid/"></iframe>')

        def no_network(*a, **k):
            raise AssertionError('network access attempted')
        with patch.object(socket.socket, 'connect', no_network), patch.object(urllib.request, 'urlopen', no_network):
            job = self.preview_ok(hostile, 'hostile.html', race_date=DAY)
            self.save(job)
        stored = repr(job['parsed'])
        self.assertNotIn('RAN', stored)
        self.assertNotIn('example.invalid', stored)
        self.assertEqual(len(self.entries(job)), 2)


# --- compatibility: S2 corrections, F1 slot selection, search, training, older stores -------------------------------
class CompatibilityTests(S4Case):
    def setUp(self):
        super().setUp()
        self.v5()
        self.a = self.preview_ok(results_csv(), 'a.csv')
        self.save(self.a)

    def test_a_saved_results_file_can_be_corrected_as_a_new_version(self):
        version = self.store.current_version(self.a['job_id'])
        self.store.correct(self.a['job_id'], {'entry-0-0-jockey_name': 'J Fixed'}, reviewer='Reviewer Two',
                           reason='jockey misread', base_token=version['token'])
        current = self.store.current_version(self.a['job_id'])
        self.assertEqual(current['races'][0]['entries'][0]['jockey_name'], 'J Fixed')
        self.assertEqual(self.entries(self.a)[0]['jockey_name'], 'J One')    # the original stays unchanged
        self.assertTrue(integ.audit(self.store.dir)['healthy'])

    def test_competing_results_files_need_an_explicit_slot_selection(self):
        html = self.preview_ok(page([(1, [('1', 'Alpha Star', 'J'), ('2', 'Beta Run', 'K')], [('3', 'Synthetic Runner 14')])]),
                               'p.html', race_date=DAY)
        self.save(html)
        mine = next(e['entry_id'] for e in self.entries(html) if e['program_number'] == '1')
        shown = next(e['entry_id'] for e in self.entries(self.a) if e['program_number'] == '1' and e['race_number'] == 1)
        self.assertNotIn(mine, self.store.current_entry_ids())          # never switched automatically
        state = self.store.selection_state(mine)
        self.assertEqual(state['shown']['head'], shown)
        self.store.select(shown, mine, reviewer='Reviewer Two', reason='the saved page is the official one',
                          base_token=state['token'])
        self.assertIn(mine, self.store.current_entry_ids())
        self.assertNotIn(shown, self.store.current_entry_ids())
        self.assertTrue(integ.audit(self.store.dir)['healthy'])

    def test_search_clear_pagination_and_source_labels(self):
        html = self.preview_ok(page([(3, [('1', 'Page Winner', 'J'), ('2', 'Page Second', 'K')], [])]), 'p.html', race_date=DAY)
        self.save(html)
        paths = make_sources(self.dir.parent)
        with patch.dict(da.SOURCES, {
                'equibase': (paths['equibase'], 'equibase_results', 'Equibase'), 'history': (paths['history'], 'race_results', 'History'),
                'imported': (paths['imported'], 'imported_horse_results', 'Imported'),
                'imports': (self.store.path, 'import_results', 'Racing-form imports (development)')}):
            found, total = da.query_results('imports', {'track': 'OP'})
            self.assertEqual(total, 7)
            self.assertEqual({r['source'] for r in found}, {'IMPORT LICENSED_CSV', 'IMPORT OAKLAWN_SAVED_HTML'})
            pages = [da.query_results('imports', {'track': 'OP'}, limit=3, offset=o)[0] for o in (0, 3, 6)]
            self.assertEqual(sorted(r['horse'] for p in pages for r in p), sorted(r['horse'] for r in found))
            winner = da.query_results('imports', {'horse': 'Page Winner'})[0]
            self.assertEqual((winner[0]['finish_position'], winner[0]['won']), (1, 1))
            client = studio.app.test_client()
            self.assertIn('No search yet', client.get('/results').get_data(as_text=True))   # Clear: nothing searched
            body = client.get('/results?source=imports&horse=Page+Winner&search=1').get_data(as_text=True)
            self.assertIn('Page Winner', body)

    def test_saved_results_never_become_trainable(self):
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM races WHERE training_eligible <> 0').fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM results WHERE verification_status <> 'UNVERIFIED'").fetchone()[0], 0)
            with self.assertRaises(sqlite3.IntegrityError):              # the schema itself refuses it
                c.execute('INSERT INTO races (card_id, race_key, track, race_date, race_number, training_eligible, '
                          "training_block_reasons) VALUES (1, 'x', 'OP', ?, 9, 1, '[]')", (DAY,))
        gate = (ROOT / 'models' / 'training_gate.py').read_text(encoding='utf-8')
        self.assertNotIn('unified_import', gate)                         # the training gate never reads the import store


class OlderStoreTests(S4Case):
    def test_v3_and_v4_stores_read_as_before_and_are_never_upgraded(self):
        for version in (3, 4):
            store = ui.ImportStore(self.dir.parent / f'v{version}')
            with patch.object(ui, 'SCHEMA_VERSION', version):
                job = store.preview(card_csv(), 'card.csv')
                store.save(job['job_id'], {})
            digest, current = sha(store.path), store.current_entry_ids()
            with self.assertRaisesRegex(ui.DestinationUnavailable, f'schema v{version}'):
                store.preview(results_csv(), 'r.csv')
            self.assertEqual(store.legacy_destination()[0], False)
            self.assertEqual((sha(store.path), store.current_entry_ids(), store.schema_version()), (digest, current, version))
            self.assertEqual(len(store.search_entries('Synthetic Alpha')), 1)


# --- the Studio: the existing Import files workflow; the older routes stay unable to write ------------------------------
class StudioTests(S4Case):
    def setUp(self):
        super().setUp()
        self.client = studio.app.test_client()

    def token(self):
        return re.search(r'name="_csrf" value="([^"]+)"', self.client.get('/collector').get_data(as_text=True)).group(1)

    def upload(self, data, name, race_date='', token=None):
        return self.client.post('/collector/racing-form/preview', data={'_csrf': token or self.token(), 'race_date': race_date,
                                'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')

    def test_the_older_routes_still_write_nothing(self):
        token = self.token()
        r = self.client.post('/collector/import-csv', data={'_csrf': token, 'file': (io.BytesIO(results_csv()), 'r.csv')},
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 404)
        r = self.client.post('/collector/import-html', data={'_csrf': token, 'race_date': DAY,
                             'file': (io.BytesIO(SAVED_HTML.encode()), 's.html')}, content_type='multipart/form-data')
        self.assertEqual(r.status_code, 404)
        self.assertFalse(self.store.dir.exists())                        # nor do they create the development store

    def test_no_store_the_upload_is_refused_and_the_date_kept(self):
        page_ = self.client.get('/collector').get_data(as_text=True)
        self.assertNotIn('name="race_date"', page_)
        r = self.upload(SAVED_HTML.encode(), 'saved.html', race_date=DAY)
        self.assertEqual(r.status_code, 422)
        body = r.get_data(as_text=True)
        self.assertIn('Upload not accepted', body)
        self.assertIn('no development import store exists', body)
        self.assertIn(f'value="{DAY}"', body)
        self.assertFalse(self.store.dir.exists())
        self.assertEqual(self.client.post('/collector/racing-form/preview', data={'_csrf': 'wrong'}).status_code, 400)

    def test_upload_review_refusal_and_save(self):
        with closing(self.store.connect()):
            pass
        r = self.upload(SAVED_HTML.encode(), 'saved.html', race_date=DAY)
        self.assertEqual(r.status_code, 302)
        job_url = r.headers['Location']
        body = self.client.get(job_url).get_data(as_text=True)
        self.assertIn('A results file: unverified, development only', body)
        self.assertIn('REVIEWER (REQUIRED FOR RESULTS FILES)', body)
        token = self.token()
        refused = self.client.post(job_url + '/save', data={'_csrf': token, 'reviewer': '', 'entry-0-0-jockey_name': 'Kept J'})
        self.assertEqual(refused.status_code, 422)
        page_ = refused.get_data(as_text=True)
        self.assertIn('enter your name as reviewer', page_)
        self.assertIn('Kept J', page_)                                   # the typed correction is kept
        done = self.client.post(job_url + '/save', data={'_csrf': token, 'reviewer': 'Reviewer One',
                                                          'entry-0-0-jockey_name': 'Kept J'})
        self.assertEqual(done.status_code, 302)
        job_id = int(job_url.rstrip('/').rsplit('/', 1)[1])
        self.assertEqual(self.store.job(job_id)['status'], 'SAVED')
        self.assertEqual(len(list((self.store.dir / 'backups').glob('*.sqlite3'))), 1)
        csv_upload = self.upload(results_csv(), 'results.csv')
        self.assertEqual(csv_upload.status_code, 302)
        self.assertIn('LICENSED CSV', self.client.get(csv_upload.headers['Location']).get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
