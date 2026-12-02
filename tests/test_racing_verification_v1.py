import csv
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import racing_multitrack_v1 as mt
import racing_verification_v1 as rv

KEY = 'OP:2025-12-28:4'
# (horse, status, finish, dead_heat) as stored in the results archive: a dead heat for fourth and one scratch.
RUNNERS = [('Synthetic Runner 11', 'STARTER', 1, 0), ('Synthetic Runner 18', 'STARTER', 2, 0), ('Synthetic Runner 20', 'STARTER', 3, 0),
       ('Synthetic Runner 27', 'STARTER', 4, 1), ('Synthetic Runner 03', 'STARTER', 4, 1), ('Synthetic Runner 12', 'NON_RUNNER', None, None)]
FIELDS = ['race_date', 'track', 'race_number', 'horse', 'program_number', 'runner_status', 'finish_position',
          'is_winner', 'dead_heat', 'jockey', 'trainer', 'odds', 'source_name', 'source_url', 'permission_note']


def chart_csv(rows=RUNNERS, date='2025-12-28', track='OP', race=4, source='Equibase chart', dead_heat_column=True):
    out = io.StringIO()
    fields = FIELDS if dead_heat_column else [f for f in FIELDS if f != 'dead_heat']
    w = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    for i, (horse, status, pos, dh) in enumerate(rows, 1):
        w.writerow({'race_date': date, 'track': track, 'race_number': race, 'horse': horse, 'program_number': i,
                    'runner_status': 'SCRATCHED' if status == 'NON_RUNNER' else status,
                    'finish_position': '' if pos is None else pos, 'dead_heat': '' if dh is None else dh,
                    'source_name': source, 'permission_note': 'saved manually by owner'})
    return out.getvalue().encode('utf-8')


def seed_results(conn, rows=RUNNERS, race=4):
    mt.ensure_schema(conn)
    key = f'OP:2025-12-28:{race}'
    digest = f'source-{race}'
    conn.execute("INSERT INTO results_races (race_key, track_code, race_date, race_number, post_time_local, source_sha256) "
                 "VALUES (?, 'OP', '2025-12-28', ?, '13:55', ?)", (key, race, digest))
    conn.executemany("INSERT INTO results_entries (race_key, entry_key, horse, runner_status, finish_position, "
                     "dead_heat, original_row_json) VALUES (?, ?, ?, ?, ?, ?, '{}')",
                     [(key, rv.entry_key(horse), horse, status, pos, dead_heat)
                      for horse, status, pos, dead_heat in rows])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.db = self.dir / 'a.sqlite3'
        with self.conn() as c:
            seed_results(c)
        self.snapshot = self.archive_snapshot()

    def tearDown(self):
        self.assertEqual(self.archive_snapshot(self.snapshot[0]), self.snapshot, 'original results changed')
        self.tmp.cleanup()

    def conn(self):
        c = sqlite3.connect(self.db)
        return _Conn(c)

    def archive_snapshot(self, original_races=None):
        with closing(sqlite3.connect(self.db)) as c:
            races = c.execute('SELECT * FROM results_races').fetchall()
            entries = c.execute('SELECT * FROM results_entries').fetchall()
        if original_races is not None:
            keys = {row[0] for row in original_races}
            races = [row for row in races if row[0] in keys]
            entries = [row for row in entries if row[0] in keys]
        return sorted(races), sorted(entries)

    def submit(self, data, name='chart.csv', who='Reviewer'):
        with self.conn() as c:
            return rv.submit_chart(c, data, name, source_type='EQUIBASE_CHART', description='Equibase chart saved 2026-10-16',
                                   uploaded_by=who, root=self.dir, store=self.dir / 'store')

    def status(self, key=KEY):
        with self.conn() as c:
            return rv.current_status(c, key)


class _Conn:
    """sqlite3 connection as a context manager that commits and always closes (Windows locks)."""
    def __init__(self, c):
        self.c = c

    def __enter__(self):
        return self.c

    def __exit__(self, exc, *_):
        if exc is None:
            self.c.commit()
        self.c.close()


class VerificationTests(Base):
    def test_unverified_until_a_chart_arrives(self):
        with self.conn() as c:
            s = rv.summary(c)
        self.assertEqual((s['counts']['UNVERIFIED'], s['total'], s['sources']), (1, 1, []))

    def test_matching_chart_then_explicit_approval(self):
        report = self.submit(chart_csv())
        self.assertEqual([r['outcome'] for r in report['races']], ['MATCH'])
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')
        with self.conn() as c:
            with self.assertRaises(rv.ChartRefused):
                rv.approve(c, KEY, 'Reviewer', confirmed=False)
            with self.assertRaises(rv.ChartRefused):
                rv.approve(c, KEY, '  ', confirmed=True)
            rv.approve(c, KEY, 'Reviewer', 'checked', confirmed=True)
            self.assertEqual(rv.approved_race_keys(c), {KEY})
            row = c.execute('SELECT approved_by, approval_sources_json FROM race_verification').fetchone()
        self.assertEqual(row[0], 'Reviewer')
        self.assertEqual(json.loads(row[1]), [report['source_sha256']])
        self.assertTrue((self.dir / 'store').glob('*chart.csv'))

    def test_dead_heat_inferred_from_tied_positions_when_chart_has_no_column(self):
        self.submit(chart_csv(dead_heat_column=False))
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')

    def test_each_kind_of_conflict(self):
        cases = {
            'FINISH_MISMATCH': [('Synthetic Runner 11', 'STARTER', 2, 0), ('Synthetic Runner 18', 'STARTER', 1, 0)] + RUNNERS[2:],
            'SCRATCH_MISMATCH': RUNNERS[:5] + [('Synthetic Runner 12', 'STARTER', 6, 0)],
            'MISSING_FROM_CHART': RUNNERS[:3] + RUNNERS[4:],
            'NOT_IN_ARCHIVE': RUNNERS + [('Extra Horse', 'STARTER', 6, 0)],
            'DEAD_HEAT_MISMATCH': RUNNERS[:3] + [('Synthetic Runner 27', 'STARTER', 4, 0), ('Synthetic Runner 03', 'STARTER', 5, 0)] + RUNNERS[5:],
        }
        for i, (kind, rows) in enumerate(cases.items()):
            with self.subTest(kind):
                report = self.submit(chart_csv(rows), name=f'c{i}.csv')
                race = report['races'][0]
                self.assertEqual(race['outcome'], 'CONFLICT')
                self.assertIn(kind, {d['type'] for d in race['differences']})
                self.assertEqual(self.status(), 'CONFLICT')

    def test_conflict_revokes_approval_and_is_audited(self):
        self.submit(chart_csv())
        with self.conn() as c:
            rv.approve(c, KEY, 'Reviewer', confirmed=True)
        self.submit(chart_csv([('Synthetic Runner 11', 'STARTER', 2, 0), ('Synthetic Runner 18', 'STARTER', 1, 0)] + RUNNERS[2:]), name='b.csv')
        self.assertEqual(self.status(), 'CONFLICT')
        with self.conn() as c:
            events = [e['event'] for e in rv.summary(c)['events']]
            with self.assertRaises(rv.ChartRefused):
                rv.approve(c, KEY, 'Reviewer', confirmed=True)
        self.assertEqual(events[:3], ['COMPARED_CONFLICT', 'CHART_UPLOADED', 'APPROVED'])

    def test_duplicate_upload_stores_once(self):
        data = chart_csv()
        self.submit(data)
        again = self.submit(data)
        self.assertTrue(again['duplicate_upload'])
        with self.conn() as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM verification_sources').fetchone()[0], 1)
            self.assertEqual(c.execute('SELECT COUNT(*) FROM verification_chart_rows').fetchone()[0], len(RUNNERS))
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')

    def test_top_three_excerpt_is_incomplete_not_matched(self):
        report = self.submit(chart_csv(RUNNERS[:3]))
        self.assertEqual(report['races'][0]['outcome'], 'INCOMPLETE')
        self.assertEqual(self.status(), 'UNVERIFIED')

    def test_chart_race_missing_from_archive_is_reported(self):
        report = self.submit(chart_csv(date='2025-12-29'))
        self.assertEqual(report['races'][0]['outcome'], 'NOT_IN_ARCHIVE')
        with self.conn() as c:
            self.assertEqual(rv.summary(c)['not_in_archive'], ['OP:2025-12-29:4'])

    def test_reject_and_reopen(self):
        self.submit(chart_csv())
        with self.conn() as c:
            with self.assertRaises(rv.ChartRefused):
                rv.reject(c, KEY, 'Reviewer', '')
            rv.reject(c, KEY, 'Reviewer', 'wrong card')
        self.assertEqual(self.status(), 'REJECTED')
        self.submit(chart_csv(), name='again.csv')
        self.assertEqual(self.status(), 'REJECTED')      # a new chart never overrides a person's rejection
        with self.conn() as c:
            rv.reopen(c, KEY, 'Reviewer', 'mistake')
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')

    def test_refused_inputs(self):
        bad = {
            'unknown track': chart_csv(track='ZZZ'),
            'starter without place': chart_csv([('A', 'STARTER', None, None)]),
        }
        for label, data in bad.items():
            with self.subTest(label), self.assertRaises(rv.ChartRefused):
                self.submit(data)
        with self.assertRaises(rv.ChartRefused):
            self.submit(b'{}', name='x.json')
        with self.assertRaises(rv.ChartRefused):
            self.submit(b'x', name='x.docx')
        with self.conn() as c, self.assertRaises(rv.ChartRefused):
            rv.submit_chart(c, chart_csv(), 'c.csv', source_type='EQUIBASE_CHART', description='', uploaded_by='R',
                            root=self.dir, store=self.dir / 'store')

    def test_archived_document_cannot_verify_itself(self):
        page = chart_csv()
        with self.conn() as c:
            c.execute('UPDATE results_races SET source_sha256=?', (hashlib.sha256(page).hexdigest(),))
        self.snapshot = self.archive_snapshot()
        with self.assertRaises(rv.ChartRefused):
            self.submit(page, name='x.html')

    def test_json_chart(self):
        rows = list(csv.DictReader(io.StringIO(chart_csv().decode())))
        self.submit(json.dumps({'rows': rows}).encode(), name='chart.json')
        self.assertEqual(self.status(), 'MATCHED_PENDING_APPROVAL')


class MultiTrackTests(Base):
    ROWS = [('Alpha', 'STARTER', 1, 0), ('Bravo (IRE)', 'STARTER', 2, 0), ('Charlie', 'NON_RUNNER', None, None)]

    def results(self, track='Churchill Downs', date='2025-11-29', race=7, extra=None, rows=ROWS):
        text = chart_csv(rows, date=date, track=track, race=race, source='Licensed provider').decode()
        if extra:
            lines = text.splitlines()
            lines[0] += ',foaling_year,sex,registration_id'
            lines[1:] = [l + ',' + e for l, e in zip(lines[1:], extra)]
            text = '\n'.join(lines) + '\n'
        return text.encode()

    def run_import(self, data, name='r.csv'):
        with self.conn() as c:
            return mt.import_results(c, data, name, store=self.dir / 'results', root=self.dir)

    def test_tracks_and_local_dates(self):
        self.assertEqual([mt.normalize_track(x) for x in ('Churchill-Downs', 'keeneland', 'Fair Grounds', 'rp')],
                         ['CD', 'KEE', 'FG', 'RP'])
        with self.assertRaises(ValueError):
            mt.normalize_track('Nowhere Downs')
        # 00:20 UK on 26 April: 18:20 in Arkansas, 19:20 in Kentucky, both on the 25th.
        # 05:30 UK: still the 25th in California, already the 26th nowhere in the US.

    def test_import_duplicate_and_conflict(self):
        report = self.run_import(self.results())
        self.assertEqual(report['new_races'], ['CD:2025-11-29:7'])
        self.assertEqual(self.run_import(self.results(), name='same.csv')['duplicates'], ['CD:2025-11-29:7'])
        swapped = self.results(rows=[('Alpha', 'STARTER', 2, 0), ('Bravo (IRE)', 'STARTER', 1, 0), self.ROWS[2]])
        self.assertTrue(self.run_import(swapped, name='other.csv')['conflicts'])
        with self.conn() as c:
            self.assertEqual(c.execute("SELECT finish_position FROM results_entries WHERE horse='Alpha'").fetchone(), (1,))
            self.assertEqual(rv.statuses(c)['CD:2025-11-29:7'], 'UNVERIFIED')


    def test_imported_race_can_be_verified(self):
        self.run_import(self.results())
        self.submit(self.results().replace(b'Licensed provider', b'Equibase chart'), name='chart.csv')
        self.assertEqual(self.status('CD:2025-11-29:7'), 'MATCHED_PENDING_APPROVAL')

    def test_horses_never_merged_by_name_alone(self):
        self.run_import(self.results(extra=['2021,G,', '2020,M,', ',,']))
        self.run_import(self.results(track='KEE', date='2026-04-10', race=3, extra=['2021,G,', '2019,M,', ',,']), name='k.csv')
        with self.conn() as c:
            links = {(r[0].split(':')[0], r[1]): (r[2], r[3]) for r in c.execute(
                "SELECT race_key, entry_key, horse_id, status FROM horse_entry_links WHERE source_table='results_entries'")}
            # Alpha: same name, year and sex at two tracks -> one horse.
            self.assertEqual(links[('CD', 'alpha|')][0], links[('KEE', 'alpha|')][0])
            self.assertIsNotNone(links[('CD', 'alpha|')][0])
            # Bravo (IRE): same name, different foaling year -> two horses.
            self.assertNotEqual(links[('CD', 'bravo|IRE')][0], links[('KEE', 'bravo|IRE')][0])
            # Charlie: name only -> never linked; the second sighting is at most a CANDIDATE.
            self.assertEqual({links[('CD', 'charlie|')], links[('KEE', 'charlie|')]}, {(None, 'UNRESOLVED')})

    def test_registration_id_wins_and_disagreement_is_not_merged(self):
        with self.conn() as c:
            mt.ensure_schema(c)
            a = mt.resolve_horse(c, 'Alpha', registration_id='JC1')
            self.assertEqual(mt.resolve_horse(c, 'Alpha', registration_id='JC1')[:2], (a[0], 'LINKED'))
            b = mt.resolve_horse(c, 'Alpha', foaling_year=2020, sex='G', registration_id='JC2')
            self.assertNotEqual(a[0], b[0])
            self.assertEqual(mt.resolve_horse(c, 'Alpha')[1], 'CANDIDATE')
            self.assertEqual(mt.resolve_horse(c, 'Beta', registration_id='JC1')[1], 'UNRESOLVED')


    def test_import_refusals(self):
        for bad in (self.results(track='Nowhere'),
                    self.results(rows=[('Alpha', 'STARTER', 1, 0), ('Bravo (IRE)', 'STARTER', 1, 0)]), b'race_date,track\n2025-01-01,OP\n'):
            with self.subTest(bad[:40]), self.assertRaises(mt.ImportRefused):
                self.run_import(bad)


if __name__ == '__main__':
    unittest.main()
