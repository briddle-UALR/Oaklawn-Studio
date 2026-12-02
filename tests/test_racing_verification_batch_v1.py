import io
import sqlite3
import stat
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
import racing_verification_batch_v1 as vb
import racing_verification_v1 as rv
from test_racing_verification_v1 import RUNNERS, KEY, Base, chart_csv, seed_results

KEY2 = 'OP:2025-12-28:5'
RUNNERS2 = [('Alpha', 'STARTER', 1, 0), ('Bravo', 'STARTER', 2, 0), ('Charlie', 'NON_RUNNER', None, None)]


def make_zip(members: dict, *, symlink: str = '') -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, 'target')
    return out.getvalue()


class BatchTests(Base):
    def setUp(self):
        super().setUp()
        with self.conn() as c:
            seed_results(c, RUNNERS2, race=5)
        self.snapshot = self.archive_snapshot()

    def batch(self, uploads, who='Reviewer'):
        with self.conn() as c:
            return vb.process_batch(c, uploads, source_type='EQUIBASE_CHART', description='Equibase charts saved by hand',
                                    uploaded_by=who, root=self.dir, store=self.dir / 'store')

    def outcomes(self, report):
        return {r['filename']: r['outcome'] for r in report['files']}

    def test_multiple_charts_match_and_nothing_is_approved(self):
        report = self.batch([('r4.csv', chart_csv()), ('r5.csv', chart_csv(RUNNERS2, race=5))])
        self.assertEqual(self.outcomes(report), {'r4.csv': 'MATCHED', 'r5.csv': 'MATCHED'})
        with self.conn() as c:
            self.assertEqual({rv.current_status(c, k) for k in (KEY, KEY2)}, {'MATCHED_PENDING_APPROVAL'})
            self.assertEqual(rv.approved_race_keys(c), set())

    def test_zip_upload_and_duplicates(self):
        z = make_zip({'charts/r4.csv': chart_csv(), 'charts/r5.csv': chart_csv(RUNNERS2, race=5), 'readme.txt': b'hi'})
        report = self.batch([('charts.zip', z), ('again.csv', chart_csv())])
        out = self.outcomes(report)
        self.assertEqual((out['r4.csv'], out['r5.csv'], out['again.csv'], out['readme.txt']),
                         ('MATCHED', 'MATCHED', 'DUPLICATE_IN_BATCH', 'REJECTED'))
        self.assertEqual(next(r for r in report['files'] if r['filename'] == 'r4.csv')['container'], 'charts.zip')
        later = self.batch([('r4-copy.csv', chart_csv())])
        self.assertEqual(self.outcomes(later), {'r4-copy.csv': 'DUPLICATE_ALREADY_UPLOADED'})

    def test_bad_file_does_not_undo_the_others(self):
        report = self.batch([('fake.pdf', b'<html>not a pdf</html>'), ('bad.csv', b'race_date\n2025-12-28\n'),
                             ('notes.docx', b'x'), ('empty.csv', b''), ('r4.csv', chart_csv())])
        out = self.outcomes(report)
        self.assertEqual(out['r4.csv'], 'MATCHED')
        self.assertTrue(all(out[f] == 'REJECTED' for f in ('fake.pdf', 'bad.csv', 'notes.docx', 'empty.csv')))
        with self.conn() as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM verification_sources').fetchone()[0], 1)
            self.assertEqual(c.execute('SELECT COUNT(*) FROM verification_batch_files').fetchone()[0], 5)

    def test_conflicts_dead_heats_and_non_runners(self):
        wrong = [('Synthetic Runner 11', 'STARTER', 1, 0), ('Synthetic Runner 18', 'STARTER', 2, 0), ('Synthetic Runner 20', 'STARTER', 3, 0),
                 ('Synthetic Runner 27', 'STARTER', 4, 0), ('Synthetic Runner 03', 'STARTER', 5, 0), ('Synthetic Runner 12', 'STARTER', 6, 0)]
        report = self.batch([('wrong.csv', chart_csv(wrong)), ('r5.csv', chart_csv(RUNNERS2, race=5, dead_heat_column=False))])
        self.assertEqual(self.outcomes(report), {'wrong.csv': 'CONFLICT', 'r5.csv': 'MATCHED'})
        types = {d['type'] for r in report['files'] for race in r['races'] for d in race['differences']}
        self.assertEqual(types, {'DEAD_HEAT_MISMATCH', 'FINISH_MISMATCH', 'SCRATCH_MISMATCH'})

    def test_unsafe_zips_are_refused(self):
        bomb = make_zip({'huge.csv': b'0' * (vb.MAX_FILE_BYTES + 10)})
        cases = {
            'traversal.zip': make_zip({'../evil.csv': chart_csv()}),
            'absolute.zip': make_zip({'/etc/evil.csv': chart_csv()}),
            'nested.zip': make_zip({'inner.zip': make_zip({'r4.csv': chart_csv()})}),
            'link.zip': make_zip({}, symlink='link.csv'),
            'bomb.zip': bomb,
            'broken.zip': b'PK\x03\x04 this is not really a zip',
        }
        report = self.batch(list(cases.items()) + [('r4.csv', chart_csv())])
        out = self.outcomes(report)
        for name in cases:
            self.assertEqual(out[name], 'REJECTED', name)
        self.assertEqual(out['r4.csv'], 'MATCHED')
        self.assertFalse(any(p.name == 'evil.csv' for p in self.dir.rglob('*')))


    def test_bulk_approval_needs_reviewer_and_confirmation(self):
        self.batch([('r4.csv', chart_csv()), ('wrong5.csv', chart_csv([('Alpha', 'STARTER', 2, 0), ('Bravo', 'STARTER', 1, 0), RUNNERS2[2]], race=5))])
        with self.conn() as c:
            for kwargs in ({'reviewer': 'Reviewer', 'confirmed': False}, {'reviewer': ' ', 'confirmed': True}):
                with self.assertRaises(rv.ChartRefused):
                    vb.bulk_approve(c, [KEY], kwargs['reviewer'], confirmed=kwargs['confirmed'])
            result = vb.bulk_approve(c, [KEY, KEY2, 'OP:2025-01-01:1'], 'Reviewer', confirmed=True)
            self.assertEqual(result['approved'], [KEY])
            self.assertEqual({s['race_key'] for s in result['skipped']}, {KEY2, 'OP:2025-01-01:1'})
            self.assertEqual(rv.approved_race_keys(c), {KEY})
            self.assertEqual(c.execute("SELECT actor FROM verification_events WHERE event='APPROVED'").fetchone()[0], 'Reviewer')

    def test_reports(self):
        report = self.batch([('r4.csv', chart_csv()), ('dup.csv', chart_csv())])
        with self.conn() as c:
            rows = vb.batch_rows(c, report['batch_id'])
            full = {r['race_key']: r for r in vb.verification_report(c)}
            self.assertEqual(vb.recent_batches(c)[0]['batch_id'], report['batch_id'])
        self.assertEqual([r['outcome'] for r in rows], ['MATCHED', 'DUPLICATE_IN_BATCH'])
        self.assertEqual((full[KEY]['status'], full[KEY]['latest_outcome'], full[KEY2]['status']),
                         ('MATCHED_PENDING_APPROVAL', 'MATCH', 'UNVERIFIED'))
        self.assertTrue(vb.csv_text(vb.REPORT_FIELDS, list(full.values())).startswith('race_key,race_date'))

    def test_batch_requires_provenance(self):
        with self.conn() as c, self.assertRaises(vb.BatchRefused):
            vb.process_batch(c, [('r4.csv', chart_csv())], source_type='EQUIBASE_CHART', description='', uploaded_by='R')


if __name__ == '__main__':
    unittest.main()
