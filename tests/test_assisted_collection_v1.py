import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'web'))
sys.path.insert(0, str(ROOT / 'tests'))
import oaklawn_results_page_evidence_v1 as rp
import racing_verification_v1 as rv
from test_racing_verification_v1 import KEY, seed_results

REAL_DB = ROOT / 'data' / 'oaklawn_public.sqlite3'


class ResultsPageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / 'html').mkdir()
        (self.d / 'html' / '2025-12-28.html').write_text('<html>saved results page</html>', encoding='utf-8')
        self.db = self.d / 'p.sqlite3'
        with closing(sqlite3.connect(self.db)) as c, c:
            seed_results(c)

    def tearDown(self):
        self.tmp.cleanup()

    def labels(self, top3=('Synthetic Runner 11', 'Synthetic Runner 18', 'Synthetic Runner 20'), race=4, extra=()):
        rows = [dict(race_date='2025-12-28', race_number=str(race), horse=h, program_number='', result_status=s,
                     match_status='SOURCE_MATCHED_REVIEW', source_url='https://oaklawn.com/equibase/results/2025-12-28')
                for h, s in zip(top3, ('WIN', 'PLACE', 'SHOW'))]
        rows += [dict(rows[0], horse='Synthetic Runner 12', result_status='SCRATCH'), dict(rows[0], horse='Synthetic Runner 03', result_status='ALSO_RAN')]
        return rows + list(extra)

    def submit(self, labels):
        files, prep = rp.evidence_files(labels, self.d / 'html')
        with closing(sqlite3.connect(self.db)) as c:
            out = rp.summarize(rp.apply(c, files, self.d, store=self.d / 'store'))
            c.commit()
        return out, prep

    def test_agreeing_top_three_is_incomplete_and_never_approves(self):
        out, prep = self.submit(self.labels())
        self.assertEqual((out['outcomes'], prep['races']), ({'INCOMPLETE': 1}, 1))
        with closing(sqlite3.connect(self.db)) as c:
            self.assertEqual(rv.statuses(c)[KEY], 'UNVERIFIED')
            raw = json.loads(c.execute('SELECT original_row_json FROM verification_chart_rows LIMIT 1').fetchone()[0])
        self.assertEqual(raw['source_file'], 'results_html/2025-12-28.html')

    def test_partial_evidence_does_not_remove_race_from_checklist(self):
        import oaklawn_chart_collection_v1 as cc
        self.submit(self.labels())
        with closing(sqlite3.connect(self.db)) as c:
            manifest, checklist = cc.live(c, root=self.d, staging=self.d / 'none')
        m = next(x for x in manifest if x['race_key'] == KEY)
        self.assertEqual((m['acquisition_status'], m['chart_uploaded_for_verification']), ('NEEDED', 'no'))
        self.assertIn('partial evidence', m['notes'])
        self.assertIn(KEY, {f"OP:{r['race_date']}:{r['race_number']}" for r in checklist})

    def test_disagreeing_winner_is_a_conflict(self):
        out, _ = self.submit(self.labels(top3=('Synthetic Runner 18', 'Synthetic Runner 11', 'Synthetic Runner 20')))
        self.assertEqual(out['outcomes'], {'CONFLICT': 1})
        with closing(sqlite3.connect(self.db)) as c:
            self.assertEqual(rv.statuses(c)[KEY], 'CONFLICT')

    def test_unreported_race_is_skipped(self):
        bad = self.labels(race=5, extra=[dict(self.labels()[0], race_number='5', horse='X', result_status='NOT_REPORTED')])
        _, prep = rp.evidence_files(bad, self.d / 'html')
        self.assertEqual((prep['races'], len(prep['skipped'])), (0, 1))


if __name__ == '__main__':
    unittest.main()
