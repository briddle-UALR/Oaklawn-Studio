"""scrapers/horse_results.py: licensed-CSV and saved-HTML imports (offline only), and CLI."""
import csv
import io
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scrapers import horse_results as hr

CSV_HEADER = 'race_date,track,race_number,horse,finish_position,jockey\n'
GOOD_CSV = CSV_HEADER + ('2099-01-01,op,1,Alpha Star,1,J One\n'
                         '2099-01-01,op,1,Beta Run,2,J Two\n'
                         '2099-01-01,op,2,Synthetic Runner 14,1,\n'
                         '2099-01-01,op,2,Delta Dawn,3,\n')

SAVED_HTML = """<html><body>
<h3>Race 1</h3>
<h4>Maiden Special Weight</h4>
<ul><li>Distance: 6 Furlongs</li><li>Surface: Dirt</li></ul>
<table><tr><th>Results</th><th>Win</th><th>Place</th><th>Show</th></tr>
<tr><td>3</td><td>Lead Horse</td><td>A Jockey</td></tr>
<tr><td>5</td><td>Second Horse</td><td>B Jockey</td></tr>
<tr><td>1</td><td>Third Horse</td><td>C Jockey</td></tr></table>
<p>Trainer Some Trainer</p>
<h5>Also Rans</h5><ul><li>2 - Fourth Horse</li><li>3 - Lead Horse</li></ul>
<h3>Race 2</h3>
<ul><li>Distance: 1 1/16 Miles</li></ul>
<p>No results table for this race.</p>
</body></html>"""


def rows(db):
    with closing(sqlite3.connect(db)) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute('SELECT * FROM imported_horse_results ORDER BY race_number, won DESC, horse')]


class CsvImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.db = str(self.d / 'results.sqlite')

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text):
        p = self.d / 'in.csv'
        p.write_text(text, encoding='utf-8')
        return str(p)

    def test_imports_valid_races_and_derives_winner(self):
        self.assertEqual(hr.import_licensed_csv(self.write(GOOD_CSV), self.db), 4)
        got = rows(self.db)
        self.assertEqual({r['track'] for r in got}, {'OP'})
        self.assertEqual([r['horse'] for r in got if r['won']], ['Alpha Star', 'Synthetic Runner 14'])
        self.assertEqual({r['source'] for r in got}, {'licensed_csv'})
        self.assertEqual(hr.diagnostics(self.db)['invalid_races'], 0)

    def test_reimport_updates_instead_of_duplicating(self):
        path = self.write(GOOD_CSV)
        hr.import_licensed_csv(path, self.db)
        hr.import_licensed_csv(path, self.db)
        self.assertEqual(len(rows(self.db)), 4)

    def test_rejects_race_without_exactly_one_winner(self):
        bad = CSV_HEADER + '2099-01-01,OP,1,Alpha,1,\n2099-01-01,OP,1,Beta,1,\n'
        with self.assertRaisesRegex(ValueError, 'invalid race groups'):
            hr.import_licensed_csv(self.write(bad), self.db)
        self.assertFalse(Path(self.db).exists())

    def test_rejects_single_runner_race(self):
        with self.assertRaisesRegex(ValueError, 'invalid race groups'):
            hr.import_licensed_csv(self.write(CSV_HEADER + '2099-01-01,OP,1,Alone,1,\n'), self.db)

    def test_rejects_missing_columns(self):
        with self.assertRaisesRegex(ValueError, 'CSV needs columns'):
            hr.import_licensed_csv(self.write('race_date,horse\n2099-01-01,X\n'), self.db)
        with self.assertRaisesRegex(ValueError, 'won or finish_position'):
            hr.import_licensed_csv(self.write('race_date,track,race_number,horse\n2099-01-01,OP,1,X\n'), self.db)

    def test_export_round_trip(self):
        hr.import_licensed_csv(self.write(GOOD_CSV), self.db)
        out = self.d / 'out' / 'export.csv'
        self.assertEqual(hr.export_results(self.db, str(out)), 4)
        with out.open(encoding='utf-8-sig', newline='') as f:
            exported = list(csv.DictReader(f))
        self.assertNotIn('imported_at', exported[0])
        self.assertEqual(len(exported), 4)


class SavedHtmlTests(unittest.TestCase):
    def test_parses_top_three_and_also_rans_without_inventing_positions(self):
        with redirect_stderr(io.StringIO()) as err:
            got = hr.parse_oaklawn_html(SAVED_HTML, '2099-01-01', 'local-file://x.html')
        self.assertIn('skipped race 2', err.getvalue())  # no results table -> no winner -> not imported
        self.assertEqual({r.race_number for r in got}, {1})
        by_horse = {r.horse: r for r in got}
        self.assertEqual(list(by_horse), ['Lead Horse', 'Second Horse', 'Third Horse', 'Fourth Horse'])
        w = by_horse['Lead Horse']
        self.assertEqual((w.won, w.finish_position, w.program_number, w.jockey, w.trainer),
                         (1, 1, '3', 'A Jockey', 'Some Trainer'))
        self.assertEqual((w.distance_furlongs, w.surface, w.race_class), (6.0, 'Dirt', 'Maiden Special Weight'))
        self.assertIsNone(by_horse['Second Horse'].trainer)  # trainer belongs to the winner only
        also = by_horse['Fourth Horse']
        self.assertEqual((also.finish_position, also.won, also.jockey), (None, 0, None))

    def test_save_results_is_idempotent(self):
        with tempfile.TemporaryDirectory() as t, redirect_stderr(io.StringIO()):
            db = str(Path(t) / 'r.sqlite')
            items = hr.parse_oaklawn_html(SAVED_HTML, '2099-01-01', 'local-file://x.html')
            self.assertEqual(hr.save_results(items, db), 4)
            hr.save_results(items, db)
            self.assertEqual(len(rows(db)), 4)

    def test_page_without_races_returns_nothing(self):
        self.assertEqual(hr.parse_oaklawn_html('<html><h1>Results</h1></html>', '2099-01-01', 'u'), [])
        if not (ROOT / 'automation' / 'v1_phase2a' / 'protected_sha256_after.txt').is_file():
            self.skipTest('saving inside the project needs the private protected-originals list; without it the write guard refuses (by design)')
        self.assertEqual(hr.save_results([], 'unused.sqlite'), 0)

    def test_distance_conversion(self):
        self.assertEqual(hr.distance_to_furlongs('1 1/16 Miles'), 8.5)
        self.assertEqual(hr.distance_to_furlongs('5 1/2 Furlongs'), 5.5)
        self.assertIsNone(hr.distance_to_furlongs('about a mile'))


def race_page(cells: str, also_rans: str = '') -> str:
    return (f'<h3>Race 1</h3><table><tr><th>Results</th><th>Win</th><th>Place</th><th>Show</th></tr>{cells}</table>'
            f'<h5>Also Rans</h5><ul>{also_rans}</ul>')


class KnownParserBugTests(unittest.TestCase):
    """parse_oaklawn_html defects documented 2026-10-27 (docs/PROJECT_CLEANUP_REPORT.md), fixed 2026-10-28
    (docs/V1_PHASE1_REPORT.md): split-cell names starting with Win/Place/Show were dropped, and the
    also-ran pattern held a mis-decoded en dash. These tests lock in the corrected behaviour.

    Impact review: the five saved Oaklawn pages in data/oaklawn_public/results_html use the
    combined-cell layout and contain no en dash, so their parsed rows are unchanged by the fixes.
    """

    def parse(self, html):
        with redirect_stderr(io.StringIO()):
            return hr.parse_oaklawn_html(html, '2099-01-01', 'u')

    def test_combined_cell_layout_keeps_names_starting_with_win(self):
        # Real Oaklawn layout ("Results 1 Synthetic Runner 29 Abel Cedillo"): not affected by the bug.
        got = self.parse(race_page(
            '<tr><td>Results 1 <span>Synthetic Runner 29</span> <span>Abel Cedillo</span></td><td>Win</td></tr>'
            '<tr><td>Results 4 <span>Gun Party</span> <span>B Rider</span></td><td>Place</td></tr>'))
        self.assertEqual([(r.horse, r.finish_position, r.won) for r in got],
                         [('Synthetic Runner 29', 1, 1), ('Gun Party', 2, 0)])

    def test_split_cell_layout_keeps_the_real_winner(self):
        # Formerly pinned the defect: "Winning Colors" was dropped and the runner-up recorded as the winner.
        got = self.parse(race_page('<tr><td>3</td><td>Winning Colors</td><td>A Rider</td></tr>'
                                   '<tr><td>5</td><td>Second Horse</td><td>B Rider</td></tr>'
                                   '<tr><td>1</td><td>Third Horse</td><td>C Rider</td></tr>'))
        self.assertEqual([(r.horse, r.program_number, r.jockey, r.won) for r in got],
                         [('Winning Colors', '3', 'A Rider', 1), ('Second Horse', '5', 'B Rider', 0),
                          ('Third Horse', '1', 'C Rider', 0)])

    def test_split_cell_payout_labels_are_still_not_horses_or_jockeys(self):
        # The guard the fix narrowed: a cell that IS a payout label never becomes a horse or a jockey.
        got = self.parse(race_page('<tr><td>3</td><td>Lead Horse</td><td>A Rider</td></tr>'
                                   '<tr><td>4</td><td>Win</td><td>$5.20</td></tr>'
                                   '<tr><td>5</td><td>Place $4.20</td><td>B Rider</td></tr>'
                                   '<tr><td>6</td><td>Second Horse</td><td>Show</td></tr>'))
        self.assertEqual([(r.horse, r.jockey, r.won) for r in got],
                         [('Lead Horse', 'A Rider', 1), ('Second Horse', None, 0)])

    def test_split_cell_layout_should_keep_win_place_show_names(self):
        got = self.parse(race_page('<tr><td>3</td><td>Winning Colors</td><td>A Rider</td></tr>'
                                   '<tr><td>5</td><td>Showcasing</td><td>B Rider</td></tr>'
                                   '<tr><td>1</td><td>Place Your Bets</td><td>C Rider</td></tr>'))
        self.assertEqual([(r.horse, r.finish_position) for r in got],
                         [('Winning Colors', 1), ('Showcasing', 2), ('Place Your Bets', 3)])

    def test_also_ran_with_en_dash_should_be_listed(self):
        # ALSO_RAN_RE used to hold mojibake (a-circumflex, euro sign, quote) where an en dash was meant.
        got = self.parse(race_page('<tr><td>Results 1 <span>Lead</span> <span>R1</span></td></tr>'
                                   '<tr><td>Results 2 <span>Next</span> <span>R2</span></td></tr>',
                                   '<li>7 – Dash Runner</li>'))
        self.assertIn('Dash Runner', [r.horse for r in got])

    def test_also_ran_with_hyphen_is_listed(self):
        got = self.parse(race_page('<tr><td>Results 1 <span>Lead</span> <span>R1</span></td></tr>'
                                   '<tr><td>Results 2 <span>Next</span> <span>R2</span></td></tr>',
                                   '<li>7 - Hyphen Runner</li>'))
        self.assertIn('Hyphen Runner', [r.horse for r in got])


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                hr.main(list(args))
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue() + err.getvalue()

    def test_offline_cli(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            db, page, csvp = str(d / 'r.sqlite'), d / 'p.html', d / 'in.csv'
            page.write_text(SAVED_HTML, encoding='utf-8')
            csvp.write_text(GOOD_CSV, encoding='utf-8')
            code, text = self.run_cli('--db', db, '--date', '2099-01-01', '--local-html', str(page))
            self.assertEqual((code, 'Saved 4 runners' in text), (0, True))
            code, text = self.run_cli('--db', db, '--import-licensed-csv', str(csvp), '--stats')
            self.assertEqual((code, 'Imported 4 licensed' in text, "'races': 3" in text), (0, True, True))

    def test_no_web_fetch_options(self):
        code, text = self.run_cli('--date', '2099-01-01')
        self.assertEqual(code, 2)
        self.assertIn('--local-html and --date must be used together', text)
        for retired in ('--from-date', '--archive-latest'):
            self.assertEqual(self.run_cli(retired, '1')[0], 2)
        self.assertFalse(hasattr(hr, 'scrape_oaklawn_day'))


if __name__ == '__main__':
    unittest.main()
