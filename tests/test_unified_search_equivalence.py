"""Frontend redesign Step 2: the faster All-sources search must give exactly the results of the previous
implementation. The pre-Step-2 rules are restated here as a reference and compared with the shipped code on
synthetic sources covering the hard cases: same printed name with different registration IDs (from Equibase and from
a source with another name), the same ID listed twice, unnamed runners, same-source duplicates and coupled entries.
Synthetic data only; the source files are checked unchanged."""
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import data_access as da
from test_import_phase2b import digest, make_sources

# The pre-Step-2 slot expression (the name key evaluated twice through CASE) and total rule, kept as the reference.
OLD_SLOT_SQL = (f"CASE WHEN {da._NAME_KEY} IN ('', '(namenotprinted)') THEN '#unnamed#' || source || '#' || "
                "COALESCE(CAST(program_number AS TEXT), '') || '#' || COALESCE(CAST(post_position AS TEXT), '') || '#' || "
                f"COALESCE(CAST(finish_position AS TEXT), '') || '#' || COALESCE(import_entry_id, '') ELSE {da._NAME_KEY} END")


def old_totals(filters):
    """Totals by the pre-Step-2 rule: COUNT(DISTINCT registration_id) per slot over the full union."""
    conn, used = da._unified_connection()
    try:
        where, params = [], []
        for key, op in (("track", "="), ("race_date", ">="), ("to_date", "<=")):
            value = (filters.get(key) or "").strip()
            if value:
                where.append(f'"{"race_date" if key == "to_date" else key}" {op} ?')
                params.append(value.upper() if key == "track" else value)
        horse = (filters.get("horse") or "").strip()                     # the same horse filter as query_all_sources
        if horse:
            where.append('"horse" LIKE ? ESCAPE \'\\\' COLLATE NOCASE')
            params.append('%' + horse.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%')
        with patch.object(da, 'SLOT_SQL', OLD_SLOT_SQL):
            base, base_params = da._unified_rows(used, where, params)
        return tuple(conn.execute(
            f"SELECT SUM(CASE WHEN nreg > 1 THEN nreg + has_null ELSE 1 END), COUNT(DISTINCT race_date || '|' || track || '|' || race_number) "
            f"FROM (SELECT race_date, track, race_number, COUNT(DISTINCT registration_id) AS nreg, MAX(registration_id IS NULL) AS has_null "
            f"FROM ({base}) GROUP BY race_date, track, race_number, slot)", base_params).fetchone())
    finally:
        conn.close()


class Step2EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.paths = make_sources(base)
        with closing(sqlite3.connect(self.paths['equibase'])) as c:
            c.executescript("""INSERT INTO results_races VALUES ('OP5', '2025-04-04', 'OP', 5, 6, 'Dirt');
                INSERT INTO results_entries VALUES
                  ('OP5', 'x1', 'Twin Name', '2', 2, 1, 'J', 'T', 'STARTER', 'REGA'),
                  ('OP5', 'x2', 'Twin  name', '3', 3, 2, 'J', 'T', 'STARTER', 'REGB'),
                  ('OP5', 'x3', 'Same Id Twice', '4', 4, 3, 'J', 'T', 'STARTER', 'REGS'),
                  ('OP5', 'x4', 'Same Id Twice', '4', 4, 3, 'J', 'T', 'STARTER', 'REGS'),
                  ('OP5', 'x5', '', '9', 9, NULL, 'J', 'T', 'NON_RUNNER', NULL),
                  ('OP5', 'x6', '', '10', 10, NULL, 'J', 'T', 'NON_RUNNER', NULL);
                INSERT INTO horse_entry_links VALUES ('results_entries', 'OP5', 'x1', 'LINKED'),
                  ('results_entries', 'OP5', 'x2', 'LINKED'), ('results_entries', 'OP5', 'x3', 'LINKED'),
                  ('results_entries', 'OP5', 'x4', 'LINKED');""")
        with closing(sqlite3.connect(self.paths['imported'])) as c:
            c.executescript("""INSERT INTO imported_horse_results VALUES ('2025-04-04', 'OP', 5, 'Twin Name', '2', 2, 1, 'J', 'T', NULL, NULL),
                  ('2025-04-04', 'OP', 5, 'Listed Twice', '6', 6, 4, 'J', 'T', NULL, NULL), ('2025-04-04', 'OP', 5, 'Listed Twice', '6', 6, 4, 'J', 'T', NULL, NULL),
                  ('2025-04-04', 'OP', 5, '(name not printed)', '11', 11, NULL, 'J', 'T', NULL, NULL);""")
        self.stack.enter_context(patch.dict(da.SOURCES, {
            'equibase': (self.paths['equibase'],) + da.SOURCES['equibase'][1:], 'history': (self.paths['history'],) + da.SOURCES['history'][1:],
            'imported': (self.paths['imported'],) + da.SOURCES['imported'][1:],
            'imports': (base / 'absent.sqlite3',) + da.SOURCES['imports'][1:]}))
        self.before = digest(self.paths)

    def tearDown(self):
        self.assertEqual(digest(self.paths), self.before)                      # read-only

    def enumerate(self, filters, page=2):
        rows, off = [], 0
        while True:
            chunk, total, races = da.query_all_sources(filters, limit=page, offset=off)
            if not chunk:
                return rows, total, races
            rows += chunk
            off += page

    def test_slot_key_matches_the_previous_expression(self):
        names = [None, '', ' ', '(name not printed)', '(Name Not Printed)', 'Twin Name', 'Twin  name', "Synthetic Runner 21",
                 'Synthetic Runner 02 (GB)', 'Synthetic Runner 02', 'A.B. Jones-Smith, Jr', '  padded  ']
        with closing(sqlite3.connect(':memory:')) as c:
            for n in names:
                for src, pgm, post, fin, imp in (('LEGACY_IMPORT', '1', 1, 2, None), ('IMPORT', None, None, None, 7)):
                    sel = ('SELECT {} FROM (SELECT ? AS horse, ? AS source, ? AS program_number, ? AS post_position, '
                           '? AS finish_position, ? AS import_entry_id)')
                    args = (n, src, pgm, post, fin, imp)
                    self.assertEqual(c.execute(sel.format(da.SLOT_SQL), args).fetchone(),
                                     c.execute(sel.format(OLD_SLOT_SQL), args).fetchone(), (n, src))

    def test_totals_and_rows_match_the_previous_rule(self):
        for f in ({}, {'track': 'OP'}, {'race_date': '2025-04-04', 'to_date': '2025-04-04'}, {'horse': 'twin'}, {'horse': 'same'}):
            rows, total, races = self.enumerate(f)
            self.assertEqual((total, races), old_totals(f), f)
            self.assertEqual(len(rows), total, f)

    def test_conflicting_ids_split_and_the_same_id_twice_does_not(self):
        rows, total, _ = self.enumerate({'race_date': '2025-04-04', 'to_date': '2025-04-04'})
        twin = sorted((r['registration_id'] or '', tuple(sorted(s for s, _v in r['sources']))) for r in rows if 'twin' in r['horse'].lower())
        self.assertEqual(twin, [('', ('LEGACY_IMPORT',)), ('REGA', ('EQUIBASE',)), ('REGB', ('EQUIBASE',))])
        same = [r for r in rows if r['horse'] == 'Same Id Twice']
        self.assertEqual(len(same), 1)                                          # one ID: one row, flagged as listed twice
        self.assertIn('listed 2 times in EQUIBASE', same[0]['conflicts'])
        self.assertEqual(len([r for r in rows if not r['horse'] or r['horse'].startswith('(')]), 3)   # unnamed never merge

    def test_a_source_with_another_name_that_carries_ids_is_detected(self):
        # Rows labelled HISTORY that carry their own IDs (the case that showed name-based detection is unsafe).
        part = da.UNIFIED_PARTS['equibase'][2] + (
            " UNION ALL SELECT r.race_date, r.track_code, r.race_number, e.horse, CAST(e.program_number AS TEXT), e.post_position, "
            "e.finish_position, e.jockey, e.trainer, r.distance_furlongs, r.surface, e.runner_status, 'REGZ', 'HISTORY', 'Other', 2, NULL, 'RESULT_RECORD' "
            "FROM eq.results_entries e JOIN eq.results_races r ON r.race_key = e.race_key WHERE e.entry_key = 'x1'")
        with patch.dict(da.UNIFIED_PARTS, {'equibase': ('eq', 'A', part)}):
            conn, used = da._unified_connection()
            try:
                self.assertIn('equibase', da._id_capable_parts(conn, used))
            finally:
                conn.close()
            rows, total, _ = self.enumerate({'horse': 'twin'})
            self.assertEqual(sorted(r['registration_id'] or '' for r in rows), ['', 'REGA', 'REGB', 'REGZ'])
            self.assertEqual(len(rows), total)

    def test_parts_without_ids_are_not_id_capable(self):
        conn, used = da._unified_connection()
        try:
            self.assertEqual(da._id_capable_parts(conn, used), {'equibase'})
        finally:
            conn.close()


if __name__ == '__main__':
    unittest.main()
