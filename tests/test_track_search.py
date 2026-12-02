"""Alias search and combined filters use original database identifiers."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'web'))
import data_access
from track_registry import track_codes, track_name


class TrackSearchTests(unittest.TestCase):
    def test_names_aliases_and_location(self):
        for query in ('Oaklawn', 'oak', 'OAKLAWN', 'OP', 'Oaklawn Racing Casino Resort', 'Hot Springs'):
            self.assertEqual(track_codes(query), ('OP',))
        self.assertEqual(track_codes('churchill'), ('CD',))
        self.assertEqual(track_codes('Arcadia'), ('SA',))
        self.assertEqual(track_name('ZZ_TEST'), 'ZZ_TEST')

    def test_combined_search_filters_and_csv(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / 'fixture.sqlite'
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.executescript("""
                    CREATE TABLE runners (track, race_date, race_number INTEGER, horse, finish_position, document_class);
                    INSERT INTO runners VALUES
                      ('OP','2026-12-04',2,'Example Runner',1,'RESULT_CHART'),
                      ('OP','2026-12-04',2,'Example Runner',NULL,'PRE_RACE_CARD'),
                      ('OP','2026-12-04',1,'Example Runner',1,'RESULT_CHART'),
                      ('OP','2026-12-05',2,'Example Runner',1,'RESULT_CHART'),
                      ('CD','2026-12-04',2,'Example Runner',1,'RESULT_CHART');
                """)
            selected = dict(exact_date='2026-12-04', race_date='2026-12-01', to_date='2026-12-06',
                            race_number='2', horse='Runner', document_class='RESULT_CHART', has_results='yes')
            with patch.dict(data_access.SOURCES, {'fixture': (db, 'runners', 'Fixture')}):
                rows, count = data_access.query_results('fixture', selected | {'track': 'oak'})
                self.assertEqual(count, 1)
                self.assertEqual(rows[0]['track'], 'OP')
                csv, _ = data_access.export_csv('fixture', selected | {'track': 'Oaklawn'})
                self.assertIn('Oaklawn Park', csv)
