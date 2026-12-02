"""Horse History (Database page) tests on small fixture databases; never opens the real data."""
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
import horse_history as hh
from app import app

PROD_DDL = '''
CREATE TABLE horses (horse_id INTEGER PRIMARY KEY AUTOINCREMENT, registered_name TEXT NOT NULL, name_key TEXT NOT NULL,
  country TEXT NOT NULL DEFAULT '', foaling_year INTEGER, sex TEXT, registration_id TEXT UNIQUE, created_utc TEXT NOT NULL);
CREATE TABLE results_races (race_key TEXT PRIMARY KEY, track_code TEXT NOT NULL, race_date TEXT NOT NULL, race_number INTEGER NOT NULL,
  post_time_local TEXT, distance_furlongs REAL, surface TEXT, source_sha256 TEXT NOT NULL, source_url TEXT);
CREATE TABLE results_entries (race_key TEXT NOT NULL, entry_key TEXT NOT NULL, horse TEXT NOT NULL, horse_id INTEGER,
  runner_status TEXT NOT NULL, finish_position INTEGER, dead_heat INTEGER, program_number TEXT, post_position TEXT, jockey TEXT,
  trainer TEXT, odds_raw TEXT, country TEXT, foaling_year INTEGER, sex TEXT, registration_id TEXT, original_row_json TEXT NOT NULL,
  PRIMARY KEY (race_key, entry_key));
CREATE TABLE equibase_race_details (race_key TEXT PRIMARY KEY, breed TEXT, card_id TEXT, race_type TEXT, purse TEXT,
  age_restrictions TEXT, distance_raw TEXT, distance_unit TEXT, about_distance TEXT, distance_furlongs REAL, course_id TEXT,
  course_desc TEXT, surface TEXT, post_time_raw TEXT, race_text TEXT, result_track_condition TEXT, result_weather TEXT,
  result_start_desc TEXT, result_fractions TEXT, result_win_time TEXT, result_pace_json TEXT, result_class_rating TEXT,
  result_footnotes TEXT, source_archive TEXT NOT NULL, source_member TEXT NOT NULL, source_sha256 TEXT NOT NULL);
CREATE TABLE pp_races (race_key TEXT PRIMARY KEY, card_key TEXT NOT NULL, race_date TEXT NOT NULL, race_number INTEGER NOT NULL,
  breed TEXT, course_type TEXT, surface TEXT, distance_id TEXT, distance_unit TEXT, distance_published TEXT, race_type TEXT,
  age_restriction TEXT, sex_restriction TEXT, conditions TEXT, purse_usd TEXT, max_claim_price TEXT, grade TEXT, race_name TEXT,
  number_of_runners TEXT, post_time_raw TEXT);
CREATE TABLE pp_starters (race_key TEXT NOT NULL, program_number TEXT NOT NULL, registration_id TEXT, horse_name TEXT NOT NULL,
  foaling_year INTEGER, foaling_area TEXT, sex TEXT, color TEXT, sire TEXT, dam TEXT, post_position TEXT, weight TEXT, equipment TEXT,
  medication TEXT, scratch_indicator TEXT, claim_price TEXT, morning_line_odds TEXT, apprentice_allowance TEXT,
  todays_class_rating TEXT, jockey_id TEXT, jockey TEXT, trainer_id TEXT, trainer TEXT, owner TEXT, summaries_json TEXT,
  PRIMARY KEY (race_key, program_number, horse_name));
CREATE TABLE pp_lines (registration_id TEXT NOT NULL, pp_track TEXT NOT NULL, pp_date TEXT NOT NULL, pp_race_number INTEGER NOT NULL,
  first_seen_as_of TEXT NOT NULL, horse_name TEXT, official_indicator TEXT, breed TEXT, race_type TEXT, course_type TEXT, surface TEXT,
  distance_id TEXT, distance_unit TEXT, track_condition TEXT, number_of_starters TEXT, purse_usd TEXT, max_claim_price TEXT,
  weight TEXT, odds_raw TEXT, favorite TEXT, post_position TEXT, program_number TEXT, official_finish TEXT, class_rating TEXT,
  pace_figure_1 TEXT, pace_figure_2 TEXT, pace_figure_3 TEXT, speed_figure TEXT, dead_heat TEXT, dq TEXT, claimed TEXT,
  jockey_id TEXT, trainer_id TEXT, equipment TEXT, medication TEXT, short_comment TEXT, detail_json TEXT,
  content_sha256 TEXT NOT NULL, sightings INTEGER NOT NULL DEFAULT 1, conflicts INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (registration_id, pp_track, pp_date, pp_race_number));
CREATE TABLE pp_workouts (registration_id TEXT NOT NULL, work_track TEXT NOT NULL, work_date TEXT NOT NULL, distance_id TEXT NOT NULL,
  timing_raw TEXT NOT NULL, first_seen_as_of TEXT NOT NULL, course_type TEXT, track_condition TEXT, gate TEXT, workout_type TEXT,
  ranking TEXT, ranking_group TEXT, PRIMARY KEY (registration_id, work_track, work_date, distance_id, timing_raw));
'''
WORKOUT_DDL = '''CREATE TABLE workouts(registration_id TEXT NOT NULL, work_track TEXT NOT NULL, work_date TEXT NOT NULL,
  distance_id TEXT NOT NULL, timing_raw TEXT NOT NULL, timing_status TEXT, country TEXT, distance_unit TEXT, distance_published TEXT,
  about_distance TEXT, course_type TEXT, course_type_desc TEXT, surface TEXT, track_condition TEXT, dog_indicator TEXT, rider_type TEXT,
  comment TEXT, gate TEXT, workout_type TEXT, quality_indicator TEXT, ranking TEXT, ranking_group TEXT, first_seen_as_of TEXT NOT NULL,
  first_seen_member TEXT, first_seen_card_sha256 TEXT, sightings INTEGER DEFAULT 1,
  PRIMARY KEY(registration_id, work_track, work_date, distance_id, timing_raw));'''
AUDIT_DDL = '''CREATE TABLE workout_times(registration_id TEXT, work_track TEXT, work_date TEXT, distance_id TEXT, timing_raw TEXT,
  distance_unit TEXT, furlongs REAL, decoded_seconds REAL, unit TEXT, method TEXT, category TEXT, sec_per_furlong REAL, reason TEXT,
  PRIMARY KEY(registration_id, work_track, work_date, distance_id, timing_raw));
CREATE TABLE race_times(race_key TEXT PRIMARY KEY, breed TEXT, distance_id TEXT, distance_unit TEXT, furlongs REAL, pp_raw_value TEXT,
  decoded_seconds REAL, unit TEXT, method TEXT, chart_win_time TEXT, category TEXT, sec_per_furlong REAL, reason TEXT);
CREATE TABLE individual_times(source TEXT, key1 TEXT, key2 TEXT, key3 TEXT, key4 TEXT, breed TEXT, distance_id TEXT, distance_unit TEXT,
  furlongs REAL, raw_value TEXT, decoded_seconds REAL, unit TEXT, method TEXT, category TEXT, sec_per_furlong REAL, reason TEXT,
  PRIMARY KEY(source, key1, key2, key3, key4));'''
ENRICH_DDL = '''CREATE TABLE pp_scratch_details(registration_id TEXT, scratch_track TEXT, scratch_date TEXT, race_number TEXT,
  reason_code TEXT, reason TEXT, surface TEXT, distance_id TEXT, race_type TEXT, first_seen_as_of TEXT, source_member TEXT,
  PRIMARY KEY(registration_id, scratch_track, scratch_date, race_number));'''
HIST_DDL = '''CREATE TABLE stakes_results(result_id INTEGER PRIMARY KEY AUTOINCREMENT, race_name TEXT, race_name_key TEXT, track_code TEXT,
  track_name_raw TEXT, track_basis TEXT, race_year INTEGER, division INTEGER, race_date TEXT, finish_position INTEGER, horse_name TEXT,
  horse_name_key TEXT, age_raw TEXT, jockey TEXT, trainer TEXT, owner TEXT, distance_raw TEXT, distance_furlongs REAL, surface_raw TEXT,
  final_time_raw TEXT, grade_raw TEXT, purse_raw TEXT, starters_raw TEXT, division_basis TEXT, first_doc_id INTEGER, row_json TEXT,
  safe_known_after TEXT, verification_status TEXT DEFAULT 'UNVERIFIED', training_approved INTEGER DEFAULT 0, created_utc TEXT);
CREATE TABLE horse_candidates(result_id INTEGER, candidate_db TEXT, horse_id TEXT, registration_id TEXT, foaling_year INTEGER,
  match_basis TEXT, status TEXT DEFAULT 'UNRESOLVED', PRIMARY KEY(result_id, candidate_db, horse_id));'''


def chart_json(**kw):
    base = {'breed': 'TB', 'source_file': 'op20230101tch.xml', 'source_sha256': 'ab' * 32, 'source_name': 'EQUIBASE_COMPLIMENTARY_DATASET',
            'scratch_reason': '', 'dq_flag': '0', 'speed_rating': '', 'weight': '', 'owner': '', 'comment': '', 'points_of_call': ''}
    base.update(kw)
    return json.dumps(base)


def build_fixture(folder: Path) -> dict:
    paths = {'production': folder / 'prod.sqlite3', 'workouts': folder / 'workouts.sqlite3', 'time_audit': folder / 'audit.sqlite3',
             'enrichment': folder / 'enrich.sqlite3', 'historical': folder / 'hist.sqlite3'}
    with closing(sqlite3.connect(paths['production'])) as c, c:
        c.executescript(PROD_DDL)
        horses = [('Test Runner', 'test runner', 2019, 'F', 'T001'), ('Twin Name', 'twin name', 2018, 'G', 'T002'),
                  ('Twin Name', 'twin name', 2020, 'C', 'T003')]
        c.executemany("INSERT INTO horses (registered_name, name_key, foaling_year, sex, registration_id, created_utc) VALUES (?,?,?,?,?,'x')", horses)
        c.executemany("INSERT INTO results_races VALUES (?,?,?,?,NULL,?,?,'s',NULL)", [
            ('OP:2023-01-01:1', 'OP', '2023-01-01', 1, 6.0, 'Dirt'),
            ('OP:2023-02-01:3', 'OP', '2023-02-01', 3, 8.5, 'Dirt'),
            ('CD:2023-05-01:7', 'CD', '2023-05-01', 7, 8.0, 'Turf'),
            ('OP:2023-03-01:2', 'OP', '2023-03-01', 2, 6.0, 'Dirt')])
        c.executemany("INSERT INTO equibase_race_details (race_key, breed, race_type, purse, age_restrictions, course_desc, result_track_condition, result_fractions, result_win_time, result_footnotes, source_archive, source_member, source_sha256) VALUES (?,?,?,?,?,?,?,?,?,?,'a','m','s')", [
            ('OP:2023-01-01:1', 'TB', 'Claiming', '34000', '4UF', 'Dirt', 'FT', '21.98 45.76 58.97 0.00 0.00', '72.48', 'TEST RUNNER drew clear.'),
            ('OP:2023-02-01:3', 'TB', 'Allowance', '90000', '3U', 'Dirt', 'SY', '23.10 47.00 1:11.90 0.00 0.00', '104.20', ''),
            ('CD:2023-05-01:7', 'TB', 'Stakes', '200000', '3U', 'Turf', 'FM', '24.00 0.00 0.00 0.00 0.00', '95.10', ''),
            ('OP:2023-03-01:2', 'TB', 'Claiming', '20000', '3U', 'Dirt', 'FT', '22.00 0.00 0.00 0.00 0.00', '71.00', '')])
        calls_win = json.dumps({'1': ['1', '0.5'], '2': ['1', '1.0'], 'FINAL': ['1', '2.5']})
        calls_fifth = json.dumps({'1': ['7', '6.0'], 'FINAL': ['5', '8.3']})
        entries = [
            ('OP:2023-01-01:1', 'test runner|', 'Test Runner', 1, 'STARTER', 1, 0, '2', '2', 'Jane Rider', 'Sam Trainer', '3.40', 2019, 'F', 'T001',
             chart_json(points_of_call=calls_win, speed_rating='81', weight='122', owner='Owner A', comment='drew clear', jockey_key='J1', trainer_key='TR1')),
            ('OP:2023-01-01:1', 'other|', 'Other Horse', None, 'STARTER', 2, 0, '1', '1', 'X', 'Y', '2.00', 2019, 'F', 'Z999', chart_json()),
            ('OP:2023-02-01:3', 'test runner|', 'Test Runner', 1, 'STARTER', 5, 0, '4', '4', 'Bob Jock', 'Sam Trainer', '12.50', 2019, 'F', 'T001',
             chart_json(points_of_call=calls_fifth, weight='120', comment='no factor')),
            ('OP:2023-03-01:2', 'test runner|', 'Test Runner', 1, 'NON_RUNNER', None, None, '', '', '', '', '', 2019, 'F', 'T001', chart_json(scratch_reason='Veterinarian')),
            ('CD:2023-05-01:7', 'twin name|', 'Twin Name', 3, 'STARTER', 4, 0, '6', '6', 'Ann J', 'Tom T', '9.00', 2020, 'C', 'T003', chart_json()),
            ('CD:2023-05-01:7', 'mystery horse|', 'Mystery Horse', None, 'STARTER', 6, 0, '8', '8', 'Q', 'R', '30.00', None, '', None, chart_json()),
        ]
        c.executemany('INSERT INTO results_entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,?)', entries)
        c.execute("INSERT INTO pp_races (race_key, card_key, race_date, race_number, breed, course_type, surface, distance_id, distance_unit, race_type, purse_usd, race_name) VALUES ('OP:2023-01-01:1','OP:2023-01-01','2023-01-01',1,'TB','D','D','600','F','CLM','34000.00','')")
        c.execute("INSERT INTO pp_races (race_key, card_key, race_date, race_number, breed, course_type, surface, distance_id, distance_unit, race_type, purse_usd, race_name, number_of_runners) VALUES ('OP:2023-04-01:5','OP:2023-04-01','2023-04-01',5,'TB','D','D','600','F','CLM','20000.00','',9)")
        starters = [
            ('OP:2023-01-01:1', '2', 'T001', 'Test Runner', 2019, 'KY', 'F', 'B', 'Sire One', 'Dam One', 'J1', 'Jane Rider', 'TR1', 'Sam Trainer', 'Owner A', 'N'),
            ('OP:2023-04-01:5', '3', 'W001', 'Gallop Only', 2021, 'KY', 'C', 'Ch', 'Sire W', 'Dam W', 'J2', 'Pat Pp', 'TR2', 'Lee Pp', 'Owner W', 'N'),
            ('OP:2023-04-01:5', '4', 'T004', 'Alpha', 2020, 'KY', 'G', 'B', 'S', 'D', 'J2', 'Pat Pp', 'TR2', 'Lee Pp', '', 'N'),
            ('OP:2023-01-01:1', '9', 'T004', 'Beta', 2020, 'KY', 'G', 'B', 'S', 'D', 'J2', 'Pat Pp', 'TR2', 'Lee Pp', '', 'Y'),
        ]
        c.executemany('''INSERT INTO pp_starters (race_key, program_number, registration_id, horse_name, foaling_year, foaling_area, sex, color, sire, dam,
                         jockey_id, jockey, trainer_id, trainer, owner, scratch_indicator) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', starters)
        detail = json.dumps({'fractions': [{'Fraction': '1', 'FractionPrint': 'Y', 'Time': '2310'}, {'Fraction': '2', 'FractionPrint': 'Y', 'Time': '4705'},
                                           {'Fraction': 'W', 'FractionPrint': 'Y', 'Time': '11055'}],
                             'points_of_call': [{'PointOfCall': '1', 'PointOfCallPrint': 'Y', 'Position': '3', 'LengthsBehind': '150'},
                                                {'PointOfCall': 'F', 'PointOfCallPrint': 'Y', 'Position': '2', 'LengthsBehind': '125'}],
                             'long_comment': 'stalked, gamely'})
        lines = [
            ('T001', 'RP', '2022-10-14', 6, '2023-01-01', 'Test Runner', 'TB', 'MSW', 'T', 'T', '500', 'F', 'FM', '9', '33000.00', '0', '120', '1930', 'N',
             '2', '2', '2', '72', '440', '440', '440', '680', 'N', 'N', 'N', 'J9', 'TR1', '', 'L', 'gamely', detail),
            ('T001', 'OP', '2023-01-01', 1, '2023-02-01', 'Test Runner', 'TB', 'CLM', 'D', 'D', '600', 'F', 'FT', '8', '34000.00', '0', '122', '340', 'Y',
             '2', '2', '1', '78', '1020', '1020', '1020', '640', 'N', 'N', 'N', 'J1', 'TR1', '', 'L', 'drew clear', '{}'),
        ]
        c.executemany('''INSERT INTO pp_lines (registration_id, pp_track, pp_date, pp_race_number, first_seen_as_of, horse_name, breed, race_type,
            course_type, surface, distance_id, distance_unit, track_condition, number_of_starters, purse_usd, max_claim_price, weight, odds_raw, favorite,
            post_position, program_number, official_finish, class_rating, pace_figure_1, pace_figure_2, pace_figure_3, speed_figure, dead_heat, dq,
            claimed, jockey_id, trainer_id, equipment, medication, short_comment, detail_json, content_sha256)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'h')''', lines)
        c.execute("INSERT INTO pp_starters (race_key, program_number, registration_id, horse_name, jockey_id, jockey, trainer_id, trainer) VALUES ('OP:2023-04-01:5','7','Z000','Rider Map','J9','Nina Nine','TR9','Tia Nine')")
        works = [('T001', 'OP', '2022-12-20', '400', '4998', '2023-01-01'), ('T001', 'OP', '2022-12-10', '500', '10020', '2023-01-01'),
                 ('T001', 'OP', '2022-12-01', '100', '4800', '2023-01-01'), ('T001', 'OP', '2022-11-20', '400', '48049', '2023-01-01'),
                 ('T001', 'OP', '2022-11-10', '400', '0', '2023-01-01'), ('W001', 'OP', '2023-03-01', '400', '4810', '2023-04-01'),
                 ('W002', 'HOU', '2023-03-02', '300', '3720', '2023-04-01')]
        c.executemany("INSERT INTO pp_workouts (registration_id, work_track, work_date, distance_id, timing_raw, first_seen_as_of, course_type, track_condition, workout_type, ranking, ranking_group) VALUES (?,?,?,?,?,?,'D','FT','B','3','20')", works)
    with closing(sqlite3.connect(paths['workouts'])) as c, c:
        c.executescript(WORKOUT_DDL)
        c.executemany("""INSERT INTO workouts (registration_id, work_track, work_date, distance_id, timing_raw, distance_unit, distance_published,
            course_type, course_type_desc, surface, track_condition, workout_type, ranking, ranking_group, first_seen_as_of, first_seen_member,
            first_seen_card_sha256, comment) VALUES (?,?,?,?,?,'F',?, 'D','Dirt','D','FT','B','3','20',?, 'SIMD_TEST.xml', 'cd', ?)""",
                      [(w[0], w[1], w[2], w[3], w[4], f"{int(w[3]) // 100}F", w[5], 'Gate' if w[4] == '4998' else None) for w in works])
    with closing(sqlite3.connect(paths['time_audit'])) as c, c:
        c.executescript(AUDIT_DDL)
        c.executemany('INSERT INTO workout_times VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', [
            ('T001', 'OP', '2022-12-20', '400', '4998', 'F', 4.0, 49.98, 'seconds', 'PP_PACKED_MSShh', 'VALID', 12.495, None),
            ('T001', 'OP', '2022-12-10', '500', '10020', 'F', 5.0, 60.2, 'seconds', 'PP_PACKED_MSShh', 'VALID', 12.04, None),
            ('T001', 'OP', '2022-12-01', '100', '4800', 'F', 1.0, 48.0, 'seconds', 'PP_PACKED_MSShh', 'SUSPICIOUS', 48.0, '48.00 s/furlong outside 10.5-18.0 for workout'),
            ('T001', 'OP', '2022-11-20', '400', '48049', 'F', 4.0, None, None, 'NONE', 'UNCERTAIN_ENCODING', None, 'not a valid M SS hh value'),
            ('T001', 'OP', '2022-11-10', '400', '0', 'F', 4.0, None, None, 'NONE', 'MISSING', None, 'ZERO_NOT_RECORDED'),
            ('W001', 'OP', '2023-03-01', '400', '4810', 'F', 4.0, 48.1, 'seconds', 'PP_PACKED_MSShh', 'VALID', 12.03, None)])
        c.execute("INSERT INTO race_times VALUES ('RP:2022-10-14:6','TB','500','F',5.0,'11055',70.55,'seconds','PP_PACKED_MSShh',NULL,'VALID',14.1,NULL)")
        c.execute("INSERT INTO individual_times VALUES ('PP_TIME_OF_HORSE','T001','RP','2022-10-14','6','TB','500','F',5.0,'0',NULL,NULL,'NONE','MISSING',NULL,'ZERO_NOT_RECORDED')")
    with closing(sqlite3.connect(paths['enrichment'])) as c, c:
        c.executescript(ENRICH_DDL)
        c.execute("INSERT INTO pp_scratch_details VALUES ('T001','AQU','2022-09-01','4','V','Veterinarian','D','700','MCL','2023-01-01','SIMD_TEST.xml')")
    with closing(sqlite3.connect(paths['historical'])) as c, c:
        c.executescript(HIST_DDL)
        c.execute("INSERT INTO stakes_results (race_name, track_code, race_year, finish_position, horse_name, final_time_raw) VALUES ('Wiki Stakes','OP',2022,2,'Test Runner','1:10.00')")
        c.execute("INSERT INTO horse_candidates VALUES (1,'equibase_2023','1','T001',2019,'exact normalized name, foaling year plausible','UNRESOLVED')")
    return paths


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HorseHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths = build_fixture(Path(cls.tmp.name))
        cls.before = {k: sha(p) for k, p in cls.paths.items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()
        self.store = hh.HorseHistory(self.paths)
        patcher = patch.object(hh, 'STORE', self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def get(self, url):
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200, url)
        return r.get_data(as_text=True)

    # --- search -------------------------------------------------------------
    def test_search_by_full_and_partial_name(self):
        for q in ('Test Runner', 'runner', 'TESTRUN'):
            ids = [i.get('registration_id') for i in self.store.search(q)['items']]
            self.assertEqual(ids, ['T001'], q)

    def test_search_by_registration_id(self):
        found = self.store.search('t001')
        self.assertTrue(found['items'][0]['exact_id'])
        self.assertEqual(found['items'][0]['registration_id'], 'T001')
        self.assertIn('EXACT ID', self.get('/results/horses?q=T001'))

    def test_no_results_before_search_and_clear_link(self):
        body = self.get('/results/horses')
        self.assertIn('No search yet', body)
        self.assertNotIn('Test Runner', body)
        self.assertIn('href="/results/horses">Clear', body)

    def test_short_and_unknown_queries(self):
        self.assertIn('at least 2 letters', self.store.search('x')['message'])
        self.assertEqual(self.store.search('zzzz')['total'], 0)
        self.assertIn('No matching horses', self.get('/results/horses?q=zzzz'))

    def test_search_pagination(self):
        page = self.store.search('twin', per_page=1)
        self.assertEqual(page['last_page'], 2)
        second = self.store.search('twin', page=2, per_page=1)
        self.assertFalse({i.get('registration_id') for i in page['items']} & {i.get('registration_id') for i in second['items']})

    # --- identities ---------------------------------------------------------
    def test_ambiguous_names_are_not_merged(self):
        items = self.store.search('Twin Name')['items']
        self.assertEqual(sorted(i['registration_id'] for i in items), ['T002', 'T003'])
        self.assertTrue(all('SHARED_NAME' in [f[0] for f in i['flags']] for i in items))
        profile = self.store.profile('T002')
        self.assertEqual(profile['races'], [])                      # T003's race is not attributed to T002
        self.assertEqual([h['registration_id'] for h in profile['look_alikes']], ['T003'])
        self.assertIn('Other horses with the same or a similar name', self.get('/results/horses/id/T002'))

    def test_registration_id_with_two_names_is_flagged(self):
        item = self.store.search('T004')['items'][0]
        self.assertIn('MULTIPLE_NAMES', [f[0] for f in item['flags']])
        self.assertEqual(sorted(self.store.profile('T004')['names']), ['Alpha', 'Beta'])

    def test_chart_entry_without_registration_id_stays_unresolved(self):
        items = self.store.search('Mystery')['items']
        self.assertEqual(items[0]['kind'], 'UNRESOLVED')
        body = self.get('/results/horses/unresolved?race_key=CD:2023-05-01:7&entry_key=mystery+horse|')
        self.assertIn('NO REGISTRATION ID', body)
        self.assertIn('1 race record', body)
        self.assertEqual(self.client.get('/results/horses/unresolved?race_key=CD:2023-05-01:7&entry_key=nobody|').status_code, 404)

    # --- frontend redesign step 1: the unresolved page uses a direct lookup, not the full horse index ---------
    def test_unresolved_page_needs_no_horse_index(self):
        with patch.object(self.store, 'index', side_effect=AssertionError('the full horse index was built')):
            body = self.get('/results/horses/unresolved?race_key=CD:2023-05-01:7&entry_key=mystery+horse|')
        self.assertIn('NO REGISTRATION ID', body)
        self.assertIn('1 race record', body)

    def test_unresolved_page_refuses_resolved_unknown_and_incomplete_requests(self):
        with patch.object(self.store, 'index', side_effect=AssertionError('the full horse index was built')):
            for url in ('/results/horses/unresolved?race_key=CD:2023-05-01:7&entry_key=twin+name|',   # has T003
                        '/results/horses/unresolved?race_key=CD:2023-05-01:7&entry_key=nobody|',
                        '/results/horses/unresolved?race_key=NOPE:2023-01-01:1&entry_key=mystery+horse|',
                        '/results/horses/unresolved', '/results/horses/unresolved?race_key=CD:2023-05-01:7',
                        '/results/horses/unresolved?entry_key=mystery+horse|',
                        '/results/horses/unresolved?race_key=&entry_key='):
                self.assertEqual(self.client.get(url).status_code, 404, url)

    def test_direct_lookup_matches_the_index_definition_of_unresolved(self):
        """Every chart entry: the direct lookup accepts it exactly when the index lists it as unresolved (no
        registration ID, NULL or empty). Checked on a private copy with an empty-string ID added."""
        import shutil
        import sqlite3
        copy_dir = Path(self.tmp.name) / 'step1_copy'
        copy_dir.mkdir(exist_ok=True)
        paths = dict(self.paths)
        paths['production'] = copy_dir / Path(self.paths['production']).name
        shutil.copyfile(self.paths['production'], paths['production'])
        with closing(sqlite3.connect(paths['production'])) as c, c:
            c.execute("INSERT INTO results_entries SELECT race_key, 'blank id|', 'Blank Id', NULL, runner_status, finish_position, "
                      "dead_heat, '9', '9', jockey, trainer, odds_raw, country, foaling_year, sex, '', original_row_json "
                      "FROM results_entries WHERE entry_key = 'mystery horse|'")
        store = hh.HorseHistory(paths)
        listed = {(u['race_key'], u['entry_key']) for u in store.index().unresolved}
        with closing(sqlite3.connect(paths['production'])) as c, c:
            every = c.execute('SELECT race_key, entry_key FROM results_entries').fetchall()
        self.assertIn(('CD:2023-05-01:7', 'blank id|'), listed)
        for key in every:
            self.assertEqual(store.unresolved_entry(*key) is not None, key in listed, key)

    def test_unresolved_profile_is_unchanged_by_the_direct_lookup(self):
        idx = self.store.index()                                       # the previous path, rebuilt here for comparison
        prod = self.store.connect('production')
        try:
            rows = [r for r in self.store._chart_rows(prod, ['CD:2023-05-01:7'], None) if r['entry_key'] == 'mystery horse|']
        finally:
            prod.close()
        before = self.store._merge_races(rows, [], [], [], idx)
        after = self.store.unresolved_entry('CD:2023-05-01:7', 'mystery horse|')
        self.assertEqual(after['races'], before)
        self.assertEqual((after['registration_id'], after['name'], after['counts']['charts']), (None, 'Mystery Horse', 1))

    def test_workout_only_horses(self):
        item = self.store.search('Gallop')['items'][0]
        self.assertEqual(item['registration_id'], 'W001')
        self.assertFalse(item['in_horses_table'])
        self.assertIn('WORKOUT_ONLY', [f[0] for f in item['flags']])
        body = self.get('/results/horses/id/W001')
        self.assertIn('WORKOUT ONLY', body)
        self.assertIn('1:00', self.get('/results/horses/id/T001?kind=workouts'))
        nameless = self.store.search('W002')['items'][0]
        self.assertEqual(nameless['workouts'], 1)
        self.assertIn('(name not recorded)', self.get('/results/horses/id/W002'))

    def test_unknown_registration_id_redirects(self):
        r = self.client.get('/results/horses/id/NOPE')
        self.assertEqual(r.status_code, 302)

    # --- race history -------------------------------------------------------
    def test_full_race_history_from_charts_and_pp_lines(self):
        races = {r['race_key']: r for r in self.store.profile('T001')['races']}
        self.assertEqual(set(races), {'OP:2023-01-01:1', 'OP:2023-02-01:3', 'OP:2023-03-01:2', 'RP:2022-10-14:6', 'AQU:2022-09-01:4'})
        win = races['OP:2023-01-01:1']
        self.assertEqual((win['finish'], win['field_size'], win['beaten_lengths']), ('1', 2, '0 (winner)'))
        self.assertEqual(win['win_time']['label'], '1:12.48')
        self.assertEqual(win['fractions'], ['21.98', '45.76', '58.97'])
        self.assertEqual(win['source_label'], 'OFFICIAL CHART + PP LINE + PP CARD ENTRY')
        self.assertEqual(win['odds'], '3.40')                                   # chart odds kept
        self.assertEqual(win['pp_figures']['speed figure'], '640')
        self.assertEqual(win['speed_rating'], '81')
        self.assertEqual(races['OP:2023-02-01:3']['finish'], '5')              # not just top three
        self.assertEqual(races['OP:2023-02-01:3']['beaten_lengths'], '8.3')
        scratch = races['OP:2023-03-01:2']
        self.assertEqual((scratch['status'], scratch['scratch_reason']), ('SCRATCHED', 'Veterinarian'))
        self.assertEqual(races['AQU:2022-09-01:4']['source_label'], 'PP SCRATCH LIST')
        pp = races['RP:2022-10-14:6']
        self.assertEqual((pp['finish'], pp['odds'], pp['surface'], pp['distance']), ('2', '19.30', 'TURF', '5F'))
        self.assertEqual(pp['fractions'], ['23.10', '47.05'])
        self.assertEqual(pp['win_time']['label'], '1:10.55')
        self.assertEqual(pp['beaten_lengths'], '1.25')
        self.assertEqual(pp['calls'][0], {'call': '1', 'position': '3', 'lengths': '1.5'})

    def test_profile_page_renders_history_fields(self):
        body = self.get('/results/horses/id/T001')
        for text in ('Test Runner', 'T001', 'Sire One', 'Dam One', '5 race records', '1:12.48', '1 of 2', 'Veterinarian',
                     'drew clear', 'OFFICIAL CHART', 'race leader', 'not estimated'):
            self.assertIn(text, body)

    def test_trainer_and_jockey_associations(self):
        people = {(c['role'], c['name']): c for c in self.store.profile('T001')['connections']}
        self.assertEqual(people[('trainer', 'Sam Trainer')]['races'], 3)        # 2 charts + PP-only line via ID map
        self.assertIn(('jockey', 'Nina Nine'), people)                          # PP jockey_id J9 resolved from cards
        self.assertIn(('jockey', 'Bob Jock'), people)
        self.assertEqual(people[('jockey', 'Bob Jock')]['first'], '2023-02-01')
        self.assertNotIn(('jockey', 'Ann J'), people)                           # another horse's jockey

    def test_tb_individual_time_is_not_estimated(self):
        races = {r['race_key']: r for r in self.store.profile('T001')['races']}
        for key in ('OP:2023-01-01:1', 'RP:2022-10-14:6'):
            self.assertIsNone(races[key]['individual_time']['seconds'])
        self.assertNotEqual(races['OP:2023-01-01:1']['win_time']['seconds'], races['OP:2023-01-01:1']['individual_time']['seconds'])

    # --- workouts -----------------------------------------------------------
    def test_raw_and_decoded_workout_times(self):
        works = {w['raw_time']: w for w in self.store.profile('T001')['workouts']['rows']}
        self.assertEqual((works['10020']['seconds'], works['10020']['time_label'], works['10020']['trusted']), (60.2, '1:00.20', True))
        self.assertEqual(works['4998']['ranking'] + '/' + works['4998']['ranking_group'], '3/20')
        self.assertEqual(works['4998']['published'], '2023-01-01')
        self.assertEqual(works['4998']['source_member'], 'SIMD_TEST.xml')
        self.assertEqual(works['4998']['comment'], 'Gate')

    def test_suspicious_uncertain_and_missing_workout_times_are_flagged(self):
        works = {w['raw_time']: w for w in self.store.profile('T001')['workouts']['rows']}
        self.assertFalse(works['4800']['trusted'])
        self.assertEqual(works['4800']['category'], 'SUSPICIOUS')
        self.assertIsNone(works['48049']['seconds'])
        self.assertEqual(works['48049']['category'], 'UNCERTAIN_ENCODING')
        self.assertEqual(works['0']['category'], 'MISSING')
        body = self.get('/results/horses/id/T001?kind=workouts')
        self.assertIn('(untrusted)', body)
        self.assertIn('UNCERTAIN ENCODING', body)
        self.assertNotIn('<strong>48.00</strong>', body)

    # --- filters and paging -------------------------------------------------
    def test_filters_and_order(self):
        f = hh.parse_filters({'track': 'op', 'kind': 'races', 'order': 'asc'})
        page = hh.filter_page(self.store.profile('T001')['races'], f, 1)
        self.assertEqual([r['date'] for r in page['rows']], ['2023-01-01', '2023-02-01', '2023-03-01'])
        turf = hh.filter_page(self.store.profile('T001')['races'], hh.parse_filters({'surface': 'turf'}), 1)
        self.assertEqual([r['track'] for r in turf['rows']], ['RP'])
        dated = hh.filter_page(self.store.profile('T001')['workouts']['rows'], hh.parse_filters({'date_from': '2022-12-01', 'distance': '4'}), 1)
        self.assertEqual([w['raw_time'] for w in dated['rows']], ['4998'])
        body = self.get('/results/horses/id/T001?kind=races')
        self.assertNotIn('WORKOUT HISTORY', body)
        body = self.get('/results/horses/id/T001?kind=workouts&track=OP')
        self.assertNotIn('RACE HISTORY', body)
        self.assertEqual(hh.parse_filters({'surface': 'mud', 'kind': 'x', 'order': 'sideways'})['surface'], '')

    def test_history_pagination(self):
        rows = [{'date': f'2023-01-{d:02d}', 'track': 'OP', 'race_number': 1} for d in range(1, 31)]
        page2 = hh.filter_page(rows, hh.parse_filters({}), 2)
        self.assertEqual((page2['total'], page2['last_page'], len(page2['rows'])), (30, 2, 5))
        self.assertEqual(hh.filter_page(rows, hh.parse_filters({}), 99)['page'], 2)

    # --- separation of partial data ---------------------------------------------

    # --- missing data and read-only access ------------------------------------
    def test_missing_staging_databases_still_render(self):
        store = hh.HorseHistory({**self.paths, 'workouts': Path(self.tmp.name) / 'nope1.sqlite3',
                                 'time_audit': Path(self.tmp.name) / 'nope2.sqlite3', 'enrichment': Path(self.tmp.name) / 'nope3.sqlite3',
                                 'historical': Path(self.tmp.name) / 'nope4.sqlite3'})
        profile = store.profile('T001')
        works = profile['workouts']['rows']
        self.assertEqual(profile['workouts']['source'], 'production pp_workouts (core fields only)')
        self.assertTrue(all(w['category'] == 'NOT_AUDITED' and not w['trusted'] for w in works))
        for name in ('nope1', 'nope2', 'nope3', 'nope4'):
            self.assertFalse((Path(self.tmp.name) / f'{name}.sqlite3').exists())
        with patch.object(hh, 'STORE', store):
            self.assertIn('NOT AUDITED', self.get('/results/horses/id/T001?kind=workouts'))

    def test_missing_production_database(self):
        store = hh.HorseHistory({'production': Path(self.tmp.name) / 'absent.sqlite3'})
        self.assertIn('not found', store.search('anything')['message'])
        with patch.object(hh, 'STORE', store):
            self.assertIn('Equibase database not found', self.get('/results/horses'))
        self.assertFalse((Path(self.tmp.name) / 'absent.sqlite3').exists())

    def test_connections_are_read_only(self):
        for path in self.paths.values():
            conn = hh.open_readonly(path)
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute('CREATE TABLE should_fail (x)')
            conn.close()
        self.assertIsNone(hh.open_readonly(Path(self.tmp.name) / 'missing.sqlite3'))

    def test_databases_unchanged_after_use(self):
        for url in ('/results/horses?q=t', '/results/horses/id/T001', '/results/horses/id/W001', '/results/horses/id/T002?kind=races&order=asc'):
            self.get(url)
        self.assertEqual({k: sha(p) for k, p in self.paths.items()}, self.before)

    # --- existing Studio pages ----------------------------------------------------
    def test_existing_results_page_still_works_with_tabs(self):
        body = self.get('/results')
        self.assertIn('Race <em>results</em>', body)
        self.assertIn('Enter a horse, track or date', body)
        self.assertIn('Horse history', body)
        self.assertIn('href="/results/horses"', body)
        self.assertEqual(self.client.get('/results/export').status_code, 200)
        for url in ('/', '/verification'):
            self.assertEqual(self.client.get(url).status_code, 200, url)


class FormattingTests(unittest.TestCase):
    def test_time_and_distance_helpers(self):
        self.assertEqual(hh.fmt_seconds(72.48), '1:12.48')
        self.assertEqual(hh.fmt_seconds(49.98), '49.98')
        self.assertEqual(hh.fmt_seconds(12.426), '12.426')
        self.assertEqual(hh.decode_packed_msshh('11248'), 72.48)
        self.assertIsNone(hh.decode_packed_msshh('48049'))
        self.assertIsNone(hh.decode_packed_msshh('0'))
        self.assertEqual(hh.distance('850', 'F'), (8.5, '8.5F (1 1/16M)'))
        self.assertEqual(hh.distance('220', 'Y'), (1.0, '220Y'))
        self.assertEqual(hh.surface_category('All Weather Track'), 'SYNTHETIC')
        self.assertEqual(hh.surface_category(course='I'), 'TURF')
        self.assertEqual(hh.norm_name("Nota'realhorse"), 'notarealhorse')   # apostrophes are dropped (invented name)


if __name__ == '__main__':
    unittest.main()
