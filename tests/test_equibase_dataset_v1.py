"""Tests use SYNTHETIC XML written here in the structure of the real 2023 files (CHART/RACE/ENTRY
result charts, EntryRaceCard past performances). Horses, people and numbers are invented; no
Equibase data is copied into the test suite."""
import io
import json
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'web'))
import equibase_dataset_v1 as ed
import racing_multitrack_v1 as mt


def entry(name, fin, prog, flags='', sex='G', age='4'):
    shown = f'{flags}-{name}' if flags else name                     # real charts prefix flagged names
    return (f'<ENTRY><NAME>{shown}</NAME><DH_DQ_FLAGS>{flags}</DH_DQ_FLAGS><BREED>TB</BREED><WEIGHT>120</WEIGHT><AGE>{age}</AGE>'
            f'<SEX><CODE>{sex}</CODE></SEX><DOLLAR_ODDS>3.10</DOLLAR_ODDS><PROGRAM_NUM>{prog}</PROGRAM_NUM><POST_POS>{prog}</POST_POS>'
            f'<POINT_OF_CALL WHICH="FINAL"><POSITION>{fin}</POSITION><LENGTHS>0</LENGTHS></POINT_OF_CALL>'
            f'<OFFICIAL_FIN>{fin}</OFFICIAL_FIN><SPEED_RATING>70</SPEED_RATING><JOCKEY><FIRST_NAME>Jo</FIRST_NAME>'
            f'<LAST_NAME>Rider</LAST_NAME><KEY>1</KEY></JOCKEY><TRAINER><FIRST_NAME>Tr</FIRST_NAME><LAST_NAME>Ainer</LAST_NAME>'
            f'<KEY>2</KEY></TRAINER></ENTRY>')


def race(n, entries, breed='TB', scratches=()):
    s = ''.join(f'<SCRATCH><NAME>{x}</NAME><BREED>TB</BREED><REASON>Veterinarian</REASON></SCRATCH>' for x in scratches)
    return (f'<RACE NUMBER="{n}"><BREED>{breed}</BREED><TYPE>Claiming</TYPE><PURSE>20000</PURSE><DISTANCE>600</DISTANCE>'
            f'<DIST_UNIT>F</DIST_UNIT><COURSE_DESC>Dirt</COURSE_DESC><SURFACE>D</SURFACE><TRK_COND>FT</TRK_COND>'
            f'<WIN_TIME>70.10</WIN_TIME>{"".join(entries)}{s}</RACE>')


def chart(track='OP', d='2023-03-10', races=()):
    return (f'<?xml version="1.0"?><CHART RACE_DATE="{d}"><TRACK><CODE>{track}</CODE><NAME>TEST PARK</NAME></TRACK>'
            f'{"".join(races)}</CHART>').encode()


def starter(name, reg, prog, yob='2019', sex='G', lines=()):
    pps = ''.join(f'<PastPerformance><Track><TrackID>{t}</TrackID></Track><RaceDate>{d}+00:00</RaceDate><RaceNumber>{n}</RaceNumber>'
                  f'<Start><OfficialFinish>{f}</OfficialFinish><SpeedFigure>80</SpeedFigure><Odds>450</Odds></Start></PastPerformance>'
                  for t, d, n, f in lines)
    return (f'<Starters><Horse><RegistrationNumber>{reg}</RegistrationNumber><HorseName>{name}</HorseName>'
            f'<YearOfBirth>{yob}</YearOfBirth><Sex><Value>{sex}</Value></Sex></Horse><PostPosition>{prog}</PostPosition>'
            f'<ProgramNumber>{prog}</ProgramNumber><Odds>5/2</Odds>{pps}'
            f'<Workout><Track><TrackID>OP</TrackID></Track><Date>2023-03-01+00:00</Date><Distance><DistanceId>400</DistanceId>'
            f'</Distance><Timing>4800</Timing></Workout></Starters>')


def pp_card(track='OP', d='2023-03-10', races=()):
    body = ''.join(f'<Race><RaceNumber>{n}</RaceNumber><BreedType><Value>TB</Value></BreedType>{"".join(s)}</Race>' for n, s in races)
    return (f'<?xml version="1.0"?><EntryRaceCard>{body}<Track><TrackID>{track}</TrackID><Country>USA</Country></Track>'
            f'<RaceDate>{d}+00:00</RaceDate><NumberOfRaces>{len(races)}</NumberOfRaces></EntryRaceCard>').encode()


def zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in members:
            z.writestr(name, data)
    return buf.getvalue()


HISTORY = [('RP', '2022-11-19', 3, 2), ('OP', '2023-02-10', 5, 1)]


def standard_pp():
    r1 = [starter('Alpha', '19000001', '1', lines=HISTORY + [('OP', '2023-03-10', 1, 1)]),   # same-day line: must be refused
          starter('Bravo', '19000002', '2', sex='F'), starter('Charlie (IRE)', '19000003', '3'),
          starter('Delta', '19000004', '4')]
    r2 = [starter('Echo', '19000005', '1'), starter('Foxtrot', '19000006', '2', lines=HISTORY)]
    return pp_card(races=[(1, r1), (2, r2)])


def standard_chart():
    return chart(races=[
        race(1, [entry('Alpha', 1, '1'), entry('Bravo', 2, '2', sex='F'), entry('Charlie (IRE)', 3, '3')], scratches=['Delta']),
        race(2, [entry('Echo', 1, '1', flags='dh'), entry('Foxtrot', 1, '2', flags='dh'), entry('Golf', 3, '3')]),
        race(3, [entry('Hotel', 1, '1'), entry('India', 1, '2')]),                 # two winners, no dead heat: invalid
        race(5, [entry('Lima', 1, '1'), entry('Mike', 2, '2', flags='dhdq'), entry('November', 3, '3')]),  # dh then DQ'd: not tied
        race(4, [entry('Juliet', 1, '1'), entry('Kilo', 2, '2')], breed='QH')])    # not Thoroughbred


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.inbox = self.d / 'inbox'
        self.inbox.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def deliver(self, charts=None, pps=None):
        charts = charts if charts is not None else [('op20230310tch.xml', standard_chart())]
        (self.inbox / '2023 Result Charts.zip').write_bytes(zip_bytes(charts))
        if pps is not False:
            pps = pps if pps is not None else [('SIMD20230310OP_USA.xml.zip', zip_bytes([('SIMD20230310OP_USA.xml', standard_pp())])),
                                               ('SIMD20230310OP_USA (1)/SIMD20230310OP_USA.xml', standard_pp()),
                                               ('__MACOSX/._SIMD20230310OP_USA.xml', b'\x00\x05mac')]
            (self.inbox / '2023 PPs.zip').write_bytes(zip_bytes(pps))

    def load(self, **kw):
        conn = sqlite3.connect(self.d / 'db.sqlite3')
        try:
            result = ed.run(conn, inbox=self.inbox, store=self.d / 'store', root=self.d, progress=lambda *_: None, **kw)
        except Exception:
            conn.close()
            raise
        conn.commit()
        return conn, result

    def test_full_load_identity_labels_and_features(self):
        self.deliver()
        conn, res = self.load()
        with closing(conn):
            s = res['stats']
            self.assertEqual(sorted(r[0] for r in conn.execute('SELECT race_key FROM results_races')), ['OP:2023-03-10:1', 'OP:2023-03-10:2', 'OP:2023-03-10:5'])
            self.assertEqual((s['races_failed_validation'], s['skipped_breed_QH'], s['pp_duplicate_cards']), (1, 1, 1))
            self.assertIn('one winner', res['failures'][0]['reason'])          # two winners without a dead heat
            rows = {h: (st, fin, dh, reg, yob, sex) for h, st, fin, dh, reg, yob, sex in conn.execute(
                'SELECT horse, runner_status, finish_position, dead_heat, registration_id, foaling_year, sex FROM results_entries')}
            self.assertEqual(rows['Alpha'], ('STARTER', 1, 0, '19000001', 2019, 'G'))
            self.assertEqual(rows['Delta'][:2], ('NON_RUNNER', None))                     # scratch kept as non-runner
            self.assertEqual(rows['Delta'][3], '19000004')                                # identified from the PP card by name
            self.assertEqual((rows['Echo'][2], rows['Foxtrot'][2]), (1, 1))               # dead heat for the win
            self.assertEqual(rows['Foxtrot'][3], '19000006')                              # 'dh-' prefix stripped, so the PP match works
            self.assertEqual(rows['Mike'][2], 0)                                          # dh then DQ'd: no longer tied
            self.assertEqual(rows['Golf'][3], None)                                       # not on the PP card: unresolved
            link = dict(conn.execute("SELECT entry_key, status FROM horse_entry_links WHERE race_key='OP:2023-03-10:2'"))
            self.assertEqual(link['golf|'], 'UNRESOLVED')
            raw = json.loads(conn.execute("SELECT original_row_json FROM results_entries WHERE horse='Alpha'").fetchone()[0])
            self.assertEqual((raw['source_file'], raw['source_archive'], raw['identity_source']),
                             ('op20230310tch.xml', '2023 Result Charts.zip', 'PP_PROGRAM_AND_NAME'))
            self.assertEqual(len(raw['source_sha256']), 64)
            self.assertEqual(conn.execute("SELECT distance_furlongs, result_win_time FROM equibase_race_details WHERE race_key='OP:2023-03-10:1'").fetchone(),
                             (6.0, '70.10'))
            # Features: prior races only, stored once per horse+race even though two horses carry the same history.
            lines = conn.execute('SELECT registration_id, pp_track, pp_date, first_seen_as_of FROM pp_lines ORDER BY 1, 3').fetchall()
            self.assertEqual(lines, [('19000001', 'RP', '2022-11-19', '2023-03-10'), ('19000001', 'OP', '2023-02-10', '2023-03-10'),
                                     ('19000006', 'RP', '2022-11-19', '2023-03-10'), ('19000006', 'OP', '2023-02-10', '2023-03-10')])
            self.assertEqual(s['pp_future_dated_refused'], 1)
            self.assertEqual(ed.coverage(conn)['leak_check_violations'], 0)
            with self.assertRaises(sqlite3.IntegrityError):                              # the schema itself refuses a leak
                conn.execute("INSERT INTO pp_lines (registration_id, pp_track, pp_date, pp_race_number, first_seen_as_of, content_sha256) "
                             "VALUES ('x', 'OP', '2023-03-10', 1, '2023-03-10', 'h')")
            self.assertEqual(conn.execute("SELECT name FROM tracks WHERE track_code='OP'").fetchone()[0], 'Oaklawn Park')
        conn, again = self.load()                                                         # re-run: nothing new, nothing changed
        with closing(conn):
            self.assertEqual((again['stats'].get('races_new', 0), again['stats']['races_duplicate']), (0, 3))
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM results_entries').fetchone()[0], 10)

    def test_sex_change_keeps_identity_and_earliest_figures_win(self):
        later = pp_card(d='2023-04-01', races=[(1, [starter('Alpha', '19000001', '1', sex='G',
                                                             lines=[('OP', '2023-03-10', 1, 1)])])])
        early = standard_pp().replace(b'<Sex><Value>G</Value></Sex></Horse><PostPosition>1', b'<Sex><Value>C</Value></Sex></Horse><PostPosition>1')
        self.deliver(charts=[('op20230401tch.xml', chart(d='2023-04-01', races=[race(1, [entry('Alpha', 1, '1', sex='G'), entry('Zulu', 2, '2')])])),
                             ('op20230310tch.xml', standard_chart())],
                     pps=[('SIMD20230401OP_USA.zip', zip_bytes([('SIMD20230401OP_USA.xml', later)])),
                          ('SIMD20230310OP_USA.zip', zip_bytes([('SIMD20230310OP_USA.xml', early)]))])
        conn, _ = self.load()
        with closing(conn):
            ids = conn.execute("SELECT DISTINCT horse_id FROM results_entries WHERE horse='Alpha'").fetchall()
            self.assertEqual(len(ids), 1)                                                 # colt in March, gelding in April: one horse
            ev = json.loads(conn.execute("SELECT evidence_json FROM horse_entry_links WHERE race_key='OP:2023-04-01:1' AND entry_key='alpha|'").fetchone()[0])
            self.assertEqual(ev['sex_changed_from'], 'C')
            self.assertEqual(conn.execute("SELECT first_seen_as_of FROM pp_lines WHERE pp_date='2023-02-10'").fetchone()[0], '2023-03-10')

    def test_revised_prior_line_kept_as_dated_version_not_overwritten(self):
        revised = [('OP', '2023-02-10', 5, 3)]                                           # placed 1st, later shown 3rd (e.g. a DQ)
        cards = [(d, pp_card(d=d, races=[(1, [starter('Alpha', '19000001', '1', lines=revised)])])) for d in ('2023-04-01', '2023-04-15')]
        self.deliver(pps=[(f'SIMD{d.replace("-", "")}OP_USA.zip', zip_bytes([(f'SIMD{d.replace("-", "")}OP_USA.xml', x)])) for d, x in cards]
                     + [('SIMD20230310OP_USA.zip', zip_bytes([('SIMD20230310OP_USA.xml', standard_pp())]))])
        conn, res = self.load()
        with closing(conn):
            key = "registration_id='19000001' AND pp_date='2023-02-10'"
            self.assertEqual(conn.execute(f'SELECT official_finish, first_seen_as_of, sightings, conflicts FROM pp_lines WHERE {key}').fetchone(),
                             ('1', '2023-03-10', 3, 2))                                  # first-published values stay
            rows = conn.execute(f'SELECT first_seen_as_of, last_seen_as_of, sightings, first_source_member, line_json FROM pp_line_versions WHERE {key}').fetchall()
            self.assertEqual(len(rows), 1)                                               # one later version, seen twice
            self.assertEqual(rows[0][:4], ('2023-04-01', '2023-04-15', 2, 'SIMD20230401OP_USA.zip!SIMD20230401OP_USA.xml'))
            self.assertEqual(json.loads(rows[0][4])['official_finish'], '3')
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM pp_line_versions WHERE registration_id<>'19000001'").fetchone()[0], 0)
            cov = ed.coverage(conn)
            self.assertEqual((cov['pp_line_versions'], cov['leak_check_violations']), ({'later_versions': 1, 'lines': 1}, 0))
            with self.assertRaises(sqlite3.IntegrityError):                              # a version can never predate its race
                conn.execute("INSERT INTO pp_line_versions VALUES ('x','OP','2023-03-10',1,'h','2023-03-10','2023-03-10',1,'m','{}')")

    def test_unknown_track_registered_from_the_chart(self):
        self.deliver(charts=[('zzq20230505tch.xml', chart('ZZQ', '2023-05-05', [race(1, [entry('A', 1, '1'), entry('B', 2, '2')])]))],
                     pps=False)
        conn, res = self.load()
        with closing(conn):
            self.assertEqual(conn.execute("SELECT name, timezone FROM tracks WHERE track_code='ZZQ'").fetchone(), ('TEST PARK', ''))
            self.assertEqual(res['stats']['identity_NO_PP_CARD'], 2)
            self.assertIn('no PP archive', res['refused'][0]['reason'])
        with self.assertRaises(ValueError):
            mt.track_zone('ZZQ')                                                          # never guessed

    def test_mismatched_unsafe_and_hostile_files_are_refused(self):
        self.deliver(charts=[('op20230311tch.xml', standard_chart()),                     # name says 11th, content says 10th
                             ('cd20230506tch.xml', b'<!DOCTYPE x [<!ENTITY a "a">]><CHART/>')])
        conn, res = self.load()
        with closing(conn):
            reasons = ' | '.join(r['reason'] for r in res['refused'])
            self.assertIn('does not match', reasons)
            self.assertIn('DOCTYPE', reasons)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM results_races').fetchone()[0], 0)
        (self.inbox / '2023 Result Charts.zip').write_bytes(zip_bytes([('../op20230310tch.xml', standard_chart())]))
        with self.assertRaisesRegex(ed.DatasetRefused, 'unsafe path'):
            self.load()

    def test_unrecognised_archive_stops_instead_of_being_skipped(self):
        self.deliver(pps=[('SIMD20230310OP_USA.zip', zip_bytes([('SIMD20230310OP_USA.xml', standard_pp())])),
                          ('notes/readme.xml', b'<x/>')])
        with self.assertRaisesRegex(ed.DatasetRefused, 'not recognised.*readme'):
            self.load()

    def test_dry_run_never_writes_the_target_and_import_needs_commit(self):
        self.deliver()
        target = self.d / 'target.sqlite3'
        old = (ed.INBOX, ed.WORK)
        ed.INBOX, ed.WORK = self.inbox, self.d / 'work'
        try:
            self.assertEqual(ed.main(['dry-run', '--db', str(target), '--tmp', str(self.d / 'dry'), '--workers', '1']), 0)
            self.assertFalse(target.exists())
            report = json.loads((self.d / 'work' / 'dry_run_report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['coverage']['totals']['races'], 3)
            with self.assertRaises(SystemExit):
                ed.main(['import', '--db', str(target)])
            self.assertFalse(target.exists())
        finally:
            ed.INBOX, ed.WORK = old

    def test_inspect_reads_directories_and_samples_only(self):
        self.deliver()
        out = ed.inspect(self.inbox, self.d / 'work', sample=2)
        kinds = {a['kind']: a for a in out['archives']}
        self.assertEqual((kinds['CHARTS']['cards'], kinds['PPS']['repeated_cards']), (1, 1))
        self.assertIn('/CHART@RACE_DATE', out['schema_samples']['CHARTS'])
        self.assertIn('/EntryRaceCard/Race/Starters/Horse/RegistrationNumber', out['schema_samples']['PPS'])


if __name__ == '__main__':
    unittest.main()
