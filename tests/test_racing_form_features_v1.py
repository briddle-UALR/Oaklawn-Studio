"""Synthetic XML only. Neither a chart nor a model is needed to build these features."""
import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v2_form_development as development
from test_equibase_dataset_v1 import zip_bytes

NAME = 'SIMD20230310OP_USA.xml'


def pp(day='2023-03-01', race=2, finish=2, speed=90, surface='D', distance=600, official='Y'):
    return f'''<PastPerformance><OfficialIndicator>{official}</OfficialIndicator>
        <Track><TrackID>OP</TrackID></Track><RaceDate>{day}</RaceDate><RaceNumber>{race}</RaceNumber>
        <Course><Surface><Value>{surface}</Value></Surface></Course>
        <Distance><DistanceId>{distance}</DistanceId><DistanceUnit><Value>F</Value></DistanceUnit></Distance>
        <NumberOfStarters>5</NumberOfStarters><Start><OfficialFinish>{finish}</OfficialFinish>
        <SpeedFigure>{speed}</SpeedFigure><Odds>999</Odds></Start></PastPerformance>'''


def work(day):
    return f'<Workout><Date>{day}</Date></Workout>'


def entry(program, post, weight=120, history='', code='', odds='4/1', sex='F', year='2019', registration=None):
    reg = registration if registration is not None else f'R{program}'
    return f'''<Starters><ProgramNumber>{program}</ProgramNumber><PostPosition>{post}</PostPosition>
        <WeightCarried>{weight}</WeightCarried><Odds>{odds}</Odds>
        <ScratchIndicator><Value>{code}</Value></ScratchIndicator>
        <Horse><HorseName>Horse {program}</HorseName><RegistrationNumber>{reg}</RegistrationNumber>
        <YearOfBirth>{year}</YearOfBirth><Sex><Value>{sex}</Value></Sex></Horse>{history}</Starters>'''


def card(entries, *, count=None, complete='Y', races=1, unit='F', track='OP'):
    count = len(entries) if count is None else count
    return f'''<EntryRaceCard><Track><TrackID>{track}</TrackID></Track><RaceDate>2023-03-10</RaceDate>
        <NumberOfRaces>{races}</NumberOfRaces><CompleteIndicator>{complete}</CompleteIndicator>
        <Race><RaceNumber>1</RaceNumber><NumberOfRunners>{count}</NumberOfRunners><BreedType><Value>TB</Value></BreedType>
        <Course><Surface><Value>D</Value></Surface></Course><PurseUSA>50000</PurseUSA>
        <Distance><DistanceId>600</DistanceId><DistanceUnit><Value>{unit}</Value></DistanceUnit></Distance>
        {''.join(entries)}</Race></EntryRaceCard>'''.encode()


def feature_rows(entries, config='odds_free'):
    race = form.extract_xml(card(entries), NAME, config)['races'][1]
    return {row['program_number']: row['features'] for row in race['runners']}


class FeatureTests(unittest.TestCase):
    def test_history_averages_trends_and_field_percentiles(self):
        recent = (pp() + pp('2023-02-15', finish=1, speed=80, surface='T', distance=700)
                  + pp('2023-01-10', finish=5, speed=70) + work('2023-03-04') * 2 + work('2022-11-01'))
        rows = feature_rows([entry(1, 2, 120, recent), entry(2, 6, 124, pp(finish=3, speed=70)),
                             entry(3, 9, 122, code='N'), entry('4A', 11, 135, pp(speed=300), code='A')])
        one, two, three = (rows[key] for key in ('1', '2', '3'))
        self.assertEqual(tuple(one), form.ODDS_FREE)
        self.assertEqual(one['days_since_last'], 9)
        self.assertEqual(one['printed_starts_last90'], 3)
        self.assertAlmostEqual(one['mean_finish_score_last3'], (0.75 + 1 + 0) / 3)
        self.assertAlmostEqual(one['top3_rate_last5'], 2 / 3)
        self.assertEqual(one['finish_score_trend_last3'], 0.75)
        self.assertEqual(one['mean_speed_last3'], 80)
        self.assertEqual(one['speed_trend_last3'], 20)
        self.assertAlmostEqual(one['speed_std_last5'], (200 / 3) ** 0.5)
        self.assertEqual(one['best_speed_last5'], 90)
        self.assertEqual(one['same_surface_starts_last5'], 2)
        self.assertEqual(one['near_distance_mean_finish_last5'], 0.375)
        self.assertEqual((one['days_since_last_workout'], one['workout_days_last30']), (6, 1))
        self.assertEqual((one['speed_rank_pct'], two['speed_rank_pct'], three['speed_rank_pct']), (1, 0, None))
        self.assertEqual((one['field_size'], two['post_rank_pct'], one['weight_vs_field_mean']), (3, 0.5, -2))
        self.assertEqual(one['field_speed_known_share'], 2 / 3)

    def test_missing_values_and_tied_field_values(self):
        rows = feature_rows([entry(1, '', '', pp(finish=6, speed=999), sex='?', year=''),
                             entry(2, 6, 124, pp(speed=80), registration=''),
                             entry(3, 8, 124, pp(speed=80)), entry(4, 10, 124, pp(speed=80))])
        one, two, three, four = rows.values()
        for key in ('horse_age', 'is_female', 'actual_weight', 'last_speed', 'last_finish_score',
                    'speed_std_last5', 'post_rank_pct', 'days_since_last_workout', 'workout_days_last30'):
            self.assertIsNone(one[key], key)
        self.assertEqual((one['last_speed_missing'], one['days_since_last_missing'], one['workout_missing']), (1, 0, 1))
        self.assertEqual(two['days_since_last_missing'], 1)
        self.assertIsNone(two['printed_starts_last90'])
        self.assertIsNone(two['post_rank_pct'])
        self.assertEqual((three['speed_rank_pct'], four['speed_rank_pct']), (0.5, 0.5))

    def test_morning_line_config_is_separate_and_requires_complete_coverage_for_comparisons(self):
        entries = [entry(1, 1, odds='1/1'), entry(2, 2, odds='3/1')]
        market = feature_rows(entries, 'with_morning_line')
        self.assertEqual(tuple(market['1']), form.ODDS_FREE + form.MARKET)
        self.assertEqual({k: market['1'][k] for k in form.ODDS_FREE}, feature_rows(entries)['1'])
        self.assertAlmostEqual(market['1']['morning_line_share'], 2 / 3)
        self.assertEqual(market['1']['morning_line_rank_pct'], 1)
        incomplete = [entries[0], entry(2, 2, odds='3/0')]
        self.assertEqual(feature_rows(entries), feature_rows(incomplete))
        rows = feature_rows(incomplete, 'with_morning_line')
        self.assertEqual(rows['2']['morning_line_missing'], 1)
        self.assertIsNone(rows['1']['morning_line_share'])
        self.assertIsNone(rows['1']['morning_line_rank_pct'])

    def test_partial_and_ambiguous_fields_fail_closed(self):
        entries = [entry(1, 1), entry(2, 2)]
        for kwargs in ({'complete': 'N'}, {'races': 2}):
            with self.assertRaisesRegex(form.FeatureRefused, 'incomplete'):
                form.extract_xml(card(entries, **kwargs), NAME)
        for sample, kwargs, reason in (
            (entries, {'count': 3}, 'declared_field_count_mismatch'),
            (entries, {'count': ''}, 'declared_field_count_mismatch'),
            ([entries[0], entry(1, 2)], {}, 'missing_or_duplicate_program'),
            ([entries[0], entry(2, 2, registration='R1')], {}, 'ambiguous_runner_identity'),
            ([entries[0], entry(2, 2, code='?')], {}, 'unknown_field_status'),
            ([entries[0], entry(2, 2, code='S')], {}, 'fewer_than_two_active_entries'),
            (entries, {'unit': 'M'}, 'unsupported_race_distance'),
        ):
            with self.subTest(reason=reason):
                result = form.extract_xml(card(sample, **kwargs), NAME)
                self.assertEqual(result['races'], {})
                self.assertEqual(result['refused'], {1: reason})
        with self.assertRaises(form.FeatureRefused):
            form.extract_xml(b'%PDF-x', 'synthetic.pdf')
        with self.assertRaises(form.FeatureRefused):
            form.extract_xml(b'<CHART/>', NAME)
        combined = card(entries).replace(b'</Starters>', b'<OfficialFinish>1</OfficialFinish></Starters>', 1)
        with self.assertRaisesRegex(form.FeatureRefused, 'target_race_outcome_fields'):
            form.extract_xml(combined, NAME, 'with_morning_line')

    def test_current_future_unofficial_and_duplicate_lines_cannot_change_features(self):
        baseline = pp() + work('2023-03-05')
        noise = (pp('2023-03-10', speed=600) + pp('2023-03-11', speed=700)
                 + pp('2023-03-09', official='N', speed=800) + work('2023-03-10') + pp())
        self.assertEqual(feature_rows([entry(1, 1, history=baseline), entry(2, 2)]),
                         feature_rows([entry(1, 1, history=baseline + noise), entry(2, 2)]))
        conflict = feature_rows([entry(1, 1, history=baseline + pp(speed=300)), entry(2, 2)])
        self.assertIsNone(conflict['1']['last_speed'])
        self.assertIsNone(conflict['1']['days_since_last'])

    def test_yards_and_renamed_xml_use_the_same_contract(self):
        data = card([entry(1, 1), entry(2, 2)], unit='Y').replace(b'<DistanceId>600', b'<DistanceId>1320')
        named = form.extract_xml(data, NAME)
        self.assertEqual(form.extract_xml(data, 'renamed.xml'), named)
        self.assertEqual(named['races'][1]['runners'][0]['features']['distance_furlongs'], 6)


class DevelopmentReplayTests(unittest.TestCase):
    def test_archive_and_direct_inference_parity_for_entire_printed_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, database, features = (root / n for n in ('pps.zip', 'source.sqlite3', 'features.csv'))
            archive_name = 'SIMD20230310CMR_PR.xml'
            xml = card([entry(1, 1, history=pp()), entry(2, 2), entry(3, 3), entry(4, 4, code='S')], track='CMR')
            # Only a PP receipt exists. The fake target outcome and limited starter rows are irrelevant.
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('CREATE TABLE pp_cards(card_date TEXT, track_code TEXT, source_member TEXT, source_sha256 TEXT)')
                db.execute('INSERT INTO pp_cards VALUES (?,?,?,?)', ('2023-03-10', 'CMR', 'card.zip!' + archive_name, eq.sha256(xml)))
            archive.write_bytes(zip_bytes([('card.zip', zip_bytes([(archive_name, xml)]))]))
            with features.open('w', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(['race_id', 'race_date', 'split', 'track', 'race_number', 'source', 'card_known_as_of',
                                 'program_number', 'won'])
                writer.writerow(['CMR:2023-03-10:1', '2023-03-10', 'train', 'CMR', 1, 'equibase_2023', '2023-03-09', 1, 1])
                writer.writerow(['OP:2023-11-10:1', '2023-11-10', 'test', 'OP', 1, 'equibase_2023', '', 2, 0])
            (root / 'manifest.json').write_text(json.dumps({
                'files': {'features.csv': eq.file_sha256(features)}, 'equibase_db_sha256': eq.file_sha256(database),
            }), encoding='utf-8')
            for config in form.CONFIGS:
                records = list(development.replay_development(root, database, archive, config))
                self.assertEqual(len(records), 1)
                expected = form.extract_xml(xml, 'renamed.xml', config)['races']
                self.assertEqual(records[0]['races'], expected)
                self.assertEqual(len(records[0]['races'][1]['runners']), 3)
                self.assertEqual(records[0]['races'][1]['excluded'], [{'program_number': '4', 'status': 'S'}])
            archive.write_bytes(zip_bytes([('card.zip', zip_bytes([(archive_name, xml + b' ')]))]))
            rejected = next(development.replay_development(root, database, archive))
            self.assertEqual(rejected['refused'], {1: 'source_snapshot_hash_mismatch'})

            features.write_text(features.read_text().replace('2023-03-09', '2023-03-10'), encoding='utf-8')
            manifest = json.loads((root / 'manifest.json').read_text())
            manifest['files']['features.csv'] = eq.file_sha256(features)
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(form.FeatureRefused, 'pre-race as-of'):
                next(development.replay_development(root, database, archive))
