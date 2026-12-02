"""Cross-source parity and card-time safeguards for the shared feature contract."""
import json
import unittest
from unittest.mock import patch

from test_racing_form_features_v1 import NAME, card, entry, pp, work
import shared_racing_form_v1 as shared


def history(day, finish, race=2, *, printable=True):
    call = (f'<PointOfCall><PointOfCall>F</PointOfCall><Position>{finish}</Position>'
            f'<PointOfCallPrint>{"Y" if printable else "N"}</PointOfCallPrint></PointOfCall>')
    return pp(day, race=race, finish=1, official='N').replace('</Start>', call + '</Start>')


def pdf_line(day, finish, race=2, distance='6f'):
    return {'past_date': day, 'past_track': 'OP', 'past_race_number': race, 'official_finish': finish,
            'speed_figure': 120, 'distance_text': distance, 'surface': 'T',
            'detail_json': json.dumps({'finish_source': 'printed running-line finish (DRF)',
                                       'printed_field_size': 5})}


def pdf_entry(program, weight, lines, workouts, odds='4-1'):
    return {'program_number': program, 'post_position': 9, 'sex': 'F', 'weight_lbs': weight,
            'extra': {'age_printed': 4}, 'pp_lines': lines, 'morning_line': odds,
            'workouts': [{'work_date': day} for day in workouts]}


def rows(result):
    return {runner['program_number']: runner['features'] for runner in result['races'][1]}


class SharedFormTests(unittest.TestCase):
    def test_equivalent_forms_produce_identical_feature_rows(self):
        days = ['2023-03-01', '2023-01-10', '2022-12-01', '2023-03-10']
        finishes = [2, 4, 1, 1]
        workouts = ['2023-03-08', '2023-03-08', '2023-02-08', '2023-02-01', '2023-03-10']
        xml_lines = ''.join(history(day, finish) for day, finish in zip(days, finishes))
        pdf_lines = [pdf_line(day, finish) for day, finish in zip(days, finishes)]
        xml = card([entry(1, 7, 120, xml_lines + ''.join(map(work, workouts)), code='S'),
                    entry(2, 2, 124, history(days[0], 3), odds='1/1', registration='')])
        parsed = {'track': 'OP', 'race_date': '2023-03-10', 'warnings': [],
                  'races': [{'race_number': 1, 'distance_furlongs': 6, 'purse_usd': 50000,
                             'entries': [pdf_entry('1', 120, pdf_lines, workouts),
                                         pdf_entry('2', 124, [pdf_line(days[0], 3)], [], odds='1-1')]}]}
        with (patch('pymupdf.open') as opened,
              patch('drf_paddock_pdf_v1.matches', return_value=True),
              patch('drf_paddock_pdf_v1.parse', return_value=parsed)):
            opened.return_value.__enter__.return_value.page_count = 1
            pdf_result = shared.extract_pdf(b'%PDF-fixture', 'with_morning_line')
        xml_result = shared.extract_xml(xml, NAME, 'with_morning_line')
        self.assertEqual(rows(xml_result), rows(pdf_result))
        self.assertEqual(xml_result['field_scope'], 'published_programs')
        self.assertNotEqual(pdf_result['source_sha256'], xml_result['source_sha256'])
        first = rows(xml_result)['1']
        self.assertEqual(first['printed_field_size'], 2)
        self.assertEqual(first['days_since_last_printed_line'], 9)
        self.assertEqual(first['last_printed_finish_score'], .75)
        self.assertEqual(first['printed_lines_last90'], 2)
        self.assertEqual(first['printed_finish_trend_last3'], -.25)
        self.assertEqual(first['workout_days_last30'], 2)
        self.assertEqual(first['near_distance_lines_last5'], 3)
        self.assertEqual(first['printed_form_rank_pct'], 1)
        self.assertAlmostEqual(first['morning_line_share'], 2 / 7)

    def test_odds_free_is_invariant_and_partial_market_is_missing(self):
        xml = card([entry(1, 1, history=history('2023-03-01', 2)), entry(2, 2, odds='')])
        changed = xml.replace(b'<Odds>4/1</Odds>', b'<Odds>100/1</Odds>').replace(
            b'<SpeedFigure>90</SpeedFigure>', b'<SpeedFigure>30</SpeedFigure>').replace(
            b'<PostPosition>1</PostPosition>', b'<PostPosition>7</PostPosition>').replace(
            b'<Surface><Value>D</Value>', b'<Surface><Value>T</Value>')
        free = rows(shared.extract_xml(xml, NAME))
        market = rows(shared.extract_xml(xml, NAME, 'with_morning_line'))
        self.assertEqual(free, rows(shared.extract_xml(changed, NAME)))
        self.assertEqual(tuple(free['1']), shared.ODDS_FREE)
        for program, row in market.items():
            self.assertEqual(free[program], {key: row[key] for key in shared.ODDS_FREE})
            self.assertIsNone(row['morning_line_share'])
            self.assertIsNone(row['morning_line_rank_pct'])
            self.assertEqual(row['field_morning_line_known_share'], .5)

    def test_unknown_finish_and_unclosed_windows_stay_missing(self):
        xml = card([entry(1, 1, history=history('2023-03-01', 2, printable=False) + work('2023-02-08')),
                    entry(2, 2)])
        row = rows(shared.extract_xml(xml, NAME))['1']
        self.assertEqual(row['days_since_last_workout'], 30)
        self.assertIsNone(row['workout_days_last30'])
        self.assertIsNone(row['printed_lines_last90'])
        self.assertIsNone(row['last_printed_finish_score'])
        self.assertIsNone(row['printed_top3_rate_last5'])
        self.assertEqual(row['near_distance_lines_last5'], 1)
        self.assertIsNone(row['near_distance_mean_printed_finish_last5'])
        self.assertEqual(shared._pdf_distance('about 1 1/16 mi'), 8.5)
        self.assertEqual(shared._pdf_distance('6½f'), 6.5)
        self.assertIsNone(shared._pdf_distance('350-QH'))

    def test_ambiguous_recent_order_and_duplicate_lines(self):
        same_day = '2023-03-01'
        source = history(same_day, 2) * 2 + history(same_day, 3, race=3) + history('2022-12-01', 4)
        xml = card([entry(1, 1, history=source), entry(2, 2)])
        row = rows(shared.extract_xml(xml, NAME))['1']
        self.assertIsNone(row['last_printed_finish_score'])
        self.assertIsNone(row['printed_finish_trend_last3'])
        self.assertEqual(row['printed_lines_last90'], 2)
        self.assertEqual(row['mean_printed_finish_score_last3'], .5)

    def test_refuses_mixed_results_and_duplicate_programs(self):
        xml = card([entry(1, 1), entry(2, 2)])
        with self.assertRaisesRegex(shared.FeatureRefused, 'target-race outcome'):
            shared.extract_xml(xml.replace(b'</Starters>', b'<FinalOdds>3</FinalOdds></Starters>', 1), NAME)
        duplicate = shared.extract_xml(card([entry(1, 1), entry(1, 2)]), NAME)
        self.assertEqual(duplicate['races'], {})
        self.assertIn('duplicate', duplicate['refused'][1])
