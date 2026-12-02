"""The PDF audit classifies coverage without creating inputs for a model."""
from datetime import date
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import v213_pdf_compatibility as report


def manifest():
    return {'features': {arm: list(report.form.CONFIGS[config]) for arm, config in report.MODEL_CONFIG.items()},
            'feature_contract': report.form.CONTRACT}


class CoverageTests(unittest.TestCase):
    def test_all_columns_counted_and_drf_figures_cannot_supply_speed(self):
        entry = {'extra': {'age_printed': 4}, 'sex': 'F', 'weight_lbs': 120, 'morning_line': '5-2',
                 'program_number': '1', 'pp_lines': [
                     {'past_date': '2026-10-18', 'official_finish': 2, 'speed_figure': 85, 'distance_text': '6f',
                      'detail_json': '{"speed_source":"DRF Beyer Speed Figure","printed_field_size":8}'},
                 ], 'workouts': [{'work_date': '2026-11-20'}]}
        race = {'race_number': 1, 'distance_furlongs': 6, 'purse_usd': 30000, 'entries': [entry, entry]}
        card = {'parser_layout': 'DRF_PADDOCK', 'document_class': 'PRE_RACE_CARD', 'track': 'OP',
                'race_date': '2026-11-27', 'races': [race]}
        result, = report.audit([card], report.model_columns(manifest()))
        self.assertEqual(result['evidence']['printed_beyer'], 2)
        for arm, expected in [('catboost_37', 37), ('catboost_42', 42), ('conditional_42', 42)]:
            model = result['models'][arm]
            self.assertEqual(len(model['coverage']), expected)
            self.assertFalse(model['ready'])
            self.assertTrue(all(sum(categories.values()) == 2 for categories in model['coverage'].values()))
        fields = result['features']
        for key in (*report.NUMERIC_SPEED, 'last_speed_missing', 'field_speed_known_share', 'last_finish_score'):
            self.assertEqual(fields[key][report.INCOMPATIBLE], 2)
        for key in ('field_size', 'post_position', 'surface_dirt', 'morning_line_share', 'workout_days_last30'):
            self.assertEqual(fields[key][report.MISSING], 2)
        self.assertEqual(fields['morning_line_implied'][report.CALCULATED], 2)

    def test_workout_cutoff_and_column_order(self):
        entry = {'extra': {}, 'pp_lines': [], 'workouts': [{'work_date': '2026-10-25'}]}
        fields, _ = report._runner({}, entry, date(2026, 11, 27))
        self.assertEqual(fields['workout_days_last30'], report.CALCULATED)
        frozen = manifest()
        frozen['features']['catboost_37'].reverse()
        with self.assertRaisesRegex(ValueError, 'columns'):
            report.model_columns(frozen)


if __name__ == '__main__':
    unittest.main()
