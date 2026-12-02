"""V2 experiment runner (tools/v2_experiments.py): dataset guard, availability classes and configuration assembly."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import v2_experiments as ex   # noqa: E402
import v2_model_lab as lab    # noqa: E402

ORIGINAL = ['post_position', 'morning_line_implied', 'ml_known', 'class_rating_today', 'is_claiming', 'last_speed']
MANIFEST = {'builder': 'v2_feature_builder', 'status': 'ACADEMIC EXPERIMENT DATA (Equibase 2023 only)',
            'feature_configs': {'original_49': ORIGINAL, 'core': ['cf_ml_share', 'last_speed', 'ml_missing'],
                                'enhanced': ORIGINAL + ['class_rating_today_v2', 'cf_ml_share', 'cf_speed_vs_field', 'odds_implied_last',
                                                        'cat_claiming', 'jockey_90d_win_smoothed'],
                                'retro_post_time_enhanced': ORIGINAL + ['class_rating_today_v2', 'cf_ml_share', 'rr_speed_vs_field',
                                                                        'ml_share']}}
SELECTION = {'final': {'market': {'chosen': {'optimized': {'features': ['cf_ml_share', 'last_speed', 'odds_implied_last']}}},
                       'noml': {'chosen': {'optimized': {'features': ['last_speed', 'cf_speed_vs_field']}}}}}


class GuardTests(unittest.TestCase):
    def test_guard(self):
        ex.guard(MANIFEST)
        with self.assertRaises(lab.LabRefused):
            ex.guard(dict(MANIFEST, status='PRODUCTION'))
        with self.assertRaises(lab.LabRefused):
            ex.guard(dict(MANIFEST, builder='academic_dataset_v1'))

    def test_availability_classes(self):
        original = set(ORIGINAL)
        self.assertEqual(ex.availability('pt_off_turf', original), 'chart_post_time (excluded)')
        self.assertEqual(ex.availability('rr_speed_vs_field', original), 'actual_starters (retrospective only)')
        self.assertEqual(ex.availability('field_starters', original), 'actual_starters (retrospective only)')
        self.assertEqual(ex.availability('cf_speed_vs_field', original), 'card_field')
        self.assertEqual(ex.availability('last_speed', original), 'card_or_history (V1)')
        self.assertEqual(ex.availability('jockey_30d_win_smoothed', original), 'earlier_dates_charts')


class ConfigAssemblyTests(unittest.TestCase):
    def test_superseded_and_market(self):
        enhanced = ex.config_columns(MANIFEST, SELECTION, 'final', 'enhanced')
        self.assertNotIn('class_rating_today', enhanced)
        self.assertNotIn('is_claiming', enhanced)
        self.assertIn('class_rating_today_v2', enhanced)
        noml = ex.config_columns(MANIFEST, SELECTION, 'final', 'enhanced_noml')
        self.assertFalse([c for c in noml if lab.is_market(c)])
        self.assertEqual(ex.config_columns(MANIFEST, SELECTION, 'final', 'original_49'), ORIGINAL)
        self.assertEqual(ex.config_columns(MANIFEST, SELECTION, 'final', 'optimized_noml'), ['last_speed', 'cf_speed_vs_field'])
        self.assertEqual(ex.config_columns(MANIFEST, SELECTION, 'final', 'core_noml'), ['last_speed'])

    def test_retro_only_in_retro_config(self):
        retro = ex.config_columns(MANIFEST, SELECTION, 'final', 'retro_enhanced')
        self.assertIn('rr_speed_vs_field', retro)
        bad = dict(MANIFEST, feature_configs=dict(MANIFEST['feature_configs'], enhanced=ORIGINAL + ['rr_speed_vs_field']))
        with self.assertRaises(lab.LabRefused):
            ex.config_columns(bad, SELECTION, 'final', 'enhanced')


class PredictionPathTests(unittest.TestCase):
    def test_result_keys_with_slashes_stay_in_the_run_folder(self):
        """Regression: keys like 'F2/lr_v1_original_49' were used as file names, so np.save looked for a missing folder."""
        import tempfile
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for key in ('F2/lr_v1_original_49', 'final/catboost_optimized_seed7', 'a\\b/c'):
                path = ex.prediction_path(run, 'v27', key)
                self.assertEqual(path.parent, run)
                np.save(path, np.zeros(3))
                self.assertTrue(path.exists())
            self.assertNotEqual(ex.prediction_path(run, 'v28', 'final/x'), ex.prediction_path(run, 'v28', 'final/x', '_cal'))


if __name__ == '__main__':
    unittest.main()
