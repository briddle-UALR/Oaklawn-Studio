"""The narrative follows local model effects and hides source inputs on export."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'web'))
from race_day_analysis import explain, export_explanation, status


class RaceDayAnalysisTests(unittest.TestCase):
    def test_signed_shap_runner_up_comparison_and_export(self):
        form = 'mean_printed_finish_score_last3'
        distance = 'near_distance_mean_printed_finish_last5'

        def factors(recent, near):
            return [{'feature': form, 'logit_effect': recent, 'input_value': .73},
                    {'feature': distance, 'logit_effect': near, 'input_value': None}]

        race = {'blocked': None, 'rows': [
            {'program': '7', 'probability': .47, 'baseline_probability': .32, 'effects': factors(.50, -.1)},
            {'program': '2', 'probability': .45, 'baseline_probability': .49, 'effects': factors(-.1, -.04)},
            {'program': '3', 'probability': .08, 'baseline_probability': .19},
        ]}
        result = explain(race)
        self.assertIn('2.0 percentage points', result['lead'])
        self.assertIn('0.600 more raw-score points', result['comparison'])
        self.assertEqual(result['positive'], ['Recent average finish score (+0.500)'])
        self.assertEqual(result['negative'], ['Similar-distance average finish score (-0.100)'])
        self.assertEqual(result['form'], ['Recent average finish score 73%'])
        self.assertIn('different programs', result['baseline_relation'])
        exported = export_explanation(race | {'analysis': result})
        self.assertIn('Score decreases', exported)
        self.assertNotIn('73%', exported)
        self.assertEqual(status(race | {'blocked': 'Unsupported profile'}), 'Baseline only')
        self.assertEqual(status({'blocked': 'No odds', 'rows': [{}]}), 'Blocked')
