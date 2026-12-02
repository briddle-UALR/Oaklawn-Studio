"""PDF feature audits and paired comparison checks for the shared-form freeze."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import v213f_form_freeze as freeze


class SharedFreezeTests(unittest.TestCase):
    def test_pdf_audit_profiles_missing_values_without_loading_models(self):
        columns = freeze.CANDIDATES[freeze.PRIMARY]
        full = dict.fromkeys(columns, 1)
        missing = full | {'workout_days_last30': None}
        counts = [105, 105, 101]
        cards = []
        for index, count in enumerate(counts):
            date = f'2026-11-{index + 25}'
            races = {number: [{'features': full}] * 10 for number in range(1, 11)}
            races[1] = [{'features': missing}] + [{'features': full}] * (count - 91)
            cards.append({'race_date': date, 'track': 'OP', 'source_sha256': date,
                          'races': races, 'refused': {}, 'field_scope': 'published_programs'})
        published = pd.DataFrame([full | {'track': 'OP'}])
        objective = pd.DataFrame([full | {'race_date': '2023-01-01'}])
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'{idx}.pdf' for idx in range(3)]
            for path in paths:
                path.write_bytes(b'fixture')
            with (patch.object(freeze.shared, 'extract_pdf', side_effect=cards),
                  patch.object(freeze, 'CatBoostClassifier', side_effect=AssertionError('PDF prediction attempted'))):
                audit = freeze.audit_pdf(paths, published, objective)
        self.assertEqual((audit['races'], audit['runners']), (30, 311))
        self.assertEqual(audit['pdf_scoring_eligible_races'], 0)
        self.assertEqual(audit['fold_missingness']['1'][freeze.COMPARATOR]['sample_unseen_signature_runners'], 3)
        self.assertEqual(audit['distributions']['drf_published']['workout_days_last30']['missing'], 3)

    def test_stats_preserve_unknown_feature_distribution(self):
        result = freeze._stats(pd.DataFrame({'unavailable': [None, None]}), ['unavailable'])
        self.assertEqual(result, {'unavailable': {'missing': 2, 'total': 2, 'min_p05_median_p95_max': None}})

    def test_paired_check_refuses_a_changed_interval(self):
        saved = {key: {'delta': .1, 'ci95': [0, .2]} for key in freeze.research.PAIRED_METRICS}
        changed = saved | {'brier': {'delta': .1, 'ci95': [-.1, .2]}}
        with self.assertRaises(AssertionError):
            freeze._check_paired(saved, changed)
