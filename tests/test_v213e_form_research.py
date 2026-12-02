"""Verify separation of published programs, starter outcomes and training admission."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import equibase_dataset_v1 as eq
import shared_racing_form_v1 as shared
import v212_academic_admission as prior
import v213e_form_dataset as dataset
import v213e_form_research as research
import v2_model_lab as lab


class SharedResearchTests(unittest.TestCase):
    def test_existing_authorization_cannot_open_the_new_gate(self):
        with patch.object(research, 'OWNER_AUTHORIZATION_SHA256', None):
            with self.assertRaisesRegex(prior.AdmissionRefused, 'dataset-specific'):
                research.admit(Path('old_dataset'), prior.OWNER_RECORD)

    def test_unpinned_owner_record_is_refused_before_loading_features(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / 'authorization.json'
            record.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(prior.AdmissionRefused, 'pinned digest'):
                research.admit(root, record)

    def test_guard_rejects_unadmitted_research_objects(self):
        fake = research.Admission(pd.DataFrame(), {})
        for arm in research.ARMS:
            with self.assertRaises(prior.AdmissionRefused):
                research.fit_arm(fake, 0, arm, False, Path('unused.cbm'))
        with self.assertRaises(prior.AdmissionRefused):
            research._conditional(fake, None, None)
        with self.assertRaises(prior.AdmissionRefused):
            research._morning_line(fake, None, None)

    def test_nonstarter_shares_stay_published_but_have_no_label(self):
        cols = dataset.PREFIX_COLUMNS + shared.CONFIGS['with_morning_line']
        keys = ['OP:2023-03-01:1', 'OP:2023-03-01:2']
        rows, labels = [], []
        for key in keys:
            for program in ('1', '2', '3'):
                features = dict.fromkeys(shared.CONFIGS['with_morning_line'], 1)
                features.update(printed_field_size=3, morning_line_implied=.3,
                                morning_line_share=1 / 3, printed_lines_last90=None)
                if key == keys[1] and program == '1':
                    features['morning_line_implied'] = None
                rows.append((key, '2023-03-01', 'OP', 'train', program,
                             *(features[name] for name in shared.CONFIGS['with_morning_line'])))
                if program != '3':
                    labels.append((key, program, key + '#' + program, int(program), int(program == '1')))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            market = pd.DataFrame(rows, columns=cols)
            market.to_csv(root / dataset.FEATURES['with_morning_line'], index=False)
            market[list(dataset.PREFIX_COLUMNS + shared.ODDS_FREE)].to_csv(root / dataset.FEATURES['odds_free'], index=False)
            pd.DataFrame(labels, columns=prior.prepared.OUTCOME_COLUMNS).to_csv(root / 'outcomes.csv', index=False)
            common, counts = dataset.validate(root)
        self.assertEqual(counts['published_rows'], 6)
        self.assertEqual(counts['starter_rows'], 4)
        self.assertEqual(counts['common_rows'], 2)
        self.assertEqual(counts['missing_counts']['common']['printed_lines_last90'], 2)
        self.assertEqual(set(common.race_id), {keys[0]})
        self.assertEqual(set(common.program_number), {'1', '2'})
        self.assertTrue(common.printed_field_size.eq(3).all())
        self.assertAlmostEqual(common.morning_line_share.sum(), 2 / 3)

    def test_paired_intervals_include_brier_and_top_two(self):
        frame = pd.DataFrame({'race_id': ['A', 'A', 'A', 'B', 'B', 'B'], 'won': [1, 0, 0, 1, 0, 0]})
        a = lab.per_race(frame, np.array([.7, .2, .1] * 2))
        b = lab.per_race(frame, np.array([.2, .5, .3] * 2))
        result = research.paired(a, b)
        self.assertEqual(result['top2_correct'], {'delta': 1.0, 'ci95': [1.0, 1.0]})
        self.assertLess(result['brier']['ci95'][1], 0)
        with self.assertRaisesRegex(ValueError, 'identical ordered races'):
            research.paired(a, b.iloc[::-1])

    def test_saved_comparison_keeps_only_whole_matching_races(self):
        data = pd.DataFrame({'race_id': ['A', 'A', 'B', 'B'], 'program_number': ['1', '2'] * 2,
                             'fold': [1] * 4, 'won': [1, 0] * 2})
        for arm in research.ARMS:
            data[arm] = .5
        saved = data[research.MATCH_KEYS].iloc[:3].copy()
        saved['race_date'] = '2023-05-01'
        for arm in research.PRIOR_ARMS:
            saved[arm] = .5
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'saved.csv'
            saved.to_csv(path, index=False)
            with patch.object(prior, '_read_pinned_json',
                              return_value={'saved_predictions_sha256': eq.file_sha256(path)}):
                comparison = research.matched_predictions(data, research.read_saved_predictions(path, Path(tmp)))
        self.assertEqual((comparison['races'], comparison['runners']), (1, 2))
        self.assertEqual(comparison['comparisons']['catboost_24']['paired']['log_loss']['ci95'], [0.0, 0.0])
