"""Reduced feature contract and fail-closed admission."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import v215b_reduced_form_study as study


class ReducedFormTests(unittest.TestCase):
    def test_contract_is_an_ordered_projection_without_workout_inputs(self):
        for key, cols in study.CONFIGS.items():
            self.assertEqual(cols, tuple(c for c in study.shared.CONFIGS[key] if c not in study.EXCLUDED))
            self.assertFalse(any('workout' in c or 'speed' in c or 'surface' in c or 'post_position' in c
                                 for c in cols))
        self.assertEqual(tuple(c for c in study.MARKET if c not in study.CONFIGS['odds_free']),
                         ('morning_line_implied', 'morning_line_share', 'morning_line_rank_pct'))

    def test_missing_authorization_refuses_before_reading_data(self):
        with patch.object(study, 'OWNER_RECORD_SHA', None), patch.object(study, '_source') as source:
            with self.assertRaisesRegex(ValueError, 'No pinned authorization'):
                study.admit(*([Path('unavailable')] * 4))
        source.assert_not_called()

    def test_programmatic_fit_requires_admitted_frame(self):
        with self.assertRaisesRegex(ValueError, 'separately admitted'):
            study._fit(object(), None, None, (), None, False)

    def test_owner_record_must_pin_each_feature_file_and_outcomes(self):
        manifest = {
            'contract': study.CONTRACT, 'source_manifest_sha256': study.SOURCE_SHA,
            'configs': study.CONFIGS, 'folds': list(study.prepared.FOLDS),
            'files': {f'features_{arm}.csv': arm for arm in study.CONFIGS},
            'outcomes_sha256': 'outcomes',
        }
        owner = {
            'study': 'V2.15C', 'owner_equibase_permission_confirmed': True,
            'independent_written_licence_verified': False, 'contract': study.CONTRACT,
            'scope': 'local_inactive_academic_equibase_only', 'date_range': ['2023-01-01', '2023-10-31'],
            'dataset_manifest_sha256': 'manifest', 'dataset_files_sha256': manifest['files'],
        }
        with patch.object(study, '_verified') as verify, patch.object(study, '_source') as source:
            verify.side_effect = [verify_result(owner), verify_result(manifest)]
            with self.assertRaisesRegex(ValueError, 'exact reduced files and outcomes'):
                study.admit(*([Path('unavailable')] * 4))
        source.assert_not_called()

    def test_freeze_requires_admitted_frame_before_reading_artifacts(self):
        with self.assertRaisesRegex(ValueError, 'separately admitted'):
            study.freeze(object(), None, None, None, ())


def verify_result(payload):
    from unittest.mock import Mock

    return Mock(**{'read_bytes.return_value': json.dumps(payload).encode()})
