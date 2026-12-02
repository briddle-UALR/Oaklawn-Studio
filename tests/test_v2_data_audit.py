"""V2.0 audit tool (tools/v2_data_audit.py) on a synthetic frame: history status, consistency rules, zero-vs-missing."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import multisource_dataset_v1 as ms  # noqa: E402
import v2_data_audit as va           # noqa: E402


def frame():
    cols = ms.COMMON_FEATURES[:-1] + ms.EQUIBASE_FEATURES
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.random((6, len(cols))), columns=cols)
    f['source'], f['split'], f['track'] = 'equibase_2023', ['train'] * 4 + ['test'] * 2, 'OP'
    f['race_id'], f['entry_id'] = ['A', 'A', 'A', 'B', 'B', 'B'], [f'e{i}' for i in range(6)]
    f['race_date'], f['card_known_as_of'], f['person_stats_as_of'] = '2023-05-02', '2023-04-30', '2023-05-01'
    f['identity_verified'] = [1, 1, 1, 1, 1, 0]
    f['first_time_starter'] = [0, 1, 0, 0, 0, np.nan]
    f['recent_lines_known'] = [3, 0, 2, 4, 1, np.nan]
    f[['is_dirt', 'is_turf', 'is_synthetic']] = [1, 0, 0]
    f['post_position'], f['field_size'] = [1, 2, 9, 1, 2, 3], 8
    f['works_last_30d'] = [0, 0, 1, 2, 0, np.nan]
    f['days_since_last_work'] = [np.nan, 5, 6, 7, 40, np.nan]
    return f


class AuditTests(unittest.TestCase):
    def test_history_status(self):
        status = va.history_status(frame())
        self.assertEqual(list(status), ['lines_known', 'first_time_starter', 'lines_known', 'lines_known', 'lines_known', 'unverified'])

    def test_rules_and_zero_vs_missing(self):
        f = frame()
        manifest = {'feature_sets': {'equibase_full': ms.COMMON_FEATURES[:-1] + ms.EQUIBASE_FEATURES}, 'build_id': 'x'}
        report = va.audit(f, manifest)
        self.assertEqual(report['consistency']['post_gt_field_size']['rows'], 1)
        self.assertEqual(report['consistency']['card_known_on_or_after_race']['rows'], 0)
        self.assertEqual(report['zero_vs_missing']['works_last_30d_zero_with_no_work_record'], 1)
        self.assertEqual(report['zero_vs_missing']['works_last_30d_zero_with_work_record'], 2)
        self.assertEqual(len(report['features']), 49)


if __name__ == '__main__':
    unittest.main()
