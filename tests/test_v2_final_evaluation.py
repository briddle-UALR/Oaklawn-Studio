"""V2.9 final evaluation (tools/v2_final_evaluation.py): pre-registered size rule, freeze integrity, one-time test lock and
the final leakage audit. Synthetic only; no racing data is read."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import v2_final_evaluation as fe   # noqa: E402
import v2_model_lab as lab         # noqa: E402

MANIFEST = {'feature_configs': {'original_49': ['last_speed', 'morning_line_implied']},
            'card_field_consistency': {'cf_field_size_equals_v1_field_size_share': 1.0, 'speed_ref': 0}}


class RuleTests(unittest.TestCase):
    def test_smallest_within_negligible(self):
        order = ['optimized', 'extended', 'enhanced']
        self.assertEqual(fe.choose_size({'optimized': 1.6921, 'extended': 1.6880, 'enhanced': 1.6853}, order), 'enhanced')
        self.assertEqual(fe.choose_size({'optimized': 1.6921, 'extended': 1.6870, 'enhanced': 1.6853}, order), 'extended')
        self.assertEqual(fe.choose_size({'optimized': 1.6860, 'extended': 1.6870, 'enhanced': 1.6853}, order), 'optimized')


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        (self.run / 'v26_selection.json').write_bytes(b'{}')

    def tearDown(self):
        self.tmp.cleanup()

    def test_card_time_features_pass(self):
        out = fe.leakage_audit(MANIFEST, self.run, {'m': {'features': ['last_speed', 'cf_speed_vs_field'], 'no_market': True}})
        self.assertEqual(out['m']['market'], [])
        self.assertIn('scoring_protocol', out)

    def test_refusals(self):
        for cols, no_market in ((['rr_speed_vs_field'], False), (['pt_off_turf'], False), (['field_starters'], False),
                                (['cf_ml_share'], True), (['odds_implied_last'], True), (['morning_line_implied'], True)):
            with self.assertRaises(lab.LabRefused, msg=cols):
                fe.leakage_audit(MANIFEST, self.run, {'m': {'features': cols, 'no_market': no_market}})


class FreezeIntegrityTests(unittest.TestCase):
    def test_changed_artifact_or_second_evaluation_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.pkl').write_bytes(b'abc')
            frozen = {'files': {'model.pkl': fe.sha(d / 'model.pkl')}, 'code_sha256': {c: fe.sha(ROOT / c) for c in fe.CODE_FILES}}
            (d / 'FROZEN.json').write_bytes(json.dumps(frozen).encode())
            fe.verify_frozen(d)
            (d / 'model.pkl').write_bytes(b'abd')
            with self.assertRaises(lab.LabRefused):
                fe.verify_frozen(d)
            (d / 'model.pkl').write_bytes(b'abc')
            (d / 'TEST_EVALUATED.lock').write_bytes(b'opened\n')
            with self.assertRaises(lab.LabRefused):
                fe.stage_evaluate(d, d, d)

    def test_code_change_after_freeze_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            frozen = {'files': {}, 'code_sha256': {fe.CODE_FILES[0]: '0' * 64}}
            (d / 'FROZEN.json').write_bytes(json.dumps(frozen).encode())
            with self.assertRaises(lab.LabRefused):
                fe.verify_frozen(d)


if __name__ == '__main__':
    unittest.main()
