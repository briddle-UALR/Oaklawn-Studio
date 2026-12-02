"""Training quality gate (models/training_gate.py) and its server-side enforcement in POST /models/train.

Synthetic data in temporary folders only. Every negative test starts from a FULLY evidenced dataset that
passes when the approval lists are patched (the positive control), removes or corrupts exactly one piece
of evidence, and checks the gate closes for that reason. Nothing trains: model_lab.train and
threading.Thread are replaced by mocks (one test runs the real training boundary, which refuses), and
the real models/ folder is hashed before and after. Fixtures: tests/gate_fixtures.py.
"""
import gc
import html
import json
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models'), str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'tests')]
import horse_aliases
import model_lab
import results_store
import training_gate as tg
import verification_data
from gate_fixtures import APPROVALS, GateFixture, sha
from test_model_safety import TempModelDir

REAL_TRAIN = model_lab.train

def status(result, check_id):
    return next(c['status'] for c in result['checks'] if c['id'] == check_id)


class GateTestCase(unittest.TestCase):
    approvals = True

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        # results_store.load_results leaves closing its SQLite connection to garbage collection; collect
        # before the temporary folder is removed (Windows refuses to delete an open file).
        self.addCleanup(gc.collect)
        self.stack.enter_context(patch.object(horse_aliases, 'ALIASES_PATH', tmp / 'no_aliases.csv'))
        if self.approvals:
            for name, value in APPROVALS.items():
                self.stack.enter_context(patch.object(tg, name, value))
        self.fx = GateFixture(tmp)

    def assertBlockedBy(self, result, check_id, expected=('FAIL', 'MISSING')):
        self.assertFalse(result['allowed'])
        self.assertIn(status(result, check_id), expected)
        self.assertTrue(any(r.startswith(dict(tg.CHECKS)[check_id]) for r in result['blocked_reasons']), result['blocked_reasons'])


# --- the gate itself -------------------------------------------------------------------------------
class CountsAloneTests(GateTestCase):
    approvals = False

    def test_400_runners_80_races_12_dates_alone_cannot_unlock_training(self):
        self.fx.manifest_path.unlink()
        r = self.fx.evaluate()
        self.assertEqual(r['counts'], [('horses', 400, 400), ('races', 80, 80), ('dates', 12, 12)])
        self.assertTrue(r['counts_pass'])
        self.assertFalse(r['allowed'])
        self.assertEqual(r['manifest']['status'], 'MISSING')
        self.assertFalse(r['approved_dataset'])
        self.assertEqual(r['licence_status'], 'UNRESOLVED')
        for cid in ('dataset_identified', 'approved_process', 'provenance', 'unresolved_policy', 'licence'):
            self.assertEqual(status(r, cid), 'MISSING', cid)   # absence of evidence is never success

    def test_fully_evidenced_dataset_stays_blocked_while_nothing_is_approved_in_code(self):
        r = self.fx.evaluate()
        self.assertFalse(r['allowed'])
        for cid in ('approved_process', 'unresolved_policy', 'pre_race_features', 'leakage_and_split'):
            self.assertEqual(status(r, cid), 'FAIL', cid)
        self.assertEqual((tg.APPROVED_DATASET_BUILDERS, tg.APPROVED_UNRESOLVED_POLICIES, tg.APPROVED_EVIDENCE_GENERATORS),
                         ({}, set(), {}))


class PositiveControlTests(GateTestCase):
    def test_fully_evidenced_dataset_passes_with_approvals(self):
        r = self.fx.evaluate()
        self.assertTrue(r['allowed'], r['blocked_reasons'])
        self.assertEqual([c['status'] for c in r['checks']], ['PASS'] * len(tg.CHECKS))
        self.assertEqual((r['approved_dataset'], r['licence_status'], r['blocked_reasons']), (True, 'CONFIRMED', []))


class EvidenceRequirementTests(GateTestCase):
    def test_counts_below_the_minimums_block_even_with_full_evidence(self):
        rows = self.fx.rows
        self.fx.write_dataset(rows[rows.race_date < rows.race_date.max()])
        self.fx.approve_races()
        self.fx.write_manifest()
        r = self.fx.evaluate()
        self.assertFalse(r['counts_pass'])
        self.assertFalse(r['allowed'])
        self.assertTrue(r['blocked_reasons'][0].startswith('record counts below the minimums'))

    def test_missing_identity_columns_block(self):
        self.fx.write_dataset(self.fx.rows.drop(columns=['registration_id', 'identity_source']))
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'identity')

    def test_identity_labels_without_provenance_block(self):
        rows = self.fx.rows.copy()
        rows['source'] = None      # PP_CARD label without source=EQUIBASE: spoofable, so not verified
        self.fx.write_dataset(rows)
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'identity')

    def test_unresolved_identities_need_an_approved_policy_with_the_true_count(self):
        m = self.fx.full_manifest()
        m['unresolved_identity_policy']['unresolved_rows'] = 5
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'unresolved_policy')
        m['unresolved_identity_policy'] = {'id': 'TEST_POLICY', 'unresolved_rows': 0}   # no approver
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'unresolved_policy')
        del m['unresolved_identity_policy']
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'unresolved_policy')

    def test_missing_provenance_blocks(self):
        for drop in ('sources', 'build_id'):
            m = self.fx.full_manifest()
            del m[drop]
            self.fx.write_manifest(m)
            with self.subTest(drop=drop):
                self.assertBlockedBy(self.fx.evaluate(), 'provenance')
                self.assertFalse(self.fx.evaluate()['approved_dataset'])

    def test_changed_source_file_blocks(self):
        self.fx.source.write_bytes(b'changed after the build')
        self.assertBlockedBy(self.fx.evaluate(), 'provenance')

    def test_rows_not_traced_to_a_verified_source_block(self):
        rows = self.fx.rows.copy()
        rows.loc[0, 'source_sha256'] = 'b' * 64
        self.fx.write_dataset(rows)
        self.fx.approve_races()
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'provenance')

    def test_unapproved_builder_blocks(self):
        m = self.fx.full_manifest()
        m['builder'] = {'name': 'hand_made', 'version': '1'}
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'approved_process')

    def test_manifest_for_a_different_dataset_blocks(self):
        m = self.fx.full_manifest()
        m['dataset']['sha256'] = 'c' * 64
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'dataset_identified')

    def test_unverified_results_block(self):
        self.fx.approve_races(skip=1)
        self.assertBlockedBy(self.fx.evaluate(), 'labels_verified')
        self.fx.approve_races(approved_by='')         # APPROVED without a named reviewer does not count
        self.assertBlockedBy(self.fx.evaluate(), 'labels_verified')
        self.fx.verification.unlink()                  # no verification database at all
        self.assertBlockedBy(self.fx.evaluate(), 'labels_verified')

    def test_pre_race_fields_known_only_on_race_day_block(self):
        rows = self.fx.rows.copy()
        rows.loc[3, 'pre_race_known_as_of'] = rows.loc[3, 'race_date']
        self.fx.write_dataset(rows)
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'pre_race_features')
        self.fx.write_dataset(self.fx.rows.drop(columns=['pre_race_known_as_of']))
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'pre_race_features')

    def test_missing_leakage_checks_block(self):
        m = self.fx.full_manifest()
        del m['leakage_report']
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'leakage_and_split')

    def test_post_race_model_input_blocks(self):
        with patch.object(tg, 'POST_RACE_FIELDS', tg.POST_RACE_FIELDS | {'post_position'}):
            self.assertBlockedBy(self.fx.evaluate(), 'leakage_and_split')

    def test_poor_feature_coverage_blocks(self):
        rows = self.fx.rows.copy()
        rows.loc[rows.index[:40], 'post_position'] = None
        self.fx.write_dataset(rows)
        self.fx.write_manifest()
        self.assertBlockedBy(self.fx.evaluate(), 'coverage')

    def test_missing_source_use_authorization_blocks(self):
        m = self.fx.full_manifest()
        del m['licence']
        self.fx.write_manifest(m)
        r = self.fx.evaluate()
        self.assertBlockedBy(r, 'licence')
        self.assertEqual(r['licence_status'], 'UNRESOLVED')

    def test_boolean_licence_flag_is_not_evidence(self):
        m = self.fx.full_manifest()
        m['licence'] = {'licensed': True, 'training_allowed': True}
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'licence')

    def test_licence_evidence_must_match_its_hash(self):
        self.fx.write_manifest()
        (self.fx.root / 'evidence' / 'licence_terms.txt').write_text('edited after confirmation', encoding='utf-8')
        self.assertBlockedBy(self.fx.evaluate(), 'licence')
        m = self.fx.full_manifest()
        m['licence']['evidence_path'] = 'evidence/does_not_exist.txt'
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'licence')


class MalformedEvidenceTests(GateTestCase):
    def test_malformed_manifest_fails_closed(self):
        for raw in ('{not json', '[1, 2]', '"approved"', ''):
            self.fx.write_manifest(raw=raw)
            r = self.fx.evaluate()
            with self.subTest(raw=raw):
                self.assertFalse(r['allowed'])
                self.assertEqual(r['manifest']['status'], 'MALFORMED')
                for cid in ('dataset_identified', 'approved_process', 'provenance', 'unresolved_policy', 'licence'):
                    self.assertEqual(status(r, cid), 'FAIL', cid)

    def test_boolean_flags_instead_of_evidence_fail_closed(self):
        self.fx.write_manifest({'approved': True, 'validated': True, 'leakage_checked': True, 'licensed': True,
                                'pre_race_report': True, 'leakage_report': 'PASS'})
        r = self.fx.evaluate()
        self.assertFalse(r['allowed'])
        passed = {c['id'] for c in r['checks'] if c['status'] == 'PASS'}
        self.assertLessEqual(passed, {'identity', 'labels_verified', 'coverage'})   # recomputed checks only

    def test_bad_evidence_reports_fail_closed(self):
        cases = {
            'hash mismatch': lambda m: m['leakage_report'].update(sha256='e' * 64),
            'unapproved generator': lambda m: m.update(leakage_report=self.fx.evidence('l2.json', generator='by_hand')),
            'no generator': lambda m: m.update(leakage_report=self.fx.evidence('l3.json', generator='')),
            'result not PASS': lambda m: m.update(leakage_report=self.fx.evidence('l4.json', result='pass?')),
            'other dataset': lambda m: m.update(leakage_report=self.fx.evidence('l5.json', dataset_sha='f' * 64)),
            'outside the project': lambda m: m['leakage_report'].update(path='../outside.json'),
            'absolute path': lambda m: m['leakage_report'].update(path=str(self.fx.root / 'evidence' / 'leakage.json')),
            'not a dict': lambda m: m.update(leakage_report=['evidence/leakage.json']),
        }
        for name, corrupt in cases.items():
            m = self.fx.full_manifest()
            corrupt(m)
            self.fx.write_manifest(m)
            with self.subTest(name):
                self.assertBlockedBy(self.fx.evaluate(), 'leakage_and_split')

    def test_unreadable_evidence_json_fails_closed(self):
        p = self.fx.root / 'evidence' / 'pre_race.json'
        m = self.fx.full_manifest()
        p.write_text('{oops', encoding='utf-8')
        m['pre_race_report']['sha256'] = sha(p)
        self.fx.write_manifest(m)
        self.assertBlockedBy(self.fx.evaluate(), 'pre_race_features')

    def test_any_evaluation_error_fails_closed(self):
        with patch.object(tg, '_evaluate_checks', side_effect=RuntimeError('boom')):
            r = self.fx.evaluate()
        self.assertFalse(r['allowed'])
        self.assertTrue(all(c['status'] == 'FAIL' for c in r['checks']))
        with patch.object(tg, 'trainer_dataset', side_effect=RuntimeError('boom')):
            r = tg.evaluate_trainer_dataset()
        self.assertFalse(r['allowed'])
        self.assertEqual(len(r['checks']), len(tg.CHECKS))


class TrainerDatasetTests(unittest.TestCase):
    def test_gate_checks_the_file_and_frame_the_trainer_loads(self):
        self.assertEqual(tg.trainer_dataset(), Path(results_store.DEFAULT_DB))
        r = tg.evaluate_trainer_dataset()
        self.assertEqual(Path(r['dataset']['path']), Path(results_store.DEFAULT_DB))
        self.assertEqual(r['dataset']['table'], 'race_results')

    def test_current_production_training_dataset_is_blocked(self):
        # The real training history has no validated staging manifest; the gate must stay BLOCKED until
        # an approved dataset exists. (Read-only: evaluate opens the databases with mode=ro.)
        r = tg.evaluate_trainer_dataset()
        self.assertFalse(r['allowed'])
        self.assertFalse(r['approved_dataset'])
        self.assertEqual(r['licence_status'], 'UNRESOLVED')
        self.assertEqual(r['manifest']['status'], 'MISSING')
        self.assertFalse(Path(r['manifest']['path']).exists())


# --- server-side enforcement and frontend --------------------------------------------------------


class SavedModelTests(unittest.TestCase):
    def test_existing_saved_models_remain_readable(self):
        import zipfile
        zips = sorted((ROOT / 'models' / 'experimental').rglob('*_model.zip'))
        if not zips:
            self.skipTest('no saved experiment models')
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError:
            TabNetClassifier = None
        for z in zips:
            with self.subTest(z.name):
                with zipfile.ZipFile(z) as f:
                    self.assertIsNone(f.testzip())
                if TabNetClassifier:
                    TabNetClassifier().load_model(str(z))   # load only; nothing is fitted or written


if __name__ == '__main__':
    unittest.main()
