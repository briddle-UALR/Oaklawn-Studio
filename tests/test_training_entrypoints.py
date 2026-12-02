"""Every way to start model training must pass a fail-closed authorization (entry-point safety).

The production boundary and retained research entry points must authorize their inputs before fitting.
"""
import ast
import inspect
import json
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models'), str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'tests')]
import model_lab as ml
import training_gate as tg
from gate_fixtures import authorized_dataset, sha
from test_model_safety import TempModelDir, synthetic_history

CODE_FOLDERS = ('models', 'tools', 'web', 'scrapers', 'manifest', 'automation')


def project_python_files():
    for folder in CODE_FOLDERS:
        for p in sorted((ROOT / folder).rglob('*.py')):
            if '__pycache__' not in p.parts:
                yield p


# --- 1. production boundary --------------------------------------------------------------------------
class ProductionBoundaryTests(unittest.TestCase):
    def assertRefused(self, dataset, models_dir, reason=''):
        with self.assertRaises(tg.TrainingNotAuthorized) as cm:
            ml.train(dataset, kind='baseline')
        self.assertIn(reason, str(cm.exception))
        self.assertEqual(list(models_dir.iterdir()), [])     # nothing fitted or saved
        return cm.exception

    def test_train_takes_no_approval_argument(self):
        self.assertEqual(list(inspect.signature(ml.train).parameters), ['dataset', 'kind', 'max_epochs'])
        self.assertEqual(list(inspect.signature(tg.authorize).parameters), ['dataset_path'])
        with TempModelDir(), authorized_dataset(approve=False) as fx:
            for flag in ({'authorized': True}, {'approved': True}, {'force': True}, {'skip_gate': True}):
                with self.subTest(flag=flag), self.assertRaises(TypeError):
                    ml.train(fx.dataset, kind='baseline', **flag)

    def test_direct_dataframe_call_is_refused_before_any_fitting(self):
        with TempModelDir() as m, patch.object(ml, 'prepare_data', side_effect=AssertionError('reached fitting')):
            self.assertRefused(synthetic_history(), m.models, 'cannot be authorized')

    def test_forged_authorization_object_is_refused(self):
        fake = tg.TrainingAuthorization('x', 'a' * 64, 'b' * 64, 'build-1', 'now', synthetic_history())
        with TempModelDir() as m:
            for forged in (fake, True, None, {'allowed': True}, ''):
                with self.subTest(forged=type(forged).__name__):
                    self.assertRefused(forged, m.models)

    def test_missing_approvals_refuse_a_direct_call(self):
        # A fully evidenced dataset, but the reviewed-code allow-lists are empty, as in production.
        with TempModelDir() as m, authorized_dataset(approve=False) as fx:
            self.assertRefused(fx.dataset, m.models, 'not an approved validation process')

    def test_missing_evidence_refuses_a_direct_call(self):
        cases = {'manifest': lambda fx: fx.manifest_path.unlink(),
                 'race approval': lambda fx: fx.approve_races(skip=1),
                 'licence': lambda fx: fx.write_manifest({k: v for k, v in fx.full_manifest().items() if k != 'licence'}),
                 'leakage report': lambda fx: fx.write_manifest({k: v for k, v in fx.full_manifest().items() if k != 'leakage_report'})}
        for name, remove in cases.items():
            with self.subTest(name), TempModelDir() as m, authorized_dataset() as fx:
                remove(fx)
                self.assertRefused(fx.dataset, m.models, 'blocked by the quality gate')

    def test_dataset_changed_after_approval_is_refused(self):
        with TempModelDir() as m, authorized_dataset() as fx:
            with closing(sqlite3.connect(fx.dataset)) as c, c:
                c.execute("UPDATE race_results SET horse = 'Changed' WHERE rowid = 1")
            self.assertRefused(fx.dataset, m.models, 'manifest does not name this dataset')

    def test_dataset_changed_during_authorization_is_refused(self):
        real = tg.load_trainer_rows

        def load_then_change(path):
            rows = real(path)
            with closing(sqlite3.connect(path)) as c, c:
                c.execute("UPDATE race_results SET horse = 'Changed' WHERE rowid = 1")
            return rows
        with TempModelDir() as m, authorized_dataset() as fx, \
                patch.object(tg, 'load_trainer_rows', side_effect=load_then_change):
            self.assertRefused(fx.dataset, m.models, 'changed after the gate check')

    def test_gate_error_fails_closed(self):
        with TempModelDir() as m, authorized_dataset() as fx, patch.object(tg, '_evaluate', side_effect=RuntimeError('boom')):
            self.assertRefused(fx.dataset, m.models, 'gate evaluation error')

    def test_production_training_dataset_is_refused(self):
        # Read-only on the real training history; any candidate would go to the temporary models folder.
        with TempModelDir() as m:
            self.assertRefused(tg.trainer_dataset(), m.models, 'blocked by the quality gate')

    def test_authorized_training_fits_exactly_the_evaluated_rows_and_records_provenance(self):
        seen = []
        real_prepare = ml.prepare_data
        with TempModelDir() as m, authorized_dataset() as fx, \
                patch.object(ml, 'prepare_data', side_effect=lambda h, **k: (seen.append(h.copy()), real_prepare(h, **k))[1]):
            meta, _ = ml.train(fx.dataset, kind='baseline')
            expected = tg.load_trainer_rows(fx.dataset)
            self.assertFalse(m.meta.exists())                              # inactive candidate only
            auth = meta['training_authorization']
            self.assertEqual((auth['dataset_sha256'], auth['manifest_sha256'], auth['build_id']),
                             (sha(fx.dataset), sha(fx.manifest_path), 'build-1'))
            saved = json.loads((m.models / f"{meta['version']}.json").read_text(encoding='utf-8'))
            self.assertEqual(saved['training_authorization'], auth)
        self.assertGreaterEqual(len(seen), 2)                              # the gate's check, then the fit
        for frame in seen:
            pd.testing.assert_frame_equal(frame.reset_index(drop=True), expected.reset_index(drop=True))

    def test_gate_and_studio_read_the_same_verification_database(self):
        import verification_data
        self.assertEqual(tg.VERIFICATION_DB.resolve(), verification_data.DB.resolve())


# --- 2. entry-point audit ----------------------------------------------------------------------------
FIT_METHODS = {'fit', 'fit_transform', 'partial_fit'}
ALLOWED_FIT_SITES = {('models/model_lab.py', 'train'): 'authorize',
                     # DEC-12 (2026-10-30): the separate, inactive academic experiment on CC0 data only
                     ('tools/academic_training_experiment_v1.py', 'fit_logistic'): 'academic_authorization_problems',
                     ('tools/academic_training_experiment_v1.py', 'fit_tabnet'): 'academic_authorization_problems',
                     # DEC-13 (2026-10-31): the separate, inactive multi-source academic experiment
                     ('tools/multisource_training_v1.py', 'fit_logistic'): 'multisource_authorization_problems',
                     ('tools/multisource_training_v1.py', 'fit_tabnet'): 'multisource_authorization_problems',
                     # V2 batch 2 (2026-12-01): the owner-authorized, inactive academic V2.6-V2.8 experiment
                     ('tools/v2_model_lab.py', '_fit_estimator'): 'require_v2_authorization',
                     ('tools/v2_model_lab.py', 'fit_model'): 'require_v2_authorization',
                     # V2.12C-B fits bind to the exact owner-approved development dataset.
                     ('tools/v212_form_research.py', 'fit_arm'): 'require_v212_authorization',
                     ('tools/v213e_form_research.py', 'fit_arm'): 'require_v213e_authorization',
                     ('tools/v215b_reduced_form_study.py', '_fit'): 'require_reduced_authorization'}


def enclosing_functions(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


class EntryPointAuditTests(unittest.TestCase):
    def test_only_authorized_functions_fit_models(self):
        sites = {}
        for p in project_python_files():
            tree = ast.parse(p.read_text(encoding='utf-8-sig'))
            parents = enclosing_functions(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in FIT_METHODS:
                    fn = node
                    while fn in parents and not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fn = parents[fn]
                    key = (p.relative_to(ROOT).as_posix(), getattr(fn, 'name', '<module>'))
                    sites.setdefault(key, []).append((node.lineno, fn))
        self.assertEqual(set(sites), set(ALLOWED_FIT_SITES))
        for key, calls in sites.items():
            first_fit = min(line for line, _ in calls)
            fn = calls[0][1]
            guard = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)
                     and ALLOWED_FIT_SITES[key] in (getattr(n.func, 'attr', None), getattr(n.func, 'id', None))]
            with self.subTest(key):
                self.assertTrue(guard and min(guard) < first_fit, f'{key}: no authorization before the first fit')

    def test_studio_has_no_training_entrypoint(self):
        callers = []
        for p in project_python_files():
            text = p.read_text(encoding='utf-8-sig')
            tree = ast.parse(text)
            imports_train = any(isinstance(n, ast.ImportFrom) and n.module == 'model_lab'
                                and any(a.name == 'train' for a in n.names) for n in ast.walk(tree))
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and (
                        (isinstance(n.func, ast.Attribute) and n.func.attr == 'train'
                         and getattr(n.func.value, 'id', '') in ('model_lab', 'ml'))
                        or (imports_train and isinstance(n.func, ast.Name) and n.func.id == 'train')):
                    callers.append(p.relative_to(ROOT).as_posix())
        self.assertEqual(callers, [])

    def test_no_background_job_or_scheduled_command_trains(self):
        app = (ROOT / 'web' / 'app.py').read_text(encoding='utf-8')
        targets = {n.keywords[0].value.attr if isinstance(n.keywords[0].value, ast.Attribute) else n.keywords[0].value.id
                   for n in ast.walk(ast.parse(app)) if isinstance(n, ast.Call)
                   and getattr(n.func, 'attr', '') == 'Thread' and n.keywords and n.keywords[0].arg == 'target'}
        self.assertEqual(targets, set())
        for script in ('start_oaklawn.ps1',):
            text = (ROOT / script).read_text(encoding='utf-8-sig')
            with self.subTest(script):
                for word in ('model_lab', '.fit(', '--train'):
                    self.assertNotIn(word, text)
