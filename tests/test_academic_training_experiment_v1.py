"""tools/academic_training_experiment_v1.py on a SYNTHETIC frozen dataset (never the real one): split isolation,
train-only preprocessing, no label leakage, race probabilities, determinism, artifact loading, test-once, isolation."""
import ast
import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'models')]
import academic_dataset_v1 as ad
import academic_training_experiment_v1 as ex

TINY_TABNET = dict(ex.TABNET, n_d=8, n_a=8, n_steps=3, max_epochs=3, patience=2, batch_size=256, virtual_batch_size=64)


def synthetic_entrants(seed=3, dates=30, races_per_date=3, runners=8):
    rng = np.random.default_rng(seed)
    rows, n = [], 0
    for d in range(dates):
        date = (pd.Timestamp('2001-01-01') + pd.Timedelta(days=7 * d)).date().isoformat()
        for k in range(races_per_date):
            ability = rng.normal(size=runners)
            horses = rng.choice(60, size=runners, replace=False)
            order = np.argsort(-(ability + rng.normal(scale=0.7, size=runners)))
            finish = np.empty(runners, int)
            finish[order] = np.arange(1, runners + 1)
            for i in range(runners):
                rows.append({'race_id': f'S:{d}:{k}', 'race_date': date, 'track': 'ST', 'race_number': k + 1, 'surface': 'Turf',
                             'distance_m': 1200.0, 'race_class': 4.0, 'race_prize': 1e5, 'program_number': str(i + 1),
                             'horse_id': str(horses[i]), 'jockey_id': str(i % 5), 'trainer_id': str(i % 4),
                             'post_position': float(i + 1), 'horse_age': 4.0, 'horse_rating': float(60 + 10 * ability[i]),
                             'declared_weight': 1100.0, 'actual_weight': 126.0, 'finish_position': int(finish[i]),
                             'lengths_behind': 0.0, 'market_final_odds': 5.0, 'source': 'SYN'})
                n += 1
    return pd.DataFrame(rows)


class SyntheticCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='acad_train_'))
        cls.dataset = ad.write(ad.build(synthetic_entrants(), {'source': 'synthetic', 'source_files': [{'license': 'CC0-1.0 (test)'}]}),
                               cls.tmp / 'datasets')
        cls.models_before = sorted(p.name for p in (ROOT / 'models').iterdir())
        cls.calls = []
        real = ex.evaluate_test_once

        def spy(out, features, labels, cols, test, selection, **kw):
            cls.calls.append({'selection_on_disk': (out / 'selection.json').is_file(), 'test_has_won': 'won' in test.columns,
                              'test_splits': set(features.loc[features['entry_id'].isin(test['entry_id']), 'split'])})
            return real(out, features, labels, cols, test, selection, **kw)
        with patch.object(ex, 'evaluate_test_once', spy), patch.object(sqlite3, 'connect', side_effect=AssertionError('database opened')):
            cls.out = ex.run(cls.dataset, cls.tmp / 'experiments', tabnet_cfg=TINY_TABNET, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)


class ExperimentTests(SyntheticCase):
    def test_test_labels_are_read_only_after_the_frozen_selection(self):
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0], {'selection_on_disk': True, 'test_has_won': False, 'test_splits': {'test'}})
        sel = json.loads((self.out / 'selection.json').read_text(encoding='utf-8'))
        self.assertFalse(sel['test_labels_read_before_freeze'])
        self.assertIn('INACTIVE', sel['status'])
        with self.assertRaisesRegex(ex.ExperimentRefused, 'already scored'):     # the test split is scored once
            ex.evaluate_test_once(self.out, None, None, None, None, sel, scored_models={}, candidates={})

    def test_artifacts_reload_and_reproduce_the_test_predictions(self):
        features, labels, manifest = ex.load_dataset(self.dataset)
        cols = ex.feature_columns(manifest)
        test = ex.split(features, labels, 'test', with_labels=True)
        sel = json.loads((self.out / 'selection.json').read_text(encoding='utf-8'))
        for k, a in sel['artifacts'].items():
            self.assertEqual(ex._sha(self.out / a['path']), a['sha256'], k)
        lr = joblib.load(self.out / 'models' / 'logistic.joblib')
        from pytorch_tabnet.tab_model import TabNetClassifier
        tn = TabNetClassifier()
        tn.load_model(str(self.out / sel['artifacts']['tabnet']['path']))
        imp = joblib.load(self.out / 'models' / 'tabnet_imputer.joblib')
        raw = {'logistic': lr.predict_proba(test[cols].to_numpy(float))[:, 1], 'tabnet': ex.tabnet_predict(imp, tn, test[cols].to_numpy(float))}
        name, method = sel['final_model'].split('/')
        probs = ex.race_probabilities(test, raw[name], method, sel['temperature'] or 1.0)
        saved = pd.read_csv(self.out / 'test_predictions.csv')
        np.testing.assert_allclose(probs, saved['probability'].to_numpy(), atol=1e-6)

    def test_race_probabilities_sum_to_one_and_outputs_exist(self):
        saved = pd.read_csv(self.out / 'test_predictions.csv')
        sums = saved.groupby('race_id')['probability'].sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-5)
        self.assertTrue((saved['probability'] >= 0).all())
        self.assertTrue((saved.groupby('race_id')['rank'].min() == 1).all())
        for name in ('config.json', 'validation_metrics.json', 'selection.json', 'test_metrics.json', 'SUMMARY.md'):
            self.assertTrue((self.out / name).is_file(), name)
        val = json.loads((self.out / 'validation_metrics.json').read_text(encoding='utf-8'))
        self.assertEqual(val['tabnet_status'], 'TRAINED')
        self.assertEqual(val['selected'], json.loads((self.out / 'selection.json').read_text(encoding='utf-8'))['final_model'])

    def test_no_activation_no_gate_no_models_folder_change(self):
        self.assertEqual(sorted(p.name for p in (ROOT / 'models').iterdir()), self.models_before)
        source = (ROOT / 'tools' / 'academic_training_experiment_v1.py').read_text(encoding='utf-8')
        names = {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)}
        imported = {a.name for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | \
                   {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)}
        self.assertFalse({'training_gate', 'activate_candidate', 'META_PATH', 'MODEL_DIR'} & (names | imported))
        from_model_lab = {a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and n.module == 'model_lab'
                          for a in n.names}
        self.assertEqual(from_model_lab, {'evaluate'})                           # never model_lab.train / activation
        self.assertNotIn('model_lab', {n.value.id for n in ast.walk(ast.parse(source))
                                       if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)})


class UnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='acad_train_u_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def dataset(self, licence='CC0-1.0'):
        parent = Path(tempfile.mkdtemp(dir=self.tmp))                          # a fresh parent: datasets are never overwritten
        return ad.write(ad.build(synthetic_entrants(dates=6), {'source': 'synthetic', 'source_files': [{'license': licence}]}), parent)

    def test_preprocessing_is_fitted_on_training_rows_only(self):
        ds = self.dataset()
        rng = np.random.default_rng(0)
        x_tr = rng.normal(0, 1, size=(200, 3)); x_tr[::7, 1] = np.nan
        y_tr = (rng.random(200) < 0.2).astype(int)
        model = ex.fit_logistic(x_tr, y_tr, 0.1, dataset=ds)
        np.testing.assert_allclose(model.named_steps['imputer'].statistics_, np.nanmedian(x_tr, axis=0))
        filled = np.where(np.isnan(x_tr), np.nanmedian(x_tr, axis=0), x_tr)
        np.testing.assert_allclose(model.named_steps['scaler'].mean_, filled.mean(axis=0))
        again = ex.fit_logistic(x_tr, y_tr, 0.1, dataset=ds)                  # deterministic
        x_new = rng.normal(5, 1, size=(10, 3))                                # a shifted "validation" set
        np.testing.assert_array_equal(model.predict_proba(x_new), again.predict_proba(x_new))

    def test_fitting_is_refused_outside_the_dec12_approval(self):
        x, y = np.zeros((20, 2)), np.array([0, 1] * 10)
        self.assertEqual(ex.academic_authorization_problems(self.dataset()), [])
        not_cc0 = self.dataset('Equibase terms (unconfirmed)')
        with self.assertRaisesRegex(ex.ExperimentRefused, 'not every source file is CC0'):
            ex.fit_logistic(x, y, 1.0, dataset=not_cc0)
        with self.assertRaisesRegex(ex.ExperimentRefused, 'not every source file is CC0'):
            ex.fit_tabnet(x, y, x, y, TINY_TABNET, dataset=not_cc0)
        tampered = self.dataset()
        (tampered / 'labels.csv').write_bytes((tampered / 'labels.csv').read_bytes() + b'\n')
        with self.assertRaisesRegex(ex.ExperimentRefused, 'differs from the dataset manifest'):
            ex.fit_logistic(x, y, 1.0, dataset=tampered)

    def test_label_columns_are_refused_as_features(self):
        bad = {'feature_columns': ['post_position', 'won'], 'label_columns': ['won']}
        with self.assertRaisesRegex(ex.ExperimentRefused, 'label or outcome'):
            ex.feature_columns(bad)

    def test_race_probabilities_and_grouping(self):
        frame = pd.DataFrame({'race_id': ['a', 'a', 'a', 'b', 'b']})
        raw = np.array([0.2, 0.1, 0.05, 0.3, 0.3])
        for method in ('share', 'softmax'):
            p = ex.race_probabilities(frame, raw, method, 1.7)
            sums = pd.Series(p).groupby(frame['race_id']).sum()
            np.testing.assert_allclose(sums.to_numpy(), 1.0)
            self.assertEqual(int(np.argmax(p[:3])), 0)                         # ranking within a race is kept
        np.testing.assert_allclose(ex.race_probabilities(frame, raw, 'share'), [0.2 / 0.35, 0.1 / 0.35, 0.05 / 0.35, 0.5, 0.5])

    def test_tampered_dataset_and_unsafe_output_are_refused(self):
        tmp = Path(tempfile.mkdtemp(prefix='acad_train_t_'))
        self.addCleanup(shutil.rmtree, tmp, True)
        ds = ad.write(ad.build(synthetic_entrants(dates=6), {'source': 'synthetic', 'source_files': [{'license': 'CC0-1.0'}]}), tmp)
        f = ds / 'features.csv'
        f.write_bytes(f.read_bytes().replace(b'ST', b'HV', 1))
        with self.assertRaisesRegex(ex.ExperimentRefused, 'does not match the dataset manifest'):
            ex.load_dataset(ds)
        for place in (ROOT / 'experiments_never', tmp / 'OneDrive' / 'x'):
            with self.assertRaises(ad.DatasetRefused):
                ex.new_experiment_dir(place)
            self.assertFalse(place.exists())


if __name__ == '__main__':
    unittest.main()
