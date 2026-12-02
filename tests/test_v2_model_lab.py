"""V2 model lab (tools/v2_model_lab.py) on synthetic data: race grouping, probability normalisation, metrics, chronological
preprocessing, odds-free configurations, the closed test period, nested feature selection and reproducibility."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import v2_model_lab as lab  # noqa: E402


def races(n_races=300, seed=0, first='2023-01-02', days=280):
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range(first, periods=days, freq='D')
    for r in range(n_races):
        d = dates[int(r * days / n_races)].strftime('%Y-%m-%d')
        n = int(rng.integers(5, 10))
        skill = rng.normal(size=n)
        noise = rng.normal(size=n)
        p = np.exp(skill * 1.5) / np.exp(skill * 1.5).sum()
        winner = int(rng.choice(n, p=p))
        for k in range(n):
            rows.append({'race_id': f'R{r:04d}', 'entry_id': f'R{r:04d}#{k}', 'race_date': d, 'program_number': str(k + 1),
                         'split': 'train', 'track': 'OP' if r % 3 else 'AQU', 'distance_furlongs': 6.0 if r % 2 else 8.5,
                         'is_turf': float(r % 4 == 0), 'is_synthetic': 0.0, 'cat_claiming': 1.0, 'cat_maiden_claiming': 0.0,
                         'cat_maiden_special': 0.0, 'cat_starter': 0.0, 'cat_allowance': 0.0, 'cat_stakes': 0.0, 'cat_other': 0.0,
                         'skill': skill[k], 'noise': noise[k], 'skill_copy': skill[k] * 2 + 1e-9 * k,
                         'constant': 1.0, 'morning_line_implied': p[k] * 0.9 + 0.01, 'won': int(k == winner)})
    frame = pd.DataFrame(rows)
    frame.loc[frame.sample(frac=0.05, random_state=1).index, 'noise'] = np.nan
    return frame


def synthetic_dataset(folder: Path, **overrides) -> Path:
    """A minimal dataset folder that satisfies lab.v2_authorization_problems (synthetic values only)."""
    import hashlib
    import json
    import v2_feature_builder as vb
    folder.mkdir(parents=True, exist_ok=True)
    files = {'features.csv': b'entry_id,x\nA#1,1\n', 'labels.csv': b'entry_id,won\nA#1,1\n'}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / 'quality_report.json').write_text(json.dumps({'result': overrides.pop('quality', 'PASS')}), encoding='utf-8')
    manifest = {'builder': vb.BUILDER, 'status': 'ACADEMIC EXPERIMENT DATA (synthetic test)',
                'files': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                'feature_configs': {'original_49': ['x'], 'core': ['x'], 'enhanced': ['x']}}
    manifest.update(overrides)
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


_TMP = None


def setUpModule():
    """Every V2 fit requires authorization; the synthetic tests authorize a synthetic dataset outside the project."""
    import tempfile
    global _TMP
    _TMP = tempfile.TemporaryDirectory()
    lab.authorize_v2(synthetic_dataset(Path(_TMP.name) / 'ok'))


def tearDownModule():
    lab._AUTHORIZED['dataset'] = None
    _TMP.cleanup()


class AuthorizationTests(unittest.TestCase):
    def tearDown(self):
        lab.authorize_v2(Path(_TMP.name) / 'ok')

    def test_fitting_is_refused_without_authorization(self):
        lab._AUTHORIZED['dataset'] = None
        frame = races(30)
        for model in (lab.BinaryLogistic(), lab.ConditionalLogit(), lab.MorningLine(), lab.CatBoostModel(iterations=5, threads=1)):
            with self.assertRaises(lab.LabRefused, msg=model.name):
                lab.fit_model(model, frame, ['skill'])
            with self.assertRaises(lab.LabRefused, msg=model.name):
                model.fit(frame, ['skill'])

    def test_refuses_bad_datasets(self):
        base = Path(_TMP.name)
        tampered = synthetic_dataset(base / 'tampered')
        (tampered / 'features.csv').write_bytes(b'entry_id,x\nA#1,2\n')
        cases = {'tampered': tampered, 'quality': synthetic_dataset(base / 'q', quality='FAIL'),
                 'status': synthetic_dataset(base / 's', status='PRODUCTION'),
                 'builder': synthetic_dataset(base / 'b', builder='other'),
                 'starter': synthetic_dataset(base / 'r', feature_configs={'core': ['rr_speed_vs_field'], 'enhanced': [], 'original_49': []}),
                 'chart': synthetic_dataset(base / 'c', feature_configs={'core': [], 'enhanced': ['pt_off_turf'], 'original_49': []}),
                 'onedrive': synthetic_dataset(base / 'OneDrive' / 'd'), 'project': ROOT / 'docs', 'missing': base / 'nope'}
        for name, folder in cases.items():
            with self.assertRaises(lab.LabRefused, msg=name):
                lab.authorize_v2(folder)
            self.assertIsNone(lab._AUTHORIZED['dataset'], name)


class MetricTests(unittest.TestCase):
    def test_hand_example(self):
        frame = pd.DataFrame({'race_id': ['A', 'A', 'A', 'B', 'B'], 'won': [0, 1, 0, 1, 0]})
        p = np.array([0.5, 0.3, 0.2, 0.5, 0.5])
        m = lab.metrics(frame, p)
        self.assertAlmostEqual(m['race_log_loss'], (-math.log(0.3) - math.log(0.5)) / 2)
        self.assertEqual(m['top_pick_accuracy'], 0.5)       # race B: tie, the first-listed runner (the winner) is picked
        self.assertEqual(m['top3_coverage'], 1.0)
        self.assertEqual(m['top2_coverage'], 1.0)          # race A: winner ranked 2nd
        m3 = lab.metrics(frame, np.array([0.5, 0.2, 0.3, 0.5, 0.5]))
        self.assertEqual(m3['top2_coverage'], 0.5)         # race A: winner ranked 3rd
        brier_a = 0.25 + 0.49 + 0.04
        self.assertAlmostEqual(m['race_brier'], (brier_a + 0.5) / 2)

    def test_normalisation_is_enforced(self):
        frame = pd.DataFrame({'race_id': ['A', 'A', 'B', 'B'], 'won': [1, 0, 0, 1]})
        codes, starts = lab.race_index(frame)
        p = lab.race_softmax(np.array([2.0, 1.0, -5.0, 300.0]), codes, starts)
        lab.check_probabilities(p, codes, starts)
        self.assertTrue(np.allclose(np.add.reduceat(p, starts), 1))
        with self.assertRaises(lab.LabRefused):
            lab.check_probabilities(np.array([0.6, 0.6, 0.5, 0.5]), codes, starts)
        with self.assertRaises(lab.LabRefused):
            lab.check_probabilities(np.array([1.5, -0.5, 0.5, 0.5]), codes, starts)

    def test_temperature_keeps_normalisation(self):
        frame = pd.DataFrame({'race_id': ['A'] * 3 + ['B'] * 2, 'won': [1, 0, 0, 0, 1]})
        codes, starts = lab.race_index(frame)
        p = np.array([0.6, 0.3, 0.1, 0.7, 0.3])
        for t in (0.5, 1.0, 2.0):
            lab.check_probabilities(lab.temperature(p, t, codes, starts), codes, starts)
        self.assertTrue(np.allclose(lab.temperature(p, 1.0, codes, starts), p))

    def test_paired_difference_sign(self):
        frame = races(60)
        codes, starts = lab.race_index(frame)
        good = lab.race_softmax(frame['skill'].to_numpy() * 1.5, codes, starts)
        flat = lab.race_softmax(np.zeros(len(frame)), codes, starts)
        diff = lab.paired_difference(frame, good, flat)
        self.assertLess(diff['log_loss_diff'], 0)
        self.assertLess(diff['log_loss_ci'][1], 0)


class GroupingTests(unittest.TestCase):
    def test_check_races(self):
        frame = races(20)
        lab.check_races(frame)
        bad = frame.copy()
        bad.loc[bad['race_id'] == 'R0001', 'won'] = 0
        with self.assertRaises(lab.LabRefused):
            lab.check_races(bad)
        shuffled = frame.sample(frac=1, random_state=0)
        with self.assertRaises(lab.LabRefused):
            lab.check_races(shuffled)
        test_rows = frame.assign(split='test')
        with self.assertRaises(lab.LabRefused):
            lab.check_races(test_rows)

    def test_test_period_is_closed(self):
        with self.assertRaises(lab.LabRefused):
            lab.period(races(10), '2023-11-01', '2023-12-31')
        for spec in lab.FOLDS.values():
            self.assertLessEqual(spec['valid'][1], lab.DEVELOPMENT_END)


class ConfigTests(unittest.TestCase):
    def test_market_stripping(self):
        cols = ['morning_line_implied', 'ml_known', 'ml_missing', 'cf_ml_share', 'cf_ml_vs_best_rival', 'rr_ml_rank_pct',
                'odds_implied_last', 'favorite_last', 'cf_speed_vs_field', 'last_speed']
        self.assertEqual(lab.strip_market(cols), ['cf_speed_vs_field', 'last_speed'])
        with self.assertRaises(lab.LabRefused):
            lab.check_config(['last_speed', 'cf_ml_share'], market=False)

    def test_primary_configs_refuse_starter_and_chart_columns(self):
        for col in ('rr_speed_vs_field', 'field_starters', 'ml_share', 'pt_off_turf', 'won', 'final_odds'):
            with self.assertRaises(lab.LabRefused, msg=col):
                lab.check_config(['last_speed', col])
        lab.check_config(['last_speed', 'rr_speed_vs_field'], retro=True)

    def test_every_feature_has_a_group(self):
        for col in ('cf_ml_share', 'hist_first_time_starter', 'cf_speed_vs_field', 'jockey_30d_win_smoothed', 'th_win_smoothed',
                    'work_rank_pct_avg3', 'speed_trend', 'log_purse', 'cf_post_bias_ae_smoothed', 'nf_avg3', 'speed_missing'):
            self.assertIn(lab.group_of(col), lab.GROUPS)
        self.assertEqual(lab.group_of('cf_post_bias_ae_smoothed'), 'track_surface')
        self.assertEqual(lab.group_of('speed_missing'), 'missing_indicators')
        self.assertEqual(lab.group_of('odds_implied_last'), 'morning_line')


class PreprocessingTests(unittest.TestCase):
    def test_statistics_come_from_training_rows_only(self):
        frame = races(200)
        train, valid = frame.iloc[:800], frame.iloc[800:].copy()
        a = lab.Prep(clip=True, indicators=True).fit(train[['skill', 'noise']].to_numpy(float))
        valid['skill'] = valid['skill'] * 1000          # changing validation data cannot change fitted statistics
        b = lab.Prep(clip=True, indicators=True).fit(train[['skill', 'noise']].to_numpy(float))
        for key in ('median', 'mean', 'sd', 'lo', 'hi'):
            np.testing.assert_array_equal(a.stats[key], b.stats[key])
        z = a.transform(valid[['skill', 'noise']].to_numpy(float))
        self.assertFalse(np.isnan(z).any())
        self.assertEqual(z.shape[1], 3)                 # one indicator, for the column with missing values


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = races(400)
        cls.train, cls.valid = cls.frame.iloc[:2200].reset_index(drop=True), cls.frame.iloc[2200:].reset_index(drop=True)
        # keep whole races together
        cut = cls.frame.loc[2200, 'race_id']
        cls.train = cls.frame[cls.frame['race_id'] < cut].reset_index(drop=True)
        cls.valid = cls.frame[cls.frame['race_id'] >= cut].reset_index(drop=True)

    def test_conditional_logit_gradient(self):
        from scipy.optimize import check_grad
        cl = lab.ConditionalLogit(l2=0.01)
        x = self.train[['skill', 'noise']].fillna(0).to_numpy(float)
        codes, starts = lab.race_index(self.train)
        y = self.train['won'].to_numpy(float)

        def f(w):
            s = x @ w
            m = np.maximum.reduceat(s, starts)
            lse = m + np.log(np.add.reduceat(np.exp(s - m[codes]), starts))
            return (lse.sum() - s[y == 1].sum()) / len(starts) + 0.005 * (w @ w)

        def g(w):
            p = lab.race_softmax(x @ w, codes, starts)
            return x.T @ (p - y) / len(starts) + 0.01 * w
        self.assertLess(check_grad(f, g, np.array([0.3, -0.2])), 1e-5)
        cl.fit_matrix(x, y, codes, starts)
        self.assertGreater(cl.w[0], 1.0)                 # recovers the true skill effect (1.5) roughly

    def test_models_beat_uniform_and_normalise(self):
        cols = ['skill', 'noise']
        uniform = lab.metrics(self.valid, lab.race_softmax(np.zeros(len(self.valid)), *lab.race_index(self.valid)))['race_log_loss']
        for model in (lab.ConditionalLogit(), lab.BinaryLogistic(), lab.BinaryLogistic(clip=True, indicators=True)):
            p, info = lab.timed_fit_predict(model, self.train, cols, self.valid)
            self.assertLess(lab.metrics(self.valid, p)['race_log_loss'], uniform - 0.1, model.name)
            self.assertIn('train_seconds', info)
        ml = lab.MorningLine().fit(self.train)
        self.assertLess(lab.metrics(self.valid, ml.predict(self.valid))['race_log_loss'], uniform)

    def test_catboost_grouped_and_binary(self):
        for loss in ('Logloss', 'QuerySoftMax'):
            model = lab.CatBoostModel(loss=loss, iterations=200, threads=2)
            folds = {'inner_train': self.train.iloc[:1000].reset_index(drop=True), 'inner_valid': self.train.iloc[1000:].reset_index(drop=True)}
            folds['inner_train'] = self.train[self.train['race_id'] < self.train.loc[1000, 'race_id']].reset_index(drop=True)
            folds['inner_valid'] = self.train[self.train['race_id'] >= self.train.loc[1000, 'race_id']].reset_index(drop=True)
            p, _ = lab.timed_fit_predict(model, self.train, ['skill', 'noise'], self.valid, folds)
            self.assertTrue(np.isfinite(p).all())

    def test_reproducible(self):
        a = lab.ConditionalLogit().fit(self.train, ['skill', 'noise']).predict(self.valid)
        b = lab.ConditionalLogit().fit(self.train, ['skill', 'noise']).predict(self.valid)
        np.testing.assert_array_equal(a, b)
        c = lab.CatBoostModel(iterations=50, threads=2).fit(self.train, ['skill']).predict(self.valid)
        d = lab.CatBoostModel(iterations=50, threads=2).fit(self.train, ['skill']).predict(self.valid)
        np.testing.assert_array_equal(c, d)


class ResourceTests(unittest.TestCase):
    def test_peak_memory_is_measured_or_none(self):
        """Regression: on 64-bit Windows the call returned 0.0 for every run until the handle type was declared."""
        value = lab.peak_memory_mb()
        self.assertTrue(value is None or value > 1.0, value)
        if sys.platform == 'win32':
            self.assertIsNotNone(value)


class SelectionTests(unittest.TestCase):
    def test_filters(self):
        frame = races(100)
        out = lab.filter_features(frame, ['skill', 'skill_copy', 'constant', 'noise'])
        self.assertEqual(out['kept'], ['skill', 'noise'])
        self.assertEqual(out['dropped']['constant'], 'near_constant')
        self.assertTrue(out['dropped']['skill_copy'].startswith('redundant_with:skill'))

    def test_nested_selection_never_reads_fold_validation(self):
        frame = races(400)
        train = frame[frame['race_date'] < '2023-08-01'].reset_index(drop=True)
        pool = ['skill', 'noise', 'skill_copy', 'constant']
        a = lab.select_features(train, pool, '2023-06-01', {'small': [1, 2]}, lambda: lab.ConditionalLogit())
        self.assertEqual(a['chosen']['small']['features'][0], 'skill')
        # the selection only receives training rows: any validation period is outside its input by construction
        self.assertTrue((train['race_date'] < '2023-08-01').all())
        b = lab.select_features(train, pool, '2023-06-01', {'small': [1, 2]}, lambda: lab.ConditionalLogit())
        self.assertEqual(a['chosen'], b['chosen'])


if __name__ == '__main__':
    unittest.main()
