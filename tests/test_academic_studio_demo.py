"""AI Prediction Demo (/ai-demo, web/academic_demo.py): route, race selector, real model inference, race probabilities,
outcomes only after prediction, reveal leaves predictions unchanged, missing/tampered artifacts, no activation, no
database or arbitrary-path access. Uses a SYNTHETIC dataset and a tiny synthetic experiment in a temporary folder;
one test class reads the real academic artifacts read-only when they exist."""
import ast
import re
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import academic_dataset_v1 as ad
import academic_demo as demo
import academic_training_experiment_v1 as ex
import app as studio
from test_academic_training_experiment_v1 import TINY_TABNET, synthetic_entrants

REAL_DATASET, REAL_EXPERIMENT = demo.DATASET_DIR, demo.EXPERIMENT_DIR


class SyntheticDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='acad_demo_'))
        cls.dataset = ad.write(ad.build(synthetic_entrants(), {'source': 'synthetic', 'source_files': [{'license': 'CC0-1.0 (test)'}]}),
                               cls.tmp / 'datasets')
        cls.experiment = ex.run(cls.dataset, cls.tmp / 'experiments', tabnet_cfg=TINY_TABNET, log=lambda *_: None)
        cls.client = studio.app.test_client()

    @classmethod
    def tearDownClass(cls):
        demo._cache.clear()
        shutil.rmtree(cls.tmp, True)

    def setUp(self):
        demo._cache.clear()
        p = patch.multiple(demo, DATASET_DIR=self.dataset, EXPERIMENT_DIR=self.experiment)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(demo._cache.clear)

    def races(self):
        return [r['race_id'] for r in demo.races(demo.state())]


class RouteTests(SyntheticDemo):
    def test_page_renders_with_disclaimers_selector_and_active_nav(self):
        r = self.client.get('/ai-demo')
        body = r.get_data(as_text=True)
        self.assertEqual(r.status_code, 200)
        for text in ('Historical Hong Kong Racing', 'Not an Oaklawn-trained model', 'Not a live betting system',
                     'Historical source dates are obscured', 'Predictions are probabilities, not guarantees', 'id="predict-button"'):
            self.assertIn(text, body)
        self.assertEqual(len(re.findall(r'<option value="S:', body)), len(self.races()))
        # Predictions opens the upcoming card; archived comparisons and demos remain in that section.
        self.assertRegex(body, r'class="nav-item active" href="/predictions/race-day"><svg class="ico">.*?</svg>Predictions</a>')
        self.assertIn('href="/predictions">Archived research results</a>', body)
        self.assertIn('class="nav-subitem active" href="/ai-demo/research" aria-current="page">Research demos</a>', body)
        self.assertNotIn('style="', body)
        self.assertNotIn('id="prediction"', body)                          # no prediction until asked

    def test_selector_and_unknown_or_path_like_race_ids(self):
        race = self.races()[3]
        self.assertIn(f'race ID {race}', self.client.get(f'/ai-demo?race={race}').get_data(as_text=True))
        for bad in ('S:999:9', '../../data/oaklawn_public.sqlite3', 'C:\\Windows\\win.ini'):
            r = self.client.get('/ai-demo', query_string={'race': bad, 'predict': '1'})
            self.assertEqual(r.status_code, 200)
            self.assertIn(f'race ID {self.races()[0]}', r.get_data(as_text=True))   # falls back; nothing opened

    def test_predict_runs_the_saved_model_and_reveal_does_not_change_it(self):
        race = self.races()[5]
        from sklearn.linear_model import LogisticRegression          # the saved pipeline's final step
        real = LogisticRegression.predict_proba
        with patch.object(LogisticRegression, 'predict_proba', autospec=True, side_effect=real) as spy:
            body = self.client.get(f'/ai-demo?race={race}&predict=1').get_data(as_text=True)
        self.assertTrue(spy.called)
        self.assertIn('id="prediction"', body)
        self.assertIn('id="reveal-button"', body)
        section = lambda b: re.search(r'<section class="panel demo-result" id="prediction">.*?</section>', b, re.S).group(0)
        self.assertNotIn('Actual finish', section(body))                  # (the saved held-out example below has its own)
        revealed = self.client.get(f'/ai-demo?race={race}&predict=1&reveal=1').get_data(as_text=True)
        rows = lambda b: re.findall(r'<tr class="[^"]*">\s*<td>(\d+)</td><td>(\w+)</td>.*?<b>([\d.]+)%</b>', section(b), re.S)
        self.assertTrue(rows(body))
        self.assertEqual(rows(body), rows(revealed))                       # identical ranks and probabilities
        self.assertIn('Actual finish', section(revealed))
        self.assertIn('Revealing the result did not change any prediction', revealed)

    def test_outcomes_are_read_only_after_the_prediction(self):
        race = self.races()[2]
        read = []
        real = pd.read_csv
        with patch.object(demo.pd, 'read_csv', side_effect=lambda p, *a, **k: (read.append(Path(p).name), real(p, *a, **k))[1]):
            self.client.get(f'/ai-demo?race={race}&predict=1')
            self.assertNotIn('labels.csv', read)
            self.client.get(f'/ai-demo?race={race}&predict=1&reveal=1')
        self.assertIn('labels.csv', read)
        with patch.object(demo, 'reveal', side_effect=AssertionError('labels read')):
            self.client.get(f'/ai-demo?race={race}&predict=1')           # predict alone never calls reveal

    def test_missing_tampered_or_non_cc0_artifacts_explain_instead_of_guessing(self):
        with patch.object(demo, 'EXPERIMENT_DIR', self.tmp / 'nope'):
            r = self.client.get('/ai-demo')
        self.assertEqual(r.status_code, 503)
        self.assertIn('The AI demo is unavailable', r.get_data(as_text=True))
        self.assertIn('missing', r.get_data(as_text=True))
        bad = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.copytree(self.experiment, bad / 'exp')
        (bad / 'exp' / 'models' / 'logistic.joblib').write_bytes(b'not the frozen model')
        demo._cache.clear()
        with patch.object(demo, 'EXPERIMENT_DIR', bad / 'exp'):
            r = self.client.get('/ai-demo?predict=1')
        self.assertEqual(r.status_code, 503)
        self.assertIn('does not match its frozen SHA-256', r.get_data(as_text=True))
        self.assertNotIn('id="prediction"', r.get_data(as_text=True))


class InferenceTests(SyntheticDemo):
    def test_probabilities_sum_to_one_rank_correctly_and_match_the_experiment_rule(self):
        st = demo.state()
        for race in self.races()[:10]:
            pred = demo.predict(st, race)
            probs = [p['probability'] for p in pred]
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            self.assertEqual(probs, sorted(probs, reverse=True))
            self.assertEqual([p['rank'] for p in pred], list(range(1, len(pred) + 1)))
            rows = demo.race_card(st, race)
            expected = ex.race_probabilities(rows, st['model'].predict_proba(rows[st['cols']].to_numpy(float))[:, 1],
                                             st['method'], st['temperature'])
            by_entry = dict(zip(rows['entry_id'], expected))
            for p in pred:
                self.assertAlmostEqual(p['probability'], by_entry[p['entry_id']], places=12)
            self.assertNotIn('won', pred[0])
        self.assertEqual(demo.predict(st, self.races()[0]), demo.predict(st, self.races()[0]))   # deterministic

    def test_only_validation_races_and_no_outcome_columns_are_loaded(self):
        st = demo.state()
        self.assertEqual(set(st['demo']['split']), {'validation'})
        self.assertFalse({'won', 'finish_position', 'lengths_behind', 'market_final_odds'} & set(st['demo'].columns))


class SafetyTests(SyntheticDemo):
    def test_no_database_access_no_writes_no_activation(self):
        models_before = sorted(p.name for p in (ROOT / 'models').iterdir())
        exp_before = {p: p.read_bytes() for p in self.experiment.rglob('*') if p.is_file()}
        race = self.races()[1]
        with patch.object(sqlite3, 'connect', side_effect=AssertionError('database opened')):
            for q in ('', f'?race={race}&predict=1', f'?race={race}&predict=1&reveal=1'):
                self.assertEqual(self.client.get('/ai-demo' + q).status_code, 200)
        self.assertEqual(sorted(p.name for p in (ROOT / 'models').iterdir()), models_before)
        self.assertEqual({p: p.read_bytes() for p in self.experiment.rglob('*') if p.is_file()}, exp_before)
        self.assertEqual(self.client.post('/ai-demo').status_code, 400)     # CSRF-protected; no POST route at all

    def test_the_demo_code_never_trains_activates_or_takes_paths_from_requests(self):
        source = (ROOT / 'web' / 'academic_demo.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', '') for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self.assertFalse(called & {'fit', 'fit_transform', 'train', 'activate_candidate', 'connect', 'write_text', 'write_bytes', 'mkdir', 'to_csv', 'dump'})
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        self.assertFalse(names & {'request', 'training_gate', 'model_lab', 'sqlite3'})
        route = re.search(r"@app.get\('/ai-demo'\).*?(?=\n@app\.)", (ROOT / 'web' / 'app.py').read_text(encoding='utf-8'), re.S).group(0)
        for forbidden in ('model_lab', 'training_gate', 'activate', 'sqlite3', 'open(', 'Path(request'):
            self.assertNotIn(forbidden, route)
        self.assertFalse((ROOT / 'models' / 'model_meta.json').exists())


class RealArtifactTests(unittest.TestCase):
    """The real CC0 artifacts, read-only: the page shows the saved experiment's own figures."""
    @classmethod
    def setUpClass(cls):
        if not (REAL_DATASET.is_dir() and REAL_EXPERIMENT.is_dir()):
            raise unittest.SkipTest('academic artifacts not present on this machine')
        demo._cache.clear()

    @classmethod
    def tearDownClass(cls):
        demo._cache.clear()

    def test_saved_figures_and_a_real_prediction(self):
        import json
        test = json.loads((REAL_EXPERIMENT / 'test_metrics.json').read_text(encoding='utf-8'))
        perf = demo.performance(demo.state())
        self.assertEqual(perf['final']['accuracy'], test['results'][test['final_model']]['summary']['top_pick_accuracy'])
        self.assertEqual(perf['final']['key'], 'logistic/softmax')
        self.assertEqual(perf['tabnet']['key'], 'tabnet/softmax')
        body = studio.app.test_client().get('/ai-demo').get_data(as_text=True)
        for text in (f"{100 * perf['final']['accuracy']:.1f}%", f"{100 * perf['tabnet']['accuracy']:.1f}%",
                     f"{100 * perf['random_accuracy']:.1f}%", 'The simpler model won'):
            self.assertIn(text, body)
        st = demo.state()
        race = demo.races(st)[0]['race_id']
        pred = demo.predict(st, race)
        self.assertAlmostEqual(sum(p['probability'] for p in pred), 1.0, places=9)
        self.assertEqual(len(st['demo']['race_id'].unique()), st['config']['splits']['validation']['races'])


if __name__ == '__main__':
    unittest.main()
