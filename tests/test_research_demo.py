"""The multi-source views of the AI demo (/ai-demo/research, /ai-demo/future). A synthetic dataset and experiment in a temporary
folder, plus a read-only check of the real artifacts when this machine has them."""
import ast
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import academic_dataset_v1 as ad
import app as studio
import multisource_training_v1 as mst
import research_demo as research
from test_multisource_v1 import QUICK_GRID, QUICK_TRAINING, synthetic_dataset

REAL_DATASET, REAL_EXPERIMENT = research.DATASET_DIR, research.EXPERIMENT_DIR


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='research_demo_'))
        cls.dataset = synthetic_dataset(cls.tmp)
        with patch.object(ad, 'check_output_location', side_effect=lambda p: Path(p)):
            cls.experiment = mst.run(cls.dataset, cls.tmp / 'experiments', tabnet_grid=QUICK_GRID, training=QUICK_TRAINING, log=lambda *_: None)
        cls.client = studio.app.test_client()

    @classmethod
    def tearDownClass(cls):
        research._cache.clear()
        shutil.rmtree(cls.tmp, True)

    def setUp(self):
        research._cache.clear()
        p = patch.multiple(research, DATASET_DIR=self.dataset, EXPERIMENT_DIR=self.experiment)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(research._cache.clear)

    def races(self):
        return [r['race_id'] for r in research.races(research.state(), 'OP')]


class RouteTests(Base):
    def test_page_labels_out_of_sample_model_and_cutoff(self):
        r = self.client.get('/ai-demo/research')
        body = r.get_data(as_text=True)
        self.assertEqual(r.status_code, 200)
        for text in ('Historical winner predictions', 'Out of sample', 'not independently checked', 'NOT A BETTING TOOL', 'Hong Kong demonstration', 'Full-history model', 'id="predict-button"'):
            self.assertIn(text, body)
        self.assertNotIn('id="prediction"', body)
        self.assertNotIn('style="', body)

    def test_three_views_are_linked_with_the_current_one_marked(self):
        for url, label in (('/ai-demo/research', 'Historical predictions'), ('/ai-demo/future', 'Full-history model')):
            body = self.client.get(url).get_data(as_text=True)
            self.assertRegex(body, r'class="demo-tab active" href="' + re.escape(url) + r'"><b>' + label)

    def test_unknown_or_path_like_inputs_fall_back(self):
        first = self.races()[0]
        for bad in ('OP:1999:1', '../../data/x.sqlite3', 'C:\\Windows\\win.ini'):
            r = self.client.get('/ai-demo/research', query_string={'race': bad, 'track': bad, 'predict': '1'})
            self.assertEqual(r.status_code, 200)
            self.assertIn(f'race ID {first}', r.get_data(as_text=True))

    def test_prediction_is_saved_and_reveal_does_not_change_it(self):
        race = self.races()[2]
        section = lambda b: re.search(r'<section class="panel demo-result" id="prediction">.*?</section>', b, re.S).group(0)
        rows = lambda b: re.findall(r'<tr class="[^"]*">\s*<td>(\d+)</td><td>(\w+)</td>.*?<b>([\d.]+)%</b>', section(b), re.S)
        shown = self.client.get(f'/ai-demo/research?track=OP&race={race}&predict=1').get_data(as_text=True)
        revealed = self.client.get(f'/ai-demo/research?track=OP&race={race}&predict=1&reveal=1').get_data(as_text=True)
        self.assertNotIn('Actual finish', section(shown))
        self.assertIn('Actual finish', section(revealed))
        self.assertTrue(rows(shown))
        self.assertEqual(rows(shown), rows(revealed))
        saved = pd.read_csv(self.experiment / 'test_predictions.csv', dtype={'program_number': str})
        saved = saved[saved['race_id'] == race].sort_values('rank')
        self.assertEqual([r[1] for r in rows(shown)], saved['program_number'].tolist())
        self.assertEqual([r[2] for r in rows(shown)], [f'{100 * p:.1f}' for p in saved['probability']])

    def test_prediction_carries_no_outcome(self):
        st = research.state()
        self.assertFalse(set(research.OUTCOME_COLUMNS) & set(st['predictions'].columns))
        self.assertFalse(set(research.OUTCOME_COLUMNS) & set(st['card'].columns))
        self.assertNotIn('won', research.prediction(st, self.races()[0])[0])

    def test_saved_figures_are_shown_unchanged(self):
        metrics = json.loads((self.experiment / 'test_metrics.json').read_text(encoding='utf-8'))
        body = self.client.get('/ai-demo/research').get_data(as_text=True)
        primary = metrics['models'][metrics['primary_model']]['equibase_2023']
        self.assertIn(f"{100 * primary['top_pick_accuracy']:.1f}%", body)
        self.assertIn(f"{primary['race_log_loss']:.3f}", body)

    def test_only_test_split_races_are_listed(self):
        features = pd.read_csv(self.dataset / 'features.csv', low_memory=False)
        test = set(features.loc[(features['split'] == 'test') & (features['source'] == 'equibase_2023'), 'race_id'])
        self.assertEqual(set(self.races()), test)


class FutureTests(Base):
    def test_status_only_with_no_prediction_or_score(self):
        r = self.client.get('/ai-demo/future')
        body = r.get_data(as_text=True)
        self.assertEqual(r.status_code, 200)
        for text in ('Training cutoff', 'NO ACCURACY FIGURE', 'Every eligible past race is in its training data', 'ACADEMIC RESEARCH'):
            self.assertIn(text, body)
        self.assertNotIn('id="prediction"', body)
        self.assertNotIn('Win chance', body)

    def test_changed_model_or_a_score_in_its_metadata_is_refused(self):
        bad = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.copytree(self.experiment, bad / 'exp')
        meta_path = bad / 'exp' / 'final_model' / 'final_model_meta.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        with patch.object(research, 'EXPERIMENT_DIR', bad / 'exp'):
            meta_path.write_text(json.dumps(dict(meta, reported_performance=0.9)), encoding='utf-8')
            self.assertEqual(self.client.get('/ai-demo/future').status_code, 503)
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            (bad / 'exp' / meta['artifact']['path']).write_bytes(b'changed')
            r = self.client.get('/ai-demo/future')
        self.assertEqual(r.status_code, 503)
        self.assertIn('does not match', r.get_data(as_text=True))


class MissingArtifactTests(Base):
    def test_missing_files_explain_instead_of_guessing(self):
        with patch.object(research, 'EXPERIMENT_DIR', self.tmp / 'nope'):
            for url in ('/ai-demo/research', '/ai-demo/future'):
                r = self.client.get(url)
                self.assertEqual(r.status_code, 503)
                self.assertIn('not on this machine', r.get_data(as_text=True))
                self.assertIn('Nothing was guessed', r.get_data(as_text=True))

    def test_inconsistent_predictions_or_dataset_are_refused(self):
        bad = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.copytree(self.experiment, bad / 'exp')
        path = bad / 'exp' / 'test_predictions.csv'
        saved = pd.read_csv(path, dtype={'program_number': str})
        saved['won'] = 1 - saved['won']
        saved.to_csv(path, index=False)
        with patch.object(research, 'EXPERIMENT_DIR', bad / 'exp'):
            r = self.client.get('/ai-demo/research')
        self.assertEqual(r.status_code, 503)
        self.assertIn('do not reproduce the saved test results', r.get_data(as_text=True))
        research._cache.clear()
        changed = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.copytree(self.dataset, changed / 'ds')
        (changed / 'ds' / 'features.csv').write_text('changed', encoding='utf-8')
        with patch.object(research, 'DATASET_DIR', changed / 'ds'):
            r = self.client.get('/ai-demo/research')
        self.assertEqual(r.status_code, 503)
        self.assertIn('does not match the dataset manifest', r.get_data(as_text=True))


class SafetyTests(Base):
    def test_no_database_no_writes(self):
        before = {p: p.read_bytes() for p in self.experiment.rglob('*') if p.is_file()}
        race = self.races()[0]
        with patch.object(sqlite3, 'connect', side_effect=AssertionError('database opened')):
            for url in ('/ai-demo/research', f'/ai-demo/research?track=OP&race={race}&predict=1&reveal=1', '/ai-demo/future'):
                self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual({p: p.read_bytes() for p in self.experiment.rglob('*') if p.is_file()}, before)
        self.assertEqual(self.client.post('/ai-demo/research').status_code, 400)

    def test_code_never_trains_or_activates_or_takes_paths_from_requests(self):
        tree = ast.parse((ROOT / 'web' / 'research_demo.py').read_text(encoding='utf-8'))
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', '') for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self.assertFalse(called & {'fit', 'fit_transform', 'train', 'activate_candidate', 'connect', 'write_text', 'write_bytes', 'mkdir', 'to_csv', 'dump', 'load', 'predict_proba'})
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        self.assertFalse(names & {'request', 'training_gate', 'model_lab', 'sqlite3', 'joblib'})
        self.assertFalse((ROOT / 'models' / 'model_meta.json').exists())


class RealArtifactTests(unittest.TestCase):
    """Read-only, when this machine has the real experiment. The page must show the saved figures."""
    @classmethod
    def setUpClass(cls):
        if not ((REAL_DATASET / 'manifest.json').is_file() and (REAL_EXPERIMENT / 'final_model' / 'final_model_meta.json').is_file()):
            raise unittest.SkipTest('the multi-source research artifacts are not on this machine')
        research._cache.clear()

    @classmethod
    def tearDownClass(cls):
        research._cache.clear()

    def test_saved_predictions_agree_with_saved_metrics_for_all_and_oaklawn(self):
        st = research.state()
        metrics = st['metrics']
        pred = pd.read_csv(REAL_EXPERIMENT / 'test_predictions.csv', dtype={'program_number': str}, keep_default_na=False)
        top = pred[pred['rank'] == 1]
        primary = metrics['models'][metrics['primary_model']]
        self.assertEqual(int(top['won'].sum()), primary['equibase_2023']['correct_top_picks'])
        op = top[top['track'] == 'OP']
        self.assertEqual(int(op['won'].sum()), metrics['oaklawn']['models'][metrics['primary_model']]['correct_top_picks'])
        self.assertEqual(len(op), metrics['oaklawn']['models'][metrics['primary_model']]['races'])

    def test_real_pages_render(self):
        client = studio.app.test_client()
        race = research.races(research.state(), 'OP')[0]['race_id']
        r = client.get(f'/ai-demo/research?track=OP&race={race}&predict=1&reveal=1')
        self.assertEqual(r.status_code, 200)
        self.assertIn('Oaklawn Park', r.get_data(as_text=True))
        self.assertEqual(client.get('/ai-demo/future').status_code, 200)


if __name__ == '__main__':
    unittest.main()
