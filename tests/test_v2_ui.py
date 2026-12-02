"""V2.10 Studio overhaul: six-section navigation, import steps, Data Quality, Model Lab research results, saved research
predictions, missing/changed artifact handling, refusal of new-race prediction and the closed test split.

Synthetic artifacts are used where possible; tests that need this machine's research files skip when they are absent."""
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))

import app as studio            # noqa: E402
import v2_research as research  # noqa: E402

SECTIONS = ['Overview', 'Import Data', 'Race Database', 'Data Quality', 'Model Lab', 'Predictions']


def research_present() -> bool:
    try:
        research.view()
        return True
    except Exception:  # noqa: BLE001
        return False


class EnvDirs:
    """Point the research module at given folders for one test, then restore."""
    def __init__(self, frozen, view=None):
        self.values = {research.ENV_FROZEN: str(frozen), research.ENV_VIEW: str(view or frozen)}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.values}
        os.environ.update(self.values)
        research._cache.clear()

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        research._cache.clear()


class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()

    def side(self, url):
        body = self.client.get(url).get_data(as_text=True)
        return re.search(r'<nav class="navlist".*?</nav>', body, re.S).group(0)

    def test_six_primary_sections_in_order(self):
        labels = re.findall(r'class="nav-item[^"]*" href="[^"]+"[^>]*><svg class="ico">.*?</svg>([^<]+)</a>', self.side('/'))
        self.assertEqual(labels, SECTIONS)

    def test_secondary_tools_are_kept_under_their_section(self):
        for url, section, sub in (
                                  ('/results/horses', 'Race Database', 'Horse history'), ('/verification', 'Data Quality', 'Verify charts'),
                                  ('/ai-demo/research', 'Predictions', 'Research demos')):
            with self.subTest(url=url):
                side = self.side(url)
                self.assertRegex(side, rf'class="nav-item active"[^>]*>.*?</svg>{section}</a>')
                self.assertIn(f'aria-current="page">{sub}</a>', side)

    def test_every_page_still_renders(self):
        for url in ('/', '/collector', '/results', '/results/horses',
                    '/data-quality', '/verification', '/models', '/predictions', '/ai-demo', '/ai-demo/research',
                    '/ai-demo/future', '/health'):
            with self.subTest(url=url):
                r = self.client.get(url)
                self.assertIn(r.status_code, (200, 503), url)     # 503 = an artifact is missing and the page explains why
                self.assertNotIn('Traceback', r.get_data(as_text=True))

    def test_import_steps_and_eligibility(self):
        body = self.client.get('/collector').get_data(as_text=True)
        self.assertIn('Drop a race card or results file here', body)
        self.assertEqual(body.count('type="file"'), 1)


class MissingArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()

    def test_pages_explain_missing_research_files(self):
        with tempfile.TemporaryDirectory() as tmp, EnvDirs(Path(tmp) / 'none'):
            for url, marker in (('/models', 'Research results unavailable'), ('/predictions', 'Research predictions unavailable'),
                                ('/data-quality', 'Check unavailable')):
                with self.subTest(url=url):
                    r = self.client.get(url)
                    self.assertEqual(r.status_code, 200)
                    body = r.get_data(as_text=True)
                    self.assertIn(marker, body)
                    self.assertNotIn('id="gate-summary"', body)
                    self.assertNotIn('Production training (blocked)', body)

    def test_changed_frozen_artifact_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'primary.pkl').write_bytes(b'model')
            (d / 'FROZEN.json').write_text(json.dumps({'files': {'primary.pkl': hashlib.sha256(b'other').hexdigest()},
                                                       'experiment_run': 'x'}), encoding='utf-8')
            with EnvDirs(d):
                with self.assertRaises(research.ResearchUnavailable) as ctx:
                    research.summary()
                self.assertIn('changed since the models were frozen', str(ctx.exception))

    def test_view_with_test_period_rows_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cols = ['entry_id', 'race_id', 'race_date', 'track', 'race_number', 'program_number'] + [f'p_{k}' for k in research.MODELS]
            rows = ['A#1,A,2023-11-02,OP,1,1,' + ','.join(['1'] * len(research.MODELS))]
            files = {'predictions.csv': (','.join(cols) + '\n' + '\n'.join(rows) + '\n').encode(), 'card.csv': b'entry_id\nA#1\n',
                     'outcomes.csv': b'entry_id,won\nA#1,1\n'}
            for k, v in files.items():
                (d / k).write_bytes(v)
            (d / 'manifest.json').write_text(json.dumps({'frozen_json_sha256': 'f', 'files': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}))
            with self.assertRaises(research.ResearchUnavailable) as ctx:
                with EnvDirs(d, d):
                    research._load_view(d, 'f')
            self.assertIn('test-period', str(ctx.exception))


class SafetyTests(unittest.TestCase):
    def test_web_layer_never_loads_or_runs_a_model(self):
        import ast
        tree = ast.parse((ROOT / 'web' / 'v2_research.py').read_text(encoding='utf-8'))
        imported = {a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        self.assertFalse(imported & {'pickle', 'catboost', 'joblib', 'torch', 'sklearn', 'pytorch_tabnet', 'v2_model_lab'}, imported)
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertFalse(calls & {'fit', 'predict', 'predict_proba', 'fit_model', 'load_model'}, calls)

    def test_saved_research_links_to_upcoming_predictions(self):
        body = studio.app.test_client().get('/predictions').get_data(as_text=True)
        self.assertIn('href="/predictions/race-day"', body)
        self.assertNotIn('Predicting a new race is not available', body)

    def test_production_training_stays_blocked(self):
        client = studio.app.test_client()
        client.get('/models')
        with client.session_transaction() as s:
            token = s['_csrf']
        r = client.post('/models/train', data={'_csrf': token})
        self.assertEqual(r.status_code, 404)


@unittest.skipUnless(research_present(), 'V2 research files are not on this machine')
class ResearchViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = studio.app.test_client()
        cls.view = research.view()

    def test_probabilities_sum_to_one_for_every_model(self):
        p = self.view['predictions']
        sums = p.groupby('race_id')[[f'p_{k}' for k in research.MODELS]].sum()
        self.assertTrue(((sums - 1).abs() < 1e-3).all().all())
        self.assertLessEqual(p['race_date'].max(), '2023-10-31')
        self.assertGreaterEqual(p['race_date'].min(), '2023-09-01')

    def test_outcome_hidden_until_reveal(self):
        body = self.client.get('/predictions?predict=1').get_data(as_text=True)
        self.assertIn('id="prediction"', body)
        self.assertNotIn('winner-chip', body)
        revealed = self.client.get('/predictions?reveal=1').get_data(as_text=True)
        self.assertEqual(revealed.count('<span class="winner-chip">WON</span>'), 1)

    def test_compare_models_and_reject_unknown_values(self):
        body = self.client.get('/predictions?predict=1&model=no_odds&compare=v1').get_data(as_text=True)
        self.assertIn('V2 CatBoost, no odds', body)
        self.assertIn('uses no odds', body)
        r = self.client.get('/predictions?predict=1&model=../../x&race=nope&track=<script>')
        self.assertEqual(r.status_code, 200)
        self.assertNotIn('<script>', r.get_data(as_text=True))

    def test_model_lab_separates_validation_and_test(self):
        body = self.client.get('/models').get_data(as_text=True)
        for text in ('DEVELOPMENT VALIDATION · SEPTEMBER–OCTOBER 2023', 'ONE TEST ROUND · NOVEMBER–DECEMBER 2023', 'NOT INDEPENDENT',
                     'CatBoost is the selected research model, but logistic regression performs almost as well', 'TabNet (academic)'):
            self.assertIn(text, body)

    def test_overview_summarises_research_and_labels_factors(self):
        body = self.client.get('/').get_data(as_text=True)
        self.assertIn('Historical races', body)
        self.assertIn('Recommended model', body)
        self.assertIn('Upcoming race card', body)
        self.assertNotIn('OVERVIEW <b>/</b> Overview', body)
        for col in ('cf_ml_vs_field', 'trainer_90d_top3_rate', 'cf_best_speed_vs_best_rival', 'work_best_rank_pct5'):
            self.assertNotIn('_', research.label(col))

    def test_unknown_track_is_explained(self):
        body = self.client.get('/predictions?track=UNKNOWN', follow_redirects=True).get_data(as_text=True)
        self.assertIn('No saved research races for that track', body)
        self.assertNotIn('selected>UNKNOWN', body)

    def test_test_split_was_evaluated_exactly_once(self):
        lock = research.summary()['dir'] / 'TEST_EVALUATED.lock'
        lines = lock.read_text(encoding='utf-8').splitlines()
        self.assertEqual([l.split()[0] for l in lines], ['opened', 'completed'])


if __name__ == '__main__':
    unittest.main()
