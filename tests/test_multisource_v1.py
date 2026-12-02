"""Multi-source academic dataset and experiment. Synthetic data in temporary folders only: no racing data is opened."""
import ast
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'models')]
import academic_dataset_v1 as ad
import multisource_dataset_v1 as msd
import multisource_training_v1 as mst

SCHEMA = """
CREATE TABLE results_races (race_key TEXT, track_code TEXT, race_date TEXT, race_number INT, distance_furlongs REAL, surface TEXT);
CREATE TABLE results_entries (race_key TEXT, entry_key TEXT, horse TEXT, runner_status TEXT, finish_position INT, program_number TEXT,
                              registration_id TEXT, original_row_json TEXT);
CREATE TABLE horse_entry_links (source_table TEXT, race_key TEXT, entry_key TEXT, status TEXT);
CREATE TABLE pp_races (race_key TEXT, card_key TEXT, surface TEXT, course_type TEXT, distance_id TEXT, distance_unit TEXT, race_type TEXT, purse_usd TEXT, max_claim_price TEXT);
CREATE TABLE pp_starters (race_key TEXT, program_number TEXT, registration_id TEXT, foaling_year INT, sex TEXT, post_position TEXT, weight TEXT, equipment TEXT, medication TEXT,
                          scratch_indicator TEXT, claim_price TEXT, morning_line_odds TEXT, apprentice_allowance TEXT, todays_class_rating TEXT, jockey_id TEXT, jockey TEXT,
                          trainer_id TEXT, trainer TEXT, summaries_json TEXT);
CREATE TABLE pp_lines (registration_id TEXT, pp_track TEXT, pp_date TEXT, first_seen_as_of TEXT, distance_id TEXT, distance_unit TEXT, number_of_starters TEXT, official_finish TEXT,
                       speed_figure TEXT, class_rating TEXT, official_indicator TEXT);
CREATE TABLE pp_workouts (registration_id TEXT, work_date TEXT, first_seen_as_of TEXT, ranking TEXT, ranking_group TEXT);
"""


def add_race(c, date_text, number, runners, *, track='OP', tier_rows=None, stamp_rows=None, known=None, identity='PP_PROGRAM_AND_NAME', scratch=None):
    """runners: list of (registration id, finish, jockey id)."""
    key = f'{track}:{date_text}:{number}'
    card = f'{track}:{date_text}'
    c.execute('INSERT INTO results_races VALUES (?,?,?,?,6.0,?)', (key, track, date_text, number, 'Dirt'))
    c.execute('INSERT INTO pp_races VALUES (?,?,?,?,?,?,?,?,?)', (key, card, 'D', 'D', '600', 'F', 'CLM', '20000', '5000'))
    for i, (reg, finish, jockey) in enumerate(runners, 1):
        entry = f'h{reg}'
        row = json.dumps({'identity_source': identity, 'jockey_key': jockey, 'trainer_key': 'T1'})
        c.execute('INSERT INTO results_entries VALUES (?,?,?,?,?,?,?,?)', (key, entry, f'Name {reg}', 'STARTER', finish, str(i), reg, row))
        c.execute('INSERT INTO horse_entry_links VALUES (?,?,?,?)', ('results_entries', key, entry, 'LINKED'))
        c.execute('INSERT INTO pp_starters VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                  (key, str(i), reg, 2019, 'G', str(i), '120', '', 'L', '', '5000', '3/1', '0', '70', jockey, f'J {jockey}', 'T1', 'Trainer One',
                   json.dumps([{'Surface': 'D', 'NumberOfStarts': '4', 'NumberOfWins': '1'}, {'Surface': 'O', 'NumberOfStarts': '2', 'NumberOfWins': '1'}])))
    if scratch:
        c.execute('INSERT INTO pp_starters (race_key, program_number, registration_id, scratch_indicator, summaries_json) VALUES (?,?,?,?,?)', (key, '99', scratch, 'S', '[]'))
    if tier_rows is not None:
        tier_rows.append({'race_key': key, 'tier': 'L2_RECONCILED_ALL_STARTERS'})
    if stamp_rows is not None and card not in {s['card_key'] for s in stamp_rows}:
        file_date = known or (date.fromisoformat(date_text) - timedelta(days=3)).isoformat()
        stamp_rows.append({'card_key': card, 'card_date': date_text, 'file_ts': file_date + ' 10:00:00'})


class Fixture:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / 'eq.sqlite3'
        self.tiers, self.stamps = [], []
        self.conn = sqlite3.connect(self.db)
        self.conn.executescript(SCHEMA)

    def build(self):
        self.conn.commit()
        self.conn.close()
        pd.DataFrame(self.tiers).to_csv(self.root / 'tiers.csv', index=False)
        pd.DataFrame(self.stamps).to_csv(self.root / 'stamps.csv', index=False)
        return msd.build_equibase(self.db, self.root / 'tiers.csv', self.root / 'stamps.csv', log=lambda *_: None)

    def close(self):
        self.conn.close()
        self.tmp.cleanup()


class FixtureTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)


class HelperTests(unittest.TestCase):
    def test_distance_units(self):
        self.assertEqual(msd.distance_furlongs('600', 'F'), 6.0)
        self.assertEqual(msd.distance_furlongs('850', 'M'), 8.5)
        self.assertAlmostEqual(msd.distance_furlongs('440', 'Y'), 2.0)
        self.assertTrue(math.isnan(msd.distance_furlongs('0', 'F')))

    def test_morning_line_and_sentinels(self):
        self.assertEqual(msd.morning_line('3/1'), 0.25)
        self.assertEqual(msd.morning_line('5-2'), 2 / 7)
        self.assertTrue(math.isnan(msd.morning_line('')))
        self.assertTrue(math.isnan(msd.figure('0')))
        self.assertTrue(math.isnan(msd.figure('999')))
        self.assertEqual(msd.figure('620', 10.0), 62.0)

    def test_summaries_do_not_double_count_overlapping_surfaces(self):
        rows = json.dumps([{'Surface': 'D', 'NumberOfStarts': '5', 'NumberOfWins': '2'}, {'Surface': 'O', 'NumberOfStarts': '3', 'NumberOfWins': '1'},
                           {'Surface': 'T', 'NumberOfStarts': '2', 'NumberOfWins': '1'}, {'Surface': 'F', 'NumberOfStarts': '1', 'NumberOfWins': '0'}])
        self.assertEqual(msd.lifetime_record(rows, 'D'), {'past_starts': 7, 'past_wins': 3, 'surface_starts': 5, 'surface_wins': 2})

    def test_surname_ignores_suffixes(self):
        self.assertEqual(msd.surname('Ricardo Santana, Jr.'), 'santana')


class PointInTimeTests(FixtureTest):
    def line(self, reg, pp_date, seen, finish='1', speed='700'):
        self.fx.conn.execute('INSERT INTO pp_lines VALUES (?,?,?,?,?,?,?,?,?,?,?)', (reg, 'OP', pp_date, seen, '600', 'F', '8', finish, speed, '80', 'Y'))

    def test_lines_after_the_card_and_on_race_day_never_count(self):
        add_race(self.fx.conn, '2023-05-10', 1, [('R1', 1, 'J1'), ('R2', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps, known='2023-05-07')
        self.line('R1', '2023-05-01', '2023-05-10')             # printed on this card: counts
        self.line('R1', '2023-05-08', '2023-05-09', '9')        # raced after the card was written: must not count
        self.line('R1', '2023-05-10', '2023-05-11', '9')        # same day: must not count
        self.line('R1', '2023-04-01', '2023-05-12', '9')        # first seen after race day: must not count
        row = self.fx.build()['features'].set_index('horse_key').loc['REG:R1']
        self.assertEqual(row['recent_lines_known'], 1)
        self.assertEqual(row['last_finish'], 1)
        self.assertEqual(row['days_since_last'], 9)

    def test_workouts_follow_the_same_rule(self):
        add_race(self.fx.conn, '2023-05-10', 1, [('R1', 1, 'J1'), ('R2', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps, known='2023-05-07')
        self.fx.conn.executemany('INSERT INTO pp_workouts VALUES (?,?,?,?,?)', [('R1', '2023-05-01', '2023-05-10', '2', '10'), ('R1', '2023-05-08', '2023-05-09', '1', '10'), ('R1', '2023-05-11', '2023-05-12', '1', '10')])
        row = self.fx.build()['features'].set_index('horse_key').loc['REG:R1']
        self.assertEqual((row['works_last_30d'], row['days_since_last_work'], row['last_work_rank_pct']), (1, 9, 0.2))

    def test_person_stats_use_earlier_dates_only(self):
        add_race(self.fx.conn, '2023-05-01', 1, [('A', 1, 'J1'), ('B', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        add_race(self.fx.conn, '2023-05-02', 1, [('C', 1, 'J1'), ('D', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        add_race(self.fx.conn, '2023-05-02', 2, [('E', 2, 'J1'), ('F', 1, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        rows = self.fx.build()['features'].set_index('horse_key')
        self.assertEqual(rows.loc['REG:A', 'jockey_starts'], 0)
        self.assertEqual((rows.loc['REG:C', 'jockey_starts'], rows.loc['REG:C', 'jockey_win_pct']), (1, 1.0))
        self.assertEqual(rows.loc['REG:E', 'jockey_starts'], 1)                 # the same-day race 1 win is not counted

    def test_changing_the_target_result_cannot_change_its_features(self):
        def features(first_wins):
            fx = Fixture()
            self.addCleanup(fx.close)
            add_race(fx.conn, '2023-05-01', 1, [('A', 1 if first_wins else 2, 'J1'), ('B', 2 if first_wins else 1, 'J2')], tier_rows=fx.tiers, stamp_rows=fx.stamps)
            return fx.build()['features'].drop(columns=['entry_id']).reset_index(drop=True)
        pd.testing.assert_frame_equal(features(True), features(False))

    def test_card_field_values_come_from_the_card_and_scratches_leave_field_size(self):
        add_race(self.fx.conn, '2023-05-01', 1, [('A', 1, 'J1'), ('B', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps, scratch='S1')
        rows = self.fx.build()['features'].set_index('horse_key')
        self.assertEqual(rows.loc['REG:A', 'field_size'], 2)
        self.assertEqual(rows.loc['REG:A', 'past_starts'], 4)                   # D only; the O row is not added


class EligibilityTests(FixtureTest):
    def test_unproven_card_and_review_tiers_are_excluded(self):
        add_race(self.fx.conn, '2023-05-01', 1, [('A', 1, 'J1'), ('B', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        add_race(self.fx.conn, '2023-05-02', 1, [('C', 1, 'J1'), ('D', 2, 'J2')], track='GP', tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps, known='2023-05-02')
        add_race(self.fx.conn, '2023-05-03', 1, [('E', 1, 'J1'), ('F', 2, 'J2')], track='KEE', stamp_rows=self.fx.stamps)
        self.fx.tiers.append({'race_key': 'KEE:2023-05-03:1', 'tier': 'EXCLUDE_REVIEW'})
        add_race(self.fx.conn, '2023-05-04', 1, [('G', 1, 'J1'), ('H', 1, 'J2')], track='CD', stamp_rows=self.fx.stamps)
        self.fx.tiers.append({'race_key': 'CD:2023-05-04:1', 'tier': 'DEAD_HEAT_WIN'})
        out = self.fx.build()
        self.assertEqual(set(out['features']['race_id']), {'OP:2023-05-01:1'})
        self.assertEqual(dict(zip(out['exclusions']['race_id'], out['exclusions']['reason'])),
                         {'GP:2023-05-02:1': 'CARD_TIME_NOT_PROVEN', 'KEE:2023-05-03:1': 'LABEL_TIER_EXCLUDE_REVIEW', 'CD:2023-05-04:1': 'LABEL_TIER_DEAD_HEAT_WIN'})

    def test_unverified_identity_never_receives_history_or_a_name_link(self):
        add_race(self.fx.conn, '2023-05-01', 1, [('A', 1, 'J1'), ('B', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps, identity='REGISTRATION_ID_DISAGREES')
        self.fx.conn.execute('INSERT INTO pp_lines VALUES (?,?,?,?,?,?,?,?,?,?,?)', ('A', 'OP', '2023-04-01', '2023-04-02', '600', 'F', '8', '1', '700', '80', 'Y'))
        rows = self.fx.build()['features']
        self.assertTrue(rows['horse_key'].str.startswith('SRC:EQB:').all())
        self.assertTrue((rows['history_known'] == 0).all())
        self.assertTrue(rows['past_starts'].isna().all() and rows['last_finish'].isna().all() and rows['post_position'].isna().all())

    def test_placeholder_and_conflicting_person_ids_are_unknown(self):
        add_race(self.fx.conn, '2023-05-01', 1, [('A', 1, '0'), ('B', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        add_race(self.fx.conn, '2023-05-02', 1, [('C', 1, '0'), ('D', 2, 'J2')], tier_rows=self.fx.tiers, stamp_rows=self.fx.stamps)
        self.fx.conn.execute("UPDATE pp_starters SET jockey = 'Other Person' WHERE registration_id = 'D'")
        rows = self.fx.build()['features'].set_index('horse_key')
        self.assertTrue(math.isnan(rows.loc['REG:C', 'jockey_starts']))
        self.assertTrue(math.isnan(rows.loc['REG:D', 'jockey_starts']))


def synthetic_dataset(root: Path, *, tamper=None) -> Path:
    """A small frozen dataset in the builder's format. The first program number tends to win, so models can learn."""
    rng = np.random.default_rng(7)
    feature_sets = {'equibase_full': msd.COMMON_FEATURES[:-1] + msd.EQUIBASE_FEATURES, 'combined_common': list(msd.COMMON_FEATURES)}
    rows, labels, runners = [], [], []
    plans = [('equibase_2023', 'OP', date(2023, 1, 1), 210), ('hk_cc0', 'ST', date(2001, 1, 1), 60)]
    for source, track, start, days in plans:
        for offset in range(0, days, 2):
            d = start + timedelta(days=offset)
            split = 'train' if offset < days * 0.6 else 'validation' if offset < days * 0.8 else 'test'
            race = f'{track}:{d}:1'
            winner = int(rng.integers(0, 6)) if rng.random() < 0.4 else 0
            for i in range(6):
                entry = f'{race}#{i}'
                row = {c: float(rng.normal()) for c in msd.COMMON_FEATURES + msd.EQUIBASE_FEATURES}
                row.update(post_position=float(i + 1), morning_line_implied=(0.5 if i == 0 else 0.1), source_is_equibase=float(source == 'equibase_2023'),
                           past_wins=float(i == 0) + rng.normal(0, .1), history_known=1.0, recent_lines_known=5.0, first_time_starter=0.0)
                row.update(entry_id=entry, source=source, race_id=race, race_date=str(d), track=track, race_number=1, program_number=str(i + 1), horse_key=f'REG:{i}',
                           jockey_key='J', trainer_key='T', split=split, card_known_as_of=str(d - timedelta(days=2)), person_stats_as_of=str(d - timedelta(days=1)),
                           pre_race_known_as_of=str(d - timedelta(days=1)), identity_verified=1)
                rows.append(row)
                labels.append({'entry_id': entry, 'race_id': race, 'finish_position': 1 if i == winner else 2, 'won': int(i == winner)})
                runners.append({'entry_id': entry, 'runner_name': f'Runner {i}'})
    features = pd.DataFrame(rows)[msd.ID_COLUMNS + list(dict.fromkeys(msd.COMMON_FEATURES + msd.EQUIBASE_FEATURES))]
    labels = pd.DataFrame(labels)
    folder = root / 'dataset'
    folder.mkdir()
    features.to_csv(folder / 'features.csv', index=False)
    labels.to_csv(folder / 'labels.csv', index=False)
    pd.DataFrame(runners).to_csv(folder / 'runners.csv', index=False)
    report = msd.quality_report(features, labels, feature_sets) if tamper != 'quality' else {'result': 'FAIL', 'checks': {}}
    (folder / 'quality_report.json').write_text(json.dumps(report), encoding='utf-8')
    manifest = {'builder': msd.BUILDER, 'files': {n: ad.file_sha256(folder / n) for n in ('features.csv', 'labels.csv', 'runners.csv')},
                'quality_report_sha256': ad.file_sha256(folder / 'quality_report.json'), 'feature_sets': feature_sets, 'hk_source_files': [{'license': 'CC0-1.0'}],
                'splits': msd._describe(features), 'equibase_counts': {}, 'feature_definitions': {}}
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


QUICK_GRID = {f: ({'n_d': 8, 'n_a': 8, 'n_steps': 3, 'gamma': 1.3},) for f in mst.FAMILIES}
QUICK_TRAINING = {'lr': 0.02, 'max_epochs': 2, 'patience': 2, 'batch_size': 64, 'virtual_batch_size': 32}


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = synthetic_dataset(cls.root)
        cls.events = []
        real_read = pd.read_csv

        def spying_read(path, *a, **k):
            if str(path).endswith('labels.csv'):
                frame = real_read(path, *a, **k)
                cls.events.append(('labels', (cls.out_root / 'x').parent.exists() and any(cls.out_root.glob('*/selection.json'))))
                return frame
            return real_read(path, *a, **k)
        cls.out_root = cls.root / 'experiments'
        with patch.object(ad, 'check_output_location', side_effect=lambda p: Path(p)), patch.object(pd, 'read_csv', side_effect=spying_read):
            cls.out = mst.run(cls.dataset, cls.out_root, tabnet_grid=QUICK_GRID, training=QUICK_TRAINING, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read(self, name):
        return json.loads((self.out / name).read_text(encoding='utf-8'))

    def test_labels_of_the_test_split_are_absent_during_development(self):
        features, labels, _ = mst.load_development(self.dataset)
        test_ids = set(features.loc[features['split'] == 'test', 'entry_id'])
        self.assertTrue(test_ids and not test_ids & set(labels['entry_id']))

    def test_full_label_file_is_first_read_after_the_freeze(self):
        self.assertEqual([frozen for _, frozen in self.events], [False, True, True])

    def test_every_candidate_is_frozen_and_scored_with_baselines(self):
        selection, metrics = self.read('selection.json'), self.read('test_metrics.json')
        self.assertEqual(set(selection['candidates']), {f'{f}/{a}' for f in mst.FAMILIES for a in ('logistic', 'tabnet')})
        self.assertEqual(set(metrics['models']), set(selection['candidates']))
        self.assertIn('morning_line', metrics['baselines']['equibase_2023'])
        self.assertIn('oaklawn', metrics)
        self.assertIn('hk_cc0', metrics['models']['combined_common/logistic'])
        self.assertNotIn('hk_cc0', metrics['models']['equibase_full/logistic'])
        for key, art in selection['artifacts'].items():
            self.assertEqual(mst.base._sha(self.out / art['path']), art['sha256'], key)

    def test_selection_uses_validation_only(self):
        selection, validation = self.read('selection.json'), self.read('validation_metrics.json')
        best = min(selection['candidates'], key=lambda k: validation[k]['equibase_validation']['race_log_loss'])
        self.assertEqual(selection['primary_model'], best)

    def test_saved_predictions_match_saved_metrics(self):
        metrics = self.read('test_metrics.json')
        pred = pd.read_csv(self.out / 'test_predictions.csv')
        self.assertAlmostEqual(pred.groupby('race_id')['probability'].sum().min(), 1.0, places=3)
        top = pred[pred['rank'] == 1]
        primary = metrics['models'][metrics['primary_model']]['equibase_2023']
        self.assertEqual(int(top['won'].sum()), primary['correct_top_picks'])
        self.assertEqual(top['race_id'].nunique(), primary['races'])

    def test_second_test_scoring_is_refused(self):
        with self.assertRaisesRegex(mst.ExperimentRefused, 'already scored'):
            mst.evaluate_test_once(self.out, self.dataset, None, {}, {})

    def test_final_model_has_no_reported_performance_and_was_fitted_on_all_rows(self):
        meta = self.read('final_model/final_model_meta.json')
        self.assertIsNone(meta['reported_performance'])
        features = pd.read_csv(self.dataset / 'features.csv', low_memory=False)
        scope = features if meta['family'] == 'combined_common' else features[features['source'] == 'equibase_2023']
        self.assertEqual(meta['training_runners'], len(scope))
        self.assertEqual(meta['training_cutoff'], scope['race_date'].max())

    def test_final_model_needs_a_recorded_test_result(self):
        empty = self.root / 'empty'
        empty.mkdir()
        with self.assertRaisesRegex(mst.ExperimentRefused, 'after the test result'):
            mst.fit_final_model(empty, self.dataset, None, {}, {}, {})

    def test_frozen_artifact_change_is_refused(self):
        copy = self.root / 'copy'
        shutil.copytree(self.out, copy)
        (copy / 'test_metrics.json').unlink()
        selection = json.loads((copy / 'selection.json').read_text(encoding='utf-8'))
        first = next(iter(selection['artifacts'].values()))
        (copy / first['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(mst.ExperimentRefused, 'changed before testing'):
            mst.evaluate_test_once(copy, self.dataset, None, {}, selection)


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_intact_dataset_passes(self):
        self.assertEqual(mst.multisource_authorization_problems(synthetic_dataset(self.root)), [])

    def test_refusals(self):
        cases = {}
        folder = synthetic_dataset(self.root)
        (folder / 'labels.csv').write_text('changed', encoding='utf-8')
        cases['labels.csv differs'] = folder
        second = self.root / 'two'
        second.mkdir()
        cases['quality report did not pass'] = synthetic_dataset(second, tamper='quality')
        for name, change in {'reviewed builder': lambda m: m.update(builder='other'), 'not CC0': lambda m: m.update(hk_source_files=[{'license': 'proprietary'}]),
                             'post-race columns': lambda m: m['feature_sets']['combined_common'].append('final_odds'), 'does not cover': lambda m: m['splits'].update(atr={})}.items():
            base_dir = self.root / name.replace(' ', '_')
            base_dir.mkdir()
            d = synthetic_dataset(base_dir)
            m = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
            change(m)
            (d / 'manifest.json').write_text(json.dumps(m), encoding='utf-8')
            cases[name] = d
        for reason, d in cases.items():
            with self.subTest(reason):
                self.assertTrue(any(reason in p for p in mst.multisource_authorization_problems(d)), mst.multisource_authorization_problems(d))
                with self.assertRaises(mst.ExperimentRefused):
                    mst.fit_logistic(np.zeros((4, 1)), np.array([0, 1, 0, 1]), 1.0, dataset=d)

    def test_dataset_inside_the_project_and_missing_dataset_are_refused(self):
        self.assertIn('outside the project', mst.multisource_authorization_problems(ROOT / 'docs')[0])
        self.assertTrue(mst.multisource_authorization_problems(self.root / 'none'))

    def test_no_gate_activation_or_database_use_in_the_experiment(self):
        tree = ast.parse((ROOT / 'tools' / 'multisource_training_v1.py').read_text(encoding='utf-8'))
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse(imports & {'training_gate', 'model_lab', 'sqlite3'})
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertNotIn('activate_candidate', names)


if __name__ == '__main__':
    unittest.main()
