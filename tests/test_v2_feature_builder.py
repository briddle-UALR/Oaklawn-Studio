"""V2 feature builder (tools/v2_feature_builder.py) on synthetic data only: point-in-time rules, race-relative arithmetic,
missing-data handling, smoothing and the feature configurations. No licensed data is needed or read."""
import json
import math
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import multisource_dataset_v1 as ms  # noqa: E402
import v2_feature_builder as vb      # noqa: E402


def line(d, seen, *, finish=2, starters=8, speed='700', jockey='J1', trainer='T1', pos1='3', behind='200', final='150',
         race_type='CLM', purse='20000', claim='10000', odds='400', furlongs_id='600', surface='D', claimed='N'):
    calls = [{'PointOfCall': '1', 'PointOfCallPrint': 'Y', 'Position': pos1, 'LengthsBehind': behind},
             {'PointOfCall': 'F', 'PointOfCallPrint': 'Y', 'Position': str(finish), 'LengthsBehind': final}]
    return {'registration_id': 'H1', 'pp_track': 'OP', 'pp_date': d, 'pp_race_number': '1', 'first_seen_as_of': seen,
            'race_type': race_type, 'course_type': 'D', 'surface': surface, 'distance_id': furlongs_id, 'distance_unit': 'F',
            'track_condition': 'FT', 'number_of_starters': str(starters), 'purse_usd': purse, 'max_claim_price': claim,
            'odds_raw': odds, 'favorite': 'N', 'post_position': '3', 'official_finish': str(finish), 'class_rating': '80',
            'speed_figure': speed, 'claimed': claimed, 'jockey_id': jockey, 'trainer_id': trainer,
            'detail_json': json.dumps({'points_of_call': calls})}


CTX = {'log_purse': math.log1p(20000), 'log_claim': math.log1p(10000), 'furlongs': 6.0, 'surface': 'D', 'is_maiden': False,
       'is_claiming': True, 'jockey': 'J1', 'trainer': 'T2'}


class HelperTests(unittest.TestCase):
    def test_unknown_surface_is_not_dirt(self):
        self.assertEqual(vb.card_surface_v2('', 'D'), 'D' if False else 'U')
        self.assertEqual(vb.card_surface_v2(None, None), 'U')
        self.assertEqual(vb.card_surface_v2('D', 'D'), 'D')
        self.assertEqual(vb.card_surface_v2('T', 'I'), 'T')
        self.assertEqual(vb.card_surface_v2('D', 'E'), 'E')
        self.assertEqual(ms.card_surface('', ''), 'D')     # V1 behaviour, kept unchanged for the frozen dataset

    def test_race_categories(self):
        self.assertEqual(vb.race_category('MCL'), 'maiden_claiming')
        self.assertEqual(vb.race_category('aoc'), 'allowance')
        self.assertEqual(vb.race_category('STR'), 'starter')
        self.assertEqual(vb.race_category('TRL'), 'other')
        self.assertEqual(vb.race_category(None), 'other')

    def test_parse_calls(self):
        pos, behind, beaten = vb.parse_calls(line('2023-01-01', '2023-01-02')['detail_json'], 2, 8)
        self.assertEqual((pos, behind, beaten), (3.0, 2.0, 1.5))
        self.assertEqual(vb.parse_calls(line('2023-01-01', '2023-01-02', finish=1)['detail_json'], 1, 8)[2], 0.0)
        self.assertTrue(math.isnan(vb.parse_calls('not json', 2, 8)[0]))
        self.assertTrue(math.isnan(vb.parse_calls(line('2023-01-01', '2023-01-02', pos1='12')['detail_json'], 2, 8)[0]))

    def test_smoothing_shrinks_small_samples(self):
        tiny = vb.smooth([1], [1], 0.125, 30)[0]
        big = vb.smooth([300], [300], 0.125, 30)[0]
        self.assertLess(tiny, 0.2)
        self.assertGreater(big, 0.9)
        self.assertTrue(math.isnan(vb.smooth([0], [np.nan], 0.125, 30)[0]))


class PriorSumsTests(unittest.TestCase):
    def test_same_day_and_window(self):
        hc = np.array([0, 0, 0, 1])
        hd = np.array([10, 20, 30, 20])
        hv = np.array([1.0, 2.0, 4.0, 8.0])
        out = vb.prior_sums(hc, hd, hv, np.array([0, 0, 0, 1, -1]), np.array([30, 31, 30, 21, 30]), None)[:, 0]
        self.assertEqual(out[0], 3.0)          # day 30 excludes its own day
        self.assertEqual(out[1], 7.0)
        self.assertEqual(out[3], 8.0)
        self.assertTrue(math.isnan(out[4]))    # unknown key
        windowed = vb.prior_sums(hc, hd, hv, np.array([0]), np.array([31]), 10)[:, 0]
        self.assertEqual(windowed[0], 4.0)     # days 21..30 only

    def test_future_history_cannot_change_earlier_sums(self):
        rng = np.random.default_rng(1)
        hc, hd = rng.integers(0, 5, 200), rng.integers(0, 100, 200)
        hv = rng.random(200)
        q = vb.prior_sums(hc, hd, hv, hc, hd, 30)
        early = hd < 50
        q2 = vb.prior_sums(hc[early], hd[early], hv[early], hc, hd, 30)
        np.testing.assert_allclose(q[early], q2[early])


class HorseHistoryTests(unittest.TestCase):
    def setUp(self):
        self.lines = vb.prepare_lines(pd.DataFrame([
            line('2023-03-01', '2023-03-09', finish=1, speed='800', jockey='J1', trainer='T1'),
            line('2023-02-01', '2023-02-09', finish=5, speed='700', jockey='J2', trainer='T1'),
            line('2023-01-01', '2023-01-09', finish=8, speed='600', jockey='J1', trainer='T1'),
        ]))['H1']

    def test_values(self):
        f = vb.horse_line_features(self.lines, '2023-03-20', '2023-03-25', date(2023, 3, 25), CTX)
        self.assertEqual(f['nf_last'], 0.0)
        self.assertAlmostEqual(f['nf_avg3'], (0 + 4 / 7 + 1) / 3)
        self.assertEqual(f['speed_change_last'], 10.0)
        self.assertAlmostEqual(f['speed_slope3'], 10.0)
        self.assertEqual(f['jh_starts'], 2.0)
        self.assertEqual(f['jh_wins'], 1.0)
        self.assertEqual(f['trainer_change'], 1.0)
        self.assertEqual(f['first_start_for_trainer'], 1.0)
        self.assertEqual(f['beaten_lengths_last'], 0.0)
        self.assertEqual(f['early_pos_last'], 2 / 7)

    def test_lines_after_card_or_seen_late_are_ignored(self):
        before = vb.horse_line_features(self.lines, '2023-02-20', '2023-02-25', date(2023, 2, 25), CTX)
        self.assertEqual(before['nf_last'], 4 / 7)       # the March line happened after the card
        late = vb.prepare_lines(pd.DataFrame([line('2023-02-10', '2023-03-01', finish=1), line('2023-01-01', '2023-01-09', finish=8)]))['H1']
        f = vb.horse_line_features(late, '2023-02-20', '2023-02-25', date(2023, 2, 25), CTX)
        self.assertEqual(f['nf_last'], 1.0)              # seen only after race day: does not count

    def test_no_history_returns_nothing(self):
        self.assertEqual(vb.horse_line_features(self.lines, '2022-12-01', '2022-12-05', date(2022, 12, 5), CTX), {})

    def test_workouts(self):
        works = vb.prepare_works(pd.DataFrame([
            {'registration_id': 'H1', 'work_date': '2023-03-15', 'first_seen_as_of': '2023-03-20', 'distance_id': '400',
             'timing_raw': '4800', 'course_type': 'D', 'gate': 'G', 'workout_type': 'H', 'ranking': '1', 'ranking_group': '20'},
            {'registration_id': 'H1', 'work_date': '2023-03-22', 'first_seen_as_of': '2023-03-24', 'distance_id': '500',
             'timing_raw': '6000', 'course_type': 'D', 'gate': '', 'workout_type': 'B', 'ranking': '5', 'ranking_group': '10'}]))['H1']
        f = vb.horse_work_features(works, '2023-03-20', '2023-03-25', date(2023, 3, 25), float(vb.day_number('2023-03-01')))
        self.assertEqual(f['last_work_sec_per_f'], 12.0)   # the 22nd is after the card: ignored
        self.assertEqual(f['bullet_last3'], 1.0)
        self.assertEqual(f['works_since_last_start'], 1.0)


class RaceRelativeTests(unittest.TestCase):
    def test_rank_field_and_rival(self):
        frame = pd.DataFrame({'race_id': ['A'] * 4 + ['B'] * 2, '_v': [90, 80, 70, np.nan, 50, 50]})
        out = vb.race_relative(frame, '_v', True, 'x', best_rival=True)
        self.assertEqual(list(out['x_rank_pct'][:3]), [0.0, 0.5, 1.0])
        self.assertTrue(math.isnan(out['x_rank_pct'][3]))
        self.assertEqual(out['x_vs_field'][0], 90 - 75)
        self.assertEqual(out['x_vs_best_rival'][0], 10)
        self.assertEqual(out['x_vs_best_rival'][1], -10)
        self.assertEqual(out['x_vs_best_rival'][4], 0)      # tie for best
        low = vb.race_relative(frame, '_v', False, 'y')
        self.assertEqual(low['y_rank_pct'][2], 0.0)


def synthetic(n_dates=6, races_per_date=2, runners=5, seed=0):
    """A tiny frozen dataset + raw store shaped like the real ones."""
    rng = np.random.default_rng(seed)
    rows, labels, chart, lines_, works, pr, ps = [], [], [], [], [], [], []
    start = date(2023, 1, 2)
    original = ms.COMMON_FEATURES[:-1] + ms.EQUIBASE_FEATURES
    for d in range(n_dates):
        day = (start + timedelta(days=3 * d)).isoformat()
        card_known = (start + timedelta(days=3 * d - 2)).isoformat()
        for r in range(races_per_date):
            race = f'OP-{day}-{r}'
            pr.append({'race_key': race, 'card_key': f'C{d}', 'surface': 'D' if r == 0 else 'T', 'course_type': 'D' if r == 0 else 'T',
                       'race_type': 'CLM' if r == 0 else 'ALW', 'grade': '', 'sex_restriction': '', 'age_restriction': '',
                       'breed': 'TB', 'purse_usd': '20000', 'max_claim_price': '10000'})
            winner = int(rng.integers(0, runners))
            for k in range(runners):
                horse = f'H{(k + r * runners + d) % 12}'
                entry = f'{race}#{k}'
                row = {c: float(rng.random()) for c in original}
                row.update({'entry_id': entry, 'source': 'equibase_2023', 'race_id': race, 'race_date': day, 'track': 'OP',
                            'race_number': r + 1, 'program_number': str(k + 1), 'horse_key': f'REG:{horse}',
                            'jockey_key': f'J{k % 3}', 'trainer_key': f'T{k % 2}', 'split': 'train', 'card_known_as_of': card_known,
                            'person_stats_as_of': card_known, 'pre_race_known_as_of': card_known, 'identity_verified': 1,
                            'post_position': float(k + 1), 'field_size': float(runners), 'distance_furlongs': 6.0 if r == 0 else 8.5,
                            'is_dirt': float(r == 0), 'is_turf': float(r == 1), 'is_synthetic': 0.0, 'first_time_starter': 0.0,
                            'recent_lines_known': 3.0, 'is_claiming': float(r == 0), 'is_maiden': 0.0, 'past_starts': 4.0,
                            'past_wins': 1.0, 'surface_starts': 2.0, 'surface_win_pct': 0.5, 'distance_starts': 2.0,
                            'distance_win_pct': 0.0, 'track_starts': 1.0, 'track_win_pct': 1.0, 'log_purse': math.log1p(20000),
                            'log_claim_price': math.log1p(10000) if r == 0 else math.nan, 'morning_line_implied': 0.1 + 0.05 * k,
                            'days_since_last': 20.0, 'days_since_last_work': 7.0, 'jockey_starts': 1.0, 'trainer_starts': 1.0})
                row['actual_weight'] = float(118 + k)
                if d == 0 and k == 0 and r == 0:
                    row.update({'identity_verified': 0, 'horse_key': f'SRC:EQB:{race}:{k}', 'jockey_key': '', 'trainer_key': ''})
                rows.append(row)
                labels.append({'entry_id': entry, 'race_id': race, 'finish_position': 1 if k == winner else k + 2, 'won': int(k == winner)})
                chart.append({'race_key': race, 'entry_key': str(k), 'finish_position': 1 if k == winner else k + 2,
                              'chart_jockey_id': f'J{k % 3}', 'chart_trainer_id': f'T{k % 2}', 'track_code': 'OP', 'race_date': day,
                              'chart_surface': 'D'})
                ps.append({'race_key': race, 'registration_id': horse, 'todays_class_rating': '700', 'jockey_id': f'J{k % 3}',
                           'jockey': f'Rider {k % 3}', 'trainer_id': f'T{k % 2}', 'trainer': f'Trainer {k % 2}',
                           'post_position': str(k + 1), 'weight': str(row['actual_weight']), 'scratch_indicator': '',
                           'morning_line_odds': f'{1 / (0.1 + 0.05 * k) - 1:.4f}-1',
                           'summaries_json': '[{"Surface": "D", "NumberOfStarts": "4", "NumberOfWins": "1"}]'})
                lines_.append(dict(line(day, (start + timedelta(days=3 * d + 2)).isoformat(), finish=1 if k == winner else k + 2,
                                        jockey=f'J{k % 3}', trainer=f'T{k % 2}'), registration_id=horse))
                works.append({'registration_id': horse, 'work_date': (start + timedelta(days=3 * d - 1)).isoformat(),
                              'first_seen_as_of': card_known, 'distance_id': '400', 'timing_raw': '4900', 'course_type': 'D',
                              'gate': '', 'workout_type': 'B', 'ranking': '2', 'ranking_group': '9'})
            # one scratched card entry per race: in the card field, never a starter row
            ps.append({'race_key': race, 'registration_id': f'X{d}{r}', 'todays_class_rating': '650', 'jockey_id': 'J9',
                       'jockey': 'Rider 9', 'trainer_id': 'T9', 'trainer': 'Trainer 9', 'post_position': str(runners + 1),
                       'weight': '120', 'scratch_indicator': '', 'morning_line_odds': '5-1', 'summaries_json': '[]'})
    for p_ in ps:
        hit = [x for x in rows if x['race_id'] == p_['race_key'] and x['horse_key'] == f"REG:{p_['registration_id']}"]
        if hit:
            p_['weight'] = str(hit[0]['actual_weight'])
    features = pd.DataFrame(rows)
    frozen = {'features': features, 'labels': pd.DataFrame(labels),
              'exclusions': pd.DataFrame(columns=['race_id', 'race_date', 'track', 'reason', 'starters']),
              'manifest': {'feature_sets': {'equibase_full': original}, 'build_id': 'synthetic', 'files': {}}}
    chart_races = pd.DataFrame([{'race_key': x['race_key'], 'track_code': 'OP', 'race_date': x['race_key'][3:13],
                                 'chart_surface': 'Dirt' if x['surface'] == 'D' or i % 3 == 1 else 'Turf',
                                 'result_track_condition': 'SY' if i % 2 else 'FT'} for i, x in enumerate(pr)])
    raw = {'pp_races': pd.DataFrame(pr), 'pp_starters': pd.DataFrame(ps), 'chart': pd.DataFrame(chart), 'chart_races': chart_races,
           'lines': pd.DataFrame(lines_), 'works': pd.DataFrame(works), 'db_sha256': 'synthetic'}
    return frozen, raw


def v2_frame(result):
    return result['v2'].set_index(result['rows']['entry_id'])


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen, cls.raw = synthetic()
        cls.full = vb.build(cls.frozen, cls.raw, log=lambda *a: None)

    def test_prerequisites_pass(self):
        facts = vb.check_prerequisites(self.frozen)
        self.assertEqual(facts['card_known_not_before_race'], 0)

    def test_prerequisites_refuse_late_card(self):
        frozen = dict(self.frozen)
        bad = self.frozen['features'].copy()
        bad.loc[0, 'card_known_as_of'] = bad.loc[0, 'race_date']
        frozen['features'] = bad
        with self.assertRaises(vb.BuildRefused):
            vb.check_prerequisites(frozen)

    def test_future_data_cannot_change_earlier_features(self):
        dates = sorted(self.frozen['features']['race_date'].unique())
        cutoff = dates[2]
        truncated = vb.build(self.frozen, self.raw, cutoff=cutoff, log=lambda *a: None)
        a, b = v2_frame(self.full), v2_frame(truncated)
        a = a.loc[b.index, b.columns]
        pd.testing.assert_frame_equal(a, b, check_dtype=False)

    def test_same_day_results_cannot_change_same_day_features(self):
        dates = sorted(self.frozen['features']['race_date'].unique())
        day = dates[3]
        entries = self.frozen['labels'].loc[self.frozen['features']['race_date'] == day, 'entry_id']
        flipped = pd.Series(1 - self.frozen['labels'].set_index('entry_id').loc[entries, 'won'].to_numpy(), index=entries.to_numpy())
        changed = vb.build(self.frozen, self.raw, label_override=flipped, log=lambda *a: None)
        a, b = v2_frame(self.full), v2_frame(changed)
        upto = self.frozen['features'].loc[self.frozen['features']['race_date'] <= day, 'entry_id']
        pd.testing.assert_frame_equal(a.loc[upto], b.loc[upto], check_dtype=False)
        later = self.frozen['features'].loc[self.frozen['features']['race_date'] > day, 'entry_id']
        self.assertFalse(a.loc[later, 'jockey_all_win_smoothed'].equals(b.loc[later, 'jockey_all_win_smoothed']))

    def test_unverified_rows_keep_unknown_history(self):
        rows, v2 = self.full['rows'], self.full['v2']
        unverified = rows['identity_verified'] == 0
        self.assertTrue(v2.loc[unverified, self.full['horse_columns']].isna().all().all())
        self.assertTrue(v2.loc[unverified, 'jockey_all_win_smoothed'].isna().all())
        self.assertEqual(v2.loc[unverified, 'hist_unverified'].iloc[0], 1.0)

    def test_first_dates_have_zero_not_missing_person_history(self):
        v2, rows = self.full['v2'], self.full['rows']
        first = (rows['race_date'] == rows['race_date'].min()) & (rows['identity_verified'] == 1)
        self.assertTrue((v2.loc[first, 'jockey_all_starts'] == 0).all())
        self.assertTrue(np.allclose(v2.loc[first, 'jockey_all_win_smoothed'], vb.P0_WIN))

    def test_race_relative_sums(self):
        v2, rows = self.full['v2'], self.full['rows']
        ml = v2.groupby(rows['race_id'])['ml_share'].sum()
        self.assertTrue(np.allclose(ml, 1.0))
        self.assertTrue(np.allclose(v2.groupby(rows['race_id'])['post_rail'].sum(), 1.0))
        self.assertTrue(v2['post_norm'].between(0, 1).all())

    def test_configs_and_quality(self):
        configs = vb.feature_configs(self.full['original'], list(self.full['v2'].columns))
        self.assertEqual(len(configs['original_49']), 49)
        self.assertTrue(20 <= len(configs['core']) <= 30)
        self.assertTrue(set(configs['original_49']) <= set(configs['enhanced']))
        self.assertFalse(set().union(*configs.values()) & ms.FORBIDDEN_FEATURES)
        report = vb.quality(self.full, configs)
        # Synthetic feature values are random, not derived from the synthetic lines, so the card-entry reproduction check
        # can only be meaningful on real data (enforced there by the build script). Every other check must pass.
        failed = [k for k, v in report['checks'].items() if v['status'] != 'PASS' and k != 'card_entries_reproduce_starter_values']
        self.assertEqual(failed, [], report)

    def test_post_time_features_kept_out_of_core_and_enhanced(self):
        configs = vb.feature_configs(self.full['original'], list(self.full['v2'].columns))
        for name, cols in configs.items():          # owner decision (batch 2): pt_ features are in no configuration
            self.assertFalse([c for c in cols if c.startswith(vb.POST_TIME_PREFIX)], name)
        v2, rows = self.full['v2'], self.full['rows']
        turf_on_dirt = (rows['v2_surface'] == 'T') & (v2['pt_off_turf'] == 1)
        self.assertTrue(turf_on_dirt.any())
        self.assertTrue((v2.loc[rows['v2_surface'] == 'D', 'pt_off_turf'] == 0).all())
        self.assertTrue(v2['pt_off_track_today'].isin([0.0, 1.0]).all())

    def test_wet_record_counts_only_off_track_lines(self):
        lines = vb.prepare_lines(pd.DataFrame([dict(line('2023-03-01', '2023-03-02', finish=1), track_condition='SY'),
                                               dict(line('2023-02-01', '2023-02-02', finish=1), track_condition='FT')]))['H1']
        f = vb.horse_line_features(lines, '2023-03-20', '2023-03-25', date(2023, 3, 25), CTX)
        self.assertEqual((f['wet_starts'], f['wet_wins']), (1.0, 1.0))

    def test_primary_configs_are_card_time_only(self):
        configs = vb.feature_configs(self.full['original'], list(self.full['v2'].columns))
        for name in ('core', 'enhanced'):
            self.assertFalse([c for c in configs[name] if vb.is_starter_derived(c) or c.startswith('pt_')], name)
        self.assertIn('rr_speed_vs_field', configs['retro_post_time_enhanced'])
        self.assertNotIn('pt_off_turf', configs['retro_post_time_enhanced'])

    def test_card_field_features_ignore_who_actually_started(self):
        """Removing a non-winning starter (a late scratch) must leave every other runner's cf_ features unchanged."""
        f, lab = self.frozen['features'], self.frozen['labels']
        race = f['race_id'].iloc[-1]
        loser = lab[(lab['race_id'] == race) & (lab['won'] == 0)]['entry_id'].iloc[0]
        keep = (f['entry_id'] != loser).to_numpy()
        frozen = dict(self.frozen, features=f[keep].reset_index(drop=True), labels=lab[keep].reset_index(drop=True))
        scratched = vb.build(frozen, self.raw, log=lambda *a: None)
        a, b = v2_frame(self.full), v2_frame(scratched)
        cf = [c for c in b.columns if c.startswith('cf_') and 'post_bias' not in c]
        same_race = b.index[b.index.str.startswith(race)]
        pd.testing.assert_frame_equal(a.loc[same_race, cf], b.loc[same_race, cf], check_dtype=False)
        self.assertFalse(a.loc[same_race, 'field_starters'].equals(b.loc[same_race, 'field_starters']))

    def test_card_field_ml_share_and_size(self):
        v2, rows = self.full['v2'], self.full['rows']
        # every race has one scratched in-field entry, so starters' card-field shares sum to less than 1
        sums = v2.groupby(rows['race_id'])['cf_ml_share'].sum()
        self.assertTrue((sums < 1).all())
        self.assertTrue((v2.loc[rows['identity_verified'] == 1, 'cf_field_size'] == 6).all())
        self.assertTrue(v2['cf_post_norm'].dropna().between(0, 1).all())

    def test_original_columns_untouched(self):
        original = self.full['original']
        pd.testing.assert_frame_equal(self.full['rows'][original], self.frozen['features'][original])


if __name__ == '__main__':
    unittest.main()
