"""tools/academic_dataset_v1.py: leakage, splits, grouping, scratches, labels, identity, isolation, determinism.

Synthetic frames for the rules; the real HK CC0 database (CC0, read-only, immutable) for counts and invariants.
Nothing is written except into temporary folders outside the project."""
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools')]
import academic_dataset_v1 as ad
import protected_write_guard_v1 as pwg

PROV = {'source': 'synthetic', 'note': 'test only'}


def entrant(race, date, prog, horse, finish, *, jockey='J1', trainer='T1', surface='Turf', track='ST', name=None):
    return {'race_id': f'S:{race}', 'race_date': date, 'track': track, 'race_number': int(race[-1]), 'surface': surface,
            'distance_m': 1200.0, 'race_class': 4.0, 'race_prize': 500000.0, 'program_number': str(prog),
            'horse_id': horse, 'jockey_id': jockey, 'trainer_id': trainer, 'post_position': float(prog),
            'horse_age': 4.0, 'horse_rating': 60.0, 'declared_weight': 1100.0, 'actual_weight': 126.0,
            'finish_position': finish, 'lengths_behind': 0.0 if finish == 1 else 2.0, 'market_final_odds': 5.0,
            'source': 'SYN', **({'horse_name': name} if name else {})}


def frame(rows):
    return pd.DataFrame(rows)


BASE = [entrant('R1', '2020-01-01', 1, 'A', 1, jockey='J1'), entrant('R1', '2020-01-01', 2, 'B', 2, jockey='J2'),
        entrant('R2', '2020-01-01', 1, 'C', 1, jockey='J1'), entrant('R2', '2020-01-01', 2, 'D', 2, jockey='J3'),
        entrant('R3', '2020-01-08', 1, 'A', 2, jockey='J1'), entrant('R3', '2020-01-08', 2, 'C', 1, jockey='J2'),
        entrant('R4', '2020-01-15', 1, 'A', 1, jockey='J2'), entrant('R4', '2020-01-15', 2, 'B', 2, jockey='J1')]


def feats(rows):
    return ad.build(frame(rows), PROV)['features'].set_index('entry_id')


class LeakageTests(unittest.TestCase):
    def test_history_uses_earlier_dates_only_and_never_same_day_results(self):
        f = feats(BASE)
        self.assertEqual(f.loc['S:R2:1', 'jockey_starts'], 0.0)     # J1 rode R1 earlier the same day: not counted
        self.assertEqual(f.loc['S:R3:1', 'jockey_starts'], 2.0)     # both 2020-01-01 rides count a week later
        self.assertEqual((f.loc['S:R3:1', 'past_starts'], f.loc['S:R3:1', 'past_wins'], f.loc['S:R3:1', 'last_finish']), (1.0, 1.0, 1.0))
        self.assertEqual((f.loc['S:R4:1', 'past_starts'], f.loc['S:R4:1', 'avg_finish_last_3'], f.loc['S:R4:1', 'days_since_last']),
                         (2.0, 1.5, 7.0))
        self.assertEqual(f.loc['S:R1:1', 'past_starts'], 0.0)
        self.assertTrue(np.isnan(f.loc['S:R1:1', 'career_win_pct']))

    def test_the_target_outcome_and_any_future_race_never_change_features(self):
        before = feats(BASE)
        flipped = [dict(r) for r in BASE]
        flipped[6]['finish_position'], flipped[7]['finish_position'] = 2, 1     # change R4's own result
        after = feats(flipped)
        pd.testing.assert_series_equal(before.loc['S:R4:1', ad.FEATURE_COLUMNS], after.loc['S:R4:1', ad.FEATURE_COLUMNS])
        future = BASE + [entrant('R5', '2020-02-01', 1, 'A', 1), entrant('R5', '2020-02-01', 2, 'C', 2)]
        with_future = feats(future)
        pd.testing.assert_frame_equal(before[ad.FEATURE_COLUMNS], with_future.loc[before.index, ad.FEATURE_COLUMNS])

    def test_no_post_race_column_is_a_feature(self):
        for col in ad.FEATURE_COLUMNS + ad.ID_COLUMNS:
            self.assertFalse(any(col == p or col.startswith(p) for p in ad.POST_RACE_SOURCE_COLUMNS) and col != 'won', col)
        self.assertFalse({'finish_position', 'won', 'lengths_behind', 'market_final_odds'} & set(ad.FEATURE_COLUMNS + ad.ID_COLUMNS))


class SplitAndGroupTests(unittest.TestCase):
    def test_splits_are_whole_dates_in_order(self):
        rows = [entrant(f'R{d}{k}', f'2020-{1 + d // 28:02d}-{1 + d % 28:02d}', p, f'H{(d + p + k) % 9}', p)
                for d in range(30) for k in (1, 2) for p in (1, 2)]
        for r in rows:                       # race ids unique per date and race number
            r['race_id'] = f"S:{r['race_date']}:{r['race_number']}"
        f = ad.build(frame(rows), PROV)['features']
        by = {s: f[f['split'] == s] for s in ('train', 'validation', 'test')}
        self.assertTrue(by['train']['race_date'].max() < by['validation']['race_date'].min())
        self.assertTrue(by['validation']['race_date'].max() < by['test']['race_date'].min())
        self.assertEqual(f.groupby('race_id')['split'].nunique().max(), 1)
        self.assertEqual(f.groupby('race_date')['split'].nunique().max(), 1)

    def test_race_groups_and_winner_labels(self):
        out = ad.build(frame(BASE), PROV)
        f, labels = out['features'], out['labels']
        self.assertEqual(list(f['entry_id']), list(labels['entry_id']))           # aligned, separate files
        self.assertTrue((labels.groupby('race_id')['won'].sum() == 1).all())
        self.assertTrue((f.groupby('race_id')['field_size'].transform('first') == f.groupby('race_id')['entry_id'].transform('count')).all())
        self.assertEqual(f.groupby('race_id')['race_date'].nunique().max(), 1)


class ExclusionTests(unittest.TestCase):
    def test_scratches_dead_heats_duplicates_and_small_fields(self):
        rows = BASE + [entrant('R6', '2020-01-15', 3, 'E', np.nan)]      # scratched in R4's date, its own race
        rows[-1]['race_id'] = 'S:R4'
        rows += [entrant('R7', '2020-01-20', 1, 'A', 1), entrant('R7', '2020-01-20', 2, 'B', 1)]        # dead heat
        rows += [entrant('R8', '2020-01-21', 1, 'A', 1), entrant('R8', '2020-01-21', 1, 'C', 2)]        # program twice
        rows += [entrant('R9', '2020-01-22', 1, 'A', 1)]                                               # one starter
        out = ad.build(frame(rows), PROV)
        ex = out['excluded']
        self.assertEqual(ex[ex['level'] == 'ENTRY']['reason'].tolist(), ['SCRATCH_OR_NO_FINISH'])
        self.assertEqual(dict(zip(ex[ex['level'] == 'RACE']['race_id'], ex[ex['level'] == 'RACE']['reason'])),
                         {'S:R7': 'DEAD_HEAT_OR_NO_WINNER', 'S:R8': 'DUPLICATE_ENTRY', 'S:R9': 'FEWER_THAN_TWO_STARTERS'})
        f = out['features'].set_index('entry_id')
        self.assertNotIn('S:R4:3', f.index)
        self.assertEqual(f.loc['S:R4:1', 'field_size'], 2.0)                 # the scratch is not in the field
        self.assertFalse({'S:R7', 'S:R8', 'S:R9'} & set(out['features']['race_id']))

    def test_missing_ids_give_unknown_history_never_zero(self):
        rows = [dict(r) for r in BASE]
        rows[6]['horse_id'] = ''
        rows[6]['jockey_id'] = ''
        f = feats(rows)
        for col in ('past_starts', 'career_win_pct', 'days_since_last', 'surface_starts'):
            self.assertTrue(np.isnan(f.loc['S:R4:1', col]), col)
        self.assertEqual((f.loc['S:R4:1', 'history_known'], f.loc['S:R4:1', 'horse_key']), (0.0, ''))
        self.assertTrue(np.isnan(f.loc['S:R4:1', 'jockey_starts']))


class IdentityTests(unittest.TestCase):
    def test_names_never_merge_horses(self):
        rows = [entrant('R1', '2020-01-01', 1, 'A', 1, name='Same Name'), entrant('R1', '2020-01-01', 2, 'B', 2),
                entrant('R2', '2020-01-08', 1, 'Z', 2, name='Same Name'), entrant('R2', '2020-01-08', 2, 'B', 1),
                entrant('R3', '2020-01-15', 1, 'A', 1), entrant('R3', '2020-01-15', 2, 'B', 2)]
        f = feats(rows)
        self.assertEqual(f.loc['S:R2:1', 'past_starts'], 0.0)                # same name, different ID: no history
        self.assertNotIn('horse_name', ad.build(frame(rows), PROV)['features'].columns)

    def test_the_real_source_query_reads_no_names(self):
        source = (ROOT / 'tools' / 'academic_dataset_v1.py').read_text(encoding='utf-8')
        self.assertNotIn('name_key', source)
        self.assertNotRegex(source, r"\['(horse|horse_name|jockey|trainer)'\]")


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='acad_ds_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_unsafe_locations_and_unlicensed_sources_are_refused(self):
        out = ad.build(frame(BASE), PROV)
        for place, message in ((ROOT / 'academic_test_never', 'inside the project'), (ROOT / 'data' / 'x', 'inside the project'),
                               (self.tmp / 'OneDrive' / 'x', 'OneDrive')):
            with self.assertRaisesRegex(ad.DatasetRefused, message):
                ad.write(out, place)
            self.assertFalse(place.exists())
        with patch.object(pwg, 'EXTRA_PROTECTED', [self.tmp / 'guarded']):
            with self.assertRaises(pwg.ProtectedWriteDenied):
                ad.write(out, self.tmp / 'guarded')
        with self.assertRaisesRegex(ad.DatasetRefused, 'rights are not established'):
            ad.load_source('equibase_2023')

    def test_deterministic_and_never_overwritten(self):
        a = ad.build(frame(BASE), PROV)
        b = ad.build(frame(list(reversed(BASE))), PROV)                      # input order does not matter
        self.assertEqual(ad._csv_bytes(a['features']), ad._csv_bytes(b['features']))
        self.assertEqual(ad._csv_bytes(a['labels']), ad._csv_bytes(b['labels']))
        first = ad.write(a, self.tmp)
        with self.assertRaisesRegex(ad.DatasetRefused, 'never overwritten'):
            ad.write(b, self.tmp)
        self.assertEqual(sorted(p.name for p in first.iterdir()), ['excluded.csv', 'features.csv', 'labels.csv', 'manifest.json'])
        self.assertEqual([p.name for p in self.tmp.iterdir()], [first.name])   # no .part leftovers


class RealSourceTests(unittest.TestCase):
    """The real CC0 database: read-only, unchanged, and the dataset invariants hold on it."""
    @classmethod
    def setUpClass(cls):
        if not ad.HK_DB.is_file():
            raise unittest.SkipTest('HK CC0 database not present (fresh clone)')
        cls.before = hashlib.sha256(ad.HK_DB.read_bytes()).hexdigest()
        entrants, prov = ad.load_hk_cc0()
        cls.out = ad.build(entrants, prov)

    def test_counts_and_unchanged_source(self):
        c = self.out['manifest']['counts']
        self.assertEqual((c['source_entrants'], c['rows'], c['races']), (79447, 79295, 6336))
        self.assertEqual(c['excluded_races_by_reason'], {'DEAD_HEAT_OR_NO_WINNER': 12})
        self.assertEqual(hashlib.sha256(ad.HK_DB.read_bytes()).hexdigest(), self.before)
        self.assertEqual(self.out['manifest']['source']['database_sha256'], self.before)

    def test_past_starts_count_only_earlier_dates(self):
        f = self.out['features']
        sample = f[f['horse_key'] != ''].sample(300, random_state=7)
        for r in sample.itertuples():
            earlier = f[(f['horse_key'] == r.horse_key) & (f['race_date'] < r.race_date)]
            self.assertEqual(r.past_starts, float(len(earlier)), r.entry_id)
        self.assertTrue((self.out['labels'].groupby('race_id')['won'].sum() == 1).all())


if __name__ == '__main__':
    unittest.main()
