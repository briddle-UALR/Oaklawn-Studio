"""Model-safety regression tests for the Studio training pipeline (models/), before any TabNet integration.

Synthetic data only, in temporary folders: model_lab / predictor paths are redirected, so nothing is
written to the real models/ folder or any database, and no model is activated outside a temp folder.

Identity rule (docs/MODEL_SAFETY_FOUNDATION_REPORT.md): horse histories are linked ONLY by verified
registration ID. Records without a reliable ID keep their own identity, and their prior history is
UNKNOWN (NaN) unless an independently verified mapping exists. Names are never used to link.
Phase 1 and 2 fixed the horse-identity defects (their expectedFailure markers were removed); pinned
`test_current_*` tests document remaining risks (jockey/trainer names, record-count gate). Originally the code linked by normalised name; the tests marked `expectedFailure` stated the correct rule
and fail today (they become unexpected successes, failing the run, once fixed: then drop the
decorator). Companion `test_current_*` tests pin today's defective behaviour so it stays visible.
"""
import ast
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models'), str(ROOT / 'tools'), str(ROOT / 'tests')]
import history_features as hf
import model_lab as ml
import predictor as pr
from gate_fixtures import authorized_dataset

POST_RACE_FIELDS = {'finish_position', 'won', 'final_odds', 'odds_decimal', 'final_time', 'fractional_times',
                    'quarter_call', 'half_call', 'three_quarter_call', 'stretch_call', 'finish_call',
                    'start_position', 'comments', 'runner_status', 'beaten_lengths'}

try:
    import pytorch_tabnet  # noqa: F401
    HAVE_TABNET = True
except ImportError:
    HAVE_TABNET = False


def row(date, race, horse, finish, *, reg=None, src='verified', jockey='J One', trainer='T One', post=1,
        dist=6.0, surface='Dirt', odds=5.0, track='OP', source=None):
    """A runner row. With `reg`, the ID is verified (identity_source PP_CARD with Equibase provenance:
    source EQUIBASE and the archive SHA-256) unless `src` says otherwise."""
    identity_source = ('PP_CARD' if src == 'verified' else src) if reg else None
    verified = bool(reg) and src == 'verified'
    return dict(race_date=date, track=track, race_number=race, horse=horse, registration_id=reg,
                identity_source=identity_source, source=source or ('EQUIBASE' if verified else None),
                source_sha256=('a' * 64 if verified else None),
                finish_position=finish, post_position=post, distance_furlongs=dist, surface=surface,
                jockey=jockey, trainer=trainer, final_odds=odds)


def frame(*rows):
    return pd.DataFrame(list(rows))


def feature_row(features, date, horse, race=None):
    sel = (features.race_date == date) & (features.horse == horse)
    if race is not None:
        sel &= features.race_number == race
    return features[sel].iloc[0]


def synthetic_history(dates=14, races_per_day=7, field=6, seed=7):
    """>= 12 dates, >= 80 races, >= 400 rows; registered horses with unique names; one winner per race."""
    rng = np.random.default_rng(seed)
    horses = [(f'Horse {i:03d}', f'REG{i:05d}') for i in range(90)]
    jockeys = [f'Jockey {i}' for i in range(12)]
    trainers = [f'Trainer {i}' for i in range(10)]
    start = pd.Timestamp('2025-01-04')
    out = []
    for d in range(dates):
        day = (start + pd.Timedelta(days=7 * d)).strftime('%Y-%m-%d')
        for r in range(1, races_per_day + 1):
            picks = rng.choice(len(horses), size=field, replace=False)
            order = rng.permutation(field) + 1
            for k, (h, finish) in enumerate(zip(picks, order)):
                name, reg = horses[h]
                out.append(row(day, r, name, int(finish), reg=reg, jockey=jockeys[int(rng.integers(12))],
                               trainer=trainers[int(rng.integers(10))], post=k + 1,
                               dist=float(rng.choice([6.0, 8.0, 8.5])), surface=str(rng.choice(['Dirt', 'Turf'])),
                               odds=float(rng.integers(2, 30))))
    return pd.DataFrame(out)


class TempModelDir:
    """Redirect model_lab and predictor to a temporary project root."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.models = root / 'models'
        self.models.mkdir()
        self.meta = self.models / 'model_meta.json'
        self.patches = [patch.object(ml, 'ROOT', root), patch.object(ml, 'MODEL_DIR', self.models),
                        patch.object(ml, 'META_PATH', self.meta),
                        patch.object(pr, 'ROOT', self.models), patch.object(pr, 'PROJECT_ROOT', root),
                        patch.object(pr, 'PROJECT_META_PATH', self.meta),
                        patch.object(hf, 'MODEL_FEATURES', hf.MODEL_FEATURES)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()


# --- 1. Identity ----------------------------------------------------------------------------------
class RegistrationIdentityTests(unittest.TestCase):
    """Different registered horses, renamed horses and records without IDs."""

    SAME_NAME = [row('2025-01-04', 1, 'Octane', 1, reg='90000004'), row('2025-01-04', 1, 'Filler A', 2, reg='F1'),
                 row('2025-02-01', 1, 'Octane', 3, reg='F0046698'), row('2025-02-01', 1, 'Filler B', 1, reg='F2')]
    RENAMED = [row('2025-01-04', 1, 'Ascertained', 1, reg='90000006'), row('2025-01-04', 1, 'Filler A', 2, reg='F1'),
               row('2025-02-01', 1, 'Synthetic Runner 05', 2, reg='90000006'), row('2025-02-01', 1, 'Filler B', 1, reg='F2')]
    NO_IDS = [row('2025-01-04', 1, 'Lookalike', 1), row('2025-01-04', 1, 'Filler A', 2),
              row('2025-02-01', 1, 'Lookalike', 2), row('2025-02-01', 1, 'Filler B', 1)]

    # Fixed in identity fix phase 1 (expectedFailure removed; these were failing before the fix).
    def test_different_registered_horses_with_one_name_keep_separate_histories(self):
        f = hf.build_training_frame(frame(*self.SAME_NAME))
        later = feature_row(f, '2025-02-01', 'Octane')
        self.assertEqual((later.past_starts, later.past_wins, later.history_known), (0.0, 0.0, 1.0))

    def test_one_registered_horse_with_two_names_keeps_one_history(self):
        f = hf.build_training_frame(frame(*self.RENAMED))
        later = feature_row(f, '2025-02-01', 'Synthetic Runner 05')
        self.assertEqual((later.past_starts, later.past_wins, later.last_finish), (1.0, 1.0, 1.0))

    def test_records_without_ids_have_unknown_history_not_name_links(self):
        f = hf.build_training_frame(frame(*self.NO_IDS))
        later = feature_row(f, '2025-02-01', 'Lookalike')
        for name in hf.HORSE_HISTORY_FEATURES:
            self.assertTrue(math.isnan(later[name]), name)
        self.assertEqual(later.history_known, 0.0)

    def test_card_features_link_by_registration_id_not_name(self):
        card = pd.DataFrame([row('2025-03-01', 1, 'Octane', None, reg='F0046698'),
                             row('2025-03-01', 1, 'Octane Two', None, reg='90000004', post=2)])
        f = hf.features_for_card(card, frame(*self.SAME_NAME[:2]))   # history: only 90000004 raced
        self.assertEqual((f.iloc[0].past_starts, f.iloc[0].history_known), (0.0, 1.0))
        self.assertEqual((f.iloc[1].past_starts, f.iloc[1].past_wins), (1.0, 1.0))  # renamed card entry, same ID

    # New cases for the corrected rule.
    def test_populated_but_unverified_registration_id_is_not_trusted(self):
        rows = [row('2025-01-04', 1, 'Steady', 1, reg='R9'), row('2025-01-04', 1, 'Filler A', 2, reg='F1'),
                row('2025-02-01', 1, 'Steady', 2, reg='R9', src='NO_PP_MATCH'), row('2025-02-01', 1, 'Filler B', 1, reg='F2'),
                row('2025-03-01', 1, 'Steady', 1, reg='R9', src=None), row('2025-03-01', 1, 'Filler C', 2, reg='F3')]
        f = hf.build_training_frame(frame(*rows))
        for date in ('2025-02-01', '2025-03-01'):
            r = feature_row(f, date, 'Steady')
            self.assertTrue(math.isnan(r.past_starts), date)
            self.assertEqual(r.history_known, 0.0)

    def test_same_registration_id_twice_in_one_race_is_ambiguous(self):
        rows = [row('2025-01-04', 1, 'Twin A', 1, reg='DUP', post=1), row('2025-01-04', 1, 'Twin B', 2, reg='DUP', post=2),
                row('2025-02-01', 1, 'Twin A', 1, reg='DUP'), row('2025-02-01', 1, 'Filler', 2, reg='F1', post=2)]
        f = hf.build_training_frame(frame(*rows))
        for horse in ('Twin A', 'Twin B'):
            self.assertEqual(feature_row(f, '2025-01-04', horse).history_known, 0.0)
        later = feature_row(f, '2025-02-01', 'Twin A')   # the ambiguous race contributes no history
        self.assertEqual((later.past_starts, later.history_known), (0.0, 1.0))

    def test_verified_first_start_is_zero_but_unknown_is_nan(self):
        f = hf.build_training_frame(frame(row('2025-01-04', 1, 'Debut', 1, reg='D1'),
                                          row('2025-01-04', 1, 'Mystery', 2, post=2)))
        debut, mystery = feature_row(f, '2025-01-04', 'Debut'), feature_row(f, '2025-01-04', 'Mystery')
        self.assertEqual((debut.past_starts, debut.history_known), (0.0, 1.0))
        self.assertTrue(math.isnan(mystery.past_starts))
        self.assertEqual(mystery.history_known, 0.0)

    def test_card_without_id_never_borrows_a_same_name_registered_history(self):
        card = pd.DataFrame([row('2025-03-01', 1, 'Octane', None), row('2025-03-01', 1, 'Other', None, post=2)])
        f = hf.features_for_card(card, frame(*self.SAME_NAME))
        self.assertTrue(math.isnan(f.iloc[0].past_starts))
        self.assertEqual(f.iloc[0].history_known, 0.0)

    def test_imported_rows_without_ids_stay_unlinked_in_model_features(self):
        rows = [row('2026-01-01', 1, 'Common Name', 1, source='IMPORT'), row('2026-01-01', 1, 'Other', 2, source='IMPORT', post=2),
                row('2026-01-20', 1, 'Common Name', 2, source='IMPORT'), row('2026-01-20', 1, 'Third', 1, source='IMPORT', post=2)]
        later = feature_row(hf.build_training_frame(frame(*rows)), '2026-01-20', 'Common Name')
        self.assertTrue(math.isnan(later.past_starts))
        self.assertEqual(later.history_known, 0.0)

    def test_aliases_cannot_change_identity(self):
        import horse_aliases as ha
        with tempfile.TemporaryDirectory() as t, patch.object(ha, 'ALIASES_PATH', Path(t) / 'a.csv'):
            ha.save_aliases(pd.DataFrame([{'variant': 'Lookalike', 'canonical': 'Octane'}]), registry={})
            data = frame(*self.SAME_NAME, row('2025-03-01', 1, 'Lookalike', 1), row('2025-03-01', 1, 'Z', 2, reg='Z1', post=2))
            f = hf.build_training_frame(data)
            renamed = f[(f.race_date == '2025-03-01') & (f.horse == 'Octane')].iloc[0]   # alias renamed the display name
            self.assertTrue(math.isnan(renamed.past_starts))                         # ...but borrowed no history
            self.assertEqual(feature_row(f, '2025-02-01', 'Octane').past_starts, 0.0)

    def test_aliases_only_apply_when_a_reviewed_file_exists(self):
        import horse_aliases as ha
        with tempfile.TemporaryDirectory() as t, patch.object(ha, 'ALIASES_PATH', Path(t) / 'none.csv'):
            data = frame(*self.SAME_NAME)
            self.assertTrue(ha.apply_aliases(data).equals(data))

    # Fixed in identity phase 2 (expectedFailure removed): save_aliases checks a name -> ID registry.
    def test_alias_cannot_join_two_registration_ids(self):
        import horse_aliases as ha
        registry = {'Octane': {'90000004'}, 'Octane (GB)': {'F0046698'}}
        with tempfile.TemporaryDirectory() as t, patch.object(ha, 'ALIASES_PATH', Path(t) / 'a.csv'):
            with self.assertRaises(ValueError):
                ha.save_aliases(pd.DataFrame([{'variant': 'Octane', 'canonical': 'Octane (GB)'}]), registry=registry)
            self.assertFalse((Path(t) / 'a.csv').exists())

    def test_alias_save_fails_closed_and_refuses_ambiguity(self):
        import horse_aliases as ha
        with tempfile.TemporaryDirectory() as t, patch.object(ha, 'ALIASES_PATH', Path(t) / 'a.csv'):
            one = pd.DataFrame([{'variant': 'Synthetic Runner 05', 'canonical': 'Ascertained'}])
            with self.assertRaises(ValueError):                       # no registry -> nothing saved
                ha.save_aliases(one)
            with self.assertRaises(ValueError):                       # name printed for two registered horses
                ha.save_aliases(pd.DataFrame([{'variant': 'Octane', 'canonical': 'Octane Star'}]),
                                registry={'Octane': {'90000004', 'F0046698'}})
            with self.assertRaises(ValueError):                       # chain A -> B, B -> C
                ha.save_aliases(pd.DataFrame([{'variant': 'A', 'canonical': 'B'}, {'variant': 'B', 'canonical': 'C'}]),
                                registry={})
            self.assertFalse((Path(t) / 'a.csv').exists())
            self.assertEqual(ha.save_aliases(one, registry={'Synthetic Runner 05': {'90000006'}, 'Ascertained': {'90000006'}}), 1)

    def test_aliases_change_display_name_only(self):
        import horse_aliases as ha
        data = frame(row('2025-01-04', 1, 'Ascertained', 1, reg='90000006'))
        out = ha.apply_aliases(data, pd.DataFrame([{'variant': 'Ascertained', 'canonical': 'Synthetic Runner 05'}]))
        self.assertEqual((out.horse[0], out.horse_as_printed[0]), ('Synthetic Runner 05', 'Ascertained'))
        for col in ('registration_id', 'identity_source', 'source', 'source_sha256'):
            self.assertEqual(out[col][0], data[col][0])


class IdentityProvenanceTests(unittest.TestCase):
    """A verified-source label is not proof by itself (phase 2)."""

    BASE = dict(registration_id='R1', source='EQUIBASE', source_sha256='a' * 64)

    def problems(self, **kw):
        return hf.identity_provenance_problems({**self.BASE, **kw})

    def test_pp_card_requires_equibase_source_and_archive_hash(self):
        self.assertEqual(self.problems(identity_source='PP_CARD'), [])
        self.assertTrue(self.problems(identity_source='PP_CARD', source='IMPORT'))
        self.assertTrue(self.problems(identity_source='PP_CARD', source_sha256=''))
        self.assertTrue(self.problems(identity_source='PP_CARD', source_sha256='not-a-hash'))

    def test_chart_links_must_be_linked_not_unresolved(self):
        self.assertTrue(self.problems(identity_source='PP_PROGRAM_AND_NAME'))                 # no status
        self.assertTrue(self.problems(identity_source='PP_PROGRAM_AND_NAME', identity_link_status='UNRESOLVED'))
        self.assertEqual(self.problems(identity_source='PP_NAME_UNIQUE_IN_RACE', identity_link_status='LINKED'), [])

    def test_mapping_requires_reviewer_and_approval(self):
        bare = {'registration_id': 'R1', 'identity_source': 'VERIFIED_MAPPING'}
        self.assertTrue(hf.identity_provenance_problems(bare))
        self.assertEqual(hf.identity_provenance_problems({**bare, 'identity_reviewer': 'JR',
                                                          'identity_approved_utc': '2026-10-27T00:00:00Z'}), [])

    def test_unverified_methods_and_spoofed_labels_get_unknown_history(self):
        rows = [row('2025-01-04', 1, 'Spoof', 1, reg='S1'), row('2025-01-04', 1, 'F', 2, reg='F1', post=2),
                {**row('2025-02-01', 1, 'Spoof', 1, reg='S1'), 'source_sha256': None},           # label without hash
                row('2025-02-01', 1, 'G', 2, reg='G1', post=2),
                {**row('2025-03-01', 1, 'Spoof', 1, reg='S1'), 'identity_source': 'NEW_REGISTRATION_ID'},
                row('2025-03-01', 1, 'H', 2, reg='H1', post=2)]
        f = hf.build_training_frame(frame(*rows))
        for date in ('2025-02-01', '2025-03-01'):
            r = feature_row(f, date, 'Spoof')
            self.assertEqual(r.history_known, 0.0, date)
            self.assertTrue(math.isnan(r.past_starts), date)


class PersonIdentityRiskTests(unittest.TestCase):
    """Jockey/trainer statistics still key on names (audited in phase 2, change not yet approved)."""

    def test_current_jockey_statistics_join_different_people_with_one_name(self):
        # RISK pinned: two different jockeys (IDs 172506 / 172560 in Equibase) printed with one name share statistics.
        rows = [row('2025-01-04', 1, 'A', 1, reg='A', jockey='Luis R Rivera Cuadrado'), row('2025-01-04', 1, 'B', 2, reg='B'),
                row('2025-02-01', 1, 'C', 2, reg='C', jockey='Luis R Rivera Cuadrado'), row('2025-02-01', 1, 'D', 1, reg='D')]
        c = feature_row(hf.build_training_frame(frame(*rows)), '2025-02-01', 'C')
        self.assertEqual((c.jockey_starts, c.jockey_win_pct), (1.0, 1.0))


class TrainingGateRiskTests(unittest.TestCase):
    def test_current_gate_opens_when_no_horse_history_is_verified(self):
        # FAIL-OPEN pinned: the record-count gate (400 rows / 80 races / 12 dates) passes even when every
        # runner's identity is unverified, so every horse-history feature is unknown. model_lab.prepare_data
        # still counts records only; Studio's POST /models/train now also requires the fail-closed quality
        # gate in models/training_gate.py (tests/test_training_quality_gate.py).
        h = synthetic_history().drop(columns=['registration_id', 'identity_source', 'source', 'source_sha256'])
        train, test, _ = ml.prepare_data(h)
        self.assertGreater(len(train), 0)
        self.assertTrue((pd.concat([train, test]).history_known == 0).all())


class HistoryCompletenessTests(unittest.TestCase):
    def test_history_known_means_verified_identity_not_complete_career(self):
        # A verified horse first seen in the data window gets 0 observed starts, which is NOT evidence of a
        # first-time starter: earlier starts outside the window are simply not in the data.
        f = hf.build_training_frame(frame(row('2025-01-04', 1, 'Veteran', 1, reg='V1'), row('2025-01-04', 1, 'X', 2, reg='X1', post=2)))
        v = feature_row(f, '2025-01-04', 'Veteran')
        self.assertEqual((v.past_starts, v.history_known), (0.0, 1.0))
        self.assertNotIn('first_time_starter', hf.MODEL_FEATURES)   # no feature claims career completeness


# --- 2. Pre-race availability and leakage ------------------------------------------------------------
class PreRaceFeatureTests(unittest.TestCase):
    def test_same_day_results_never_reach_another_race_that_day(self):
        rows = [row('2025-01-04', 1, 'A', 1, reg='A', jockey='J X', trainer='T X'), row('2025-01-04', 1, 'B', 2, reg='B'),
                row('2025-01-04', 2, 'C', 1, reg='C', jockey='J X', trainer='T X'), row('2025-01-04', 2, 'D', 2, reg='D')]
        c = feature_row(hf.build_training_frame(frame(*rows)), '2025-01-04', 'C', race=2)
        self.assertEqual((c.jockey_starts, c.trainer_starts), (0.0, 0.0))

    def test_future_rows_never_change_earlier_features(self):
        history = synthetic_history(dates=6, races_per_day=3)
        base = hf.build_training_frame(history)
        future = pd.concat([history, synthetic_history(dates=2, races_per_day=3, seed=99).assign(race_date='2030-01-01')])
        after = hf.build_training_frame(future)
        after = after[after.race_date < '2030-01-01'].reset_index(drop=True)
        pd.testing.assert_frame_equal(base[hf.MODEL_FEATURES], after[hf.MODEL_FEATURES])

    def test_target_and_post_race_fields_never_change_their_own_features(self):
        history = synthetic_history(dates=4, races_per_day=2)
        base = hf.build_training_frame(history)
        last = history.race_date.max()
        changed = history.copy()
        mask = changed.race_date == last
        changed.loc[mask, 'finish_position'] = changed.loc[mask, 'finish_position'].map(lambda f: 7 - f)
        changed.loc[mask, 'final_odds'] = 99.0
        after = hf.build_training_frame(changed)
        sel = base.race_date == last
        pd.testing.assert_frame_equal(base.loc[sel, hf.MODEL_FEATURES].reset_index(drop=True),
                                      after.loc[after.race_date == last, hf.MODEL_FEATURES].reset_index(drop=True))

    def test_model_inputs_exclude_target_and_post_race_fields(self):
        self.assertEqual(set(hf.MODEL_FEATURES) & POST_RACE_FIELDS, set())
        f = hf.build_training_frame(synthetic_history(dates=3, races_per_day=2))
        self.assertIn('won', f.columns)                                   # target kept for labels...
        self.assertEqual(list(ml._safe_arr(f).columns), hf.MODEL_FEATURES)  # ...but never as an input

    def test_unknown_history_flag_reaches_the_model_inputs(self):
        # Imputation fills NaN with training medians, so the model must also see that the value was unknown.
        rows = [row('2025-01-04', 1, 'Known', 1, reg='K1'), row('2025-01-04', 1, 'Unknown', 2, post=2),
                row('2025-02-01', 1, 'Known', 2, reg='K1'), row('2025-02-01', 1, 'Unknown', 1, post=2)]
        x = ml._safe_arr(hf.build_training_frame(frame(*rows)))
        self.assertIn('history_known', x.columns)
        self.assertEqual(list(x.history_known), [1.0, 0.0, 1.0, 0.0])
        self.assertTrue(x.loc[x.history_known == 0, hf.HORSE_HISTORY_FEATURES].isna().all().all())
        self.assertFalse(x.loc[x.history_known == 1, 'past_starts'].isna().any())

    def test_card_features_ignore_history_on_or_after_the_card_date(self):
        history = frame(row('2025-01-04', 1, 'A', 1, reg='A'), row('2025-01-04', 1, 'B', 2, reg='B'),
                        row('2025-03-01', 1, 'A', 1, reg='A'), row('2025-04-01', 1, 'A', 1, reg='A'))
        card = pd.DataFrame([row('2025-03-01', 2, 'A', None, reg='A')])
        f = hf.features_for_card(card, history)
        self.assertEqual((f.iloc[0].past_starts, f.iloc[0].past_wins), (1.0, 1.0))

    def test_scratches_and_non_runners_are_not_starts(self):
        rows = [row('2025-01-04', 1, 'A', 1, reg='A'), row('2025-01-04', 1, 'B', 2, reg='B'),
                row('2025-01-04', 1, 'Scratched', None, reg='S'), row('2025-01-04', 1, 'NonRunner', 0, reg='N'),
                row('2025-02-01', 1, 'Scratched', 1, reg='S'), row('2025-02-01', 1, 'NonRunner', 2, reg='N')]
        f = hf.build_training_frame(frame(*rows))
        self.assertNotIn('2025-01-04', set(f[f.horse.isin(['Scratched', 'NonRunner'])].race_date))
        self.assertEqual(feature_row(f, '2025-02-01', 'Scratched').past_starts, 0.0)
        self.assertEqual(feature_row(f, '2025-02-01', 'NonRunner').past_starts, 0.0)


# --- 3. Chronological split and preparation --------------------------------------------------------
class SplitAndPreparationTests(unittest.TestCase):
    def test_split_at_a_whole_date_boundary(self):
        data = hf.build_training_frame(synthetic_history())
        train, test, cut = ml.chronological_split(data)
        self.assertLess(train.race_date.max(), cut)
        self.assertGreaterEqual(test.race_date.min(), cut)
        self.assertEqual(set(train.race_date) & set(test.race_date), set())
        for (d, t, r), race in data.groupby(['race_date', 'track', 'race_number']):
            self.assertTrue(race.race_date.isin(train.race_date).all() or race.race_date.isin(test.race_date).all())

    def test_split_requires_twelve_dates(self):
        with self.assertRaises(ml.InsufficientHistory):
            ml.chronological_split(hf.build_training_frame(synthetic_history(dates=11)))

    def test_prepare_data_enforces_the_training_gate(self):
        with self.assertRaises(ml.InsufficientHistory):
            ml.prepare_data(synthetic_history().head(399))                       # < 400 rows
        with self.assertRaises(ml.InsufficientHistory):
            ml.prepare_data(synthetic_history(dates=14, races_per_day=5, field=8))  # 70 races < 80

    def test_prepare_data_refuses_missing_finish_including_scratches(self):
        # Current behaviour: a scratch row (no finish) blocks training; scratches must be removed upstream.
        h = synthetic_history()
        h.loc[0, 'finish_position'] = None
        with self.assertRaises(ValueError):
            ml.prepare_data(h)

    def test_prepare_data_drops_races_without_exactly_one_winner(self):
        h = synthetic_history()
        bad = (h.race_date == h.race_date.min()) & (h.race_number == 1)
        h.loc[bad, 'finish_position'] = 1                                   # every runner "won"
        train, test, _ = ml.prepare_data(h)
        kept = pd.concat([train, test])
        self.assertFalse(((kept.race_date == h.race_date.min()) & (kept.race_number == 1)).any())
        self.assertTrue((kept.groupby(['race_date', 'track', 'race_number']).won.sum() == 1).all())


# --- 4. Training, evaluation, activation ------------------------------------------------------------
class TrainingAndActivationTests(unittest.TestCase):
    def test_baseline_training_saves_an_inactive_candidate_only(self):
        # model_lab.train authorizes its own dataset file; the synthetic one is fully evidenced (gate_fixtures).
        with TempModelDir() as m, patch.object(ml, 'activate_candidate', side_effect=AssertionError('activated')),                 authorized_dataset(synthetic_history()) as fx:
            meta, details = ml.train(fx.dataset, kind='baseline')
            files = {p.name for p in m.models.iterdir()}
            self.assertIn(f"{meta['version']}.json", files)
            self.assertIn(f"{meta['version']}.joblib", files)
            self.assertNotIn('model_meta.json', files)                     # never activated
            self.assertIsNone(ml.active_meta())
            self.assertEqual(meta['feature_columns'], hf.MODEL_FEATURES)
            holdout = pd.read_csv(m.models / f"{meta['version']}_holdout.csv")
            self.assertTrue((holdout.race_date >= meta['holdout_start']).all())
            self.assertGreater(meta['train_races'], 0)
            self.assertEqual([c['version'] for c in ml.candidates()], [meta['version']])

    @unittest.skipUnless(HAVE_TABNET, 'pytorch_tabnet not installed')
    def test_tabnet_training_saves_an_inactive_candidate_only(self):
        with TempModelDir() as m, patch.object(ml, 'activate_candidate', side_effect=AssertionError('activated')),                 authorized_dataset(synthetic_history()) as fx:
            meta, _ = ml.train(fx.dataset, kind='tabnet', max_epochs=1)
            self.assertEqual(meta['model_type'], 'tabnet')
            self.assertEqual(len(meta['impute_values']), len(hf.MODEL_FEATURES))
            self.assertFalse(m.meta.exists())
            self.assertTrue((m.models / meta['model_path'].split('/')[-1]).is_file())

    def test_evaluate_known_scores(self):
        data = hf.build_training_frame(synthetic_history(dates=3, races_per_day=3))
        summary, detail, scored = ml.evaluate(data, data.won.to_numpy(float) * 10 + 0.1)
        self.assertEqual(summary['top_pick_accuracy'], 1.0)
        sums = scored.groupby(['race_date', 'track', 'race_number']).share.sum()
        self.assertTrue(np.allclose(sums, 1.0))

    def test_manual_activation_and_archive_of_previous(self):
        with TempModelDir() as m:
            with self.assertRaises(ValueError):
                ml.activate_candidate('baseline_missing')
            self.assertFalse(m.meta.exists())
            with authorized_dataset(synthetic_history(seed=1)) as fx:
                first, _ = ml.train(fx.dataset, kind='baseline')
            with authorized_dataset(synthetic_history(seed=2)) as fx:
                second, _ = ml.train(fx.dataset, kind='baseline')
            ml.activate_candidate(first['version'])
            self.assertEqual(ml.active_meta()['version'], first['version'])
            ml.activate_candidate(second['version'])
            self.assertEqual(ml.active_meta()['version'], second['version'])
            archived = json.loads((m.models / 'previous_active.json').read_text(encoding='utf-8'))
            self.assertEqual(archived['version'], first['version'])

    def test_no_code_path_calls_activate_candidate(self):
        calls = []
        for folder in ('web', 'tools', 'models', 'scrapers'):
            for p in (ROOT / folder).glob('*.py'):
                for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
                    if isinstance(node, ast.Call) and getattr(node.func, 'attr', getattr(node.func, 'id', '')) == 'activate_candidate':
                        calls.append(p.name)
        self.assertEqual(calls, [])


# --- 5. Predictions --------------------------------------------------------------------------------
class PredictionTests(unittest.TestCase):
    def card(self, n=4):
        return pd.DataFrame([row('2025-06-01', 1, f'Horse {i:03d}', None, reg=f'REG{i:05d}', post=i + 1)
                             for i in range(n)])

    def test_prediction_refused_without_an_active_model(self):
        with TempModelDir():
            ready, reason = pr.model_status()
            self.assertFalse(ready)
            with self.assertRaises(pr.ModelNotReady):
                pr.predict_race(self.card())

    def test_prediction_output_integrity_after_manual_activation(self):
        history = synthetic_history()
        with TempModelDir(), patch.object(pr, 'load_results', return_value=history), authorized_dataset(history) as fx:
            meta, _ = ml.train(fx.dataset, kind='baseline')
            ml.activate_candidate(meta['version'])
            out = pr.predict_race(self.card())
            self.assertEqual(len(out), 4)
            self.assertTrue(np.isfinite(out.relative_share_pct).all())
            self.assertAlmostEqual(out.relative_share_pct.sum(), 100.0, places=6)
            self.assertTrue(out.relative_share_pct.is_monotonic_decreasing)
            self.assertEqual(set(out.horse), set(self.card().horse))

    def test_prediction_rejects_invalid_cards(self):
        history = synthetic_history()
        with TempModelDir(), authorized_dataset(history) as fx:
            meta, _ = ml.train(fx.dataset, kind='baseline')
            for bad in (self.card(1), pd.concat([self.card(2), self.card(1)]),
                        self.card().drop(columns=['post_position'])):
                with self.assertRaises(ValueError):
                    ml.model_scores(bad, history, meta)


if __name__ == '__main__':
    unittest.main()
