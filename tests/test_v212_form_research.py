"""Synthetic checks of the dedicated academic authorization and research fold boundaries."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v212_academic_admission as authority
import v212_form_research as research
import v2_form_dataset as prepared


def rows():
    data = []
    for day, split, weight in (('2023-03-10', 'train', 100), ('2023-05-12', 'train', 200)):
        race = 'OP:' + day + ':1'
        for program in ('1', '2'):
            record = {name: None for name in form.CONFIGS['with_morning_line']}
            record.update(actual_weight=weight, morning_line_implied=0.2, field_size=3)
            data.append(dict(race_id=race, race_date=day, track='OP', split=split, program_number=program,
                             **record, entry_id=race + '#' + program, finish_position=int(program), won=int(program == '1')))
    return pd.DataFrame(data)


class DedicatedAdmissionTests(unittest.TestCase):
    def test_unadmitted_fit_is_refused_before_any_model_code(self):
        fake = authority.Admission(rows(), {})
        for arm in research.ARMS:
            with self.assertRaisesRegex(authority.AdmissionRefused, 'admit'):
                research.fit_arm(fake, 0, arm, False, Path('unused.cbm'))

    def test_tampered_manifest_revokes_prior_admission(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)
            (target / 'manifest.json').write_text('{}', encoding='utf-8')
            fake = authority.Admission(rows(), {})
            with patch.object(authority, '_admitted', fake), self.assertRaisesRegex(authority.AdmissionRefused, 'pinned'):
                try:
                    authority.admit(target, target, target, target, target, target)
                finally:
                    with self.assertRaisesRegex(authority.AdmissionRefused, 'admit'):
                        authority.require_v212_authorization(fake)

    def test_checks_every_actual_starter_against_chart(self):
        frame = rows().iloc[:2].copy()
        race = frame.race_id.iloc[0]
        starters = {r.entry_id: prepared.Starter(r.entry_id, r.program_number, 'R' + r.program_number,
                                                r.finish_position, r.won, True)
                    for r in frame.itertuples(index=False)}
        with patch.object(prepared, '_chart_starters', return_value={race: starters}):
            authority._verify_outcomes(frame, Path('unused'))
            with self.assertRaisesRegex(authority.AdmissionRefused, 'omit'):
                authority._verify_outcomes(frame.iloc[:1], Path('unused'))
            frame.loc[0, 'won'] = 0
            with self.assertRaisesRegex(authority.AdmissionRefused, 'verified chart'):
                authority._verify_outcomes(frame, Path('unused'))

    def test_eligible_frame_rejects_future_dates_before_any_training(self):
        frame = rows().iloc[:2].copy()
        frame.loc[0, 'race_date'] = '2023-11-01'
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)
            frame[list(prepared.PREFIX_COLUMNS + form.CONFIGS['with_morning_line'])].to_csv(
                target / 'features_with_morning_line.csv', index=False)
            frame.rename(columns={'entry_id': 'chart_entry_id'})[list(prepared.OUTCOME_COLUMNS)].to_csv(
                target / 'outcomes.csv', index=False)
            with self.assertRaisesRegex(authority.AdmissionRefused, 'development dates'):
                authority._eligible_frame(target, {})

    def test_preprocessing_uses_only_fold_training_rows_and_37_columns(self):
        frame = rows()
        columns = list(form.CONFIGS['with_morning_line'])
        frame[columns] = frame[columns].astype(float).fillna(0)
        admitted = authority.Admission(frame, {})

        def fake_conditional(auth, train, x):
            self.assertIs(auth, admitted)
            self.assertEqual(list(train.race_date.unique()), ['2023-03-10'])
            self.assertEqual(x.shape, (2, 37))
            return np.zeros(x.shape[1])

        with patch.object(authority, '_admitted', admitted), patch.object(research, '_conditional', fake_conditional):
            p, fit = research.fit_arm(admitted, 0, 'conditional_37', False, Path('unused.cbm'))
        self.assertEqual(fit['preprocessing']['median'][form.ODDS_FREE.index('actual_weight')], 100)
        self.assertEqual(tuple(fit['columns']), form.ODDS_FREE)
        np.testing.assert_allclose(p, [0.5, 0.5])
        self.assertEqual(eq.file_sha256(authority.OWNER_RECORD), authority.OWNER_RECORD_SHA256)
