"""Fail-closed admission for the exact owner-approved V2.12C-A academic dataset."""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import academic_dataset_v1 as academic
import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
import v2_form_dataset as prepared
import v2_form_development as development
import v2_model_lab as lab

MANIFEST_SHA256 = 'e09773d095464889242f84b69734851f6958d2c1b6391e9ce463e5458e186f91'
FROZEN_MANIFEST_SHA256 = '2e024c54a6fe0cca2c84cceb0da380814ca32d4b8873878366f213b6bf73cf1a'
OWNER_RECORD = Path(__file__).resolve().parents[1] / 'docs/V2_RACING_FORM_ACADEMIC_AUTHORIZATION.md'
OWNER_RECORD_SHA256 = '450b3ac6aea2e9b7ad5b065e946a6757e71c83ce83c41f9e2a2bca52eb4d14bf'
FILES = {'features_odds_free.csv', 'features_with_morning_line.csv', 'outcomes.csv', 'coverage.csv',
         'feature_distributions.csv', 'race_exclusions.csv', 'excluded_printed_entries.csv'}


class AdmissionRefused(ValueError):
    """The requested run is outside the owner-approved research contract."""


@dataclass(frozen=True, eq=False)
class Admission:
    _frame: pd.DataFrame
    evidence: dict


_admitted = None


def require_v212_authorization(admission: Admission):
    if _admitted is None or admission is not _admitted:
        raise AdmissionRefused('V2.12 fitting requires this process to admit the approved dataset first')


def _read_pinned_json(path, expected):
    raw = path.read_bytes()
    if eq.sha256(raw) != expected:
        raise AdmissionRefused(f'{path.name} does not match its pinned digest')
    return json.loads(raw)


def _check_contract(m):
    if (m.get('status') != 'prepared_for_review' or m.get('contract') != form.CONTRACT
            or m.get('objective') != 'complete_verified_actual_starter_groups'
            or m.get('join_keys') != ['race_id', 'program_number']
            or set(m.get('files', {})) != FILES
            or {key: tuple(value) for key, value in m.get('configs', {}).items()} != form.CONFIGS
            or len(form.ODDS_FREE) != 37 or len(form.CONFIGS['with_morning_line']) != 42
            or m.get('date_range') != [development.START, development.END]
            or m.get('folds') != list(prepared.FOLDS) or not m.get('serialized_projection_verified')):
        raise AdmissionRefused('dataset contract, feature lists or date windows differ from the approved study')
    lab.check_config(form.ODDS_FREE, market=False)
    lab.check_config(form.MARKET)


def _eligible_frame(dataset, m):
    keys = ['race_id', 'program_number']
    frame = pd.read_csv(dataset / 'features_with_morning_line.csv', dtype={'program_number': str},
                        keep_default_na=False, na_values=[''])
    labels = pd.read_csv(dataset / 'outcomes.csv', dtype={'program_number': str})
    if (tuple(frame) != prepared.PREFIX_COLUMNS + form.CONFIGS['with_morning_line']
            or tuple(labels) != prepared.OUTCOME_COLUMNS or set(frame.split) != {'train', 'validation'}
            or not frame.race_date.between(development.START, development.END).all()
            or not frame.race_id.str.split(':').str[1].eq(frame.race_date).all()
            or not frame.race_id.str.split(':').str[0].eq(frame.track).all()
            or not frame.split.eq(frame.race_date.ge(development.VALIDATION).map({True: 'validation', False: 'train'})).all()
            or not labels.race_id.str.split(':').str[1].between(development.START, development.END).all()
            or not labels.won.isin([0, 1]).all() or not labels.finish_position.ge(1).all()
            or not labels.won.eq(labels.finish_position.eq(1).astype(int)).all()):
        raise AdmissionRefused('unexpected model inputs, outcomes or development dates')
    data = frame.merge(labels, on=keys, how='inner', validate='one_to_one').rename(columns={'chart_entry_id': 'entry_id'})
    if (len(frame) != m['counts']['active_printed_rows'] or len(data) != len(labels)
            or len(labels) != m['counts']['objective_rows'] or data.race_id.nunique() != m['counts']['objective_races']
            or data.groupby('race_id').size().min() < 2):
        raise AdmissionRefused('objective groups do not join to the printed field')
    data['_program'] = data.program_number.str.extract(r'^(\d+)', expand=False).astype(int)
    data = data.sort_values(['race_date', 'race_id', '_program', 'program_number']).drop(columns='_program').reset_index(drop=True)
    lab.check_races(data)
    return data


def _verify_outcomes(frame, database):
    keys = set(frame.race_id)
    chart = prepared._chart_starters(database, keys)
    if chart.keys() != keys:
        raise AdmissionRefused('chart starter groups are missing')
    for race_id, group in frame.groupby('race_id', sort=False):
        starters = chart[race_id]
        if len(group) != len(starters):
            raise AdmissionRefused('outcomes omit one or more chart starters')
        regs = set()
        for row in group.itertuples(index=False):
            official = starters.get(row.entry_id)
            if (not official or not official.verified or official.registration_id in regs
                    or (row.program_number, row.finish_position, row.won) != (official.program, official.finish, official.won)):
                raise AdmissionRefused('outcome differs from the verified chart starter')
            regs.add(official.registration_id)


def _verify_archive(m, replay, archive_path, database):
    sampled = {}
    receipts = development._receipts(database)
    with replay.open(encoding='utf-8') as f, zipfile.ZipFile(archive_path) as archive:
        header = json.loads(next(f))
        if (header['contract'] != m['contract'] or header['extractor_sha256'] != m['extractor_sha256']
                or header['dataset_manifest_sha256'] != m['source_dataset_manifest_sha256']):
            raise AdmissionRefused('replay provenance is inconsistent')
        for line in f:
            card = json.loads(line)
            if card.get('complete'):
                break
            day, track = card['date'], card['track']
            if not development.START <= day <= development.END:
                raise AdmissionRefused('out-of-window card in replay')
            if day[:7] not in sampled and card['races']:
                sampled[day[:7]] = prepared._verify_parity(card, archive, receipts[day, track])
        else:
            raise AdmissionRefused('replay is incomplete')
    if len(sampled) != 10 or sampled != m['parity_and_odds_invariance_sample_rows']:
        raise AdmissionRefused('monthly archived-card parity or odds check differs from the prepared audit')
    return sampled


def admit(dataset: Path, freeze: Path, upstream_manifest: Path, database: Path, replay: Path, archive: Path):
    global _admitted
    _admitted = None
    dataset = academic.check_output_location(dataset)
    m = _read_pinned_json(dataset / 'manifest.json', MANIFEST_SHA256)
    _check_contract(m)
    frozen = _read_pinned_json(freeze / 'FROZEN.json', FROZEN_MANIFEST_SHA256)
    if frozen['dataset_manifest_sha256'] != m['source_dataset_manifest_sha256']:
        raise AdmissionRefused('the 2023 development manifest is not the frozen source')
    upstream = _read_pinned_json(upstream_manifest, m['source_dataset_manifest_sha256'])
    if upstream['equibase_db_sha256'] != m['source_database_sha256']:
        raise AdmissionRefused('upstream database and prepared provenance differ')
    checks = [(dataset / name, digest) for name, digest in m['files'].items()]
    checks += [(database, m['source_database_sha256']), (replay, m['replay_sha256']),
               (Path(form.__file__), m['extractor_sha256']), (Path(prepared.__file__), m['dataset_builder_sha256'])]
    for path, expected in checks:
        if path.is_symlink() or eq.file_sha256(path) != expected:
            raise AdmissionRefused(f'{path.name} differs from recorded provenance')
    owner_digest = eq.file_sha256(OWNER_RECORD)
    if owner_digest != OWNER_RECORD_SHA256:
        raise AdmissionRefused('the recorded owner authorization differs from the approved statement')
    frame = _eligible_frame(dataset, m)
    _verify_outcomes(frame, database)
    monthly = _verify_archive(m, replay, archive, database)
    prepared._verify_feature_files(dataset, m['counts']['active_printed_rows'])
    positive = frame.morning_line_implied.between(0, 1, inclusive='neither')
    complete = positive.groupby(frame.race_id).transform('all')
    common = frame[complete].reset_index(drop=True)
    for fold in prepared.FOLDS:
        fit, val = (lab.period(common, *fold[k]) for k in ('train', 'validation'))
        if fit.empty or val.empty or fit.race_date.max() >= val.race_date.min():
            raise AdmissionRefused('a common chronological fold is empty or overlaps')
    evidence = {'purpose': 'inactive_local_academic_research_only', 'manifest_sha256': MANIFEST_SHA256,
                'owner_confirmation_sha256': owner_digest, 'independent_written_licence_verified': False,
                'source_manifest_sha256': m['source_dataset_manifest_sha256'],
                'source_database_sha256': m['source_database_sha256'], 'months_replayed_for_parity': monthly,
                'races_verified': int(frame.race_id.nunique()), 'starters_verified': len(frame),
                'common_races': int(common.race_id.nunique()), 'common_starters': len(common),
                'incomplete_morning_line_races_excluded': int(frame.race_id.nunique() - common.race_id.nunique())}
    _admitted = Admission(common, evidence)
    return _admitted
