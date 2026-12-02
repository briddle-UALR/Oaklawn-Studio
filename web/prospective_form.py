"""Document-scoped experimental inference on the frozen reduced CatBoost models."""
from datetime import datetime, time, timezone
import json
import math
import re
import sqlite3

from academic_use import OWNER_DECLARATION
import form_research as research
import race_day as daily
import race_day_analysis as analysis

CONTRACT = 'shared-printed-form-reduced-v1'
FREEZE_SHA = '6fadd5b781efcfdeb852c632f2cde9dfc8a61c74dcc4ea6741258ba3d76ecffe'
OWNER_SHA = '28aa29ddccd4938b657a2fccfe1002924d79abd32a5ce690e1baaa416921382f'
DECLARATION_SHA = research.digest_json(OWNER_DECLARATION)
FRIDAY = '2026-12-04'
MODELS = {'with_morning_line': 'CatBoost 17', 'odds_free': 'CatBoost 14'}
FILENAMES = {arm: f'fold_3_{arm}.cbm' for arm in MODELS}
MODE = 'prospective_academic_experimental'
HASH = re.compile(r'[0-9a-f]{64}')
def _freeze(base):
    directory = base / 'models' / 'v215c_reduced_form_freeze'
    manifest = json.loads(research._checked_bytes(directory / 'FROZEN.json', FREEZE_SHA))
    if manifest['contract'] != CONTRACT or set(manifest['configs']) != set(MODELS):
        raise research.Refused('The frozen experimental feature contract differs.')
    return directory, manifest


def _cutoff(parsed):
    # Oaklawn's dated entries and Equibase's race index both list 12:30 p.m. CT.
    scheduled = time(12, 30) if parsed['track'] == 'OP' and parsed['race_date'] == FRIDAY else None
    return daily._cutoff(parsed, scheduled_first_post=scheduled)


def availability(parsed, job, base=research.BASE, *, blob=None):
    """Read pinned eligibility evidence without loading a model."""
    if not parsed:
        return None
    options, recommended = [], None
    try:
        _, manifest = _freeze(base)
        if datetime.now(timezone.utc) >= _cutoff(parsed):
            raise research.Refused('The verified pre-race cutoff has passed.')
        _check_code(manifest)
        data = blob() if callable(blob) else blob
        options = [arm for arm, races in audit_inputs(parsed, job, data, manifest).items()
                   if any(not race['reason'] for race in races)]
        recommended = next(iter(options), None)
        return {'reason': None if options else 'No race has supported inputs.', 'options': options,
                'recommended': recommended}
    except research.Refused as exc:
        return {'reason': str(exc), 'options': options, 'recommended': recommended}
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error):
        return {'reason': 'The frozen model or audit evidence could not be verified.',
                'options': [], 'recommended': None}


def _project(blob, job, parsed):
    import shared_racing_form_v1 as shared

    card = (shared.extract_pdf(blob, 'with_morning_line') if parsed['adapter'] == 'DRF_PP_PDF_TEXT'
            else shared.extract_xml(blob, job['original_name'], 'with_morning_line'))
    if (card['source_sha256'] != job['file_sha256'] or card['track'] != parsed['track']
            or card['race_date'] != parsed['race_date'] or card['field_scope'] != 'published_programs'):
        raise research.Refused('The projected inputs differ from the authenticated pre-race card.')
    return card


def _check_code(manifest):
    for name, digest in manifest['code_sha256'].items():
        research._checked_bytes(research.ROOT / name, digest)


def _card_inputs(parsed, job, blob):
    card = _project(blob, job, parsed)
    races = daily.race_roster(parsed)
    if set(card['races']) | set(card['refused']) != {race['number'] for race in races}:
        raise research.Refused('The projected race list differs from the full printed card.')
    return card, races


def _eligible(race, values, columns, ranges, patterns):
    roster = [row['program'] for row in race['rows']]
    if race.get('roster_error') or set(roster) != values.keys():
        return 'The model inputs do not establish the complete published roster.'
    for row in race['rows']:
        features = values[row['program']]
        row['missing'] = [key for key in columns if features[key] is None]
    for row in race['rows']:
        features = values[row['program']]
        if tuple(row['missing']) not in patterns:
            return f"Program {row['program']} has an unsupported joint missing-feature pattern."
        for key in columns:
            value = features[key]
            low, high = ranges[key]
            if value is not None and (not math.isfinite(value) or not low <= value <= high):
                return f"Program {row['program']} has an out-of-range value for {key}."
    return None


def _race_inputs(card, race, manifest, arm):
    columns = manifest['configs'][arm]
    patterns = {tuple(item['missing_columns']) for item in manifest['training_missingness_by_model'][FILENAMES[arm]]}
    values = {item['program_number']: item['features'] for item in card['races'].get(race['number'], [])}
    reason = card['refused'].get(race['number']) or _eligible(
        race, values, columns, manifest['published_feature_ranges'], patterns)
    if not reason and arm == 'with_morning_line' and any(row['implied'] is None for row in race['rows']):
        reason = 'CatBoost 17 requires usable morning-line odds for the entire printed field.'
    return values, reason


def audit_inputs(parsed, job, blob, manifest):
    """Check the live scoring input rules without loading or running a model."""
    card, races = _card_inputs(parsed, job, blob)
    return {arm: [{'race': race['number'], 'programs': len(race['rows']),
                   'reason': _race_inputs(card, race, manifest, arm)[1]} for race in races] for arm in MODELS}


def _load_model(path, digest, columns):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier().load_model(blob=research._checked_bytes(path, digest))
    params = model.get_all_params()
    if (tuple(model.feature_names_) != tuple(columns) or params['loss_function'] != 'Logloss'
            or params['nan_mode'] != 'Min'):
        raise research.Refused('The serialized model has an unexpected feature contract.')
    return model


def _score(model, race, columns, values, limits):
    import pandas as pd
    from catboost import Pool

    rows = race['rows']
    pool = Pool(pd.DataFrame([values[row['program']] for row in rows], columns=columns, dtype=float))
    logits = model.predict(pool, prediction_type='RawFormulaVal')
    effects = model.get_feature_importance(pool, type='ShapValues')
    if not all(math.isfinite(value) for value in logits) or not all(
            math.isfinite(value) for runner in effects for value in runner):
        raise research.Refused('The model returned non-finite estimates.')
    weights = [1 / (1 + math.exp(-min(limits[1], max(limits[0], float(raw))))) for raw in logits]
    total = math.fsum(weights)
    for row, weight, influence in zip(rows, weights, effects):
        row['probability'] = weight / total
        inputs = values[row['program']]
        row['effects'] = [{'feature': key, 'logit_effect': float(effect), 'input_value': inputs[key]}
                          for key, effect in zip(columns, influence[:-1])]
    rows.sort(key=lambda row: (-row['probability'], research.program_key(row['program'])))
    for rank, row in enumerate(rows, 1):
        row['rank'] = rank


def generate(parsed, job, blob, arm, selected=None, *, base=research.BASE):
    if arm not in MODELS:
        raise research.Refused('Choose a supported experimental model.')
    stamp = datetime.now(timezone.utc)
    cutoff = _cutoff(parsed)
    if stamp >= cutoff:
        raise research.Refused('The verified pre-race cutoff has passed.')
    directory, manifest = _freeze(base)
    _check_code(manifest)
    card, races = _card_inputs(parsed, job, blob)
    if selected is not None:
        races = [race for race in races if race['number'] == selected]
        if not races:
            raise research.Refused('Choose a race from this card.')
    filename, columns = FILENAMES[arm], manifest['configs'][arm]
    digest = manifest['files'][filename]
    model = None
    for race in races:
        for row in race['rows']:
            row['baseline_probability'] = row.pop('probability', None)
            row.pop('rank', None)
        values, reason = _race_inputs(card, race, manifest, arm)
        race['blocked'] = reason
        if reason:
            continue
        race['input_sha256'] = research.digest_json({program: {key: row[key] for key in columns}
                                                     for program, row in values.items()})
        if model is None:
            model = _load_model(directory / filename, digest, columns)
        _score(model, race, columns, values, manifest['probability_contract']['raw_logit_clip'])
        race['analysis'] = analysis.explain(race)
    generated = datetime.now(timezone.utc)
    if generated >= cutoff:
        raise research.Refused('The verified pre-race cutoff passed during prediction.')
    return {'kind': MODE, 'evaluation_mode': 'prospective', 'method': MODELS[arm], 'arm': arm,
            'contract': CONTRACT, 'freeze_sha256': FREEZE_SHA, 'model_sha256': digest,
            'model_version': filename, 'validation': _historical_validation(directory, manifest, arm),
            'authorization_sha256': DECLARATION_SHA,
            'document_format': daily.ADAPTERS[parsed['adapter']], 'track': parsed['track'],
            'race_date': parsed['race_date'], 'source_sha256': job['file_sha256'],
            'input_sha256': research.digest_json([(race['number'], race.get('input_sha256')) for race in races]),
            'created_utc': generated.isoformat(), 'pre_race_cutoff': cutoff.isoformat(),
            'races': races, 'source_name': job['original_name']}


def _historical_validation(directory, manifest, arm):
    report = json.loads(research._checked_bytes(directory / 'report.json', manifest['files']['report.json']))
    keys = ('races', 'top_pick_accuracy', 'top2_coverage', 'top3_coverage', 'race_log_loss', 'race_brier', 'ece')
    return {model: {key: report['metrics'][model][key] for key in keys} for model in (arm, 'morning_line')}


def saved_validation(base=research.BASE):
    """Read previously saved development results without loading or scoring a model."""
    directory, manifest = _freeze(base)
    report = json.loads(research._checked_bytes(directory / 'report.json', manifest['files']['report.json']))
    return [(name, report['metrics'][arm]) for arm, name in MODELS.items()]


class Records(research.Records):
    def __init__(self, base=research.BASE):
        self.base = base
        self.path = base / 'research_records' / 'v217_experimental.sqlite3'

    def save(self, record):
        key = research.digest_json(record)
        self._validated_record(key, json.dumps(record))
        if record.get('local_save_allowed') is False:
            raise research.Refused('This historical report was recorded as preview only.')
        if not any(not race['blocked'] for race in record['races']):
            raise research.Refused('There are no eligible experimental predictions to save.')
        if datetime.now(timezone.utc) >= datetime.fromisoformat(record['pre_race_cutoff']):
            raise research.Refused('The verified cutoff passed before this prediction was saved.')
        return super().save(record)

    @staticmethod
    def _validated_record(record_id, payload):
        record = json.loads(payload)
        if (research.digest_json(record) != record_id or record.get('kind') != MODE
                or record.get('contract') != CONTRACT or record.get('freeze_sha256') != FREEZE_SHA
                or record.get('authorization_sha256') not in (OWNER_SHA, DECLARATION_SHA)
                or any(type(record.get(flag, True)) is not bool for flag in
                       ('academic_export_allowed', 'local_save_allowed', 'grant_registered'))
                or record.get('evaluation_mode') != 'prospective'
                or MODELS.get(record.get('arm')) != record.get('method')
                or any(not HASH.fullmatch(record[key]) for key in
                       ('model_sha256', 'input_sha256', 'source_sha256'))
                or ('provider_grant_sha256' in record and not HASH.fullmatch(record['provider_grant_sha256']))
                or datetime.fromisoformat(record['created_utc']) >= datetime.fromisoformat(record['pre_race_cutoff'])):
            raise research.Refused('The saved experimental record failed its integrity or pre-race check.')
        for race in record['races']:
            if race['blocked']:
                if any('probability' in row for row in race['rows']):
                    raise research.Refused('A blocked race contains a partial forecast.')
                continue
            rows = race['rows']
            probabilities = [row['probability'] for row in rows]
            if (not HASH.fullmatch(race['input_sha256'])
                    or len(rows) < 2 or len({row['program'] for row in rows}) != len(rows)
                    or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                    or not math.isclose(math.fsum(probabilities), 1, rel_tol=0, abs_tol=1e-12)):
                raise research.Refused('The saved experimental probabilities do not cover the printed race.')
            ranked = sorted(rows, key=lambda row: (-row['probability'], research.program_key(row['program'])))
            if any(row['rank'] != rank for rank, row in enumerate(ranked, 1)):
                raise research.Refused('The saved experimental rankings differ from the model probabilities.')
        return record
