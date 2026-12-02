"""Local V2.12E inference for the approved historical Equibase research cohort."""
from __future__ import annotations

import csv
from contextlib import closing
from datetime import date, datetime, timezone
from functools import cached_property, lru_cache
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3

import equibase_dataset_v1 as eq
import racing_form_features_v1 as form
from v2_form_dataset import DEVELOPMENT_ROWS, FOLDS, FROZEN_MANIFEST
from v2_form_development import _same_track

BASE = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'v2_development'
ROOT = Path(__file__).resolve().parents[1]
FREEZE = 'v212d_form_research_freeze'
FREEZE_SHA = 'bf65a417909ada8746da7c2addd6fa8d2edd4a1cac052f94354444516c7b86d0'
MODELS = {'catboost_42': 'CatBoost 42 · Market-aware', 'catboost_37': 'CatBoost 37 · Odds-free',
          'conditional_42': 'Conditional logistic 42 · Comparator'}
FIELDS = {'printed': 'Printed-field estimate', 'starters': 'Validated actual-starter probabilities'}
UPLOAD_LIMIT = 17 * 1024 * 1024
XML_DECLARATION = re.compile(br'<!\s*(?:DOCTYPE|ENTITY)\b', re.IGNORECASE)


class Refused(ValueError):
    """A request fails the frozen research contract."""


def _checked_bytes(path, digest):
    if path.is_symlink():
        raise Refused(f'Research integrity check failed for {path.name}.')
    data = path.read_bytes()
    if eq.sha256(data) != digest:
        raise Refused(f'Research integrity check failed for {path.name}.')
    return data


@lru_cache(maxsize=12)
def _check_large(path, digest, stamp):
    if eq.file_sha256(path) != digest or _stamp(path) != stamp:
        raise Refused(f'Research integrity check failed for {path.name}.')


def _stamp(path):
    if path.is_symlink():
        raise Refused(f'Research integrity check failed for {path.name}.')
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _fold(day):
    for i, dates in enumerate(FOLDS, 1):
        if dates['validation'][0] <= day <= dates['validation'][1]:
            return i
    raise Refused('Only May–October 2023 validation races are eligible. New races and November–December are blocked.')


def program_key(value):
    match = re.fullmatch(r'(\d+)([A-Z]?)', value)
    return int(match[1]), match[2]


@lru_cache(maxsize=2)
def _cohort(path, digest, stamp):
    _check_large(path, digest, stamp)
    races = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            day = row['race_date']
            if _fold(day) != int(row['fold']) or not row['race_id'].startswith(f"{row['track']}:{day}:"):
                raise Refused('The saved research cohort has inconsistent race or fold identities.')
            races.setdefault(row['race_id'], set()).add(row['program_number'])
    return races


@lru_cache(maxsize=2)
def _inventory(path, digest, stamp):
    _check_large(path, digest, stamp)
    races = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in islice(csv.DictReader(stream), DEVELOPMENT_ROWS):
            day = row['race_date']
            if not '2023-01-01' <= day <= '2023-10-31' or row['source'] != 'equibase_2023':
                raise Refused('The archived pre-race inventory has an unexpected date or source.')
            if day < '2023-05-01':
                continue
            known, entries = races.setdefault(row['race_id'], (row['card_known_as_of'], []))
            if known != row['card_known_as_of']:
                raise Refused('The archived card has inconsistent pre-race provenance.')
            key = row['horse_key']
            reg = key[4:] if row['identity_verified'] == '1' and key.startswith('REG:') else ''
            entries.append((row['program_number'].strip().upper(), reg))
    return races


class Research:
    def __init__(self, base=BASE, database=None):
        self.base = base
        from track_registry import equibase_path

        override = os.environ.get('OAKLAWN_V212_SOURCE_DB')
        self.database = database or (Path(override) if override else equibase_path())
        self.freeze = base / 'models' / FREEZE

    @cached_property
    def manifest(self):
        manifest = json.loads(_checked_bytes(self.freeze / 'FROZEN.json', FREEZE_SHA))
        if (manifest['status'] != 'inactive_academic_development_only'
                or manifest['feature_contract'] != form.CONTRACT
                or manifest['folds'] != list(FOLDS) or manifest['selected'] != list(MODELS)):
            raise Refused('The frozen research configuration does not match Studio.')
        for name in ('tools/racing_form_features_v1.py', 'tools/v2_model_lab.py'):
            _checked_bytes(ROOT / name, manifest['code_and_contract_sha256'][name])
        return manifest

    def provenance(self, race_id):
        """Return the pinned pre-race receipt and verified roster keys, without outcome columns."""
        track, day, _ = race_id.split(':')
        _fold(day)
        cohort = self.base / 'experiments/v212cb_research/development_predictions.csv'
        programs = _cohort(cohort, self.manifest['saved_predictions_sha256'], _stamp(cohort)).get(race_id)
        if not programs:
            raise Refused('This race is outside the approved V2.12 validation cohort.')
        prepared = self.base / 'datasets/v212c_form_dev_2023/manifest.json'
        prepared = json.loads(_checked_bytes(prepared, self.manifest['dataset_manifest_sha256']))
        upstream = self.base / 'datasets' / FROZEN_MANIFEST
        manifest = json.loads(_checked_bytes(upstream / 'manifest.json', prepared['source_dataset_manifest_sha256']))
        features = upstream / 'features.csv'
        known, entries = _inventory(features, manifest['files']['features.csv'], _stamp(features)).get(race_id, ('', []))
        if not known or date.fromisoformat(known) >= date.fromisoformat(day):
            raise Refused('The archived snapshot has no verified pre-race as-of date.')
        _check_large(self.database, prepared['source_database_sha256'], _stamp(self.database))
        with closing(sqlite3.connect(self.database.absolute().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            receipts = db.execute('SELECT source_member, source_sha256 FROM pp_cards WHERE track_code = ? AND card_date = ?',
                                  (track, day)).fetchall()
        if len(receipts) != 1:
            raise Refused('No unique archived XML receipt exists for this card.')
        member, digest = receipts[0]
        return known, member, digest, programs, entries

    def predict(self, blob, filename, number, field, models):
        if field not in FIELDS or not models or len(models) > 2 or len(set(models)) != len(models) or any(m not in MODELS for m in models):
            raise Refused('Choose a scoring field and one or two distinct frozen models.')
        if not filename.lower().endswith('.xml') or not blob or len(blob) > UPLOAD_LIMIT:
            raise Refused('Upload an original Equibase SIMD XML card under 17 MB. PDF, OCR and other formats are blocked.')
        if b'\x00' in blob or XML_DECLARATION.search(blob):
            raise Refused('The XML uses an unsupported encoding or contains a DTD or entity declaration.')

        # Read the card header only to reject out-of-fold dates before consulting protected data.
        root = eq.parse_xml(blob, filename)
        if root.tag != 'EntryRaceCard':
            raise Refused('Choose an Equibase SIMD pre-race card. Result charts are separate.')
        day, printed_track = eq._date(eq._t(root, 'RaceDate')), eq._t(root, 'Track/TrackID').upper()
        fold = _fold(day)
        if not re.fullmatch('[A-Z0-9]{1,4}', printed_track):
            raise Refused('The XML does not identify a supported Equibase track code.')
        track = printed_track
        race_id = f'{track}:{day}:{number}'
        known, member, digest, programs, identities = self.provenance(race_id)
        card_sha = eq.sha256(blob)
        if card_sha != digest:
            raise Refused('The XML bytes do not match the verified pre-race archive receipt.')
        name = PurePosixPath(member.rsplit('!', 1)[-1]).name
        parsed = eq.parse_pp_card(blob, name)
        names = {e['program_number'].upper(): e['horse_name'] for e in parsed['starters'] if e['race_number'] == str(number)}
        selections = {}
        for config in dict.fromkeys('odds_free' if m == 'catboost_37' else 'with_morning_line' for m in models):
            try:
                card = form.extract_xml(blob, name, config)
            except form.FeatureRefused as exc:
                raise Refused(str(exc).replace('_', ' ').capitalize() + '.') from exc
            if card['race_date'] != day or not _same_track(card['track'], track):
                raise Refused('The XML race identity conflicts with the archive receipt.')
            if number not in card['races']:
                code = card['refused'].get(number, 'Race absent from the approved card')
                raise Refused(code.replace('_', ' ').capitalize() + '.')
            selections[config] = card['races'][number]

        printed = next(iter(selections.values()))
        runners = {r['program_number']: r for r in printed['runners']}
        active = sorted(runners, key=program_key)
        if any(not names.get(p) for p in active):
            raise Refused('The printed runner names could not be matched to the XML field.')
        if field == 'starters':
            require_starters(runners, programs, identities)
        scoring = [p for p in active if field == 'printed' or p in programs]
        rows = {p: {'program': p, 'name': names[p], 'registration': runners[p]['registration_id'],
                    'scores': {}, 'status': 'Scored' if p in scoring else 'Did not start'} for p in active}
        details = {}
        for model in models:
            config = 'odds_free' if model == 'catboost_37' else 'with_morning_line'
            by_program = {r['program_number']: r['features'] for r in selections[config]['runners']}
            data = [by_program[p] for p in scoring]
            if config == 'with_morning_line':
                missing_line = [p for p in scoring if not 0 < (by_program[p]['morning_line_implied'] or 0) < 1]
                if missing_line:
                    raise Refused(f'{MODELS[model]} requires a usable printed morning line. Missing for program '
                                  f'{", ".join(missing_line)}.')
            probs, explanations, artifact = self.score(fold, model, data)
            ranking = sorted(zip(scoring, probs), key=lambda pair: (-pair[1], program_key(pair[0])))
            ranks = {p: i for i, (p, _) in enumerate(ranking, 1)}
            for p, prob, reasons in zip(scoring, probs, explanations, strict=True):
                rows[p]['scores'][model] = {'rank': ranks[p], 'probability': float(prob), 'reasons': reasons,
                                            'missing': [k for k, v in by_program[p].items() if v is None]}
            details[model] = artifact | {'input_sha256': digest_json([{'program': p, 'features': by_program[p]} for p in active])}

        ordered = sorted(rows.values(), key=lambda r: (r['scores'].get(models[0], {}).get('rank', len(active) + 1),
                                                        program_key(r['program'])))
        excluded = [e | {'name': names.get(e['program_number'])} for e in printed['excluded']]
        return {'schema': 1, 'version': FREEZE, 'freeze_sha256': FREEZE_SHA, 'contract': form.CONTRACT,
                'race': race_id, 'track': track, 'race_date': day, 'number': number, 'fold': fold, 'field': field,
                'card_sha256': card_sha, 'card_known_as_of': known, 'card_name': name, 'active_printed': active,
                'scored_programs': scoring, 'excluded': excluded, 'models': models, 'artifacts': details, 'rows': ordered}

    def score(self, fold, arm, data):
        import numpy as np
        import pandas as pd
        from v2_model_lab import Prep, race_share, race_softmax

        columns = form.ODDS_FREE if arm == 'catboost_37' else form.CONFIGS['with_morning_line']
        stem = f'fold_{fold}_{arm}'
        meta_path = f'{stem}.json'
        files = self.manifest['files']
        meta = json.loads(_checked_bytes(self.freeze / meta_path, files[meta_path]))
        if (tuple(meta['columns']) != columns or tuple(self.manifest['features'][arm]) != columns
                or any(tuple(row) != columns for row in data)):
            raise Refused('The extracted and frozen feature orders do not match.')
        frame = pd.DataFrame(data, columns=columns, dtype=float)
        if len(frame) < 2 or np.isinf(frame.to_numpy()).any():
            raise Refused('Scoring requires at least two runners with valid numeric features.')
        codes, starts = np.zeros(len(frame), dtype=int), np.array([0])
        artifacts = {'metadata_sha256': files[meta_path]}
        if arm == 'conditional_42':
            stats = {key: np.asarray(v, dtype=float) for key, v in meta['preprocessing'].items()}
            weights = np.asarray(meta['weights'], dtype=float)
            if (set(stats) != {'median', 'mean', 'sd'} or np.any(stats['sd'] <= 0)
                    or any(v.shape != (len(columns),) or not np.isfinite(v).all() for v in (*stats.values(), weights))):
                raise Refused('The frozen logistic preprocessing is invalid.')
            values = Prep(stats=stats).transform(frame.to_numpy())
            probs = race_softmax(values @ weights, codes, starts)
            factors = (values - values.mean(axis=0)) * weights
        else:
            from catboost import CatBoostClassifier, CatBoostError, Pool

            model_path = f'{stem}.cbm'
            model_bytes = _checked_bytes(self.freeze / model_path, files[model_path])
            model = CatBoostClassifier().load_model(blob=model_bytes)
            if tuple(model.feature_names_) != columns or model.get_all_params()['loss_function'] != 'Logloss':
                raise Refused('The CatBoost binary has an incompatible feature or loss contract.')
            raw = model.predict(frame, prediction_type='RawFormulaVal', thread_count=1)
            probs = race_share(1 / (1 + np.exp(-np.clip(raw, -50, 50))), codes, starts)
            artifacts['model_sha256'] = files[model_path]
            try:
                shap = model.get_feature_importance(Pool(frame), type='ShapValues', thread_count=1)
                factors = shap[:, :-1] if np.isfinite(shap).all() and np.allclose(shap.sum(axis=1), raw) else None
            except CatBoostError:
                factors = None
        if not np.isfinite(probs).all() or np.any(probs < 0) or not np.isclose(probs.sum(), 1, rtol=0, atol=1e-12):
            raise Refused('The frozen model did not return a valid race probability distribution.')
        explanations = [[] for _ in data] if factors is None else [
            [{'feature': columns[i], 'direction': 'up' if row[i] > 0 else 'down'}
             for i in np.argsort(-np.abs(row), kind='stable')[:3] if abs(row[i]) > 1e-9] for row in factors]
        return probs, explanations, artifacts


def require_starters(printed, programs, identities):
    roster = dict(identities)
    if (len(programs) < 2 or set(roster) != programs or len(roster) != len(identities)
            or not all(roster.values()) or len(set(roster.values())) != len(roster)
            or any(p not in printed or printed[p]['registration_id'] != reg for p, reg in roster.items())):
        raise Refused('The complete verified starter group cannot be matched inside the active printed field.')


def digest_json(data):
    return eq.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


class Records:
    """Append-only records outside the repository, separate from document imports and outcomes."""

    def __init__(self, base=BASE):
        self.path = base / 'research_records' / 'v212e_predictions.sqlite3'

    def save(self, record):
        import protected_write_guard_v1 as guard

        parent = self.path.parent.resolve()
        if (parent == ROOT or ROOT in parent.parents or self.path.is_symlink()
                or any(p.lower() == 'onedrive' or p.lower().startswith('onedrive -') for p in parent.parts)):
            raise Refused('Research records need a local destination outside the repository and OneDrive.')
        guard.assert_writable(self.path, action='Saving a local academic prediction record')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record_id = digest_json(record)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.executescript('''CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS predictions_no_update BEFORE UPDATE ON predictions
                BEGIN SELECT RAISE(ABORT, 'prediction records are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS predictions_no_delete BEFORE DELETE ON predictions
                BEGIN SELECT RAISE(ABORT, 'prediction records are append-only'); END;''')
            db.execute('INSERT INTO predictions VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING',
                       (record_id, datetime.now(timezone.utc).isoformat(), json.dumps(record, allow_nan=False)))
        return record_id

    def get(self, record_id):
        if not re.fullmatch('[0-9a-f]{64}', record_id) or not self.path.is_file() or self.path.is_symlink():
            raise Refused('The saved research record was not found.')
        with closing(sqlite3.connect(self.path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            found = db.execute('SELECT payload FROM predictions WHERE id = ?', (record_id,)).fetchone()
        if not found:
            raise Refused('The saved research record was not found.')
        return self._validated_record(record_id, found[0])

    @staticmethod
    def _validated_record(record_id, payload):
        record = json.loads(payload)
        if (digest_json(record) != record_id or record.get('freeze_sha256') != FREEZE_SHA
                or record.get('contract') != form.CONTRACT or record['fold'] != _fold(record['race_date'])):
            raise Refused('The saved research record failed its integrity check.')
        return record

    def history(self):
        """Read older schema-1 records and flag integrity failures without trusting their contents."""
        if not self.path.is_file() or self.path.is_symlink():
            return []
        with closing(sqlite3.connect(self.path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute('SELECT id, created_utc, payload FROM predictions ORDER BY created_utc, id').fetchall()
        history = []
        for record_id, created, payload in rows:
            try:
                record = self._validated_record(record_id, payload)
            except (ValueError, KeyError, TypeError, AttributeError):
                record = None
            history.append({'id': record_id, 'created': created, 'record': record})
        return history

    def recent(self):
        if not self.path.is_file() or self.path.is_symlink():
            return []
        with closing(sqlite3.connect(self.path.absolute().as_uri() + '?mode=ro', uri=True)) as db:
            return [{'id': record_id, 'race': race, 'field': field} for record_id, race, field in db.execute('''
                SELECT id, json_extract(payload, '$.race'), json_extract(payload, '$.field')
                FROM predictions ORDER BY created_utc DESC LIMIT 12''')]


def imported_result(store, record, programs, *, published_after=None):
    """Reveal a complete current chart separately from the immutable saved scores."""
    from racing_document_v1 import _norm, _scratched
    from unified_import_v1 import _current_predicate

    with store.reading() as db:
        if db is None:
            return None
        prospective_columns = ', j.adapter, j.saved_utc, o.dead_heat' if published_after is not None else ''
        rows = [dict(row) for row in db.execute(f'''SELECT c.job_id, c.file_sha256, c.completeness, e.program_number,
                   e.horse_name, e.registration_id, e.scratch_indicator, o.finish_position,
                   o.verification_status{prospective_columns}
            FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id
            JOIN entries e ON e.race_id = r.race_id LEFT JOIN results o ON o.entry_id = e.entry_id
            WHERE r.track = ? AND r.race_date = ? AND r.race_number = ? AND c.document_class = 'RESULT_CHART'
              AND j.status = 'SAVED' AND {_current_predicate(db)}''',
            (record['track'], record['race_date'], record['number']))]
    if not rows:
        return None
    runners = {row['program']: row for row in record['rows']}
    matched = {}
    jobs = {row['job_id'] for row in rows}
    if len(jobs) != 1 or (published_after is None and any(row['completeness'] != 'COMPLETE' for row in rows)):
        raise Refused('The imported results are incomplete or span competing document versions.')
    if published_after is not None:
        chart = rows[0]
        if (chart['adapter'] not in ('EQUIBASE_CHART_XML', 'EQUIBASE_CHART_PDF')
                or not chart['saved_utc'] or datetime.fromisoformat(chart['saved_utc']) <= published_after):
            raise Refused('Use a separately imported official chart saved after the prediction.')
        source = store.source_file(chart['job_id'])
        if not source:
            raise Refused('The official chart source is unavailable.')
        _checked_bytes(source[0], chart['file_sha256'])
    seen = set()
    for row in rows:
        scratched = _scratched(row)
        if scratched and published_after is None:
            continue
        program = (row['program_number'] or '').strip().upper()
        if scratched and not program:
            name = _norm(row['horse_name'])
            candidates = [key for key, entry in runners.items() if name and _norm(entry['name']) == name]
            if len(candidates) == 1:
                program = candidates[0]
        original = runners.get(program)
        if not program or program in seen:
            raise Refused('The result chart has a missing or duplicate program.')
        seen.add(program)
        if not original:
            raise Refused(f'Result chart program {program} does not match the saved race roster.')
        reg = row['registration_id']
        identity_verified = bool(reg and reg == original['registration'])
        if not identity_verified and ((reg and original['registration'])
                                     or _norm(row['horse_name']) != _norm(original['name'])):
            raise Refused('The imported results contain a conflicting runner identity.')
        if scratched:
            continue
        if not row['finish_position'] or row['finish_position'] < 1 or (published_after is not None and row['dead_heat']):
            raise Refused(f'Result chart program {program} has an unusable finish or a dead heat.')
        matched[program] = {'program': program, 'name': original['name'], 'finish': row['finish_position'],
                            'verified': identity_verified and row['verification_status'] == 'VERIFIED'}
    chart_programs = seen if published_after is not None else set(matched)
    if chart_programs != programs:
        missing = ', '.join(sorted(programs - chart_programs, key=program_key))
        extra = ', '.join(sorted(chart_programs - programs, key=program_key))
        details = '; '.join(text for text in (f'missing from chart: {missing}' if missing else '',
                                                f'outside scoring field: {extra}' if extra else '') if text)
        scope = 'published group including explicit scratches' if published_after is not None else 'historical starter group'
        raise Refused(f'The imported results do not match the complete {scope} ({details}).')
    if sum(r['finish'] == 1 for r in matched.values()) != 1:
        raise Refused('The imported results require one official winner for metrics.')
    return {'rows': sorted(matched.values(), key=lambda row: (row['finish'], program_key(row['program']))),
            'job_id': rows[0]['job_id'], 'sha256': rows[0]['file_sha256']}
