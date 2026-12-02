"""Fail-closed quality gate for the Studio Model lab training action (POST /models/train).

Record counts (400 runner rows, 80 races, 12 dates) are necessary but NOT sufficient. Training is
allowed only when EVERY check below passes for the exact dataset the trainer would consume:
results_store.load_results(<trainer_dataset()>) followed by horse_aliases.apply_aliases, i.e.
data/race_history.sqlite3 -> race_results (load_trainer_rows builds that same frame).

  1 dataset_identified   the approval manifest names this dataset file (current SHA-256) and table
  2 approved_process     produced by a builder listed in APPROVED_DATASET_BUILDERS (reviewed code only)
  3 provenance           build_id; every listed source file exists inside the project and matches its
                         SHA-256; every row's source_sha256 is one of those verified sources
  4 identity             recomputed from the rows: >= MIN_VERIFIED_IDENTITY_SHARE carry a verified
                         registration ID (history_features.identity_provenance_problems)
  5 unresolved_policy    unresolved identities handled under a policy in APPROVED_UNRESOLVED_POLICIES,
                         approved by a named person, and its stated count equals the recomputed count
  6 labels_verified      every race is APPROVED, with a named approver, in the verification database
  7 pre_race_features    recomputed: every row's pre_race_known_as_of is before its race date; plus an
                         evidence report from an approved generator for this dataset
  8 leakage_and_split    recomputed: no label/post-race column among the model inputs and a whole-date
                         chronological split; plus an evidence report from an approved generator
  9 coverage             recomputed: usable rows/races/dates after preparation, verified-history coverage
                         and required pre-race feature completeness meet the minimums below
 10 licence              training/use rights confirmed by a named person with a date and an evidence file
                         whose SHA-256 matches (a boolean such as "licensed": true is ignored)

The manifest sits next to the dataset (<dataset>.training_manifest.json). Missing evidence is never a
pass; a malformed manifest fails closed; any error while evaluating fails closed. No builder, policy or
evidence generator is approved yet, so the gate is BLOCKED until a reviewed code change approves one.
This module only reads; it never trains, activates or writes anything.

authorize(dataset) is the production training boundary: model_lab.train calls it itself, so a direct
Python call cannot skip the gate. It takes no approval argument; it re-runs every check with this
module's configuration and returns the exact rows it evaluated, bound to the dataset and manifest SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERIFICATION_DB = PROJECT_ROOT / 'data' / 'oaklawn_public.sqlite3'   # same file as web/verification_data.DB
COUNT_MINIMUMS = {'horses': 400, 'races': 80, 'dates': 12}   # runner rows, races, racing dates
DATASET_TABLE = 'race_results'
MANIFEST_SUFFIX = '.training_manifest.json'
# Approved only by reviewed code changes. All empty: the gate stays BLOCKED.
APPROVED_DATASET_BUILDERS: dict[str, set[str]] = {}        # builder name -> approved versions
APPROVED_UNRESOLVED_POLICIES: set[str] = set()              # e.g. 'EXCLUDE_UNRESOLVED_V1' once approved
APPROVED_EVIDENCE_GENERATORS: dict[str, set[str]] = {}      # report kind -> approved generator names
MIN_VERIFIED_IDENTITY_SHARE = 0.90
MIN_HISTORY_COVERAGE = 0.60          # share of usable rows with a verified earlier start
REQUIRED_FEATURE_MAX_MISSING = {'post_position': 0.05, 'distance_furlongs': 0.0}
# Post-race values: labels or results. None of them may ever be a model input.
POST_RACE_FIELDS = {'finish_position', 'won', 'dead_heat', 'final_odds', 'odds_decimal', 'final_time',
                    'fractional_times', 'quarter_call', 'half_call', 'three_quarter_call', 'stretch_call',
                    'finish_call', 'start_position', 'comments', 'beaten_lengths', 'runner_status'}
CHECKS = [('dataset_identified', 'Training dataset identified'),
          ('approved_process', 'Built by an approved validation process'),
          ('provenance', 'Source provenance and build identity verified'),
          ('identity', 'Verified horse identities'),
          ('unresolved_policy', 'Approved policy for unresolved identities'),
          ('labels_verified', 'Race results independently verified'),
          ('pre_race_features', 'Pre-race features available before each race'),
          ('leakage_and_split', 'Leakage and chronological split checks'),
          ('coverage', 'Minimum usable data and feature coverage'),
          ('licence', 'Training/use rights confirmed with evidence')]
NO_MANIFEST = 'no approved training-dataset manifest exists for this dataset'


class TrainingNotAuthorized(PermissionError):
    """Raised by authorize(); training must not start."""


@dataclass(frozen=True)
class TrainingAuthorization:
    """What authorize() approved: the rows it evaluated and the hashes that bind them."""
    dataset_path: str
    dataset_sha256: str
    manifest_sha256: str
    build_id: str
    authorized_utc: str
    rows: pd.DataFrame

    def record(self) -> dict:
        """Provenance stored in the trained candidate's metadata."""
        return {'dataset_path': self.dataset_path, 'dataset_sha256': self.dataset_sha256,
                'manifest_sha256': self.manifest_sha256, 'build_id': self.build_id,
                'authorized_utc': self.authorized_utc, 'gate': 'models/training_gate.py'}


def authorize(dataset_path) -> TrainingAuthorization:
    """The production training boundary. Re-runs the full gate on this dataset file (fixed project
    configuration; nothing the caller passes can approve anything) and fails closed: anything but a clean
    pass raises TrainingNotAuthorized. The file must not change while it is checked."""
    if not isinstance(dataset_path, (str, Path)) or not str(dataset_path).strip():
        raise TrainingNotAuthorized('training needs the path of an approved dataset file')
    path = Path(dataset_path)
    try:
        result, rows = _evaluate(path, root=PROJECT_ROOT, verification_db=VERIFICATION_DB)
        unchanged = path.is_file() and sha256_file(path) == result['dataset']['sha256']
    except Exception as exc:   # fail closed
        raise TrainingNotAuthorized(f'gate evaluation error: {type(exc).__name__}: {exc}') from exc
    if result.get('allowed') is not True or rows is None:
        raise TrainingNotAuthorized('training blocked by the quality gate: ' +
                                    '; '.join(result.get('blocked_reasons') or ['not allowed']))
    if not unchanged:
        raise TrainingNotAuthorized('the training dataset changed after the gate check')
    return TrainingAuthorization(dataset_path=str(path.resolve()), dataset_sha256=result['dataset']['sha256'],
                                 manifest_sha256=result['manifest']['sha256'], build_id=result['build_id'],
                                 authorized_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                                 rows=rows.copy())


def trainer_dataset() -> Path:
    """The file the Studio trainer reads (results_store.load_results' database)."""
    import results_store
    return Path(results_store.DEFAULT_DB)


def load_trainer_rows(path: Path) -> pd.DataFrame:
    """Exactly the frame the Studio training worker passes to model_lab.train."""
    from horse_aliases import apply_aliases
    from results_store import load_results
    return apply_aliases(load_results(Path(path)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _check(status: str, reason: str) -> dict:
    return {'status': status, 'reason': reason}


def _text(v) -> str:
    return '' if v is None or (isinstance(v, float) and v != v) else str(v).strip()


def _inside(root: Path, rel) -> Path | None:
    """A path inside the project root, or None (absolute paths and '..' escapes are refused)."""
    try:
        if not rel or Path(str(rel)).is_absolute():
            return None
        p = (root / str(rel)).resolve()
        return p if root.resolve() in p.parents else None
    except (OSError, ValueError, TypeError):
        return None


def _evidence(spec, root: Path, dataset_sha: str, kind: str, what: str) -> dict:
    """An evidence file inside the project whose SHA-256 matches, written by an approved generator, whose
    JSON records result PASS for this dataset. Anything else (missing, a bare boolean, a hash mismatch,
    an unapproved or unnamed generator, unreadable) fails."""
    if not isinstance(spec, dict) or not spec.get('path') or not spec.get('sha256'):
        return _check('MISSING', f'no {what} evidence file (path + sha256) in the manifest')
    p = _inside(root, spec['path'])
    if p is None or not p.is_file():
        return _check('FAIL', f'{what} evidence file not found inside the project: {spec.get("path")}')
    if sha256_file(p) != str(spec['sha256']).lower():
        return _check('FAIL', f'{what} evidence file does not match its recorded SHA-256')
    try:
        report = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return _check('FAIL', f'{what} evidence file is not readable JSON')
    if not isinstance(report, dict):
        return _check('FAIL', f'{what} evidence file is not a JSON object')
    generator = _text(report.get('generator'))
    if generator not in APPROVED_EVIDENCE_GENERATORS.get(kind, set()):
        return _check('FAIL', f'{what} report generator {generator or "(none)"} is not an approved process')
    if report.get('result') != 'PASS':
        return _check('FAIL', f'{what} report does not record result PASS')
    if report.get('dataset_sha256') != dataset_sha:
        return _check('FAIL', f'{what} report was produced for a different dataset')
    return _check('PASS', f'{what} report verified ({p.name}, {generator})')


def _approved_races(verification_db: Path | None) -> set[str]:
    """race_keys APPROVED by a named reviewer at a recorded time, read-only. No database -> none."""
    if verification_db is None or not Path(verification_db).is_file():
        return set()
    with closing(sqlite3.connect(Path(verification_db).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'race_verification', 'results_races'} <= tables:
            return set()
        return {k for k, s, by, at in conn.execute(
                    'SELECT v.race_key, v.status, v.approved_by, v.approved_utc FROM race_verification v '
                    'JOIN results_races r ON r.race_key = v.race_key')
                if s == 'APPROVED' and _text(by) and _text(at)}


def _load_dataset(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (DATASET_TABLE,)).fetchone():
            return None
    return load_trainer_rows(path)


def _counts(rows: pd.DataFrame | None) -> dict:
    if rows is None or rows.empty:
        return {'horses': 0, 'races': 0, 'dates': 0}
    return {'horses': int(len(rows)),
            'races': int(rows[['race_date', 'track', 'race_number']].drop_duplicates().shape[0]),
            'dates': int(rows['race_date'].nunique())}


def evaluate_trainer_dataset() -> dict:
    """The gate for what POST /models/train would train on (used by Studio's route, worker and pages)."""
    try:
        return evaluate(trainer_dataset(), root=PROJECT_ROOT, verification_db=VERIFICATION_DB)
    except Exception as exc:   # fail closed, in the same shape the pages expect
        reason = f'gate evaluation error: {type(exc).__name__}: {exc}'
        return {'dataset': {'path': '', 'exists': False, 'sha256': None, 'table': DATASET_TABLE},
                'manifest': {'path': '', 'status': 'MISSING'},
                'counts': [(k, 0, need) for k, need in COUNT_MINIMUMS.items()], 'counts_pass': False,
                'checks': [{'id': cid, 'title': title, **_check('FAIL', reason)} for cid, title in CHECKS],
                'allowed': False, 'blocked_reasons': [reason], 'approved_dataset': False, 'licence_status': 'UNRESOLVED'}


def evaluate(dataset_path: Path, *, root: Path, verification_db: Path | None = None) -> dict:
    """Evaluate the gate for one dataset file. Never raises: any error fails closed."""
    return _evaluate(dataset_path, root=root, verification_db=verification_db)[0]


def _evaluate(dataset_path: Path, *, root: Path, verification_db: Path | None = None):
    """(result, rows evaluated). rows is None when the dataset could not be loaded or evaluation failed."""
    dataset_path = Path(dataset_path)
    rows = None
    result = {'dataset': {'path': str(dataset_path), 'exists': dataset_path.is_file(), 'sha256': None,
                          'table': DATASET_TABLE},
              'manifest': {'path': str(dataset_path.with_name(dataset_path.name + MANIFEST_SUFFIX)), 'status': 'MISSING'},
              'counts': [(k, 0, need) for k, need in COUNT_MINIMUMS.items()], 'counts_pass': False,
              'checks': [], 'allowed': False, 'blocked_reasons': [], 'approved_dataset': False,
              'licence_status': 'UNRESOLVED', 'build_id': None}
    try:
        if dataset_path.is_file():
            result['dataset']['sha256'] = sha256_file(dataset_path)
        rows = _load_dataset(dataset_path)
        counts = _counts(rows)
        result['counts'] = [(k, counts[k], need) for k, need in COUNT_MINIMUMS.items()]
        result['counts_pass'] = all(have >= need for _, have, need in result['counts'])
        # The checks get a copy, so the rows handed to the trainer are exactly the rows as loaded.
        checks = _evaluate_checks(None if rows is None else rows.copy(), result['dataset']['sha256'],
                                  Path(result['manifest']['path']),
                                  Path(root), verification_db, result)
    except Exception as exc:   # fail closed on anything unexpected
        rows = None
        checks = {cid: _check('FAIL', f'gate evaluation error: {type(exc).__name__}: {exc}') for cid, _ in CHECKS}
    result['checks'] = [{'id': cid, 'title': title, **checks[cid]} for cid, title in CHECKS]
    result['approved_dataset'] = all(checks[c]['status'] == 'PASS' for c in ('dataset_identified', 'approved_process', 'provenance'))
    result['licence_status'] = 'CONFIRMED' if checks['licence']['status'] == 'PASS' else 'UNRESOLVED'
    reasons = [] if result['counts_pass'] else [
        'record counts below the minimums (' + ', '.join(f'{k} {h:,}/{n:,}' for k, h, n in result['counts'] if h < n) + ')']
    reasons += [f'{c["title"]}: {c["reason"]}' for c in result['checks'] if c['status'] != 'PASS']
    result['blocked_reasons'] = reasons
    result['allowed'] = bool(result['counts_pass'] and not reasons
                             and len(result['checks']) == len(CHECKS)
                             and all(c['status'] == 'PASS' for c in result['checks']))
    return result, rows


def _read_manifest(manifest_path: Path, result: dict, out: dict) -> dict | None:
    if not manifest_path.is_file():
        for cid in ('dataset_identified', 'approved_process', 'provenance', 'unresolved_policy', 'licence'):
            out[cid] = _check('MISSING', NO_MANIFEST)
        out['licence'] = _check('MISSING', NO_MANIFEST + '; training rights are unresolved')
        return None
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode('utf-8'))
        if not isinstance(manifest, dict):
            raise ValueError('manifest is not a JSON object')
    except (OSError, ValueError, UnicodeError) as exc:
        result['manifest']['status'] = 'MALFORMED'
        for cid in ('dataset_identified', 'approved_process', 'provenance', 'unresolved_policy', 'licence'):
            out[cid] = _check('FAIL', f'approval manifest is malformed ({type(exc).__name__}); failing closed')
        return None
    result['manifest']['status'] = 'PRESENT'
    result['manifest']['sha256'] = hashlib.sha256(raw).hexdigest()   # the exact bytes that were checked
    result['build_id'] = _text(manifest.get('build_id')) or None
    return manifest


def _evaluate_checks(rows, dataset_sha, manifest_path: Path, root: Path, verification_db, result) -> dict:
    from history_features import MODEL_FEATURES, identity_provenance_problems
    import model_lab

    out = {cid: _check('MISSING', 'not evaluated') for cid, _ in CHECKS}
    manifest = _read_manifest(manifest_path, result, out)
    m = manifest or {}
    have_rows = rows is not None and not rows.empty
    records = rows.to_dict('records') if have_rows else []

    # 1 dataset identified
    if rows is None:
        out['dataset_identified'] = _check('FAIL', f'training dataset or table {DATASET_TABLE} not found')
    elif manifest is not None:
        ds = m.get('dataset') if isinstance(m.get('dataset'), dict) else {}
        out['dataset_identified'] = (
            _check('PASS', f'manifest names this dataset ({dataset_sha[:12]}…)')
            if ds.get('sha256') == dataset_sha and ds.get('table') == DATASET_TABLE else
            _check('FAIL', 'manifest does not name this dataset (SHA-256 or table differs)'))

    # 2 approved process
    if manifest is not None:
        b = m.get('builder') if isinstance(m.get('builder'), dict) else {}
        name, version = _text(b.get('name')), _text(b.get('version'))
        out['approved_process'] = (
            _check('MISSING', 'manifest names no dataset builder') if not name else
            _check('PASS', f'approved builder {name} {version}') if version in APPROVED_DATASET_BUILDERS.get(name, set()) else
            _check('FAIL', f'builder {name} {version} is not an approved validation process'))

    # 3 provenance: build id, source files, and every row traced to a verified source
    if manifest is not None:
        sources = m.get('sources')
        if not _text(m.get('build_id')):
            out['provenance'] = _check('MISSING', 'manifest has no build_id')
        elif not isinstance(sources, list) or not sources:
            out['provenance'] = _check('MISSING', 'manifest lists no source files')
        else:
            bad, verified = [], set()
            for s in sources:
                p = _inside(root, s.get('path')) if isinstance(s, dict) else None
                want = _text(s.get('sha256')).lower() if isinstance(s, dict) else ''
                if p is None or not p.is_file() or sha256_file(p) != want:
                    bad.append(_text(s.get('path')) if isinstance(s, dict) else _text(s))
                else:
                    verified.add(want)
            row_build = {_text(r.get('build_id')) for r in records}
            untraced = sum(_text(r.get('source_sha256')).lower() not in verified for r in records)
            out['provenance'] = (
                _check('FAIL', f'source files missing or changed: {", ".join(bad[:3])}') if bad else
                _check('FAIL', f'rows do not all carry build_id {m["build_id"]}') if row_build != {_text(m['build_id'])} else
                _check('FAIL', f'{untraced} row(s) do not trace to a verified source file') if untraced else
                _check('PASS', f'build {m["build_id"]}: {len(sources)} source file(s) verified; every row traced'))

    # 4 identity (recomputed from the rows; the manifest is not trusted for this)
    unresolved = None
    if not have_rows:
        out['identity'] = _check('FAIL', 'no training rows to check')
    elif not {'registration_id', 'identity_source'} <= set(rows.columns):
        unresolved = len(rows)
        out['identity'] = _check('FAIL', 'the training dataset has no registration-ID / identity-source columns, '
                                          'so no horse identity can be verified')
    else:
        verified_ids = sum(not identity_provenance_problems(r) for r in records)
        unresolved = len(rows) - verified_ids
        share = verified_ids / len(rows)
        out['identity'] = (_check('PASS', f'{share:.0%} of rows have a verified registration ID')
                           if share >= MIN_VERIFIED_IDENTITY_SHARE else
                           _check('FAIL', f'only {share:.0%} of rows have a verified registration ID '
                                          f'(need {MIN_VERIFIED_IDENTITY_SHARE:.0%})'))

    # 5 unresolved-identity policy (its count must equal the recomputed one)
    if manifest is not None:
        pol = m.get('unresolved_identity_policy') if isinstance(m.get('unresolved_identity_policy'), dict) else {}
        out['unresolved_policy'] = (
            _check('MISSING', 'manifest states no unresolved-identity policy') if not pol else
            _check('FAIL', f'policy {pol.get("id")!r} is not an approved policy') if pol.get('id') not in APPROVED_UNRESOLVED_POLICIES else
            _check('FAIL', 'policy has no named approver and approval time') if not (_text(pol.get('approved_by')) and _text(pol.get('approved_utc'))) else
            _check('FAIL', f'stated unresolved count {pol.get("unresolved_rows")} does not match the recomputed {unresolved}')
            if unresolved is None or pol.get('unresolved_rows') != unresolved else
            _check('PASS', f'policy {pol["id"]} covers {unresolved} unresolved row(s)'))

    # 6 labels verified (recomputed from the verification database)
    if not have_rows:
        out['labels_verified'] = _check('FAIL', 'no races to check')
    else:
        import racing_multitrack_v1 as mt
        approved_keys = _approved_races(verification_db)
        keys = {mt.race_key(t, d, n) for d, t, n in rows[['race_date', 'track', 'race_number']].drop_duplicates().itertuples(index=False)}
        approved = len(keys & approved_keys)
        out['labels_verified'] = (_check('PASS', f'all {len(keys)} race(s) approved by a named reviewer') if approved == len(keys) else
                                  _check('FAIL', f'{approved} of {len(keys)} race(s) have independently verified results'))

    # 7 pre-race availability: recomputed timing AND evidence
    if not have_rows:
        timing = _check('FAIL', 'no training rows')
    elif 'pre_race_known_as_of' not in rows.columns:
        timing = _check('FAIL', 'rows carry no pre_race_known_as_of, so pre-race availability cannot be checked')
    else:
        late = sum(not (_text(r.get('pre_race_known_as_of')) and _text(r['pre_race_known_as_of']) < _text(r['race_date']))
                   for r in records)
        timing = (_check('FAIL', f'{late} row(s) have pre-race fields not known before the race date') if late else
                  _check('PASS', 'every row\'s pre-race fields were known before its race date'))
    evidence = (_evidence(m.get('pre_race_report'), root, dataset_sha, 'pre_race', 'pre-race availability')
                if manifest is not None else _check('MISSING', NO_MANIFEST))
    out['pre_race_features'] = _combine(timing, evidence)

    # 8 leakage: no post-race inputs, a recomputed whole-date split, AND evidence
    split, frame = None, None
    leaked = sorted(POST_RACE_FIELDS & set(MODEL_FEATURES))
    if leaked:
        split = _check('FAIL', f'post-race fields among model inputs: {", ".join(leaked)}')
    elif have_rows:
        try:
            train, test, cut = model_lab.prepare_data(rows)
            if not (train['race_date'].max() < cut <= test['race_date'].min()):
                raise ValueError('train and test dates overlap')
            split, frame = _check('PASS', f'no post-race inputs; whole-date split at {cut}'), pd.concat([train, test])
        except Exception as exc:   # InsufficientHistory, ValueError, ...
            split = _check('FAIL', f'chronological split not possible: {exc}')
    else:
        split = _check('FAIL', 'no training rows')
    leak = (_evidence(m.get('leakage_report'), root, dataset_sha, 'leakage', 'leakage')
            if manifest is not None else _check('MISSING', NO_MANIFEST))
    out['leakage_and_split'] = _combine(split, leak)

    # 9 coverage (recomputed on the prepared rows)
    if frame is None:
        out['coverage'] = _check('FAIL', 'no usable prepared training rows (see the split check)')
    else:
        usable = _counts(frame)
        short = [f'usable {k} {usable[k]}/{need}' for k, need in COUNT_MINIMUMS.items() if usable[k] < need]
        known = frame['history_known'] == 1 if 'history_known' in frame else pd.Series(False, index=frame.index)
        with_history = float((known & (frame['past_starts'].fillna(0) > 0)).mean()) if len(frame) else 0.0
        missing = {f: float(frame[f].isna().mean()) for f in REQUIRED_FEATURE_MAX_MISSING if f in frame}
        too_missing = [f'{f} {missing.get(f, 1.0):.0%} missing' for f, lim in REQUIRED_FEATURE_MAX_MISSING.items()
                       if missing.get(f, 1.0) > lim]
        problems = short + ([f'verified-history coverage {with_history:.0%} < {MIN_HISTORY_COVERAGE:.0%}']
                            if with_history < MIN_HISTORY_COVERAGE else []) + too_missing
        out['coverage'] = (_check('FAIL', '; '.join(problems)) if problems else
                           _check('PASS', f'{usable["races"]} usable races; verified-history coverage {with_history:.0%}'))

    # 10 licence / use rights with evidence (a boolean flag is ignored)
    if manifest is not None:
        lic = m.get('licence') if isinstance(m.get('licence'), dict) else {}
        if not lic:
            out['licence'] = _check('MISSING', 'manifest records no confirmation of training/use rights')
        elif not (_text(lic.get('confirmed_by')) and _text(lic.get('confirmed_utc'))):
            out['licence'] = _check('FAIL', 'use rights not confirmed by a named person with a date')
        else:
            p = _inside(root, lic.get('evidence_path'))
            if p is None or not p.is_file() or sha256_file(p) != _text(lic.get('evidence_sha256')).lower():
                out['licence'] = _check('FAIL', 'licence evidence file missing or does not match its SHA-256')
            else:
                out['licence'] = _check('PASS', f'use rights confirmed by {lic["confirmed_by"]} ({p.name})')
    return out


def _combine(recomputed: dict, evidence: dict) -> dict:
    """PASS only if both pass; otherwise FAIL if either failed, else MISSING."""
    if recomputed['status'] == evidence['status'] == 'PASS':
        return _check('PASS', f'{recomputed["reason"]}; {evidence["reason"]}')
    bad = [c for c in (recomputed, evidence) if c['status'] != 'PASS']
    return _check('FAIL' if any(c['status'] == 'FAIL' for c in bad) else 'MISSING', '; '.join(c['reason'] for c in bad))
