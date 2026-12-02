"""Independent append-only verification ledger (Phase 2D D3, TASK OAKLAWN-PHASE2D-D3-VERIFICATION-STORE-V1).

Design: docs/PHASE2D_D3_VERIFICATION_STORE_DESIGN.md, amended by docs/PHASE2D_D3_SAFETY_ADDENDUM.md (the addendum wins).
SYNTHETIC USE ONLY at this stage: no production location is approved, so a store is created only in a folder the caller
names explicitly (there is no default), never inside the project, OneDrive or protected data (protected-write guard).
Nothing here is connected to the Studio routes, the collection controller, the importers or the training gate.

What it records (every table append-only by triggers; nothing is updated or deleted):
- chart_sources / chart_rows: official charts (or unofficial copies) by SHA-256, stored byte-for-byte in sources/
- subjects: immutable snapshots of the archived result being judged, with their origin reference and source SHA-256
- comparisons: one chart against one subject, with the pairing basis and outcome
- reconciliations: a reviewer's explicit row pairing for one subject and one chart (no identity is ever created)
- decisions: APPROVE / REJECT / REOPEN, one linear chain per race, each naming the head it supersedes

Status is derived, never stored (status()). VERIFIED means: a named, confirmed approval whose subject still equals the
live result, whose chart files still match their SHA-256 and whose evidence still agrees. Anything else is not
verified. VERIFIED here is a ledger state for synthetic tests; it says nothing about any real race.

Runners are paired by registration ID, else by program number, never by printed name; missing, repeated or contradictory
identifiers make the comparison UNRESOLVED_ASSOCIATION (status NEEDS_REVIEW) until a reviewer reconciliation names the
exact rows of both sources. Pending policy (addendum section 6, item 2): an approval may NOT rest on reviewer-reconciled
pairings (the safe default) until you decide otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS.parent
DB_NAME = 'verification.sqlite3'
PURPOSE = 'VERIFICATION store'
SCHEMA_VERSION = 1
RACE_KEY_RE = re.compile(r'^[A-Z0-9]{2,4}:\d{4}-\d{2}-\d{2}:\d{1,2}$')
SOURCE_TYPES = ('EQUIBASE_CHART', 'TRACK_OFFICIAL', 'OTHER_OFFICIAL', 'UNOFFICIAL')
OFFICIAL = ('EQUIBASE_CHART', 'TRACK_OFFICIAL', 'OTHER_OFFICIAL')
ORIGINS = ('MULTITRACK_ARCHIVE', 'IMPORT_STORE')
# The SQL constraint recognizes the historical origin so existing ledger records remain readable.
APPEND_ONLY = ('meta', 'chart_sources', 'chart_rows', 'subjects', 'comparisons', 'reconciliations', 'decisions', 'events')

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chart_sources (
  source_sha256 TEXT PRIMARY KEY CHECK (length(source_sha256) = 64), original_name TEXT NOT NULL, format TEXT NOT NULL,
  source_type TEXT NOT NULL CHECK (source_type IN ('EQUIBASE_CHART','TRACK_OFFICIAL','OTHER_OFFICIAL','UNOFFICIAL')),
  coverage TEXT NOT NULL CHECK (coverage IN ('FULL','PARTIAL')),
  description TEXT NOT NULL CHECK (length(trim(description)) > 0),
  uploaded_by TEXT NOT NULL CHECK (length(trim(uploaded_by)) BETWEEN 1 AND 80),
  attestation TEXT NOT NULL CHECK (length(trim(attestation)) > 0),
  uploaded_utc TEXT NOT NULL, stored_path TEXT NOT NULL, size_bytes INTEGER NOT NULL);
CREATE TABLE chart_rows (
  source_sha256 TEXT NOT NULL REFERENCES chart_sources(source_sha256), race_key TEXT NOT NULL, row_ref TEXT NOT NULL,
  program_number TEXT, registration_id TEXT, horse_printed TEXT,
  runner_status TEXT NOT NULL CHECK (runner_status IN ('STARTER','NON_RUNNER')), finish_position INTEGER, dead_heat INTEGER,
  PRIMARY KEY (source_sha256, race_key, row_ref));
CREATE TABLE subjects (
  subject_id INTEGER PRIMARY KEY AUTOINCREMENT, race_key TEXT NOT NULL,
  origin TEXT NOT NULL CHECK (origin IN ('ATR_ARCHIVE','MULTITRACK_ARCHIVE','IMPORT_STORE')),
  origin_ref_json TEXT NOT NULL, origin_source_sha256 TEXT NOT NULL CHECK (length(origin_source_sha256) = 64),
  snapshot_sha256 TEXT NOT NULL, snapshot_json TEXT NOT NULL, captured_utc TEXT NOT NULL);
CREATE INDEX subjects_race ON subjects (race_key, subject_id);
CREATE TABLE reconciliations (
  reconciliation_id INTEGER PRIMARY KEY AUTOINCREMENT, race_key TEXT NOT NULL,
  subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
  source_sha256 TEXT NOT NULL REFERENCES chart_sources(source_sha256), pairs_json TEXT NOT NULL,
  reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) BETWEEN 1 AND 80), reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
  evidence TEXT NOT NULL CHECK (length(trim(evidence)) > 0), created_utc TEXT NOT NULL,
  supersedes_reconciliation_id INTEGER UNIQUE REFERENCES reconciliations(reconciliation_id),
  CHECK (supersedes_reconciliation_id IS NULL OR supersedes_reconciliation_id < reconciliation_id));
CREATE TABLE comparisons (
  comparison_id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
  source_sha256 TEXT NOT NULL REFERENCES chart_sources(source_sha256),
  outcome TEXT NOT NULL CHECK (outcome IN ('MATCH','CONFLICT','INCOMPLETE','UNRESOLVED_ASSOCIATION','NAME_MISMATCH')),
  pairing_basis TEXT CHECK (pairing_basis IS NULL OR pairing_basis IN ('REGISTRATION_ID','PROGRAM_NUMBER','REVIEWER_RECONCILED')),
  reconciliation_id INTEGER REFERENCES reconciliations(reconciliation_id),
  pairs_json TEXT NOT NULL, differences_json TEXT NOT NULL, compared_utc TEXT NOT NULL);
CREATE TABLE decisions (
  decision_id INTEGER PRIMARY KEY AUTOINCREMENT, race_key TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('APPROVE','REJECT','REOPEN')),
  subject_id INTEGER NOT NULL REFERENCES subjects(subject_id), basis_comparison_ids TEXT NOT NULL,
  scope TEXT NOT NULL DEFAULT 'RACE_RESULT' CHECK (scope = 'RACE_RESULT'),
  reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) BETWEEN 1 AND 80), reason TEXT NOT NULL DEFAULT '',
  confirmed INTEGER NOT NULL DEFAULT 0, supersedes_decision_id INTEGER UNIQUE REFERENCES decisions(decision_id),
  created_utc TEXT NOT NULL,
  CHECK (decision <> 'APPROVE' OR confirmed = 1),
  CHECK (decision = 'APPROVE' OR length(trim(reason)) > 0),
  CHECK (supersedes_decision_id IS NULL OR supersedes_decision_id < decision_id));
CREATE UNIQUE INDEX one_first_decision ON decisions (race_key) WHERE supersedes_decision_id IS NULL;
CREATE UNIQUE INDEX one_first_reconciliation ON reconciliations (subject_id, source_sha256) WHERE supersedes_reconciliation_id IS NULL;
CREATE TABLE events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, event TEXT NOT NULL, detail TEXT NOT NULL, actor TEXT NOT NULL,
  created_utc TEXT NOT NULL);
CREATE TRIGGER decisions_valid BEFORE INSERT ON decisions BEGIN
  SELECT RAISE(ABORT, 'stale: a decision must supersede the current head decision of its race, or be the first')
  WHERE COALESCE(NEW.supersedes_decision_id, -1) <> COALESCE((SELECT d.decision_id FROM decisions d WHERE d.race_key = NEW.race_key
        AND NOT EXISTS (SELECT 1 FROM decisions e WHERE e.supersedes_decision_id = d.decision_id)), -1);
  SELECT RAISE(ABORT, 'stale: the decision must judge the race''s latest subject snapshot')
  WHERE NEW.subject_id IS NOT (SELECT MAX(subject_id) FROM subjects WHERE race_key = NEW.race_key);
  SELECT RAISE(ABORT, 'basis: every basis comparison must belong to the judged snapshot')
  WHERE EXISTS (SELECT 1 FROM json_each(NEW.basis_comparison_ids) j LEFT JOIN comparisons c ON c.comparison_id = j.value
                WHERE c.comparison_id IS NULL OR c.subject_id <> NEW.subject_id);
  SELECT RAISE(ABORT, 'basis: an approval needs a FULL official chart that MATCHES, with no reviewer-reconciled pairing')
  WHERE NEW.decision = 'APPROVE' AND NOT EXISTS (
        SELECT 1 FROM json_each(NEW.basis_comparison_ids) j JOIN comparisons c ON c.comparison_id = j.value
        JOIN chart_sources s ON s.source_sha256 = c.source_sha256
        WHERE c.outcome = 'MATCH' AND s.coverage = 'FULL' AND s.source_type IN ('EQUIBASE_CHART','TRACK_OFFICIAL','OTHER_OFFICIAL'));
  SELECT RAISE(ABORT, 'basis: reviewer-reconciled pairings cannot support an approval (policy pending your decision)')
  WHERE NEW.decision = 'APPROVE' AND EXISTS (
        SELECT 1 FROM json_each(NEW.basis_comparison_ids) j JOIN comparisons c ON c.comparison_id = j.value
        WHERE c.pairing_basis = 'REVIEWER_RECONCILED');
  SELECT RAISE(ABORT, 'basis: a chart built from the same document as the archived result cannot verify it')
  WHERE NEW.decision = 'APPROVE' AND EXISTS (
        SELECT 1 FROM json_each(NEW.basis_comparison_ids) j JOIN comparisons c ON c.comparison_id = j.value
        JOIN subjects s ON s.subject_id = NEW.subject_id WHERE c.source_sha256 = s.origin_source_sha256);
  SELECT RAISE(ABORT, 'evidence: the latest comparison of some chart disagrees or is unresolved')
  WHERE NEW.decision = 'APPROVE' AND EXISTS (
        SELECT 1 FROM comparisons c WHERE c.subject_id = NEW.subject_id
        AND c.outcome IN ('CONFLICT','UNRESOLVED_ASSOCIATION','NAME_MISMATCH')
        AND c.comparison_id = (SELECT MAX(x.comparison_id) FROM comparisons x WHERE x.subject_id = c.subject_id
                               AND x.source_sha256 = c.source_sha256));
END;
CREATE TRIGGER reconciliations_valid BEFORE INSERT ON reconciliations BEGIN
  SELECT RAISE(ABORT, 'stale: a reconciliation must supersede the latest one for this snapshot and chart, or be the first')
  WHERE COALESCE(NEW.supersedes_reconciliation_id, -1) <> COALESCE((SELECT r.reconciliation_id FROM reconciliations r
        WHERE r.subject_id = NEW.subject_id AND r.source_sha256 = NEW.source_sha256
        AND NOT EXISTS (SELECT 1 FROM reconciliations q WHERE q.supersedes_reconciliation_id = r.reconciliation_id)), -1);
  SELECT RAISE(ABORT, 'stale: a reconciliation must name the race''s latest subject snapshot')
  WHERE NEW.subject_id IS NOT (SELECT MAX(subject_id) FROM subjects WHERE race_key = NEW.race_key);
END;
CREATE TRIGGER comparisons_valid BEFORE INSERT ON comparisons BEGIN
  SELECT RAISE(ABORT, 'comparison: the chart has no rows for this race')
  WHERE NOT EXISTS (SELECT 1 FROM chart_rows r JOIN subjects s ON s.subject_id = NEW.subject_id
                    WHERE r.source_sha256 = NEW.source_sha256 AND r.race_key = s.race_key);
END;
"""
for _t in APPEND_ONLY:
    SCHEMA += (f"CREATE TRIGGER {_t}_no_update BEFORE UPDATE ON {_t} BEGIN SELECT RAISE(ABORT, 'append-only: {_t}'); END;\n"
               f"CREATE TRIGGER {_t}_no_delete BEFORE DELETE ON {_t} BEGIN SELECT RAISE(ABORT, 'append-only: {_t}'); END;\n")


class VerificationRefused(ValueError):
    """The request cannot be accepted; nothing was written."""


class VerificationConflict(VerificationRefused):
    """The ledger changed since the caller read it (another reviewer, new evidence); nothing was written."""


class StoreUnavailable(VerificationRefused):
    """No usable verification store at this location (missing, corrupt, wrong purpose or version). Fail closed."""


class VerificationFailed(RuntimeError):
    """A write failed (backup or transaction) and was rolled back; nothing was written."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def _person(value, what, limit=80) -> str:
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    if not text or len(text) > limit or not text.isprintable():
        raise VerificationRefused(f'{what} must be 1-{limit} printable characters')
    return text


def _race_key(value) -> str:
    if not isinstance(value, str) or not RACE_KEY_RE.match(value):
        raise VerificationRefused(f'race key {value!r} is not TRACK:YYYY-MM-DD:N')
    return value


def _sha_ok(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _clean_rows(rows, what) -> list[dict]:
    """Rows of one race: row_ref unique and required; runner_status STARTER/NON_RUNNER; identifiers kept verbatim."""
    out, refs = [], set()
    for r in rows or []:
        ref = str(r.get('row_ref') or '').strip()
        if not ref:
            raise VerificationRefused(f'{what}: every row needs a row reference (its place in the source document)')
        if ref in refs:
            raise VerificationRefused(f'{what}: row reference {ref!r} appears twice')
        refs.add(ref)
        status = r.get('runner_status')
        if status not in ('STARTER', 'NON_RUNNER'):
            raise VerificationRefused(f'{what}: row {ref}: runner_status must be STARTER or NON_RUNNER')
        finish = r.get('finish_position')
        if status == 'STARTER' and not isinstance(finish, int):
            raise VerificationRefused(f'{what}: row {ref}: a starter needs a whole-number finish position')
        out.append({'row_ref': ref, 'program_number': (str(r['program_number']).strip() or None) if r.get('program_number') not in (None, '') else None,
                    'registration_id': (str(r['registration_id']).strip() or None) if r.get('registration_id') not in (None, '') else None,
                    'horse_printed': r.get('horse_printed') or None, 'runner_status': status,
                    'finish_position': finish if status == 'STARTER' else None,
                    'dead_heat': int(bool(r.get('dead_heat'))) if status == 'STARTER' else None})
    if not out:
        raise VerificationRefused(f'{what}: no rows')
    return sorted(out, key=lambda r: r['row_ref'])


def snapshot(rows: list[dict], origin: str, origin_ref: dict, origin_source_sha256: str) -> tuple[str, str]:
    """Canonical JSON of the judged result and its provenance, and its SHA-256: a change of any value OR of the source
    (an S2 correction, an F1 selection of another file, a different original) gives a different snapshot."""
    body = json.dumps({'rows': rows, 'origin': origin, 'origin_ref': origin_ref, 'origin_source_sha256': origin_source_sha256},
                      sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(body.encode('utf-8')).hexdigest(), body


def _name_key(text) -> str:
    return re.sub(r"[^a-z0-9]", '', str(text or '').casefold())


# ------------------------------------------------------------------ the association contract (addendum section 3)
def associate(subject_rows: list[dict], chart_rows: list[dict], coverage: str, reconciliation_pairs=None) -> dict:
    """Pair the runners of one race. Returns {'state': RESOLVED|NEEDS_REVIEW, 'basis', 'pairs': [(subject ref, chart ref)],
    'reasons'}. Names are NEVER a pairing key. A reviewer reconciliation (already validated and bound by the caller) is
    used as-is; otherwise registration ID, then program number, each only when complete and unique on both sides."""
    if reconciliation_pairs is not None:
        return {'state': 'RESOLVED', 'basis': 'REVIEWER_RECONCILED', 'pairs': sorted(map(tuple, reconciliation_pairs)), 'reasons': []}
    for field, basis in (('registration_id', 'REGISTRATION_ID'), ('program_number', 'PROGRAM_NUMBER')):
        s_vals = [r[field] for r in subject_rows]
        c_vals = [r[field] for r in chart_rows]
        if None in s_vals or None in c_vals:
            continue
        if len(set(s_vals)) != len(s_vals) or len(set(c_vals)) != len(c_vals):
            return {'state': 'NEEDS_REVIEW', 'basis': basis, 'pairs': [], 'reasons': [f'{field} repeated within the race']}
        s_by = {r[field]: r for r in subject_rows}
        c_by = {r[field]: r for r in chart_rows}
        shared = s_by.keys() & c_by.keys()
        if basis == 'REGISTRATION_ID' and all(r['program_number'] for r in subject_rows + chart_rows) \
                and any(s_by[k]['program_number'] != c_by[k]['program_number'] for k in shared):
            return {'state': 'NEEDS_REVIEW', 'basis': basis, 'pairs': [], 'reasons': ['registration ID and program number disagree']}
        only_chart = set(c_by) - set(s_by)
        only_subject = set(s_by) - set(c_by)
        if only_chart or (coverage == 'FULL' and only_subject):
            return {'state': 'NEEDS_REVIEW', 'basis': basis, 'pairs': [],
                    'reasons': [f'{field} present on one side only: {sorted(only_chart | only_subject)}']}
        return {'state': 'RESOLVED', 'basis': basis, 'pairs': sorted((s_by[k]['row_ref'], c_by[k]['row_ref']) for k in shared),
                'reasons': []}
    return {'state': 'NEEDS_REVIEW', 'basis': None, 'pairs': [],
            'reasons': ['no complete stable identifier on both sides (names are never used): a reviewer reconciliation is needed']}


def compare_rows(subject_rows, chart_rows, coverage, association) -> tuple[str, list[dict]]:
    """Outcome of one chart against one subject under a resolved association."""
    if association['state'] != 'RESOLVED':
        return 'UNRESOLVED_ASSOCIATION', [{'type': 'UNRESOLVED_ASSOCIATION', 'reasons': association['reasons']}]
    s_by = {r['row_ref']: r for r in subject_rows}
    c_by = {r['row_ref']: r for r in chart_rows}
    diffs, names = [], []
    for s_ref, c_ref in association['pairs']:
        s, c = s_by[s_ref], c_by[c_ref]
        if s['horse_printed'] and c['horse_printed'] and _name_key(s['horse_printed']) != _name_key(c['horse_printed']):
            names.append({'type': 'NAME_MISMATCH', 'subject_row': s_ref, 'chart_row': c_ref})
        for field in ('runner_status', 'finish_position', 'dead_heat'):
            if s[field] != c[field]:
                diffs.append({'type': field.upper() + '_MISMATCH', 'subject_row': s_ref, 'chart_row': c_ref,
                              'archive': s[field], 'chart': c[field]})
    paired_chart = {c for _s, c in association['pairs']}
    unpaired_chart = sorted(set(c_by) - paired_chart)
    if unpaired_chart:
        return 'UNRESOLVED_ASSOCIATION', [{'type': 'UNPAIRED_CHART_ROWS', 'rows': unpaired_chart}]
    if names:                                            # pairing doubtful: the values cannot be trusted either way
        return 'NAME_MISMATCH', names + diffs
    if diffs:
        return 'CONFLICT', diffs
    covers_all = len(association['pairs']) == len(subject_rows)
    return ('MATCH' if coverage == 'FULL' and covers_all else 'INCOMPLETE'), []


# ------------------------------------------------------------------ the store
def _refuse_location(directory: Path) -> None:
    import protected_write_guard_v1 as pwg
    resolved = Path(directory).resolve(strict=False)
    root = PROJECT_ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise VerificationRefused('a verification store may not be inside the project folder')
    if any(part.casefold() == 'onedrive' or part.casefold().startswith('onedrive -') for part in resolved.parts):
        raise VerificationRefused('a verification store may not be inside OneDrive (a live SQLite file must not be synced)')
    pwg.assert_writable(resolved / DB_NAME, action='Creating or writing a verification store')


class VerificationStore:
    """One verification ledger in an explicitly named folder. There is deliberately no default location."""

    def __init__(self, directory):
        if directory is None or str(directory).strip() == '':
            raise VerificationRefused('name the verification store folder explicitly (no location is approved yet)')
        self.dir = Path(directory)
        self.path = self.dir / DB_NAME
        self.sources = self.dir / 'sources'
        self.backups = self.dir / 'backups'

    # ---------------------------------------------------------------- creation (explicit only)
    def create(self, *, created_by: str, authorization: str) -> None:
        """Create a NEW store. Refuses an existing one, protected or project/OneDrive locations. Built in a temporary file
        and renamed into place, so an interrupted creation leaves no store at all."""
        _refuse_location(self.dir)
        created_by = _person(created_by, 'created_by')
        authorization = _person(authorization, 'authorization', 200)
        if self.path.exists():
            raise VerificationRefused(f'a verification store already exists at {self.path}')
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f'.creating-{uuid.uuid4().hex}.sqlite3'
        try:
            with closing(sqlite3.connect(tmp, isolation_level=None)) as conn:
                conn.execute('BEGIN')
                for statement in _statements(SCHEMA):
                    conn.execute(statement)
                for key, value in (('purpose', PURPOSE), ('schema_version', str(SCHEMA_VERSION)), ('created_by', created_by),
                                   ('created_utc', _now()), ('authorization', authorization)):
                    conn.execute('INSERT INTO meta VALUES (?, ?)', (key, value))
                conn.execute('COMMIT')
                if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise VerificationFailed('the new store failed its integrity check')
            os.rename(tmp, self.path)                        # never replaces an existing file on Windows
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def exists(self) -> bool:
        return self.path.is_file()

    # ---------------------------------------------------------------- reading (never creates, never upgrades)
    @contextmanager
    def _read(self):
        if not self.path.is_file():
            raise StoreUnavailable(f'no verification store at {self.dir}')
        try:
            conn = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
        except sqlite3.Error as exc:
            raise StoreUnavailable(f'the verification store cannot be opened ({exc})') from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute('PRAGMA query_only = ON')
            try:
                meta = dict(conn.execute('SELECT key, value FROM meta').fetchall())
            except sqlite3.Error as exc:
                raise StoreUnavailable(f'the verification store is unreadable ({exc})') from exc
            if meta.get('purpose') != PURPOSE or meta.get('schema_version') != str(SCHEMA_VERSION):
                raise StoreUnavailable('the store is not a verification store of a known version')
            yield conn
        finally:
            conn.close()

    def available(self) -> tuple[bool, str]:
        try:
            with self._read() as conn:
                ok = conn.execute('PRAGMA quick_check').fetchone()[0]
            return (ok == 'ok', 'available' if ok == 'ok' else f'quick_check: {ok}')
        except StoreUnavailable as exc:
            return False, str(exc)

    # ---------------------------------------------------------------- writing (backup first; one transaction)
    def _backup(self) -> Path:
        """A verified copy before every write (F2 pattern): a unique name, never overwriting; any failure stops the write."""
        try:
            self.backups.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            part = self.backups / f'verification_{stamp}_{uuid.uuid4().hex[:8]}.sqlite3.part'
            with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)) as src, closing(sqlite3.connect(part)) as dst:
                counts = lambda c: [c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in APPEND_ONLY]
                # Pin the source snapshot for both the row counts and the backup.
                src.execute('BEGIN')
                source_counts = counts(src)
                src.backup(dst)
                if dst.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or counts(dst) != source_counts:
                    raise VerificationFailed('the backup copy did not verify')
            final = part.with_suffix('')
            os.rename(part, final)
            return final
        except VerificationFailed:
            raise
        except Exception as exc:
            raise VerificationFailed(f'the pre-change backup could not be made ({type(exc).__name__}: {exc}); nothing was written') from exc

    def _write(self, action: str, fn):
        _refuse_location(self.dir)
        with self._read():                                   # the store must exist and be a known verification store
            pass
        self._backup()
        conn = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute('PRAGMA foreign_keys = ON')
            conn.execute('BEGIN IMMEDIATE')
            result = fn(conn)
            conn.execute('INSERT INTO events (event, detail, actor, created_utc) VALUES (?,?,?,?)',
                         (action, json.dumps(result, default=str)[:2000], 'ledger', self._stamp(conn)))
            conn.execute('COMMIT')
            return result
        except sqlite3.IntegrityError as exc:
            conn.execute('ROLLBACK')
            if 'stale' in str(exc):
                raise VerificationConflict(f'{exc}. Nothing was written: reload and review again') from exc
            raise VerificationRefused(f'{exc}. Nothing was written') from exc
        except VerificationRefused:
            conn.execute('ROLLBACK')
            raise
        except Exception as exc:
            conn.execute('ROLLBACK')
            raise VerificationFailed(f'the write was rolled back, nothing was written ({type(exc).__name__}: {exc})') from exc
        finally:
            conn.close()

    @staticmethod
    def _stamp(conn) -> str:
        """Strictly increasing UTC time inside one store (as-of reads need an order without ties)."""
        last = conn.execute("""SELECT MAX(t) FROM (SELECT MAX(uploaded_utc) t FROM chart_sources UNION ALL
               SELECT MAX(captured_utc) FROM subjects UNION ALL SELECT MAX(compared_utc) FROM comparisons UNION ALL
               SELECT MAX(created_utc) FROM reconciliations UNION ALL SELECT MAX(created_utc) FROM decisions UNION ALL
               SELECT MAX(created_utc) FROM events)""").fetchone()[0]
        now = _now()
        if last and now <= last:
            now = (datetime.fromisoformat(last) + timedelta(microseconds=1)).isoformat(timespec='microseconds')
        return now

    def add_chart(self, data: bytes, filename: str, *, race_rows: dict, source_type: str, coverage: str, description: str,
                  uploaded_by: str, attestation: str, fmt: str = 'ROWS') -> str:
        """Store a chart byte-for-byte (by SHA-256) with its rows per race {race_key: [rows]}. Returns its SHA-256."""
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise VerificationRefused('the chart file is empty')
        if source_type not in SOURCE_TYPES or coverage not in ('FULL', 'PARTIAL'):
            raise VerificationRefused('choose a known source type and coverage (FULL or PARTIAL)')
        rows = {_race_key(k): _clean_rows(v, f'chart {filename}') for k, v in (race_rows or {}).items()}
        if not rows:
            raise VerificationRefused('the chart names no race')
        sha = hashlib.sha256(data).hexdigest()
        name = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(str(filename)).name)[-80:] or 'chart'

        def write(conn):
            if conn.execute('SELECT 1 FROM chart_sources WHERE source_sha256 = ?', (sha,)).fetchone():
                raise VerificationRefused('this exact chart is already recorded')
            target = self.sources / f'{sha}{Path(name).suffix.lower()[:6]}'
            self.sources.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tmp = target.with_name(target.name + f'.{uuid.uuid4().hex[:8]}.part')
                tmp.write_bytes(bytes(data))
                os.rename(tmp, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                raise VerificationRefused('a stored chart file with this name has different content')
            conn.execute('INSERT INTO chart_sources VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                         (sha, name, fmt, source_type, coverage, description, _person(uploaded_by, 'uploaded_by'),
                          attestation, self._stamp(conn), target.relative_to(self.dir).as_posix(), len(data)))
            for key, race in rows.items():
                for r in race:
                    conn.execute('INSERT INTO chart_rows VALUES (?,?,?,?,?,?,?,?,?)',
                                 (sha, key, r['row_ref'], r['program_number'], r['registration_id'], r['horse_printed'],
                                  r['runner_status'], r['finish_position'], r['dead_heat']))
            return {'source_sha256': sha, 'races': sorted(rows)}
        self._write('CHART_ADDED', write)
        return sha

    def capture_subject(self, race_key: str, *, origin: str, origin_ref: dict, origin_source_sha256: str, rows) -> int:
        """Append the archived result being judged as an immutable snapshot (only if it differs from the latest one)."""
        race_key = _race_key(race_key)
        if origin not in ORIGINS:
            raise VerificationRefused(f'origin must be one of {", ".join(ORIGINS)}')
        if not _sha_ok(origin_source_sha256):
            raise VerificationRefused('the archived result needs the SHA-256 of the document it was built from')
        if not isinstance(origin_ref, dict) or not origin_ref:
            raise VerificationRefused('the archived result needs an exact origin reference')
        clean = _clean_rows(rows, f'subject {race_key}')
        snap_sha, body = snapshot(clean, origin, origin_ref, origin_source_sha256)

        def write(conn):
            latest = conn.execute('SELECT subject_id, snapshot_sha256 FROM subjects WHERE race_key = ? ORDER BY subject_id DESC '
                                  'LIMIT 1', (race_key,)).fetchone()
            if latest and latest['snapshot_sha256'] == snap_sha:
                return {'subject_id': latest['subject_id'], 'new': False}
            # An earlier state may become current again (an F1 selection switched back): it is a NEW subject row, so
            # approvals and reconciliations made on the earlier row stay bound to it and need re-review.
            sid = conn.execute('INSERT INTO subjects (race_key, origin, origin_ref_json, origin_source_sha256, snapshot_sha256, '
                               'snapshot_json, captured_utc) VALUES (?,?,?,?,?,?,?)',
                               (race_key, origin, json.dumps(origin_ref, sort_keys=True), origin_source_sha256, snap_sha, body,
                                self._stamp(conn))).lastrowid
            return {'subject_id': sid, 'new': True}
        return self._write('SUBJECT_CAPTURED', write)['subject_id']

    def reconcile(self, race_key: str, source_sha256: str, pairs, *, reviewer: str, reason: str, evidence: str,
                  base_subject_id: int, base_reconciliation_id: int | None = None) -> int:
        """A reviewer's explicit pairing of exact rows of the latest subject and one chart, citing where both documents
        show it. It creates no identifier and no horse identity; it is bound to that snapshot and that chart."""
        race_key = _race_key(race_key)
        reviewer, reason = _person(reviewer, 'reviewer'), _person(reason, 'reason', 300)
        evidence = _person(evidence, 'evidence (where on both documents the pairing is shown)', 500)
        pairs = [tuple(map(str, p)) for p in (pairs or [])]
        if not pairs:
            raise VerificationRefused('a reconciliation needs at least one row pair')

        def write(conn):
            subject = conn.execute('SELECT * FROM subjects WHERE race_key = ? ORDER BY subject_id DESC LIMIT 1', (race_key,)).fetchone()
            if subject is None or subject['subject_id'] != base_subject_id:
                raise VerificationConflict('the archived result changed since you reviewed it; reload and review again')
            s_refs = {r['row_ref'] for r in json.loads(subject['snapshot_json'])['rows']}
            c_refs = {r[0] for r in conn.execute('SELECT row_ref FROM chart_rows WHERE source_sha256 = ? AND race_key = ?',
                                                 (source_sha256, race_key))}
            used_s, used_c = [p[0] for p in pairs], [p[1] for p in pairs]
            if not c_refs:
                raise VerificationRefused('that chart has no rows for this race')
            if not set(used_s) <= s_refs or not set(used_c) <= c_refs:
                raise VerificationRefused('the reconciliation names rows that are not in both source documents')
            if len(set(used_s)) != len(used_s) or len(set(used_c)) != len(used_c):
                raise VerificationRefused('a row may be paired only once (no merging)')
            rid = conn.execute('INSERT INTO reconciliations (race_key, subject_id, source_sha256, pairs_json, reviewer, reason, '
                               'evidence, created_utc, supersedes_reconciliation_id) VALUES (?,?,?,?,?,?,?,?,?)',
                               (race_key, subject['subject_id'], source_sha256, json.dumps(sorted(pairs)), reviewer, reason,
                                evidence, self._stamp(conn), base_reconciliation_id)).lastrowid
            return {'reconciliation_id': rid}
        return self._write('RECONCILED', write)['reconciliation_id']

    def compare(self, race_key: str, source_sha256: str) -> dict:
        """Compare one chart with the latest subject of the race under the association contract; appends the outcome."""
        race_key = _race_key(race_key)

        def write(conn):
            subject = conn.execute('SELECT * FROM subjects WHERE race_key = ? ORDER BY subject_id DESC LIMIT 1', (race_key,)).fetchone()
            if subject is None:
                raise VerificationRefused(f'{race_key} has no archived result to compare (NOT IN ARCHIVE)')
            source = conn.execute('SELECT * FROM chart_sources WHERE source_sha256 = ?', (source_sha256,)).fetchone()
            if source is None:
                raise VerificationRefused('unknown chart')
            self._check_chart_file(source)
            s_rows = json.loads(subject['snapshot_json'])['rows']
            c_rows = [dict(r) for r in conn.execute('SELECT row_ref, program_number, registration_id, horse_printed, runner_status, '
                                                    'finish_position, dead_heat FROM chart_rows WHERE source_sha256 = ? AND '
                                                    'race_key = ? ORDER BY row_ref', (source_sha256, race_key))]
            rec = conn.execute('SELECT * FROM reconciliations r WHERE subject_id = ? AND source_sha256 = ? AND NOT EXISTS '
                               '(SELECT 1 FROM reconciliations q WHERE q.supersedes_reconciliation_id = r.reconciliation_id)',
                               (subject['subject_id'], source_sha256)).fetchone()
            association = associate(s_rows, c_rows, source['coverage'], json.loads(rec['pairs_json']) if rec else None)
            outcome, diffs = compare_rows(s_rows, c_rows, source['coverage'], association)
            cid = conn.execute('INSERT INTO comparisons (subject_id, source_sha256, outcome, pairing_basis, reconciliation_id, '
                               'pairs_json, differences_json, compared_utc) VALUES (?,?,?,?,?,?,?,?)',
                               (subject['subject_id'], source_sha256, outcome,
                                association['basis'] if association['state'] == 'RESOLVED' else None,
                                rec['reconciliation_id'] if rec and association['basis'] == 'REVIEWER_RECONCILED' else None,
                                json.dumps(association['pairs']), json.dumps(diffs), self._stamp(conn))).lastrowid
            return {'comparison_id': cid, 'outcome': outcome, 'basis': association['basis'], 'differences': diffs}
        return self._write('COMPARED', write)

    def _check_chart_file(self, source) -> None:
        path = self.dir / source['stored_path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source['source_sha256']:
            raise VerificationRefused('the stored chart file is missing or changed (tampering); nothing is compared')

    def decide(self, race_key: str, decision: str, *, reviewer: str, reason: str = '', confirmed: bool = False,
               base_head_id: int | None, base_subject_id: int, basis=()) -> int:
        """Append APPROVE / REJECT / REOPEN. The caller names the head decision and the subject it reviewed; anything
        newer is a conflict (409). The schema itself enforces the approval rules."""
        race_key = _race_key(race_key)
        if decision not in ('APPROVE', 'REJECT', 'REOPEN'):
            raise VerificationRefused('decision must be APPROVE, REJECT or REOPEN')
        reviewer = _person(reviewer, 'reviewer')
        reason = re.sub(r'\s+', ' ', str(reason or '')).strip()[:300]
        if decision == 'APPROVE' and confirmed is not True:
            raise VerificationRefused('an approval must be confirmed explicitly')
        if decision != 'APPROVE' and not reason:
            raise VerificationRefused('a reason is required to reject or reopen')
        basis = [int(b) for b in basis]

        def write(conn):
            latest = conn.execute('SELECT MAX(subject_id) FROM subjects WHERE race_key = ?', (race_key,)).fetchone()[0]
            if latest is None:
                raise VerificationRefused(f'{race_key} has no archived result (NOT IN ARCHIVE)')
            if latest != base_subject_id:
                raise VerificationConflict('stale: the archived result changed since you reviewed it')
            did = conn.execute('INSERT INTO decisions (race_key, decision, subject_id, basis_comparison_ids, reviewer, reason, '
                               'confirmed, supersedes_decision_id, created_utc) VALUES (?,?,?,?,?,?,?,?,?)',
                               (race_key, decision, latest, json.dumps(basis), reviewer, reason, int(bool(confirmed)),
                                base_head_id, self._stamp(conn))).lastrowid
            return {'decision_id': did}
        return self._write(f'DECISION_{decision}', write)['decision_id']

    # ---------------------------------------------------------------- derived status (read only)
    def status(self, race_key: str, *, as_of: str | None = None, live=None) -> dict:
        """Deterministic status. Without as_of: VERIFIED needs `live(race_key)` -> the current archived result (rows, origin,
        origin_ref, origin_source_sha256) equal to the approved snapshot, and intact chart files. With as_of: only rows
        recorded strictly before that time, judged as they stood then (no live or file check: a reproducible history)."""
        race_key = _race_key(race_key)
        with self._read() as conn:
            return self._status(conn, race_key, as_of, live)

    def _status(self, conn, race_key, as_of, live) -> dict:
        t = lambda col: f'(? IS NULL OR {col} < ?)'
        subject = conn.execute(f'SELECT * FROM subjects WHERE race_key = ? AND {t("captured_utc")} ORDER BY subject_id DESC LIMIT 1',
                               (race_key, as_of, as_of)).fetchone()
        decisions = conn.execute(f'SELECT * FROM decisions WHERE race_key = ? AND {t("created_utc")} ORDER BY decision_id',
                                 (race_key, as_of, as_of)).fetchall()
        succ = {d['supersedes_decision_id'] for d in decisions}
        heads = [d for d in decisions if d['decision_id'] not in succ]
        head = heads[0] if heads else None
        out = {'race_key': race_key, 'as_of': as_of, 'head_decision_id': head['decision_id'] if head else None,
               'subject_id': subject['subject_id'] if subject else None, 'entries': {}, 'completeness': 'NONE'}
        if subject is None:
            return dict(out, status='NOT_IN_ARCHIVE', verified=False)
        latest = {}
        for c in conn.execute(f'SELECT c.*, s.coverage, s.source_type FROM comparisons c JOIN chart_sources s ON '
                              f's.source_sha256 = c.source_sha256 WHERE c.subject_id = ? AND {t("c.compared_utc")} '
                              'ORDER BY c.comparison_id', (subject['subject_id'], as_of, as_of)):
            latest[c['source_sha256']] = c
        outcomes = {c['outcome'] for c in latest.values()}
        rows = json.loads(subject['snapshot_json'])['rows']
        confirmed = set()
        for c in latest.values():
            if c['outcome'] in ('MATCH', 'INCOMPLETE'):
                confirmed |= {p[0] for p in json.loads(c['pairs_json'])}
        out['entries'] = {r['row_ref']: ('CONFIRMED' if r['row_ref'] in confirmed else 'UNCHECKED') for r in rows}
        full_official = any(c['outcome'] == 'MATCH' and c['coverage'] == 'FULL' and c['source_type'] in OFFICIAL
                            for c in latest.values())
        out['completeness'] = 'FULL' if full_official else 'PARTIAL' if confirmed else 'NONE'
        if head and head['decision'] == 'REJECT':
            return dict(out, status='REJECTED', verified=False)
        if outcomes & {'UNRESOLVED_ASSOCIATION', 'NAME_MISMATCH'}:
            return dict(out, status='NEEDS_REVIEW', verified=False)
        if 'CONFLICT' in outcomes:
            return dict(out, status='CONFLICT', verified=False)
        if head and head['decision'] == 'APPROVE':
            fresh = head['subject_id'] == subject['subject_id']
            if as_of is None:
                fresh = fresh and self._live_matches(subject, race_key, live) and self._basis_intact(conn, head)
            return dict(out, status='VERIFIED' if fresh else 'APPROVED_STALE', verified=fresh)
        if full_official:
            return dict(out, status='MATCHED_PENDING_APPROVAL', verified=False)
        if 'INCOMPLETE' in outcomes or 'MATCH' in outcomes:
            return dict(out, status='PARTIAL_EVIDENCE', verified=False)
        return dict(out, status='NOT_REVIEWED', verified=False)

    @staticmethod
    def _live_matches(subject, race_key, live) -> bool:
        if live is None:
            return False                                      # fail closed: freshness cannot be confirmed
        try:
            now = live(race_key)
        except Exception:
            return False
        if not now:
            return False
        try:
            rows = _clean_rows(now['rows'], 'live result')
        except VerificationRefused:
            return False
        return snapshot(rows, now['origin'], now['origin_ref'], now['origin_source_sha256'])[0] == subject['snapshot_sha256']

    def _basis_intact(self, conn, head) -> bool:
        for cid in json.loads(head['basis_comparison_ids']):
            row = conn.execute('SELECT s.* FROM comparisons c JOIN chart_sources s ON s.source_sha256 = c.source_sha256 '
                               'WHERE c.comparison_id = ?', (cid,)).fetchone()
            try:
                self._check_chart_file(row)
            except (VerificationRefused, TypeError):
                return False
        return True

    def verified_race_keys(self, race_keys, *, live) -> set[str]:
        """Races VERIFIED now. Not connected to the training gate (a later, separately authorized step)."""
        return {k for k in race_keys if self.status(k, live=live)['verified']}

    def history(self, race_key: str) -> dict:
        race_key = _race_key(race_key)
        with self._read() as conn:
            q = lambda sql: [dict(r) for r in conn.execute(sql, (race_key,))]
            return {'subjects': q('SELECT subject_id, origin, origin_ref_json, origin_source_sha256, snapshot_sha256, captured_utc '
                                  'FROM subjects WHERE race_key = ? ORDER BY subject_id'),
                    'comparisons': q('SELECT c.* FROM comparisons c JOIN subjects s ON s.subject_id = c.subject_id '
                                     'WHERE s.race_key = ? ORDER BY c.comparison_id'),
                    'reconciliations': q('SELECT * FROM reconciliations WHERE race_key = ? ORDER BY reconciliation_id'),
                    'decisions': q('SELECT * FROM decisions WHERE race_key = ? ORDER BY decision_id')}

    def verify(self) -> dict:
        """Read-only audit: integrity, append-only triggers, chart files against SHA-256, linear chains, basis membership."""
        problems = []
        with self._read() as conn:
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                problems.append('integrity_check failed')
            triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
            for t in APPEND_ONLY:
                if not {f'{t}_no_update', f'{t}_no_delete'} <= triggers:
                    problems.append(f'append-only triggers missing on {t}')
            for s in conn.execute('SELECT * FROM chart_sources'):
                try:
                    self._check_chart_file(s)
                except VerificationRefused:
                    problems.append(f'chart file missing or changed: {s["source_sha256"][:12]}')
            for race_key, heads in conn.execute('SELECT race_key, COUNT(*) FROM decisions d WHERE NOT EXISTS (SELECT 1 FROM '
                                                'decisions e WHERE e.supersedes_decision_id = d.decision_id) GROUP BY race_key'):
                if heads != 1:
                    problems.append(f'{race_key}: {heads} head decisions')
            for d in conn.execute('SELECT * FROM decisions'):
                for cid in json.loads(d['basis_comparison_ids']):
                    c = conn.execute('SELECT subject_id FROM comparisons WHERE comparison_id = ?', (cid,)).fetchone()
                    if c is None or c[0] != d['subject_id']:
                        problems.append(f'decision {d["decision_id"]}: basis {cid} is not on its subject')
        return {'ok': not problems, 'problems': problems}


def _statements(script: str) -> list[str]:
    """Split the schema into statements (triggers contain semicolons, so complete_statement decides)."""
    out, buf = [], ''
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            if buf.strip():
                out.append(buf.strip())
            buf = ''
    if buf.strip():
        raise ValueError('incomplete statement in the schema')
    return out
