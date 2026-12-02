"""Horse identity resolution POLICY: pure functions only (TASK OAKLAWN-IDENTITY-SYNTHETIC-TODO-V1).

NOT INTEGRATED. Nothing in the project calls this module yet. It opens no database, reads or writes no file and
imports no project data; its tests use synthetic rows only. A future, separately authorized task may route
racing_multitrack_v1.resolve_horse through it
(docs/PHASE2D_SYNTHETIC_IDENTITY_POLICY_TODO_REPORT.md section 5; TODO/REQUIRED_BEFORE_RELEASE.md).

Three different things, never confused (docs/PHASE2D_IDENTITY_LINK_AUDIT_REPORT.md; docs/PHASE2D_D3_SAFETY_ADDENDUM.md 3):
  A. PERMANENT horse identity: only a registration ID from an accepted authority, carried by a source with a
     SHA-256. Printed name, country, foaling year, sex, gelding status, times and similar attributes are descriptive
     evidence; they never establish, and never merge, an identity.
  B. RACE-LOCAL runner pairing: rows of ONE exact race paired by the D3 contract (verification_store_v1.associate:
     registration ID, then program number, each complete and unique on both sides; never names) or by a reviewer
     reconciliation bound to both sources' SHA-256. A pairing is local to that race and is never an identity.
  C. Everything else is NEEDS_REVIEW: absent, ambiguous, conflicting or stale evidence is never linked or merged.
     Where the D3 and identity policies give no safe rule, the answer is NEEDS_REVIEW, not a new rule.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import verification_store_v1 as d3   # only the pure association contract and race-key format are used

# Accepted registration-ID authorities. Equibase is the only one the project has evidence for; adding another is a
# user decision (TODO/DECISIONS_NEEDED.md, identity evidence standard).
AUTHORITATIVE_ID_SOURCES = frozenset({'EQUIBASE'})
IDENTIFIED, NEEDS_REVIEW = 'IDENTIFIED', 'NEEDS_REVIEW'
SAME, DIFFERENT, CONFLICT = 'SAME', 'DIFFERENT', 'CONFLICT'
RESOLVED, STALE = 'RESOLVED', 'STALE'
# Legacy resolver methods (racing_multitrack_v1.resolve_horse, oaklawn_overnights_v1.link_identity) that rest on a
# registration ID; every other method (NAME_COUNTRY_YEAR_SEX, NAME_ONLY_..., INSUFFICIENT_...) is descriptive only.
LEGACY_ID_METHODS = frozenset({'REGISTRATION_ID', 'NEW_REGISTRATION_ID'})
_SHA = re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class SourceRow:
    """One runner row exactly as a hashed source printed it. Nothing is normalized away: the printed name and
    identifiers are kept verbatim; descriptive attributes are evidence only."""
    source: str                          # e.g. 'EQUIBASE_CHART', 'OVERNIGHT_PDF'
    source_sha256: str
    race_key: str                        # TRACK:YYYY-MM-DD:N
    row_ref: str                         # stable place of the row in its source
    printed_name: str
    program_number: str | None = None    # race-local; never an identity
    registration_id: str | None = None
    id_authority: str | None = None      # who issued/printed the registration ID
    foaling_year: int | None = None
    sex: str | None = None
    country: str | None = None
    available_utc: str | None = None     # when this row became known (point-in-time use)

    @property
    def race_date(self) -> str:
        return self.race_key.split(':')[1]


@dataclass(frozen=True)
class Decision:
    status: str
    key: str | None = None
    reasons: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Reconciliation:
    """A reviewer's explicit pairing of rows of ONE race, bound to both sources' SHA-256. Race-local only."""
    race_key: str
    pairs: tuple[tuple[str, str], ...]
    reviewer: str
    reason: str
    evidence: str
    left_source_sha256: str
    right_source_sha256: str


def _text(value) -> str:
    return re.sub(r'\s+', ' ', str(value or '')).strip()


def printed_key(name) -> str:
    """Typographic comparison key (case, spacing, punctuation, a trailing country suffix). Display/comparison only:
    never a join key and never identity."""
    base = re.sub(r'\s*\([A-Z]{2,3}\)\s*$', '', _text(name))
    return re.sub(r'[^a-z0-9]', '', base.casefold())


def _provenance_problems(row: SourceRow) -> list[str]:
    problems = []
    if not _SHA.fullmatch(_text(row.source_sha256)):
        problems.append('source has no valid SHA-256')
    if not isinstance(row.race_key, str) or not d3.RACE_KEY_RE.match(row.race_key):
        problems.append('race key is not TRACK:YYYY-MM-DD:N')
    if not _text(row.row_ref):
        problems.append('row has no stable reference in its source')
    return problems


# ------------------------------------------------------------------ A. permanent identity
def permanent_identity(row: SourceRow) -> Decision:
    """IDENTIFIED with key REG:<authority>:<id> only for an accepted-authority registration ID on a hashed source.
    Descriptive attributes are recorded as evidence and never used."""
    evidence = {'printed_name': row.printed_name, 'foaling_year': row.foaling_year, 'sex': row.sex, 'country': row.country,
                'source': row.source, 'source_sha256': row.source_sha256, 'race_key': row.race_key, 'row_ref': row.row_ref}
    reasons = _provenance_problems(row)
    reg, authority = _text(row.registration_id), _text(row.id_authority).upper()
    if not reg:
        reasons.append('no registration ID (name, year, sex and country are not identity)')
    elif authority not in AUTHORITATIVE_ID_SOURCES:
        reasons.append(f'registration ID authority {authority or "missing"} is not accepted')
    if reasons:
        return Decision(NEEDS_REVIEW, None, tuple(reasons), evidence)
    return Decision(IDENTIFIED, f'REG:{authority}:{reg}', (), evidence)


def compare_identities(a: SourceRow, b: SourceRow) -> Decision:
    """Are two rows the same horse? SAME only for one accepted registration ID with no contradicting evidence;
    DIFFERENT only for two different accepted IDs; otherwise NEEDS_REVIEW or CONFLICT. Agreeing names, years and
    sexes never make SAME; differing names never make DIFFERENT."""
    ia, ib = permanent_identity(a), permanent_identity(b)
    agree = {'name': printed_key(a.printed_name) == printed_key(b.printed_name) if a.printed_name and b.printed_name else None,
             'foaling_year': a.foaling_year == b.foaling_year if a.foaling_year and b.foaling_year else None,
             'sex': (a.sex or '').upper() == (b.sex or '').upper() if a.sex and b.sex else None}
    evidence = {'descriptive_agreement': agree, 'note': 'descriptive attributes are evidence, not identity'}
    if ia.status != IDENTIFIED or ib.status != IDENTIFIED:
        return Decision(NEEDS_REVIEW, None, tuple(f'{side}: {r}' for side, d in (('first', ia), ('second', ib))
                                                  for r in d.reasons), evidence)
    if ia.key != ib.key:
        return Decision(DIFFERENT, None, ('different registration IDs: never merged',), evidence)
    if agree['foaling_year'] is False:
        return Decision(CONFLICT, ia.key, ('one registration ID with two foaling years: a misread ID or a source error',), evidence)
    if agree['name'] is False:
        return Decision(NEEDS_REVIEW, ia.key, ('one registration ID printed with different names: a rename or a misread ID',),
                        evidence)
    if agree['sex'] is False:
        evidence = dict(evidence, sex_recorded=(a.sex, b.sex))   # gelding (C->G), age (C->H, F->M): the same horse
    return Decision(SAME, ia.key, (), evidence)


# ------------------------------------------------------------------ B. race-local pairing
def _d3_rows(rows: list[SourceRow]) -> list[dict]:
    """D3 association rows; a registration ID from an unaccepted authority is not used as a pairing key."""
    return [{'row_ref': r.row_ref, 'program_number': _text(r.program_number) or None,
             'registration_id': (_text(r.registration_id) or None) if _text(r.id_authority).upper() in AUTHORITATIVE_ID_SOURCES else None,
             'horse_printed': r.printed_name} for r in rows]


def reconciliation_problems(rec: Reconciliation, left: list[SourceRow], right: list[SourceRow]) -> list[str]:
    """Why a reconciliation cannot be used now ([] = usable). A changed source (correction, other file) makes it stale."""
    problems = []
    if not left or not right:
        return ['no rows to reconcile']
    if rec.race_key != left[0].race_key:
        problems.append('reconciliation is for another race')
    if {r.source_sha256 for r in left} != {rec.left_source_sha256} or {r.source_sha256 for r in right} != {rec.right_source_sha256}:
        problems.append('STALE: a source changed since the reconciliation (correction or different file); review again')
    if not all(_text(x) for x in (rec.reviewer, rec.reason, rec.evidence)):
        problems.append('a reconciliation needs a named reviewer, a reason and evidence')
    lrefs, rrefs = {r.row_ref for r in left}, {r.row_ref for r in right}
    ls, rs = [p[0] for p in rec.pairs], [p[1] for p in rec.pairs]
    if len(set(ls)) != len(ls) or len(set(rs)) != len(rs):
        problems.append('a row is paired more than once')
    if not set(ls) <= lrefs or not set(rs) <= rrefs:
        problems.append('a paired row is not in its source')
    return problems


def pair_race_rows(left: list[SourceRow], right: list[SourceRow], *, coverage: str = 'FULL',
                   reconciliation: Reconciliation | None = None) -> dict:
    """Pair the runners of ONE race from two sources. The result is race-local: 'permanent_identity' is always
    False, and the pairs are (left row_ref, right row_ref), never horse keys."""
    out = {'scope': 'RACE_LOCAL', 'permanent_identity': False, 'race_key': None, 'pairs': [], 'basis': None,
           'name_differences': [], 'reasons': []}
    keys = {r.race_key for r in list(left) + list(right)}
    problems = [p for r in list(left) + list(right) for p in _provenance_problems(r)]
    if len(keys) != 1 or problems:
        return dict(out, state=NEEDS_REVIEW, reasons=sorted(set(problems)) or ['rows from more than one race are never paired'])
    out['race_key'] = keys.pop()
    for side in (left, right):
        refs = [r.row_ref for r in side]
        if len(set(refs)) != len(refs):
            return dict(out, state=NEEDS_REVIEW, reasons=['a row reference appears twice in one source'])
    pairs = None
    if reconciliation is not None:
        stale = reconciliation_problems(reconciliation, left, right)
        if stale:
            return dict(out, state=STALE if any(p.startswith('STALE') for p in stale) else NEEDS_REVIEW, reasons=stale)
        pairs = reconciliation.pairs
    assoc = d3.associate(_d3_rows(left), _d3_rows(right), coverage, pairs)
    out.update(basis=assoc['basis'], reasons=list(assoc['reasons']))
    if assoc['state'] != 'RESOLVED':
        return dict(out, state=NEEDS_REVIEW)
    lb, rb = {r.row_ref: r for r in left}, {r.row_ref: r for r in right}
    out['pairs'] = [tuple(p) for p in assoc['pairs']]
    out['name_differences'] = [p for p in out['pairs'] if printed_key(lb[p[0]].printed_name) != printed_key(rb[p[1]].printed_name)]
    if out['name_differences']:                       # the pairing is doubtful; names never re-pair rows
        return dict(out, state=NEEDS_REVIEW, reasons=['paired rows print different names'])
    return dict(out, state=RESOLVED)


# ------------------------------------------------------------------ point-in-time history (no future data)
def prior_history(target: SourceRow, candidates: list[SourceRow], *, known_as_of: str) -> dict:
    """Earlier starts of the target's horse: only rows with the SAME accepted registration ID, on racing dates
    strictly before the target's (same-day races never count), and known before `known_as_of`. An unidentified
    target has unknown history (never filled by name)."""
    tid = permanent_identity(target)
    if tid.status != IDENTIFIED:
        return {'history_known': False, 'rows': [], 'reasons': list(tid.reasons)}
    rows = [c for c in candidates
            if permanent_identity(c).key == tid.key and c.race_date < target.race_date
            and c.available_utc is not None and c.available_utc < known_as_of]
    return {'history_known': True, 'rows': sorted(rows, key=lambda r: (r.race_date, r.race_key, r.row_ref)), 'reasons': []}


# ------------------------------------------------------------------ C. what the legacy resolver's links mean
def classify_legacy_link(method: str, *, registration_id: str | None = None, id_authority: str | None = None,
                         source_sha256: str | None = None) -> Decision:
    """Policy reading of a legacy horse_entry_links row. Only a registration-ID method with an accepted authority
    and a hashed source can be IDENTIFIED; every name/year/sex method is a CANDIDATE needing review."""
    m = _text(method).upper().removeprefix('OVERNIGHT_')
    reg, authority = _text(registration_id), _text(id_authority).upper()
    if m in LEGACY_ID_METHODS and reg and authority in AUTHORITATIVE_ID_SOURCES and _SHA.fullmatch(_text(source_sha256)):
        return Decision(IDENTIFIED, f'REG:{authority}:{reg}', (), {'legacy_method': method})
    if m in LEGACY_ID_METHODS:
        return Decision(NEEDS_REVIEW, None, ('registration-ID link without an accepted authority or source SHA-256',),
                        {'legacy_method': method})
    return Decision(NEEDS_REVIEW, None, ('legacy link rests on descriptive attributes (name, country, year, sex): a candidate only',),
                    {'legacy_method': method})
