"""Shared synthetic fixtures for the training quality gate (models/training_gate.py). Not a test module.

GateFixture builds a temporary project: a training dataset file, its sidecar approval manifest, evidence
files and a verification database, everything a fully evidenced dataset needs. authorized_dataset()
also patches the gate's reviewed-code allow-lists (APPROVALS) and points the gate at the temporary
project, so model_lab.train can be exercised on synthetic data. Temporary folders only.
"""
import gc
import hashlib
import json
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'models', ROOT / 'tools'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import horse_aliases
import racing_multitrack_v1 as mt
import training_gate as tg

BUILDER = {'name': 'synthetic_builder', 'version': '1'}
APPROVALS = {'APPROVED_DATASET_BUILDERS': {'synthetic_builder': {'1'}},
             'APPROVED_UNRESOLVED_POLICIES': {'TEST_POLICY'},
             'APPROVED_EVIDENCE_GENERATORS': {'pre_race': {'test_generator'}, 'leakage': {'test_generator'}}}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def minimum_history() -> pd.DataFrame:
    """Exactly 400 runner rows, 80 races and 12 racing dates; verified registered horses, one winner per race."""
    horses = [(f'Horse {i:03d}', f'REG{i:05d}') for i in range(60)]
    out, h = [], 0
    for d in range(12):
        day = (pd.Timestamp('2025-01-04') + pd.Timedelta(days=7 * d)).strftime('%Y-%m-%d')
        for r in range(1, (7 if d < 8 else 6) + 1):
            for k in range(5):
                name, reg = horses[(h + 7 * k) % len(horses)]
                out.append(dict(race_date=day, track='OP', race_number=r, horse=name, registration_id=reg,
                                identity_source='PP_CARD', source='EQUIBASE', finish_position=k + 1,
                                post_position=k + 1, distance_furlongs=6.0, surface='Dirt',
                                jockey=f'J {k}', trainer=f'T {r}', final_odds=5.0))
            h += 3
    return pd.DataFrame(out)


def with_provenance(rows: pd.DataFrame, source_sha: str) -> pd.DataFrame:
    """The columns an approved builder would write: source hash, build id, pre-race timing, program number."""
    df = rows.copy()
    df['source_sha256'] = source_sha
    df['build_id'] = 'build-1'
    df['pre_race_known_as_of'] = (pd.to_datetime(df['race_date']) - pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
    if 'program_number' not in df:
        df['program_number'] = df['post_position']
    return df


class GateFixture:
    """A temporary project: training dataset, sidecar manifest, evidence files and a verification DB."""

    def __init__(self, tmp: Path, history: pd.DataFrame | None = None):
        self.root = tmp
        (tmp / 'data').mkdir()
        (tmp / 'evidence').mkdir()
        self.source = tmp / 'data' / 'source_archive.zip'
        self.source.write_bytes(b'synthetic source archive')
        self.dataset = tmp / 'data' / 'race_history.sqlite3'
        self.verification = tmp / 'data' / 'verification.sqlite3'
        self.manifest_path = self.dataset.with_name(self.dataset.name + tg.MANIFEST_SUFFIX)
        self.write_dataset(with_provenance(minimum_history() if history is None else history, sha(self.source)))
        self.approve_races()
        self.write_manifest()

    def write_dataset(self, rows: pd.DataFrame):
        self.rows = rows
        self.dataset.unlink(missing_ok=True)
        with closing(sqlite3.connect(self.dataset)) as c:
            rows.to_sql('race_results', c, index=False)

    def approve_races(self, skip=0, approved_by='Reviewer'):
        self.verification.unlink(missing_ok=True)
        keys = sorted({mt.race_key(t, d, n) for d, t, n in
                       self.rows[['race_date', 'track', 'race_number']].drop_duplicates().itertuples(index=False)})
        with closing(sqlite3.connect(self.verification)) as c, c:
            c.execute('CREATE TABLE results_races (race_key TEXT PRIMARY KEY)')
            c.executemany('INSERT INTO results_races VALUES (?)', [(key,) for key in keys])
            c.execute('CREATE TABLE race_verification (race_key TEXT PRIMARY KEY, status TEXT, updated_utc TEXT,'
                      ' approved_by TEXT, approved_utc TEXT, approval_sources_json TEXT, note TEXT)')
            c.executemany('INSERT INTO race_verification VALUES (?,?,?,?,?,?,?)',
                          [(k, 'APPROVED', 'now', approved_by, '2026-10-28T00:00:00Z', '[]', '') for k in keys[skip:]])

    def evidence(self, name, *, generator='test_generator', result='PASS', dataset_sha=None):
        p = self.root / 'evidence' / name
        p.write_text(json.dumps({'generator': generator, 'result': result,
                                 'dataset_sha256': dataset_sha or sha(self.dataset)}), encoding='utf-8')
        return {'path': f'evidence/{name}', 'sha256': sha(p)}

    def full_manifest(self) -> dict:
        licence = self.root / 'evidence' / 'licence_terms.txt'
        licence.write_text('Terms accepted for model training (synthetic).', encoding='utf-8')
        return {'dataset': {'sha256': sha(self.dataset), 'table': 'race_results'},
                'builder': dict(BUILDER), 'build_id': 'build-1',
                'sources': [{'path': 'data/source_archive.zip', 'sha256': sha(self.source)}],
                'unresolved_identity_policy': {'id': 'TEST_POLICY', 'approved_by': 'Owner',
                                               'approved_utc': '2026-10-28T00:00:00Z', 'unresolved_rows': 0},
                'pre_race_report': self.evidence('pre_race.json'),
                'leakage_report': self.evidence('leakage.json'),
                'licence': {'confirmed_by': 'Owner', 'confirmed_utc': '2026-10-28T00:00:00Z',
                            'evidence_path': 'evidence/licence_terms.txt', 'evidence_sha256': sha(licence)}}

    def write_manifest(self, manifest=None, raw=None):
        self.manifest = self.full_manifest() if manifest is None and raw is None else manifest
        self.manifest_path.write_text(raw if raw is not None else json.dumps(self.manifest), encoding='utf-8')

    def evaluate(self):
        return tg.evaluate(self.dataset, root=self.root, verification_db=self.verification)


@contextmanager
def authorized_dataset(history: pd.DataFrame | None = None, *, approve: bool = True):
    """A fully evidenced synthetic dataset that the gate (and so model_lab.train) accepts. With
    approve=False the reviewed-code allow-lists stay empty, as in production, so it is refused."""
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        # results_store.load_results leaves closing its SQLite connection to garbage collection; collect
        # before the temporary folder is removed (Windows refuses to delete an open file).
        stack.callback(gc.collect)
        stack.enter_context(patch.object(horse_aliases, 'ALIASES_PATH', tmp / 'no_aliases.csv'))
        if approve:
            for name, value in APPROVALS.items():
                stack.enter_context(patch.object(tg, name, value))
        fx = GateFixture(tmp, history)
        stack.enter_context(patch.object(tg, 'PROJECT_ROOT', fx.root))
        stack.enter_context(patch.object(tg, 'VERIFICATION_DB', fx.verification))
        yield fx
