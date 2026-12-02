"""Oaklawn Studio adapter for tools/racing_verification_v1.py.

Reads are read-only. Every write (chart upload, approve, reject, reopen) first saves a
SQLite backup of the database under backups/verification/, then runs in one transaction.
Original results tables are never written here.
"""
from __future__ import annotations

import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'tools'))

import racing_verification_v1 as rv

DB = PROJECT_ROOT / 'data' / 'oaklawn_public.sqlite3'
BACKUPS = PROJECT_ROOT / 'backups' / 'verification'
TEMPLATE = PROJECT_ROOT / 'manifest' / 'import_templates' / 'results_import_template.csv'


@contextmanager
def reader(db: Path | None = None):
    db = db or DB
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)) as conn:
        yield conn


def load_page_extras(batch_id: int | None, db: Path | None = None) -> dict:
    """Batch results, recent batches, pending approvals (read-only)."""
    import racing_verification_batch_v1 as vb
    if not (db or DB).is_file():
        return {}
    with reader(db) as conn:
        batch = vb.batch_rows(conn, batch_id) if batch_id and rv.has_table(conn, 'verification_batch_files') else []
        return {'batch': batch, 'batch_id': batch_id if batch else None, 'recent_batches': vb.recent_batches(conn),
                'pending': [k for k, st in rv.statuses(conn).items() if st == 'MATCHED_PENDING_APPROVAL']}


def load_summary(db: Path | None = None) -> dict:
    db = db or DB
    if not db.is_file():
        return {'available': False}
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)) as conn:
        out = rv.summary(conn)
    out['available'] = True
    return out


@contextmanager
def writer(action: str, db: Path | None = None, backups: Path | None = None):
    db, backups = db or DB, backups or BACKUPS
    import protected_write_guard_v1 as _pwg      # Phase 2D: refused before any open or backup of a protected file
    _pwg.assert_writable(db, action=f'Verification write ({action})')
    if not db.is_file():
        raise rv.ChartRefused('Database not found; nothing to verify yet.')
    backups.mkdir(parents=True, exist_ok=True)
    dest = backups / f'{db.stem}_before_{action}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.sqlite3'
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=rw', uri=True, timeout=15)) as conn:
        with closing(sqlite3.connect(dest)) as b:
            conn.backup(b)
        conn.execute('BEGIN IMMEDIATE')
        try:
            yield conn
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise rv.ChartRefused('integrity check failed; changes rolled back')
            conn.commit()
        except Exception:
            conn.rollback()
            raise
