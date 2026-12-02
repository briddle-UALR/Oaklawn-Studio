#!/usr/bin/env python3
"""Batch verification: many chart files (or ZIPs of them) in one step.

Each file goes through racing_verification_v1.submit_chart exactly as a single upload would
(same parsing, same comparison, same refusal of a chart verifying the
race it created). Every file runs in its own SAVEPOINT, so one bad file never undoes the
others. Duplicates are detected by SHA-256, both inside the batch and against earlier
uploads. Nothing is ever approved here: bulk_approve needs a named reviewer, an explicit
confirmation, and only touches races that are MATCHED_PENDING_APPROVAL.

ZIP safety: only .pdf/.csv/.json members; no absolute paths, '..', drive letters, links or
nested archives; member count, per-file and total uncompressed sizes are capped, and the
real decompressed size is enforced while reading (headers are not trusted), which also
stops decompression bombs.

    python tools/racing_verification_batch_v1.py --db data/oaklawn_public.sqlite3 --reviewer "Name" charts.zip a.pdf b.pdf
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import stat
import sqlite3
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import racing_verification_v1 as rv

ALLOWED = {'.pdf', '.csv', '.json'}
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_ZIP_MEMBERS = 300
MAX_ZIP_TOTAL = 200 * 1024 * 1024
MAX_RATIO = 200                      # uncompressed / compressed, per member
MAX_FILES = 300
TABLES_SQL = '''
CREATE TABLE IF NOT EXISTS verification_batches (
    batch_id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT NOT NULL, uploaded_by TEXT NOT NULL,
    source_type TEXT NOT NULL, description TEXT NOT NULL, files INTEGER NOT NULL, summary_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS verification_batch_files (
    batch_id INTEGER NOT NULL REFERENCES verification_batches(batch_id), seq INTEGER NOT NULL,
    filename TEXT NOT NULL, container TEXT, sha256 TEXT, bytes INTEGER, outcome TEXT NOT NULL,
    message TEXT, races_json TEXT NOT NULL, PRIMARY KEY (batch_id, seq));
'''


class BatchRefused(ValueError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def ensure_schema(conn) -> None:
    rv.ensure_schema(conn)
    for statement in TABLES_SQL.split(';'):
        if statement.strip():
            conn.execute(statement)


# ---------------------------------------------------------------- unpacking

def _safe_member_name(name: str) -> str:
    """Base name of a safe ZIP member, or raise. Rejects traversal and absolute paths."""
    if '\\' in name or name.startswith('/') or ':' in name.split('/')[0]:
        raise BatchRefused(f'unsafe path in ZIP: {name!r}')
    parts = PurePosixPath(name).parts
    if any(p in ('..', '') for p in parts):
        raise BatchRefused(f'unsafe path in ZIP: {name!r}')
    return parts[-1]


def unpack_zip(data: bytes, container: str) -> list[tuple[str, bytes, str]]:
    """[(filename, bytes, container)] for every allowed member; raises on anything unsafe."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise BatchRefused(f'{container}: not a valid ZIP file')
    out, total = [], 0
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_MEMBERS:
            raise BatchRefused(f'{container}: more than {MAX_ZIP_MEMBERS} files')
        for info in infos:
            name = _safe_member_name(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise BatchRefused(f'{container}: symbolic link {info.filename!r} not allowed')
            if info.flag_bits & 0x1:
                raise BatchRefused(f'{container}: encrypted member {info.filename!r}')
            ext = Path(name).suffix.lower()
            if ext == '.zip':
                raise BatchRefused(f'{container}: nested ZIP {info.filename!r} not allowed')
            if ext not in ALLOWED:
                out.append((name, b'', container + ':SKIPPED'))
                continue
            if info.file_size > MAX_FILE_BYTES or (info.compress_size and info.file_size / info.compress_size > MAX_RATIO):
                raise BatchRefused(f'{container}: {info.filename!r} is too large or too highly compressed')
            with zf.open(info) as fh:                 # enforce the real size, not the header
                blob = fh.read(MAX_FILE_BYTES + 1)
            if len(blob) > MAX_FILE_BYTES:
                raise BatchRefused(f'{container}: {info.filename!r} expands beyond {MAX_FILE_BYTES // 2**20} MB')
            total += len(blob)
            if total > MAX_ZIP_TOTAL:
                raise BatchRefused(f'{container}: total uncompressed size exceeds {MAX_ZIP_TOTAL // 2**20} MB')
            out.append((name, blob, container))
    return out


def expand(uploads: list[tuple[str, bytes]]) -> tuple[list[tuple[str, bytes, str]], list[dict]]:
    """Files to process plus up-front rejections (bad type, bad ZIP, oversize, empty)."""
    files, rejected = [], []
    for name, data in uploads:
        ext = Path(name).suffix.lower()
        try:
            if not data:
                raise BatchRefused('empty file')
            if ext == '.zip' or data[:4] == b'PK\x03\x04':
                for member, blob, container in unpack_zip(data, name):
                    if container.endswith(':SKIPPED'):
                        rejected.append({'filename': member, 'container': name, 'outcome': 'REJECTED',
                                         'message': 'not a .pdf/.csv/.json file; skipped'})
                    else:
                        files.append((member, blob, name))
                continue
            if ext not in ALLOWED:
                raise BatchRefused('only PDF, CSV, JSON or ZIP files are accepted')
            if len(data) > MAX_FILE_BYTES:
                raise BatchRefused(f'larger than {MAX_FILE_BYTES // 2**20} MB')
            if ext == '.pdf' and not data.startswith(b'%PDF-'):
                raise BatchRefused('named .pdf but is not a PDF (no %PDF- header)')
            files.append((name, data, ''))
        except BatchRefused as exc:
            rejected.append({'filename': name, 'container': '', 'outcome': 'REJECTED', 'message': str(exc)})
    if len(files) > MAX_FILES:
        raise BatchRefused(f'at most {MAX_FILES} chart files per batch')
    return files, rejected


# ---------------------------------------------------------------- processing

def process_batch(conn, uploads: list[tuple[str, bytes]], *, source_type: str, description: str, uploaded_by: str,
                  root: Path | None = None, store: Path | None = None) -> dict:
    """Compare every chart; record the batch. Caller wraps this in one transaction and commits."""
    if source_type not in rv.SOURCE_TYPES or not description.strip() or not uploaded_by.strip():
        raise BatchRefused('source type, source description and your name are required')
    files, results = expand(uploads)
    ensure_schema(conn)
    seen = {}
    for name, data, container in files:
        sha = hashlib.sha256(data).hexdigest()
        row = {'filename': name, 'container': container, 'sha256': sha, 'bytes': len(data), 'races': []}
        if sha in seen:
            results.append(dict(row, outcome='DUPLICATE_IN_BATCH', message=f'same file as {seen[sha]}'))
            continue
        seen[sha] = name
        if conn.execute('SELECT 1 FROM verification_sources WHERE source_sha256=?', (sha,)).fetchone():
            results.append(dict(row, outcome='DUPLICATE_ALREADY_UPLOADED', message='identical file uploaded earlier; not compared again'))
            continue
        conn.execute('SAVEPOINT chart_file')
        try:
            report = rv.submit_chart(conn, data, name, source_type=source_type, description=description,
                                     uploaded_by=uploaded_by, root=root, store=store)
            conn.execute('RELEASE chart_file')
        except (rv.ChartRefused, ValueError, UnicodeError, sqlite3.Error) as exc:
            conn.execute('ROLLBACK TO chart_file')
            conn.execute('RELEASE chart_file')
            results.append(dict(row, outcome='REJECTED', message=str(exc)[:400]))
            continue
        outcomes = Counter(r['outcome'] for r in report['races'])
        overall = ('CONFLICT' if outcomes.get('CONFLICT') else 'MATCHED' if outcomes.get('MATCH') else
                   'INCOMPLETE' if outcomes.get('INCOMPLETE') else 'NOT_IN_ARCHIVE')
        results.append(dict(row, outcome=overall, message=report['format'],
                            races=[{'race_key': r['race_key'], 'outcome': r['outcome'], 'status': r['status'],
                                    'differences': r['differences']} for r in report['races']]))
    summary = dict(Counter(r['outcome'] for r in results))
    cur = conn.execute('INSERT INTO verification_batches (created_utc, uploaded_by, source_type, description, files, summary_json) '
                       'VALUES (?,?,?,?,?,?)', (now(), uploaded_by.strip(), source_type, description.strip(), len(results),
                                                json.dumps(summary)))
    batch_id = cur.lastrowid
    for i, r in enumerate(results, 1):
        conn.execute('INSERT INTO verification_batch_files VALUES (?,?,?,?,?,?,?,?,?)',
                     (batch_id, i, r['filename'], r.get('container') or None, r.get('sha256'), r.get('bytes'),
                      r['outcome'], r.get('message', ''), json.dumps(r.get('races', []))))
    return {'batch_id': batch_id, 'summary': summary, 'files': results}


def bulk_approve(conn, race_keys: list[str], reviewer: str, *, confirmed: bool, note: str = '') -> dict:
    """Approve several MATCHED races; each still goes through rv.approve. Caller commits."""
    if not confirmed or not reviewer.strip():
        raise rv.ChartRefused('bulk approval needs your name and the confirmation box')
    keys = sorted(set(k for k in race_keys if k))
    if not keys:
        raise rv.ChartRefused('select at least one race')
    done, skipped = [], []
    for key in keys:
        try:
            rv.approve(conn, key, reviewer, note or f'bulk approval of {len(keys)} race(s)', confirmed=True)
            done.append(key)
        except rv.ChartRefused as exc:
            skipped.append({'race_key': key, 'reason': str(exc)})
    return {'approved': done, 'skipped': skipped}


# ---------------------------------------------------------------- reports

BATCH_FIELDS = ['batch_id', 'seq', 'filename', 'container', 'sha256', 'bytes', 'outcome', 'message',
                'race_key', 'race_outcome', 'race_status', 'differences']
REPORT_FIELDS = ['race_key', 'race_date', 'track', 'race_number', 'origin', 'status', 'latest_outcome', 'latest_source_sha256',
                 'compared_utc', 'differences', 'approved_by', 'approved_utc', 'charts_compared']


def batch_rows(conn, batch_id: int) -> list[dict]:
    out = []
    for seq, fn, cont, sha, size, outcome, msg, races in conn.execute(
            'SELECT seq, filename, container, sha256, bytes, outcome, message, races_json FROM verification_batch_files '
            'WHERE batch_id=? ORDER BY seq', (batch_id,)):
        base = {'batch_id': batch_id, 'seq': seq, 'filename': fn, 'container': cont or '', 'sha256': sha or '',
                'bytes': size or '', 'outcome': outcome, 'message': msg or ''}
        races = json.loads(races) or [{}]
        for r in races:
            out.append(dict(base, race_key=r.get('race_key', ''), race_outcome=r.get('outcome', ''),
                            race_status=r.get('status', ''), differences=_diff_text(r.get('differences', []))))
    return out


def _diff_text(diffs) -> str:
    return '; '.join(f"{d.get('type', '').lower()}" + (f" {d['horse']} (archive {d.get('archive')}, chart {d.get('chart')})" if d.get('horse') else '')
                     for d in diffs or [])


def verification_report(conn) -> list[dict]:
    s = rv.summary(conn, events=0)
    approved, charts = {}, Counter()
    if rv.has_table(conn, 'race_verification'):
        approved = {k: (b, u) for k, b, u in conn.execute('SELECT race_key, approved_by, approved_utc FROM race_verification')}
        charts = Counter(dict(conn.execute('SELECT race_key, COUNT(DISTINCT source_sha256) FROM verification_comparisons GROUP BY race_key').fetchall()))
    out = []
    for r in s['races']:
        latest = r['latest'] or {}
        by, when = approved.get(r['race_key'], (None, None))
        out.append({'race_key': r['race_key'], 'race_date': r['race_date'], 'track': r['race_key'].split(':')[0],
                    'race_number': r['race_number'], 'origin': r['origin'], 'status': r['status'],
                    'latest_outcome': latest.get('outcome', ''), 'latest_source_sha256': latest.get('source_sha256', ''),
                    'compared_utc': latest.get('compared_utc', ''), 'differences': _diff_text(latest.get('differences')),
                    'approved_by': by or '', 'approved_utc': when or '', 'charts_compared': charts.get(r['race_key'], 0)})
    return out


def csv_text(fields, rows) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def recent_batches(conn, limit: int = 5) -> list[dict]:
    if not rv.has_table(conn, 'verification_batches'):
        return []
    return [{'batch_id': b, 'created_utc': c, 'uploaded_by': u, 'files': f, 'summary': json.loads(s)}
            for b, c, u, f, s in conn.execute('SELECT batch_id, created_utc, uploaded_by, files, summary_json FROM verification_batches '
                                              'ORDER BY batch_id DESC LIMIT ?', (limit,))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--db', required=True)
    ap.add_argument('--reviewer', required=True)
    ap.add_argument('--source-type', default='EQUIBASE_CHART', choices=sorted(rv.SOURCE_TYPES))
    ap.add_argument('--description', default='Official charts saved by hand')
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'web'))
    from verification_data import writer
    db = Path(a.db) if Path(a.db).is_absolute() else ROOT / a.db
    import protected_write_guard_v1 as _pwg
    message = _pwg.refusal('Chart batch (command line)', db)
    if message:
        print('refused:', message)
        return 2
    uploads = [(Path(f).name, Path(f).read_bytes()) for f in a.files]
    with writer('batch_cli', db=db) as conn:
        report = process_batch(conn, uploads, source_type=a.source_type, description=a.description, uploaded_by=a.reviewer)
    print(json.dumps({'batch_id': report['batch_id'], 'summary': report['summary']}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
