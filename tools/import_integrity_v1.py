"""Read-only integrity audit of a racing-form import store (Phase 2D S3).

    python tools/import_integrity_v1.py                    # the configured development store
    python tools/import_integrity_v1.py --store DIR        # any store folder
    python tools/import_integrity_v1.py --json REPORT.json # also write the full report (outside the store)

REPORT ONLY. The store is opened with SQLite URI mode=ro and PRAGMA query_only; it is never created, upgraded,
repaired, quarantined or cleaned, and no file is deleted, moved or rewritten. A missing store is reported as
NO_STORE. Findings name record ids, job ids and SHA-256 prefixes only, never horse names or source contents.

Each rule has a severity: CRITICAL (provenance or integrity broken), HIGH (wrong current version, lineage or
point-in-time), MEDIUM (attribution, status or backup evidence), LOW (unreferenced leftovers, growth) and INFO.
The recovery runbook for every rule is in docs/PHASE2D_S3_INTEGRITY_RECOVERY_REPORT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import unified_import_v1 as ui  # noqa: E402

SEVERITIES = ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO')
RULES = {
    'R01': ('INFO', 'Store presence and schema version'),
    'R02': ('CRITICAL', 'SQLite integrity and foreign keys'),
    'R03': ('CRITICAL', 'Original files: path safety, presence, size and SHA-256'),
    'R04': ('LOW', 'Unreferenced files in sources/ (orphan manifests, .part leftovers)'),
    'R05': ('HIGH', 'Card, race, entry and child references; partial saves'),
    'R06': ('HIGH', 'Correction records and manifest provenance'),
    'R07': ('HIGH', 'Supersession chains and lineage'),
    'R08': ('HIGH', 'Current version: one per record and per race slot'),
    'R09': ('HIGH', 'Search shows current versions only'),
    'R10': ('HIGH', 'Point in time: nothing known before it was saved'),
    'R11': ('MEDIUM', 'Backup evidence and growth'),
    'R12': ('MEDIUM', 'Job statuses and reviewer attribution'),
    'R13': ('HIGH', 'Store folder: symbolic links and unexpected paths'),
    'R14': ('HIGH', 'Slot selections (schema v5): records, chain, one active choice, point in time'),
}
STORED_PATH = re.compile(r'sources/([0-9a-f]{64})\.([a-z0-9]{2,4})')
BACKUP_GROWTH_FACTOR = 25          # backups larger than this many times the store are reported (LOW)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def open_readonly(path: Path):
    """mode=ro never creates or writes the file; query_only also refuses writes on the connection."""
    conn = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA query_only = ON')
    return conn


class Audit:
    def __init__(self, store_dir: Path, *, growth_factor: int = BACKUP_GROWTH_FACTOR):
        self.dir = Path(store_dir)
        self.db = self.dir / ui.DB_NAME
        self.growth_factor = growth_factor
        self.findings: list[dict] = []

    def add(self, rule: str, message: str, ids=(), severity: str | None = None):
        self.findings.append({'rule': rule, 'severity': severity or RULES[rule][0], 'message': message,
                              'ids': [str(i) for i in ids][:50], 'count': len(ids) if ids else 1})

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        report = {'store_dir': str(self.dir), 'status': 'NO_STORE', 'schema_version': None, 'v4': False, 'v5': False,
                  'rules': {k: {'severity': v[0], 'title': v[1]} for k, v in RULES.items()}}
        if not self.db.is_file():
            self.add('R01', 'NO PERSISTENT DEVELOPMENT STORE at this location; nothing to audit, nothing created',
                     severity='INFO')
            return self._finish(report)
        self._folder()
        with closing(open_readonly(self.db)) as conn:
            version = self._schema(conn)
            report['schema_version'], report['v4'], report['v5'] = version, ui.has_v4(conn), ui.has_v5(conn)
            self._sqlite(conn)
            self._originals(conn)
            self._references(conn)
            self._statuses(conn)
            if report['v4']:
                self._corrections(conn)
                self._supersessions(conn)
                self._current(conn)
                self._search(conn)
                self._point_in_time(conn)
                if report['v5']:
                    self._selections(conn)
            else:
                self.add('R01', f'schema v{version}: no correction structures, so corrections cannot exist; '
                                'lineage rules skipped', severity='INFO')
            self._backups(conn)
        report['status'] = 'AUDITED'
        return self._finish(report)

    def _finish(self, report: dict) -> dict:
        order = {s: i for i, s in enumerate(SEVERITIES)}
        self.findings.sort(key=lambda f: (order[f['severity']], f['rule']))
        report['findings'] = self.findings
        report['summary'] = {s: sum(1 for f in self.findings if f['severity'] == s) for s in SEVERITIES}
        report['healthy'] = not any(report['summary'][s] for s in ('CRITICAL', 'HIGH', 'MEDIUM'))
        return report

    # ------------------------------------------------------------------ rules
    def _schema(self, conn) -> int:
        try:
            return int(conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])
        except (sqlite3.Error, TypeError, ValueError):
            self.add('R01', 'schema version unreadable', severity='HIGH')
            return 0

    def _folder(self):
        for p in self.dir.rglob('*'):
            if p.is_symlink():
                self.add('R13', 'symbolic link inside the store folder', [p.relative_to(self.dir).as_posix()])
        if (self.dir / 'sources').is_symlink():
            self.add('R13', 'sources/ itself is a symbolic link', ['sources'], severity='CRITICAL')

    def _sqlite(self, conn):
        result = conn.execute('PRAGMA integrity_check').fetchone()[0]
        if result != 'ok':
            self.add('R02', f'integrity_check: {result[:120]}')
        bad = conn.execute('PRAGMA foreign_key_check').fetchall()
        if bad:
            self.add('R02', 'foreign-key violations', [f'{r[0]}:{r[1]}' for r in bad], severity='HIGH')

    def _originals(self, conn):
        root = self.dir.resolve()
        referenced = set()
        for row in conn.execute('SELECT file_sha256, stored_path, size_bytes FROM source_files'):
            sha, stored = row['file_sha256'], row['stored_path'] or ''
            if stored == '(not stored)':
                continue
            m = STORED_PATH.fullmatch(stored)
            if not m or m.group(1) != sha:
                self.add('R03', 'stored path is not sources/<own sha256>.<ext> (path-safety rule)', [sha[:12]])
                continue
            path = (self.dir / stored)
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if root not in resolved.parents:
                self.add('R03', 'stored path resolves outside the store folder', [sha[:12]])
                continue
            referenced.add(path.name)
            if path.is_symlink():
                self.add('R03', 'stored original is a symbolic link', [sha[:12]])
            elif not path.is_file():
                self.add('R03', 'stored original is missing', [sha[:12]])
            elif _sha(path) != sha:
                self.add('R03', 'stored original does not match its SHA-256', [sha[:12]])
            elif path.stat().st_size != row['size_bytes']:
                self.add('R03', 'stored original size differs from the recorded size', [sha[:12]], severity='HIGH')
        sources = self.dir / 'sources'
        if sources.is_dir() and not sources.is_symlink():
            orphans = sorted(p.name for p in sources.iterdir() if p.is_file() and not p.name.endswith('.part')
                             and p.name not in referenced)
            parts = sorted(p.name for p in sources.iterdir() if p.name.endswith('.part'))
            if orphans:
                self.add('R04', 'files in sources/ referenced by no record (kept, never deleted)', [n[:12] for n in orphans])
            if parts:
                self.add('R04', 'interrupted write leftovers (.part) in sources/ (kept, never deleted)', [n[:12] for n in parts])

    def _references(self, conn):
        one = lambda sql: [r[0] for r in conn.execute(sql)]
        checks = [
            ('cards of a job that is not SAVED (a partial save was committed)',
             "SELECT c.card_id FROM cards c JOIN import_jobs j ON j.job_id = c.job_id WHERE j.status <> 'SAVED'"),
            ('cards whose file has no source_files row',
             'SELECT card_id FROM cards WHERE file_sha256 NOT IN (SELECT file_sha256 FROM source_files)'),
            ('races without their card', 'SELECT race_id FROM races WHERE card_id NOT IN (SELECT card_id FROM cards)'),
            ('entries without their race', 'SELECT entry_id FROM entries WHERE race_id NOT IN (SELECT race_id FROM races)'),
            ('running lines without their entry', 'SELECT line_id FROM pp_lines WHERE entry_id NOT IN (SELECT entry_id FROM entries)'),
            ('workouts without their entry', 'SELECT workout_id FROM workouts WHERE entry_id NOT IN (SELECT entry_id FROM entries)'),
            ('results without their entry', 'SELECT result_id FROM results WHERE entry_id NOT IN (SELECT entry_id FROM entries)'),
            ('results on a pre-race card', "SELECT res.result_id FROM results res JOIN entries e ON e.entry_id = res.entry_id "
             "JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id WHERE c.document_class = 'PRE_RACE_CARD'"),
            ('races marked training-eligible', 'SELECT race_id FROM races WHERE training_eligible <> 0'),
        ]
        for message, sql in checks:
            ids = one(sql)
            if ids:
                self.add('R05', message, ids)
        mismatched = []
        for job in conn.execute("SELECT job_id, counts_json FROM import_jobs WHERE status = 'SAVED'"):
            want = json.loads(job['counts_json'] or '{}')
            have = conn.execute('SELECT COUNT(DISTINCT r.race_id), COUNT(e.entry_id) FROM cards c JOIN races r ON r.card_id = c.card_id '
                                'LEFT JOIN entries e ON e.race_id = r.race_id WHERE c.job_id = ?', (job['job_id'],)).fetchone()
            if (want.get('races'), want.get('horses')) != (have[0], have[1]):
                mismatched.append(job['job_id'])
        if mismatched:
            self.add('R05', 'saved jobs whose recorded counts differ from their rows', mismatched)

    def _statuses(self, conn):
        ids = [r[0] for r in conn.execute("SELECT job_id FROM import_jobs WHERE status = 'SAVED' AND saved_utc IS NULL")]
        if ids:
            self.add('R12', 'SAVED jobs without a save time', ids)
        stale = [r[0] for r in conn.execute("SELECT task_id FROM extraction_tasks WHERE status IN ('QUEUED', 'RUNNING')")] \
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'extraction_tasks'").fetchone() else []
        if stale:
            self.add('R12', 'extraction tasks still marked QUEUED/RUNNING (the Studio shows them as interrupted; '
                            'they wait for the user\'s Retry and are never resumed automatically)', stale, severity='LOW')

    def _corrections(self, conn):
        rows = conn.execute("SELECT k.*, j.job_kind, j.corrects_job_id AS job_corrects, j.status, j.reviewer AS job_reviewer, "
                            "j.file_sha256 AS job_sha, j.corrections_json, s.stored_path, s.provider FROM corrections k "
                            "LEFT JOIN import_jobs j ON j.job_id = k.job_id "
                            "LEFT JOIN source_files s ON s.file_sha256 = k.manifest_sha256").fetchall()
        for k in rows:
            cid = k['correction_id']
            target = conn.execute('SELECT job_kind, status FROM import_jobs WHERE job_id = ?', (k['corrects_job_id'],)).fetchone()
            if k['job_kind'] != 'CORRECTION' or k['job_corrects'] != k['corrects_job_id'] or k['job_sha'] != k['manifest_sha256']:
                self.add('R06', 'correction whose job is not its own CORRECTION job', [cid])
            if target is None or target['job_kind'] != 'IMPORT' or target['status'] != 'SAVED':
                self.add('R06', 'correction of something other than a SAVED import', [cid])
            if k['provider'] != 'REVIEW_CORRECTION':
                self.add('R06', 'correction manifest is not a REVIEW_CORRECTION document', [cid], severity='CRITICAL')
            if not (k['reviewer'] or '').strip() or not (k['reason'] or '').strip():
                self.add('R12', 'correction without a reviewer or reason', [cid])
            if k['status'] == 'SAVED' and (k['job_reviewer'] or '') != (k['reviewer'] or ''):
                self.add('R12', 'correction job names a different reviewer than the correction', [cid])
            m = STORED_PATH.fullmatch(k['stored_path'] or '')
            path = self.dir / (k['stored_path'] or '')
            if not m or not path.is_file() or _sha(path) != k['manifest_sha256']:
                continue                                  # reported under R03 (missing or tampered manifest)
            try:
                manifest = json.loads(path.read_text(encoding='utf-8'))
            except (ValueError, UnicodeDecodeError):
                self.add('R06', 'correction manifest is not readable JSON', [cid], severity='CRITICAL')
                continue
            if (manifest.get('corrects_job_id') != k['corrects_job_id'] or manifest.get('reviewer') != k['reviewer']
                    or manifest.get('reason') != k['reason']):
                self.add('R06', 'correction record differs from its manifest (job, reviewer or reason)', [cid])
            selection = conn.execute('SELECT * FROM slot_selections WHERE correction_id = ?', (cid,)).fetchone() \
                if ui.has_v5(conn) else None
            if selection is not None:
                chosen = manifest.get('selection') or {}
                if (chosen.get('chosen_root'), chosen.get('replaces_root'), chosen.get('chosen_file_sha256'),
                        chosen.get('replaces_file_sha256')) != (selection['chosen_root_entry_id'], selection['replaces_root_entry_id'],
                                                                selection['chosen_file_sha256'], selection['replaces_file_sha256']):
                    self.add('R06', 'slot selection differs from its manifest (records or files)', [cid])
            if 'changes' in manifest and k['status'] == 'SAVED':
                recorded = json.loads(k['corrections_json'] or '[]')
                if len(recorded) != len(manifest['changes']):
                    self.add('R06', 'saved correction lists a different number of changes than its manifest', [cid])
            supers = conn.execute('SELECT COUNT(*) FROM supersessions WHERE correction_id = ?', (cid,)).fetchone()[0]
            if k['status'] == 'SAVED' and not supers and selection is None:
                self.add('R06', 'saved correction with no supersession (it changes nothing)', [cid], severity='MEDIUM')
            if k['status'] != 'SAVED' and supers:
                self.add('R07', 'supersessions of a correction that is not SAVED (ignored by the current-version rule)', [cid])

    def _supersessions(self, conn):
        table = {'entry': ('entries', 'entry_id'), 'race': ('races', 'race_id')}
        for s in conn.execute('SELECT s.*, k.job_id AS correction_job, k.corrects_job_id FROM supersessions s '
                              'LEFT JOIN corrections k ON k.correction_id = s.correction_id').fetchall():
            sid, kind, rtype = s['supersession_id'], s['kind'], s['record_type']
            if rtype not in table or s['correction_job'] is None:
                self.add('R07', 'supersession with an unknown record type or correction', [sid])
                continue
            tname, key = table[rtype]
            old = conn.execute(f'SELECT * FROM {tname} WHERE {key} = ?', (s['old_id'],)).fetchone()
            new = conn.execute(f'SELECT * FROM {tname} WHERE {key} = ?', (s['new_id'],)).fetchone() if s['new_id'] else None
            if old is None or (s['new_id'] and new is None):
                self.add('R07', 'supersession naming a record that does not exist', [sid])
                continue
            if (kind == 'RETRACTED') != (s['new_id'] is None) or (s['new_id'] and s['new_id'] <= s['old_id']):
                self.add('R07', 'supersession breaks the shape rules (successor, forward order)', [sid])
            if kind == 'CORRECTED' and new is not None:
                root = lambda r: r['lineage_root_id'] or r[key]
                if root(new) != root(old):
                    self.add('R07', 'corrected record with a different lineage root', [sid])
                job_of = lambda r: conn.execute('SELECT c.job_id FROM races ra JOIN cards c ON c.card_id = ra.card_id '
                                                'WHERE ra.race_id = ?', (r['race_id'],)).fetchone()[0]
                if job_of(new) != s['correction_job']:
                    self.add('R07', 'corrected record not written by its correction', [sid])
                if rtype == 'entry':
                    ok_identity = (new['identity_key'] == old['identity_key'] or
                                   (old['identity_key'].startswith('REG:') and new['identity_key'].startswith('SRC:')
                                    and new['registration_id'] is None))
                    if not ok_identity or (new['registration_id'] not in (None, old['registration_id'])):
                        self.add('R07', 'corrected entry changed or added a registration identity', [sid], severity='CRITICAL')
            if kind == 'REPLACED_BY_OTHER_FILE' and new is not None:
                slot = lambda e: conn.execute('SELECT r.track, r.race_date, r.race_number, c.document_class, c.file_sha256 '
                                              'FROM races r JOIN cards c ON c.card_id = r.card_id WHERE r.race_id = ?',
                                              (e['race_id'],)).fetchone()
                so, sn = slot(old), slot(new)
                if tuple(so)[:3] != tuple(sn)[:3]:
                    self.add('R07', 'replacement across race slots', [sid])
                if so['document_class'] != sn['document_class']:
                    self.add('R07', 'replacement across document classes', [sid])
                if not old['program_number'] or old['program_number'] != new['program_number']:
                    self.add('R07', 'replacement with a different or missing program number', [sid])
                if so['file_sha256'] == sn['file_sha256']:
                    self.add('R07', 'replacement within one file', [sid])
                if old['registration_id'] and new['registration_id'] and old['registration_id'] != new['registration_id']:
                    self.add('R07', 'replacement combining different registration IDs', [sid], severity='CRITICAL')
        for rtype, (tname, key) in table.items():
            dup_old = [r[0] for r in conn.execute('SELECT old_id FROM supersessions WHERE record_type = ? GROUP BY old_id '
                                                  'HAVING COUNT(*) > 1', (rtype,))]
            dup_new = [r[0] for r in conn.execute('SELECT new_id FROM supersessions WHERE record_type = ? AND new_id IS NOT NULL '
                                                  'GROUP BY new_id HAVING COUNT(*) > 1', (rtype,))]
            if dup_old:
                self.add('R07', f'{rtype} records with more than one successor', dup_old)
            if dup_new:
                self.add('R07', f'{rtype} records replacing more than one record (a merge)', dup_new)
            bad_root = [r[0] for r in conn.execute(f'SELECT x.{key} FROM {tname} x WHERE x.lineage_root_id IS NOT NULL AND NOT EXISTS '
                                                   f'(SELECT 1 FROM {tname} y WHERE y.{key} = x.lineage_root_id AND y.lineage_root_id IS NULL)')]
            if bad_root:
                self.add('R07', f'{rtype} records whose lineage root is not a root', bad_root)
        left = [r[0] for r in conn.execute("SELECT e.entry_id FROM entries e JOIN supersessions s ON s.record_type = 'race' "
                                           "AND s.old_id = e.race_id AND s.kind = 'CORRECTED' WHERE NOT EXISTS (SELECT 1 FROM "
                                           "supersessions t WHERE t.record_type = 'entry' AND t.old_id = e.entry_id)")]
        if left:
            self.add('R07', 'entries left behind by their corrected race', left)

    def _current(self, conn):
        current = ui.current_entry_ids(conn)
        per_lineage = conn.execute('SELECT COALESCE(lineage_root_id, entry_id) AS root, COUNT(*) FROM entries WHERE entry_id IN '
                                   f'({",".join(map(str, current)) or "NULL"}) GROUP BY root HAVING COUNT(*) > 1').fetchall()
        if per_lineage:
            self.add('R08', 'records with more than one current version', [r[0] for r in per_lineage])
        per_slot = conn.execute(
            "SELECT r.track || ':' || r.race_date || ':' || r.race_number || ' ' || c.document_class || ' pgm ' || e.program_number "
            'FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id WHERE e.program_number IS NOT NULL '
            f'AND e.entry_id IN ({",".join(map(str, current)) or "NULL"}) GROUP BY r.track, r.race_date, r.race_number, '
            'c.document_class, e.program_number HAVING COUNT(DISTINCT c.card_id) > 1').fetchall()
        if per_slot:
            self.add('R08', 'race slots with current records from more than one file', [r[0] for r in per_slot])
        view = {r[0] for r in conn.execute('SELECT entry_id FROM current_entries')}
        if view != current:
            self.add('R08', 'the current_entries view disagrees with the current-version rule', sorted(view ^ current))

    def _search(self, conn):
        shown = {r[0] for r in conn.execute(f'SELECT entry_id FROM ({ui.SEARCH_SELECT_CURRENT})')}
        superseded = {r[0] for r in conn.execute("SELECT s.old_id FROM supersessions s JOIN corrections k ON k.correction_id = "
                                                 "s.correction_id JOIN import_jobs j ON j.job_id = k.job_id WHERE j.status = 'SAVED' "
                                                 "AND s.record_type = 'entry'")}
        leaked = sorted(shown & superseded)
        if leaked:
            self.add('R09', 'superseded versions returned by the search join', leaked)
        missing = sorted(ui.current_entry_ids(conn) - shown)
        if missing:
            self.add('R09', 'current versions missing from the search join', missing, severity='MEDIUM')

    def _point_in_time(self, conn):
        for k in conn.execute("SELECT k.correction_id, j.saved_utc AS fixed, o.saved_utc AS original FROM corrections k "
                              "JOIN import_jobs j ON j.job_id = k.job_id JOIN import_jobs o ON o.job_id = k.corrects_job_id "
                              "WHERE j.status = 'SAVED'"):
            if not k['fixed'] or not k['original'] or k['fixed'] < k['original']:
                self.add('R10', 'correction saved before the import it corrects (or without a save time)', [k['correction_id']])
        late = [r[0] for r in conn.execute('SELECT l.line_id FROM pp_lines l WHERE NOT (l.past_date < l.known_as_of)')]
        late += [r[0] for r in conn.execute('SELECT w.workout_id FROM workouts w WHERE NOT (w.work_date < w.known_as_of)')]
        if late:
            self.add('R10', 'history rows dated on or after the race they are known for', late)
        wrong_as_of = [r[0] for r in conn.execute('SELECT l.line_id FROM pp_lines l JOIN entries e ON e.entry_id = l.entry_id '
                                                  'JOIN races r ON r.race_id = e.race_id WHERE l.known_as_of <> r.race_date')]
        if wrong_as_of:
            self.add('R10', 'running lines whose known-as-of date is not their race date', wrong_as_of, severity='MEDIUM')
        # For every corrected race: as of its race date, no version saved on or after that date may be current
        for race_date, in conn.execute("SELECT DISTINCT r.race_date FROM supersessions s JOIN races r ON r.race_id = s.old_id "
                                       "WHERE s.record_type = 'race'"):
            known = ui.current_entry_ids(conn, as_of=race_date)
            if known:
                bad = [r[0] for r in conn.execute(
                    f'SELECT e.entry_id FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                    f'JOIN import_jobs j ON j.job_id = c.job_id WHERE e.entry_id IN ({",".join(map(str, known))}) '
                    'AND (j.saved_utc IS NULL OR j.saved_utc >= ?)', (race_date,))]
                if bad:
                    self.add('R10', f'versions saved on or after {race_date} are current as of that date', bad)

    def _selections(self, conn):
        """F1: every slot selection names two original roots of SAVED imports in exactly its slot, class and program, with
        their recorded files; the chain per slot is linear; one choice is active; nothing is chosen before it was known."""
        rows = conn.execute('SELECT l.*, k.job_id AS kjob, k.corrects_job_id, j.job_kind, j.status, j.saved_utc FROM slot_selections l '
                            'LEFT JOIN corrections k ON k.correction_id = l.correction_id '
                            'LEFT JOIN import_jobs j ON j.job_id = k.job_id ORDER BY l.selection_id').fetchall()
        by_id = {r['selection_id']: r for r in rows}

        def root(entry_id):
            return conn.execute('SELECT e.entry_id, e.lineage_root_id, e.program_number, e.registration_id, r.track, r.race_date, '
                                'r.race_number, c.document_class, c.file_sha256, c.job_id, j.job_kind, j.status, j.saved_utc '
                                'FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                                'JOIN import_jobs j ON j.job_id = c.job_id WHERE e.entry_id = ?', (entry_id,)).fetchone()
        current = ui.current_entry_ids(conn)
        for s in rows:
            sid = s['selection_id']
            want = (s['track'], s['race_date'], s['race_number'], s['document_class'], s['program_number'])
            if s['status'] != 'SAVED':
                self.add('R14', 'selection whose correction is not SAVED (a partial save; ignored by the current-version rule)', [sid])
            if s['job_kind'] != 'CORRECTION':
                self.add('R14', 'selection without its own CORRECTION job', [sid])
            pair = {'chosen': root(s['chosen_root_entry_id']), 'replaced': root(s['replaces_root_entry_id'])}
            if any(r is None for r in pair.values()):
                self.add('R14', 'selection naming a record that does not exist', [sid])
                continue
            for side, r in pair.items():
                if (r['track'], r['race_date'], r['race_number'], r['document_class'], r['program_number']) != want:
                    self.add('R14', f'selection whose {side} record is in another race slot, class or program', [sid])
                if r['lineage_root_id'] is not None or r['job_kind'] != 'IMPORT' or r['status'] != 'SAVED':
                    self.add('R14', f'selection whose {side} record is not the original of a SAVED import', [sid])
                sha = s['chosen_file_sha256'] if side == 'chosen' else s['replaces_file_sha256']
                if r['file_sha256'] != sha:
                    self.add('R14', f'selection whose {side} file SHA-256 is not that record\'s file', [sid], severity='CRITICAL')
                if s['status'] == 'SAVED' and (not r['saved_utc'] or not s['saved_utc'] or s['saved_utc'] < r['saved_utc']):
                    self.add('R14', f'selection saved before its {side} file was imported (point in time)', [sid])
            c, o = pair['chosen'], pair['replaced']
            if c['file_sha256'] == o['file_sha256'] or c['entry_id'] == o['entry_id']:
                self.add('R14', 'selection between records of one file', [sid])
            if c['registration_id'] and o['registration_id'] and c['registration_id'] != o['registration_id']:
                self.add('R14', 'selection combining different registration IDs', [sid], severity='CRITICAL')
            if s['corrects_job_id'] != o['job_id']:
                self.add('R14', 'selection attributed to an import other than the replaced record\'s', [sid], severity='MEDIUM')
            prev = s['supersedes_selection_id']
            if prev is not None:
                before = by_id.get(prev)
                if before is None or prev >= sid or tuple(before[k] for k in ('track', 'race_date', 'race_number', 'document_class',
                                                                              'program_number')) != want:
                    self.add('R14', 'selection chain broken (it supersedes a missing, later or other-slot selection)', [sid])
                elif before['saved_utc'] and s['saved_utc'] and s['saved_utc'] < before['saved_utc']:
                    self.add('R14', 'selection saved before the selection it supersedes (timestamp order)', [sid])
        slot = 'track, race_date, race_number, document_class, program_number'
        label = "track || ':' || race_date || ':' || race_number || ' ' || document_class || ' pgm ' || program_number"
        heads = conn.execute(f'SELECT {label} FROM slot_selections l WHERE NOT EXISTS (SELECT 1 FROM slot_selections t '
                             f'WHERE t.supersedes_selection_id = l.selection_id) GROUP BY {slot} HAVING COUNT(*) > 1').fetchall()
        if heads:
            self.add('R14', 'race slots with more than one active selection', [r[0] for r in heads])
        firsts = conn.execute(f'SELECT {label} FROM slot_selections WHERE supersedes_selection_id IS NULL '
                              f'GROUP BY {slot} HAVING COUNT(*) > 1').fetchall()
        if firsts:
            self.add('R14', 'race slots with more than one first selection', [r[0] for r in firsts])
        for s in conn.execute("SELECT l.selection_id, l.chosen_root_entry_id FROM slot_selections l JOIN corrections k ON "
                              "k.correction_id = l.correction_id JOIN import_jobs j ON j.job_id = k.job_id WHERE j.status = 'SAVED' "
                              "AND NOT EXISTS (SELECT 1 FROM slot_selections t JOIN corrections tk ON tk.correction_id = t.correction_id "
                              "JOIN import_jobs tj ON tj.job_id = tk.job_id WHERE tj.status = 'SAVED' "
                              "AND t.supersedes_selection_id = l.selection_id)"):
            shown = [r[0] for r in conn.execute('SELECT entry_id FROM entries WHERE COALESCE(lineage_root_id, entry_id) = ?',
                                                (s['chosen_root_entry_id'],)) if r[0] in current]
            if len(shown) != 1:
                self.add('R14', 'active selection whose chosen file record has no single current version', [s['selection_id']])

    def _backups(self, conn):
        backups = self.dir / 'backups'
        files = sorted(backups.glob('*.sqlite3')) if backups.is_dir() else []
        # correct(), select() and the retired replace() each took one pre-change backup: at least one per saved correction
        corrections = conn.execute("SELECT COUNT(*) FROM corrections k JOIN import_jobs j ON j.job_id = k.job_id "
                                   "WHERE j.status = 'SAVED'").fetchone()[0] if ui.has_v4(conn) else 0
        if corrections and len(files) < corrections:
            self.add('R11', f'{corrections} saved correction(s) but only {len(files)} pre-change backup(s): backup evidence is missing',
                     ['backups/'])
        parts = sorted(p.name for p in backups.glob('*.part')) if backups.is_dir() else []
        if parts:                                         # F2: an interrupted backup is never published as one
            self.add('R11', 'interrupted backup leftovers (.part) in backups/ (not counted as backups; kept, never deleted)',
                     parts, severity='LOW')
        total = sum(f.stat().st_size for f in files)
        size = self.db.stat().st_size
        if files and total > self.growth_factor * max(size, 1):
            self.add('R11', f'backups total {total:,} bytes, more than {self.growth_factor}x the store ({size:,} bytes)',
                     [f'{len(files)} files'], severity='LOW')
        self.add('R11', f'{len(files)} backup file(s), {total:,} bytes, all on the same disk as the store '
                        '(no independent copy is verified)', severity='INFO')


def audit(store_dir: Path | None = None, **kw) -> dict:
    """Run every rule against a store folder (default: the configured development store). Read-only."""
    return Audit(Path(store_dir) if store_dir else ui.dev_dir(), **kw).run()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--store', type=Path, help='store folder (default: the configured development store)')
    ap.add_argument('--json', type=Path, help='also write the full report as JSON (never inside the store folder)')
    a = ap.parse_args(argv)
    report = audit(a.store)
    if a.json:
        store = Path(report['store_dir']).resolve()
        if store == a.json.resolve().parent or store in a.json.resolve().parents:
            print('refused: the report may not be written inside the store folder')
            return 2
        a.json.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(f"{report['status']}  store={report['store_dir']}  schema={report['schema_version']}  healthy={report['healthy']}")
    print('  ' + '  '.join(f'{s}={n}' for s, n in report['summary'].items()))
    for f in report['findings']:
        print(f"  [{f['severity']}] {f['rule']} {f['message']} ({f['count']}: {', '.join(f['ids'][:8])})")
    return 0 if report['healthy'] else 1


if __name__ == '__main__':
    sys.exit(main())
