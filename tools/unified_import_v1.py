"""Unified racing-form import (Phases 2A-2B): upload -> detect -> extract -> preview -> correct -> save -> search.

DEVELOPMENT DATABASE ONLY. Saved imports go to an append-only SQLite file OUTSIDE the project's data/
folder (default %LOCALAPPDATA%/OaklawnTabNet/dev/unified_import/, or $OAKLAWN_IMPORT_DEV_DIR). Writing to
any production database is refused until a reviewed change approves a production destination
(PRODUCTION_WRITES_APPROVED stays False).

Adapters (each reuses an existing parser; none is duplicated here):
  EQUIBASE_PP_XML      Equibase SIMD past-performance card -> PRE_RACE_CARD (entries, running lines, workouts)
  EQUIBASE_CHART_XML   Equibase TCH result chart          -> RESULT_CHART  (official finishes, UNVERIFIED)
  EQUIBASE_CHART_PDF   Equibase result-chart text PDF     -> RESULT_CHART  (results_parser.extract_results)
  DRF_PP_PDF_TEXT      DRF past-performance page, text PDF -> PRE_RACE_CARD, PARTIAL (drf_pp_adapter_v1)
  DRF_PP_OCR           DRF page as JPG/PNG or scanned PDF  -> PRE_RACE_CARD, PARTIAL, OCR (drf_pp_adapter_v1)
  CARD_CSV_V1          racing-card CSV (project template) -> PRE_RACE_CARD, always PARTIAL
Detected but not extracted (clear message, original kept): other image or scanned forms, other providers'
PDFs and saved pages without an identifiable race. OCR output is reviewed: every
uncertain value carries a NEEDS_REVIEW / UNKNOWN flag, and an OCR import needs a named reviewer to save.

Rules: a pre-race card never produces results; result labels come only from result charts; identities are
REG:<id> only when the file itself carries a registration ID (identity_source SOURCE_FILE_REGISTRATION_ID,
not project-verified), otherwise source-scoped SRC: keys -- never a name join. Re-uploading the same bytes
is idempotent. A save is one transaction. Every imported race is training-ineligible (schema CHECK).
The schema is versioned; migrations only ADD tables, columns, indexes, triggers and views (MIGRATIONS); nothing is
rebuilt, rewritten or deleted. A saved import is corrected by a new, superseding record, never in place (v4).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import queue
import re
import sqlite3
import threading
import zipfile
from collections import Counter
from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath

import equibase_dataset_v1 as ed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_WRITES_APPROVED = False          # changed only by a reviewed, approved change
DEV_DIR_ENV = 'OAKLAWN_IMPORT_DEV_DIR'
DB_NAME = 'unified_import_dev.sqlite3'
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_SUFFIXES = {'.pdf', '.jpg', '.jpeg', '.png', '.csv', '.html', '.htm', '.xml', '.zip'}
TRAINING_BLOCK_REASONS = ['IMPORTED_SOURCE_NOT_APPROVED_FOR_TRAINING', 'DATASET_RIGHTS_UNCONFIRMED',
                          'NOT_IN_GATED_TRAINING_DATASET']
RACE_FIELDS = ('track', 'race_date', 'race_number', 'distance_furlongs', 'surface', 'race_type', 'purse_usd')
ENTRY_FIELDS = ('horse_name', 'program_number', 'post_position', 'weight_lbs', 'jockey_name', 'trainer_name', 'morning_line',
                'sire', 'dam')
LINE_FIELDS = ('past_date', 'past_track', 'past_race_number', 'distance_text', 'speed_figure', 'odds_raw', 'official_finish')
OCR_ADAPTERS = {'DRF_PP_OCR'}                 # saving these requires a named reviewer
LEGACY_ADAPTERS = {'LEGACY_RESULTS_CSV_V1', 'OAKLAWN_SAVED_HTML_V1'}   # Phase 2D S4: only into an existing v5 store
REVIEWER_REQUIRED_ADAPTERS = OCR_ADAPTERS | LEGACY_ADAPTERS
MAX_IMAGE_PIXELS = 40_000_000                 # a racing-form page; larger images are refused before decoding
SURFACES = {'dirt': 'Dirt', 'd': 'Dirt', 'turf': 'Turf', 't': 'Turf', 'synthetic': 'Synthetic', 'all weather': 'Synthetic',
            'a': 'Synthetic', 'aw': 'Synthetic'}


class ImportRefused(ValueError):
    """The upload or correction cannot be accepted; nothing was written."""


class ImportFailed(RuntimeError):
    """A save failed and was rolled back."""


class DestinationUnavailable(ImportRefused):
    """Phase 2D S4: a legacy results file (results CSV, saved results page) has no authorized destination: there is no
    existing schema-v5 DEVELOPMENT import store. Nothing was created, upgraded or written."""


class ImportConflict(ImportRefused):
    """A correction was based on a version that is no longer current (someone saved a correction first). Nothing
    was written; the reviewer reloads the current version and applies the change again."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def precise_now() -> str:
    """UTC with microseconds, for correction saves: two versions saved within one second stay strictly ordered. As
    text it still sorts correctly against whole-second times (':00+00:00' < ':00.000001+00:00')."""
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


BACKUP_NAME_ATTEMPTS = 1000


def _publish_without_overwrite(part: Path, final: Path) -> None:
    """Make a finished backup visible under its final name, failing (FileExistsError) rather than replacing a file."""
    if os.name == 'nt':
        os.rename(part, final)                            # Windows: raises FileExistsError if `final` exists
    else:
        os.link(part, final)                              # POSIX: a new name, FileExistsError if it exists
        os.unlink(part)


def _remove_own_part(part: Path) -> None:
    """Remove the caller's OWN unpublished .part file (never a published backup)."""
    try:
        part.unlink()
    except OSError:
        pass


def dev_dir() -> Path:
    env = os.environ.get(DEV_DIR_ENV)
    if env:
        return Path(env)
    base = os.environ.get('LOCALAPPDATA') or str(Path.home() / '.local' / 'share')
    return Path(base) / 'OaklawnTabNet' / 'dev' / 'unified_import'


def db_path(directory: Path | None = None) -> Path:
    return Path(directory or dev_dir()) / DB_NAME


SCHEMA = '''
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS source_files (
    file_sha256 TEXT PRIMARY KEY, original_name TEXT NOT NULL, size_bytes INTEGER NOT NULL, media_type TEXT NOT NULL,
    provider TEXT NOT NULL, document_class TEXT NOT NULL, stored_path TEXT NOT NULL, received_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS import_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT, file_sha256 TEXT NOT NULL REFERENCES source_files(file_sha256),
    original_name TEXT NOT NULL, adapter TEXT, provider TEXT NOT NULL, document_class TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PREVIEWED','SAVED','DUPLICATE','UNSUPPORTED','REJECTED','FAILED')),
    created_utc TEXT NOT NULL, saved_utc TEXT, parsed_json TEXT, corrections_json TEXT, counts_json TEXT,
    warnings_json TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS cards (
    card_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL REFERENCES import_jobs(job_id),
    file_sha256 TEXT NOT NULL UNIQUE REFERENCES source_files(file_sha256), provider TEXT NOT NULL,
    document_class TEXT NOT NULL CHECK (document_class IN ('PRE_RACE_CARD','RESULT_CHART')),
    track TEXT NOT NULL, race_date TEXT NOT NULL, completeness TEXT NOT NULL CHECK (completeness IN ('COMPLETE','PARTIAL')),
    card_published_utc TEXT);                                 -- NULL: the file states no publication time
CREATE TABLE IF NOT EXISTS races (
    race_id INTEGER PRIMARY KEY AUTOINCREMENT, card_id INTEGER NOT NULL REFERENCES cards(card_id),
    race_key TEXT NOT NULL, track TEXT NOT NULL, race_date TEXT NOT NULL, race_number INTEGER NOT NULL,
    distance_furlongs REAL, distance_text TEXT, surface TEXT, race_type TEXT, conditions TEXT, purse_usd INTEGER,
    post_time_raw TEXT, breed TEXT,
    training_eligible INTEGER NOT NULL DEFAULT 0 CHECK (training_eligible = 0),
    training_block_reasons TEXT NOT NULL, UNIQUE (card_id, race_number));
CREATE TABLE IF NOT EXISTS entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT, race_id INTEGER NOT NULL REFERENCES races(race_id),
    program_number TEXT, post_position INTEGER, horse_name TEXT NOT NULL,
    identity_key TEXT NOT NULL, registration_id TEXT, identity_source TEXT NOT NULL,
    foaling_year INTEGER, sex TEXT, sire TEXT, dam TEXT, weight_lbs REAL, morning_line TEXT,
    jockey_name TEXT, jockey_source_id TEXT, trainer_name TEXT, trainer_source_id TEXT,
    equipment TEXT, medication TEXT, scratch_indicator TEXT, extra_json TEXT,
    duplicate_of INTEGER REFERENCES entries(entry_id));
CREATE TABLE IF NOT EXISTS pp_lines (
    line_id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
    past_track TEXT, past_date TEXT NOT NULL, past_race_number INTEGER, official_finish INTEGER,
    speed_figure INTEGER, class_rating INTEGER, odds_raw TEXT, distance_text TEXT, surface TEXT, track_condition TEXT,
    comment TEXT, detail_json TEXT, known_as_of TEXT NOT NULL, CHECK (past_date < known_as_of));
CREATE TABLE IF NOT EXISTS workouts (
    workout_id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
    work_track TEXT, work_date TEXT NOT NULL, distance_text TEXT, timing_raw TEXT, workout_type TEXT, ranking TEXT,
    known_as_of TEXT NOT NULL, CHECK (work_date < known_as_of));
CREATE TABLE IF NOT EXISTS results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id INTEGER NOT NULL UNIQUE REFERENCES entries(entry_id),
    finish_position INTEGER, dead_heat INTEGER NOT NULL DEFAULT 0, dq_flag INTEGER NOT NULL DEFAULT 0,
    final_odds_raw TEXT, comment TEXT, verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED');
CREATE TABLE IF NOT EXISTS field_flags (
    flag_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL REFERENCES import_jobs(job_id),
    record TEXT NOT NULL, field TEXT NOT NULL, raw_value TEXT, new_value TEXT,
    status TEXT NOT NULL CHECK (status IN ('UNKNOWN','NEEDS_REVIEW','CORRECTED','INFO')), note TEXT);
CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
    other_entry_id INTEGER NOT NULL REFERENCES entries(entry_id), field TEXT NOT NULL, value TEXT, other_value TEXT,
    detected_utc TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS races_lookup ON races (track, race_date, race_number);
CREATE INDEX IF NOT EXISTS entries_race ON entries (race_id);
CREATE INDEX IF NOT EXISTS entries_name ON entries (horse_name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS entries_identity ON entries (identity_key);
CREATE INDEX IF NOT EXISTS pp_entry ON pp_lines (entry_id);
CREATE INDEX IF NOT EXISTS works_entry ON workouts (entry_id);
'''

# Versioned, ADDITIVE migrations: each only adds tables, columns, indexes, triggers or views, so an older database
# keeps every record exactly as written. Applied once, in one transaction, and recorded in schema_migrations.
SCHEMA_VERSION = 5
V3_APPEND_ONLY_TABLES = ('source_files', 'cards', 'races', 'entries', 'pp_lines', 'workouts', 'results', 'field_flags',
                         'conflicts', 'entry_links')       # frozen: migration 3 creates exactly these triggers
V4_APPEND_ONLY_TABLES = ('corrections', 'supersessions', 'conflict_resolutions')
V5_APPEND_ONLY_TABLES = ('slot_selections',)
APPEND_ONLY_TABLES = V3_APPEND_ONLY_TABLES + V4_APPEND_ONLY_TABLES + V5_APPEND_ONLY_TABLES

def current_entries_sql(as_of: str = 'NULL') -> str:
    """The deterministic current-version rule (Phase 2D S1), as SQL returning entry_id. `as_of` is SQL text: 'NULL'
    means now (the current_entries view), ':as_of' a cutoff timestamp or date (point in time: only rows saved, and
    supersessions recorded, strictly before it count, so a later correction is never treated as known earlier).

    An entry is current when no applied supersession names it or its race, and its lineage root is the slot primary:
    the root has no duplicate_of, or a reviewer recorded it as REPLACED_BY_OTHER_FILE. A supersession counts only
    once its correction job is SAVED. Without supersessions this is exactly `duplicate_of IS NULL`."""
    applied = ("FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id "
               "JOIN import_jobs kj ON kj.job_id = k.job_id "
               f"WHERE kj.status = 'SAVED' AND ({as_of} IS NULL OR kj.saved_utc < {as_of})")
    return ("SELECT e.entry_id FROM entries e JOIN races r ON r.race_id = e.race_id "
            "JOIN cards c ON c.card_id = r.card_id JOIN import_jobs ej ON ej.job_id = c.job_id "
            f"WHERE ej.status = 'SAVED' AND ({as_of} IS NULL OR ej.saved_utc < {as_of}) "
            f"AND NOT EXISTS (SELECT 1 {applied} AND ((s.record_type = 'entry' AND s.old_id = e.entry_id) "
            "OR (s.record_type = 'race' AND s.old_id = e.race_id))) "
            "AND ((SELECT root.duplicate_of FROM entries root WHERE root.entry_id = COALESCE(e.lineage_root_id, e.entry_id)) "
            f"IS NULL OR EXISTS (SELECT 1 {applied} AND s.kind = 'REPLACED_BY_OTHER_FILE' AND s.record_type = 'entry' "
            "AND s.new_id = COALESCE(e.lineage_root_id, e.entry_id)))")


def current_entries_sql_v5(as_of: str = 'NULL') -> str:
    """Phase 2D F1 (schema v5): the S1 rule, plus versioned slot selections. For a race slot (track, date, race number),
    document class and program number with an APPLIED selection (its correction job SAVED, and saved strictly before
    `as_of` when given), only the chosen file's lineage is shown: its head, i.e. its latest correction. Slots without a
    selection keep the S1 rule exactly (duplicate_of, legacy REPLACED_BY_OTHER_FILE links). Selections choose LINEAGES
    by their root record, so later corrections of either file never invalidate them; the slot is the root's own slot."""
    applied = ("FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id "
               "JOIN import_jobs kj ON kj.job_id = k.job_id "
               f"WHERE kj.status = 'SAVED' AND ({as_of} IS NULL OR kj.saved_utc < {as_of})")
    chosen = ("FROM slot_selections l JOIN corrections lk ON lk.correction_id = l.correction_id "
              "JOIN import_jobs lj ON lj.job_id = lk.job_id "
              f"WHERE lj.status = 'SAVED' AND ({as_of} IS NULL OR lj.saved_utc < {as_of}) "
              "AND l.track = rr.track AND l.race_date = rr.race_date AND l.race_number = rr.race_number "
              "AND l.document_class = rc.document_class AND l.program_number = root.program_number")
    return ("SELECT e.entry_id FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id "
            "JOIN import_jobs ej ON ej.job_id = c.job_id "
            "JOIN entries root ON root.entry_id = COALESCE(e.lineage_root_id, e.entry_id) "
            "JOIN races rr ON rr.race_id = root.race_id JOIN cards rc ON rc.card_id = rr.card_id "
            f"WHERE ej.status = 'SAVED' AND ({as_of} IS NULL OR ej.saved_utc < {as_of}) "
            f"AND NOT EXISTS (SELECT 1 {applied} AND ((s.record_type = 'entry' AND s.old_id = e.entry_id) "
            "OR (s.record_type = 'race' AND s.old_id = e.race_id))) "
            f"AND (CASE WHEN root.program_number IS NOT NULL AND EXISTS (SELECT 1 {chosen}) "
            f"THEN (SELECT l.chosen_root_entry_id {chosen} ORDER BY l.selection_id DESC LIMIT 1) = root.entry_id "
            f"ELSE (root.duplicate_of IS NULL OR EXISTS (SELECT 1 {applied} AND s.kind = 'REPLACED_BY_OTHER_FILE' "
            "AND s.record_type = 'entry' AND s.new_id = root.entry_id)) END)")


def has_v5(conn, schema: str = 'main') -> bool:
    return bool(conn.execute(f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table' AND name = 'slot_selections'").fetchone())


def current_entry_ids(conn, as_of: str | None = None) -> set[int]:
    """Entry ids current now (as_of None) or as known strictly before `as_of` (ISO date or timestamp). A v5 store uses
    the selection-aware rule; a v4 store the S1 rule (identical while no selection exists)."""
    sql = current_entries_sql_v5(':as_of') if has_v5(conn) else current_entries_sql(':as_of')
    return {r[0] for r in conn.execute(sql, {'as_of': as_of})}


MIGRATIONS = {
    2: ('reviewer attribution, flag-to-record links, race extras, possible-duplicate links', [
        'ALTER TABLE import_jobs ADD COLUMN reviewer TEXT',
        'ALTER TABLE field_flags ADD COLUMN reviewer TEXT',
        'ALTER TABLE field_flags ADD COLUMN field_key TEXT',        # form key of the flagged value, e.g. line-0-1-3-speed_figure
        'ALTER TABLE field_flags ADD COLUMN entry_id INTEGER REFERENCES entries(entry_id)',
        'ALTER TABLE races ADD COLUMN extra_json TEXT',              # unverified race-level values printed in the file
        '''CREATE TABLE IF NOT EXISTS entry_links (
            link_id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
            other_entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
            link_type TEXT NOT NULL CHECK (link_type IN ('POSSIBLE_DUPLICATE', 'SAME_RUNNER_OTHER_DOCUMENT')),
            basis TEXT NOT NULL, detected_utc TEXT NOT NULL)''',
        'CREATE INDEX IF NOT EXISTS flags_entry ON field_flags (entry_id)',
        'CREATE INDEX IF NOT EXISTS flags_job ON field_flags (job_id)',
        'CREATE INDEX IF NOT EXISTS links_entry ON entry_links (entry_id)',
        'CREATE INDEX IF NOT EXISTS jobs_sha ON import_jobs (file_sha256, status)',
        'CREATE INDEX IF NOT EXISTS cards_slot ON cards (track, race_date)',
    ]),
    3: ('background extraction tasks; append-only enforcement by triggers', [
        '''CREATE TABLE IF NOT EXISTS extraction_tasks (
            task_id INTEGER PRIMARY KEY AUTOINCREMENT, file_sha256 TEXT NOT NULL, original_name TEXT NOT NULL,
            media_type TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('QUEUED','RUNNING','DONE','FAILED','INTERRUPTED')),
            progress TEXT, step INTEGER, steps INTEGER, job_id INTEGER REFERENCES import_jobs(job_id), message TEXT,
            created_utc TEXT NOT NULL, started_utc TEXT, finished_utc TEXT)''',
        # one active extraction per file: a second upload of the same bytes joins the running task
        "CREATE UNIQUE INDEX IF NOT EXISTS tasks_one_active ON extraction_tasks (file_sha256) WHERE status IN ('QUEUED','RUNNING')",
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_u BEFORE UPDATE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be changed'); END" for t in V3_APPEND_ONLY_TABLES],
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_d BEFORE DELETE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be deleted'); END" for t in V3_APPEND_ONLY_TABLES],
        # a job's status may move forward (PREVIEWED -> SAVED / DUPLICATE / FAILED); its identity never changes,
        # it is never deleted, and a SAVED job is final
        "CREATE TRIGGER IF NOT EXISTS jobs_no_delete BEFORE DELETE ON import_jobs BEGIN "
        "SELECT RAISE(ABORT, 'append-only: import jobs cannot be deleted'); END",
        "CREATE TRIGGER IF NOT EXISTS jobs_identity_fixed BEFORE UPDATE OF file_sha256, original_name, created_utc ON import_jobs "
        "BEGIN SELECT RAISE(ABORT, 'append-only: a job keeps its file and creation time'); END",
        "CREATE TRIGGER IF NOT EXISTS jobs_saved_final BEFORE UPDATE ON import_jobs WHEN OLD.status = 'SAVED' BEGIN "
        "SELECT RAISE(ABORT, 'append-only: a saved job is final'); END",
    ]),
    4: ('Phase 2D S1: post-save corrections as their own SHA-256 documents; append-only supersessions; lineage', [
        # A correction is a provenance document of its own (a JSON manifest stored by SHA-256, provider REVIEW_CORRECTION)
        # with its own job and card, so cards.file_sha256 stays UNIQUE and no existing row or constraint changes.
        "ALTER TABLE import_jobs ADD COLUMN job_kind TEXT NOT NULL DEFAULT 'IMPORT' "
        "CHECK (job_kind IN ('IMPORT','CORRECTION','LEGACY_MIGRATION'))",
        'ALTER TABLE import_jobs ADD COLUMN corrects_job_id INTEGER REFERENCES import_jobs(job_id)',
        'ALTER TABLE entries ADD COLUMN lineage_root_id INTEGER REFERENCES entries(entry_id)',   # NULL: the entry is a root
        'ALTER TABLE races ADD COLUMN lineage_root_id INTEGER REFERENCES races(race_id)',
        '''CREATE TABLE IF NOT EXISTS corrections (
            correction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL UNIQUE REFERENCES import_jobs(job_id),
            corrects_job_id INTEGER NOT NULL REFERENCES import_jobs(job_id),
            manifest_sha256 TEXT NOT NULL UNIQUE REFERENCES source_files(file_sha256),
            reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) BETWEEN 1 AND 60),
            reason TEXT NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 300),
            created_utc TEXT NOT NULL)''',
        '''CREATE TABLE IF NOT EXISTS supersessions (
            supersession_id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_type TEXT NOT NULL CHECK (record_type IN ('race','entry')),
            old_id INTEGER NOT NULL, new_id INTEGER,
            kind TEXT NOT NULL CHECK (kind IN ('CORRECTED','REPLACED_BY_OTHER_FILE','RETRACTED')),
            correction_id INTEGER NOT NULL REFERENCES corrections(correction_id),
            created_utc TEXT NOT NULL,
            UNIQUE (record_type, old_id),
            CHECK ((kind = 'RETRACTED') = (new_id IS NULL)),
            CHECK (new_id IS NULL OR new_id > old_id),
            CHECK (kind <> 'REPLACED_BY_OTHER_FILE' OR record_type = 'entry'))''',
        '''CREATE TABLE IF NOT EXISTS conflict_resolutions (
            resolution_id INTEGER PRIMARY KEY AUTOINCREMENT,
            conflict_id INTEGER NOT NULL REFERENCES conflicts(conflict_id),
            chosen_entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
            reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) BETWEEN 1 AND 60),
            reason TEXT NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 300),
            created_utc TEXT NOT NULL,
            supersedes_resolution_id INTEGER UNIQUE REFERENCES conflict_resolutions(resolution_id),
            CHECK (supersedes_resolution_id IS NULL OR supersedes_resolution_id < resolution_id))''',
        # one successor per record (UNIQUE above), one predecessor per record (no merging), forward only (no cycles)
        'CREATE UNIQUE INDEX IF NOT EXISTS supersessions_one_predecessor ON supersessions (record_type, new_id) '
        'WHERE new_id IS NOT NULL',
        'CREATE INDEX IF NOT EXISTS supersessions_correction ON supersessions (correction_id)',
        'CREATE INDEX IF NOT EXISTS entries_lineage ON entries (lineage_root_id)',
        'CREATE INDEX IF NOT EXISTS races_lineage ON races (lineage_root_id)',
        'CREATE INDEX IF NOT EXISTS jobs_corrects ON import_jobs (corrects_job_id)',
        f'CREATE VIEW IF NOT EXISTS current_entries AS {current_entries_sql("NULL")}',
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_u BEFORE UPDATE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be changed'); END" for t in V4_APPEND_ONLY_TABLES],
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_d BEFORE DELETE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be deleted'); END" for t in V4_APPEND_ONLY_TABLES],
        # job kind: fixed after insert; a CORRECTION names the job it corrects, an IMPORT names none
        "CREATE TRIGGER IF NOT EXISTS jobs_kind_fixed BEFORE UPDATE OF job_kind, corrects_job_id ON import_jobs BEGIN "
        "SELECT RAISE(ABORT, 'append-only: a job keeps its kind'); END",
        "CREATE TRIGGER IF NOT EXISTS jobs_kind_valid BEFORE INSERT ON import_jobs BEGIN "
        "SELECT RAISE(ABORT, 'lineage: a CORRECTION job must name the job it corrects, and only a CORRECTION job may') "
        "WHERE (NEW.job_kind = 'CORRECTION') <> (NEW.corrects_job_id IS NOT NULL); END",
        # lineage roots: only rows written by a correction carry one, and it names an existing root of the same kind
        '''CREATE TRIGGER IF NOT EXISTS entries_lineage_valid BEFORE INSERT ON entries WHEN NEW.lineage_root_id IS NOT NULL BEGIN
            SELECT RAISE(ABORT, 'lineage: lineage_root_id must name an existing root entry')
            WHERE NOT EXISTS (SELECT 1 FROM entries WHERE entry_id = NEW.lineage_root_id AND lineage_root_id IS NULL);
            SELECT RAISE(ABORT, 'lineage: only entries written by a CORRECTION job carry a lineage root')
            WHERE NOT EXISTS (SELECT 1 FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id
                              WHERE r.race_id = NEW.race_id AND j.job_kind = 'CORRECTION');
        END''',
        '''CREATE TRIGGER IF NOT EXISTS races_lineage_valid BEFORE INSERT ON races WHEN NEW.lineage_root_id IS NOT NULL BEGIN
            SELECT RAISE(ABORT, 'lineage: lineage_root_id must name an existing root race')
            WHERE NOT EXISTS (SELECT 1 FROM races WHERE race_id = NEW.lineage_root_id AND lineage_root_id IS NULL);
            SELECT RAISE(ABORT, 'lineage: only races written by a CORRECTION job carry a lineage root')
            WHERE NOT EXISTS (SELECT 1 FROM cards c JOIN import_jobs j ON j.job_id = c.job_id
                              WHERE c.card_id = NEW.card_id AND j.job_kind = 'CORRECTION');
        END''',
        # a correction: its own CORRECTION job keyed by the stored manifest, correcting a SAVED import
        '''CREATE TRIGGER IF NOT EXISTS corrections_valid BEFORE INSERT ON corrections BEGIN
            SELECT RAISE(ABORT, 'correction: job_id must be the CORRECTION job of this manifest and corrected job')
            WHERE NOT EXISTS (SELECT 1 FROM import_jobs j WHERE j.job_id = NEW.job_id AND j.job_kind = 'CORRECTION'
                              AND j.corrects_job_id = NEW.corrects_job_id AND j.file_sha256 = NEW.manifest_sha256);
            SELECT RAISE(ABORT, 'correction: only a SAVED import can be corrected')
            WHERE NOT EXISTS (SELECT 1 FROM import_jobs j WHERE j.job_id = NEW.corrects_job_id AND j.job_kind = 'IMPORT'
                              AND j.status = 'SAVED');
            SELECT RAISE(ABORT, 'correction: the manifest must be a stored REVIEW_CORRECTION document')
            WHERE NOT EXISTS (SELECT 1 FROM source_files s WHERE s.file_sha256 = NEW.manifest_sha256
                              AND s.provider = 'REVIEW_CORRECTION' AND s.stored_path LIKE 'sources/%');
        END''',
        # supersession rules the CHECKs cannot express. Names are never compared: no rule matches horses by name.
        '''CREATE TRIGGER IF NOT EXISTS supersessions_valid BEFORE INSERT ON supersessions BEGIN
            SELECT RAISE(ABORT, 'supersession: its correction is already final (record a new correction)')
            WHERE (SELECT j.status FROM corrections k JOIN import_jobs j ON j.job_id = k.job_id
                   WHERE k.correction_id = NEW.correction_id) <> 'PREVIEWED';
            SELECT RAISE(ABORT, 'supersession: the superseded record does not exist')
            WHERE (NEW.record_type = 'entry' AND NOT EXISTS (SELECT 1 FROM entries WHERE entry_id = NEW.old_id))
               OR (NEW.record_type = 'race' AND NOT EXISTS (SELECT 1 FROM races WHERE race_id = NEW.old_id));
            SELECT RAISE(ABORT, 'supersession: the replacing record does not exist')
            WHERE NEW.new_id IS NOT NULL
              AND ((NEW.record_type = 'entry' AND NOT EXISTS (SELECT 1 FROM entries WHERE entry_id = NEW.new_id))
                OR (NEW.record_type = 'race' AND NOT EXISTS (SELECT 1 FROM races WHERE race_id = NEW.new_id)));
            SELECT RAISE(ABORT, 'supersession: the replacing record already has a successor')
            WHERE NEW.new_id IS NOT NULL AND EXISTS (SELECT 1 FROM supersessions s WHERE s.record_type = NEW.record_type
                                                     AND s.old_id = NEW.new_id);
            SELECT RAISE(ABORT, 'supersession: the superseded record does not belong to the corrected import')
            WHERE (SELECT CASE WHEN j.job_kind = 'CORRECTION' THEN j.corrects_job_id ELSE j.job_id END
                   FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id
                   WHERE r.race_id = CASE WHEN NEW.record_type = 'race' THEN NEW.old_id
                                          ELSE (SELECT race_id FROM entries WHERE entry_id = NEW.old_id) END)
                  IS NOT (SELECT corrects_job_id FROM corrections WHERE correction_id = NEW.correction_id);
            SELECT RAISE(ABORT, 'supersession: a corrected record must be written by this correction')
            WHERE NEW.kind = 'CORRECTED'
              AND (SELECT c.job_id FROM races r JOIN cards c ON c.card_id = r.card_id
                   WHERE r.race_id = CASE WHEN NEW.record_type = 'race' THEN NEW.new_id
                                          ELSE (SELECT race_id FROM entries WHERE entry_id = NEW.new_id) END)
                  IS NOT (SELECT job_id FROM corrections WHERE correction_id = NEW.correction_id);
            SELECT RAISE(ABORT, 'supersession: a corrected record keeps the lineage of the record it corrects')
            WHERE NEW.kind = 'CORRECTED'
              AND ((NEW.record_type = 'race'
                    AND (SELECT COALESCE(lineage_root_id, race_id) FROM races WHERE race_id = NEW.new_id)
                        IS NOT (SELECT COALESCE(lineage_root_id, race_id) FROM races WHERE race_id = NEW.old_id))
                OR (NEW.record_type = 'entry'
                    AND (SELECT COALESCE(lineage_root_id, entry_id) FROM entries WHERE entry_id = NEW.new_id)
                        IS NOT (SELECT COALESCE(lineage_root_id, entry_id) FROM entries WHERE entry_id = NEW.old_id)));
            SELECT RAISE(ABORT, 'supersession: a corrected entry moves only with its race (supersede the race first)')
            WHERE NEW.kind = 'CORRECTED' AND NEW.record_type = 'entry'
              AND NOT EXISTS (SELECT 1 FROM supersessions s WHERE s.record_type = 'race' AND s.kind = 'CORRECTED'
                              AND s.correction_id = NEW.correction_id
                              AND s.old_id = (SELECT race_id FROM entries WHERE entry_id = NEW.old_id)
                              AND s.new_id = (SELECT race_id FROM entries WHERE entry_id = NEW.new_id));
            SELECT RAISE(ABORT, 'supersession: records of different document classes cannot replace each other')
            WHERE NEW.new_id IS NOT NULL
              AND (SELECT c.document_class FROM races r JOIN cards c ON c.card_id = r.card_id
                   WHERE r.race_id = CASE WHEN NEW.record_type = 'race' THEN NEW.new_id
                                          ELSE (SELECT race_id FROM entries WHERE entry_id = NEW.new_id) END)
                  IS NOT (SELECT c.document_class FROM races r JOIN cards c ON c.card_id = r.card_id
                          WHERE r.race_id = CASE WHEN NEW.record_type = 'race' THEN NEW.old_id
                                                 ELSE (SELECT race_id FROM entries WHERE entry_id = NEW.old_id) END);
            SELECT RAISE(ABORT, 'identity: a correction may keep the identity or drop a misread printed registration ID, nothing else')
            WHERE NEW.kind = 'CORRECTED' AND NEW.record_type = 'entry'
              AND NOT EXISTS (SELECT 1 FROM entries o, entries n WHERE o.entry_id = NEW.old_id AND n.entry_id = NEW.new_id
                              AND (n.registration_id IS NULL OR n.registration_id IS o.registration_id)
                              AND (n.identity_key = o.identity_key
                                   OR (o.identity_key LIKE 'REG:%' AND n.identity_key LIKE 'SRC:%' AND n.registration_id IS NULL)));
            SELECT RAISE(ABORT, 'replacement: only a SAVED import from another file, for the same race slot and program number')
            WHERE NEW.kind = 'REPLACED_BY_OTHER_FILE'
              AND NOT EXISTS (SELECT 1 FROM entries o JOIN races ro ON ro.race_id = o.race_id JOIN cards co ON co.card_id = ro.card_id,
                                            entries n JOIN races rn ON rn.race_id = n.race_id JOIN cards cn ON cn.card_id = rn.card_id
                                            JOIN import_jobs jn ON jn.job_id = cn.job_id
                              WHERE o.entry_id = NEW.old_id AND n.entry_id = NEW.new_id
                                AND jn.job_kind = 'IMPORT' AND jn.status = 'SAVED' AND cn.file_sha256 <> co.file_sha256
                                AND rn.track = ro.track AND rn.race_date = ro.race_date AND rn.race_number = ro.race_number
                                AND o.program_number IS NOT NULL AND n.program_number = o.program_number);
            SELECT RAISE(ABORT, 'replacement: only a record that is currently shown can be replaced')
            WHERE NEW.kind = 'REPLACED_BY_OTHER_FILE' AND NEW.old_id NOT IN (SELECT entry_id FROM current_entries);
            SELECT RAISE(ABORT, 'identity: different registration IDs are never combined')
            WHERE NEW.kind = 'REPLACED_BY_OTHER_FILE'
              AND EXISTS (SELECT 1 FROM entries o, entries n WHERE o.entry_id = NEW.old_id AND n.entry_id = NEW.new_id
                          AND o.registration_id IS NOT NULL AND n.registration_id IS NOT NULL
                          AND o.registration_id <> n.registration_id);
        END''',
        '''CREATE TRIGGER IF NOT EXISTS conflict_resolutions_valid BEFORE INSERT ON conflict_resolutions BEGIN
            SELECT RAISE(ABORT, 'conflict resolution: the chosen entry must be one side of the conflict')
            WHERE NOT EXISTS (SELECT 1 FROM conflicts WHERE conflict_id = NEW.conflict_id
                              AND NEW.chosen_entry_id IN (entry_id, other_entry_id));
            SELECT RAISE(ABORT, 'conflict resolution: a resolution can only supersede one of the same conflict')
            WHERE NEW.supersedes_resolution_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM conflict_resolutions WHERE resolution_id = NEW.supersedes_resolution_id
                AND conflict_id = NEW.conflict_id);
        END''',
    ]),
    5: ('Phase 2D F1: versioned slot selections (which file\'s lineage is shown per race slot, class and program)', [
        '''CREATE TABLE IF NOT EXISTS slot_selections (
            selection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            track TEXT NOT NULL, race_date TEXT NOT NULL, race_number INTEGER NOT NULL,
            document_class TEXT NOT NULL CHECK (document_class IN ('PRE_RACE_CARD','RESULT_CHART')),
            program_number TEXT NOT NULL CHECK (length(trim(program_number)) > 0),
            chosen_root_entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
            chosen_file_sha256 TEXT NOT NULL REFERENCES source_files(file_sha256),
            replaces_root_entry_id INTEGER NOT NULL REFERENCES entries(entry_id),
            replaces_file_sha256 TEXT NOT NULL REFERENCES source_files(file_sha256),
            supersedes_selection_id INTEGER UNIQUE REFERENCES slot_selections(selection_id),
            correction_id INTEGER NOT NULL UNIQUE REFERENCES corrections(correction_id),
            created_utc TEXT NOT NULL,
            CHECK (supersedes_selection_id IS NULL OR supersedes_selection_id < selection_id),
            CHECK (chosen_root_entry_id <> replaces_root_entry_id),
            CHECK (chosen_file_sha256 <> replaces_file_sha256))''',
        # one FIRST selection per slot; later ones each supersede exactly one (UNIQUE above): a single linear chain
        'CREATE UNIQUE INDEX IF NOT EXISTS slot_selections_one_first ON slot_selections '
        '(track, race_date, race_number, document_class, program_number) WHERE supersedes_selection_id IS NULL',
        'CREATE INDEX IF NOT EXISTS slot_selections_slot ON slot_selections (track, race_date, race_number, document_class, program_number)',
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_u BEFORE UPDATE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be changed'); END" for t in V5_APPEND_ONLY_TABLES],
        *[f"CREATE TRIGGER IF NOT EXISTS {t}_append_only_d BEFORE DELETE ON {t} BEGIN "
          f"SELECT RAISE(ABORT, 'append-only: {t} rows cannot be deleted'); END" for t in V5_APPEND_ONLY_TABLES],
        # Decision F1-2: no NEW legacy replacement links; existing ones stay valid and readable
        "CREATE TRIGGER IF NOT EXISTS supersessions_no_new_replacements BEFORE INSERT ON supersessions "
        "WHEN NEW.kind = 'REPLACED_BY_OTHER_FILE' BEGIN SELECT RAISE(ABORT, 'retired: a file choice is recorded as a "
        "slot selection, not as a replacement supersession'); END",
        '''CREATE TRIGGER IF NOT EXISTS slot_selections_valid BEFORE INSERT ON slot_selections BEGIN
            SELECT RAISE(ABORT, 'selection: its correction is already final (record a new one)')
            WHERE (SELECT j.status FROM corrections k JOIN import_jobs j ON j.job_id = k.job_id
                   WHERE k.correction_id = NEW.correction_id) IS NOT 'PREVIEWED';
            SELECT RAISE(ABORT, 'selection: both records must be original roots of SAVED imports in exactly this race slot, class and program, with their own files')
            WHERE (SELECT COUNT(*) FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id
                   JOIN import_jobs j ON j.job_id = c.job_id
                   WHERE ((e.entry_id = NEW.chosen_root_entry_id AND c.file_sha256 = NEW.chosen_file_sha256)
                       OR (e.entry_id = NEW.replaces_root_entry_id AND c.file_sha256 = NEW.replaces_file_sha256))
                     AND e.lineage_root_id IS NULL AND j.job_kind = 'IMPORT' AND j.status = 'SAVED'
                     AND r.track = NEW.track AND r.race_date = NEW.race_date AND r.race_number = NEW.race_number
                     AND c.document_class = NEW.document_class AND e.program_number = NEW.program_number) <> 2;
            SELECT RAISE(ABORT, 'selection: the correction record must belong to the import whose record was shown')
            WHERE (SELECT k.corrects_job_id FROM corrections k WHERE k.correction_id = NEW.correction_id) IS NOT
                  (SELECT c.job_id FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id
                   WHERE e.entry_id = NEW.replaces_root_entry_id);
            SELECT RAISE(ABORT, 'identity: different registration IDs are never combined')
            WHERE EXISTS (SELECT 1 FROM entries a, entries b WHERE a.entry_id = NEW.chosen_root_entry_id
                          AND b.entry_id = NEW.replaces_root_entry_id AND a.registration_id IS NOT NULL
                          AND b.registration_id IS NOT NULL AND a.registration_id <> b.registration_id);
            SELECT RAISE(ABORT, 'selection: stale (it must supersede the latest selection of this slot, or be the first)')
            WHERE COALESCE(NEW.supersedes_selection_id, -1) <> COALESCE((SELECT s.selection_id FROM slot_selections s
                  WHERE s.track = NEW.track AND s.race_date = NEW.race_date AND s.race_number = NEW.race_number
                    AND s.document_class = NEW.document_class AND s.program_number = NEW.program_number
                    AND NOT EXISTS (SELECT 1 FROM slot_selections t WHERE t.supersedes_selection_id = s.selection_id)), -1);
            SELECT RAISE(ABORT, 'selection: the replaced file record is not the one shown now')
            WHERE NOT EXISTS (SELECT 1 FROM current_entries ce JOIN entries e ON e.entry_id = ce.entry_id
                              WHERE COALESCE(e.lineage_root_id, e.entry_id) = NEW.replaces_root_entry_id);
            SELECT RAISE(ABORT, 'selection: the chosen record has no current version (it was retracted or replaced)')
            WHERE NOT EXISTS (SELECT 1 FROM entries e WHERE COALESCE(e.lineage_root_id, e.entry_id) = NEW.chosen_root_entry_id
                              AND NOT EXISTS (SELECT 1 FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id
                                              JOIN import_jobs kj ON kj.job_id = k.job_id WHERE kj.status = 'SAVED'
                                              AND ((s.record_type = 'entry' AND s.old_id = e.entry_id)
                                                OR (s.record_type = 'race' AND s.old_id = e.race_id))));
        END''',
        'DROP VIEW IF EXISTS current_entries',              # a view holds no data (decision F1-3)
        f'CREATE VIEW current_entries AS {current_entries_sql_v5("NULL")}',
    ]),
}


def migrate(conn) -> int:
    """Bring the database to SCHEMA_VERSION. Idempotent and safe with concurrent connections (the version
    is re-read inside the write lock). Returns the version now in effect."""
    conn.execute('CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, description TEXT NOT NULL, '
                  'applied_utc TEXT NOT NULL)')
    current = lambda: int(conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])
    if current() >= SCHEMA_VERSION:
        return current()
    conn.execute('BEGIN IMMEDIATE')
    try:
        for version in range(current() + 1, SCHEMA_VERSION + 1):
            description, statements = MIGRATIONS[version]
            for sql in statements:
                conn.execute(sql)
            conn.execute('INSERT INTO schema_migrations VALUES (?,?,?)', (version, description, now()))
            conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(version),))
        conn.execute('COMMIT')
    except Exception:
        conn.execute('ROLLBACK')
        raise
    return current()

# Read-only search join for web/data_access.py (one row per non-duplicate entry; no result is ever invented).
SEARCH_SELECT = '''SELECT r.race_date, r.track, r.race_number, e.horse_name AS horse, res.finish_position,
    CASE WHEN res.finish_position IS NULL THEN NULL WHEN res.finish_position = 1 THEN 1 ELSE 0 END AS won,
    e.program_number, e.post_position, e.jockey_name AS jockey, e.trainer_name AS trainer, r.distance_furlongs,
    r.surface, 'IMPORT ' || c.provider AS source,
    CASE WHEN e.scratch_indicator = 'NON_RUNNER' THEN 'NON_RUNNER'
         WHEN c.document_class = 'RESULT_CHART' THEN 'STARTER' ELSE 'CARD_ENTRY' END AS runner_status,
    e.registration_id, c.document_class, e.entry_id
    FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id
    LEFT JOIN results res ON res.entry_id = e.entry_id WHERE e.duplicate_of IS NULL'''
# Phase 2D S2: the same join showing only CURRENT versions (S1's current_entries view). Used when the store has the
# v4 structures; a v3 store keeps SEARCH_SELECT (identical while no supersession exists).
SEARCH_SELECT_CURRENT = SEARCH_SELECT.replace('WHERE e.duplicate_of IS NULL',
                                              'WHERE e.entry_id IN (SELECT entry_id FROM current_entries)')
assert SEARCH_SELECT_CURRENT != SEARCH_SELECT
# Fields a saved import may be corrected in (S2). Race keys (track, date, race number) and program numbers decide race
# slots and duplicate links, registration IDs are never added, and running lines / results are not corrected here.
CORRECTABLE_RACE_FIELDS = ('distance_furlongs', 'surface', 'race_type', 'purse_usd')
CORRECTABLE_ENTRY_FIELDS = ('horse_name', 'post_position', 'weight_lbs', 'jockey_name', 'trainer_name', 'morning_line',
                            'sire', 'dam')


def has_v4(conn, schema: str = 'main') -> bool:
    """Whether a store (or an ATTACHed schema) has the S1 correction structures, without changing anything."""
    names = {r[0] for r in conn.execute(f"SELECT name FROM {schema}.sqlite_master WHERE type IN ('table', 'view')")}
    return {'supersessions', 'corrections', 'current_entries'} <= names


def _current_predicate(conn) -> str:
    """SQL condition on alias `e`: the entry is a current version (v4), or not a duplicate (a store without v4)."""
    return 'e.entry_id IN (SELECT entry_id FROM current_entries)' if has_v4(conn) else 'e.duplicate_of IS NULL'


def _same(old, new) -> bool:
    if old in (None, '') and new in (None, ''):
        return True
    if old is None or new is None:
        return False
    if isinstance(old, (int, float)) or isinstance(new, (int, float)):
        try:
            return float(old) == float(new)
        except (TypeError, ValueError):
            return False
    return str(old) == str(new)


# ---------------------------------------------------------------- detection

def sniff(data: bytes) -> str:
    """File type from content, never from the name."""
    for sig, kind in ((b'%PDF-', 'pdf'), (b'\x89PNG\r\n\x1a\n', 'png'), (b'\xff\xd8\xff', 'jpeg'), (b'PK\x03\x04', 'zip')):
        if data.startswith(sig):
            return kind
    head = data[:2048].lstrip(b'\xef\xbb\xbf \t\r\n').lower()
    if head.startswith((b'<?xml', b'<entryracecard', b'<chart')):
        return 'xml'
    if head.startswith((b'<!doctype html', b'<html')) or b'<html' in head[:512]:
        return 'html'
    try:
        data[:65536].decode('utf-8')
    except UnicodeDecodeError:
        return 'binary'
    return 'text'


def _pdf_text(data: bytes) -> tuple[str, int]:
    try:
        import pymupdf as fitz                                   # PyMuPDF >= 1.24
    except ImportError:                                          # pragma: no cover - older name
        import fitz
    try:
        doc = fitz.open(stream=data, filetype='pdf')
        if doc.needs_pass and not doc.authenticate(''):
            raise ImportRefused('the PDF is password protected')
        text = ''.join(page.get_text() for page in doc)
        return text, doc.page_count
    except ImportRefused:
        raise
    except Exception as exc:                                     # malformed PDF
        raise ImportRefused(f'the PDF could not be read ({type(exc).__name__})') from exc


def _unsupported(provider: str, document_class: str, media: str, message: str, warnings=()) -> dict:
    return {'status': 'UNSUPPORTED', 'adapter': None, 'provider': provider, 'document_class': document_class,
            'media_type': media, 'message': message, 'warnings': list(warnings)}


def detect_and_parse(data: bytes, filename: str, progress=None, *, race_date: str | None = None) -> dict:
    """Return a normalized parse (status PREVIEWED) or an UNSUPPORTED description. Raises ImportRefused for
    unsafe, oversized, malformed or unrecognised input. `progress(stage, step=None, steps=None)` is called by the
    slow (OCR / multi-page) adapters. `race_date` is the reviewer-entered date of a saved results page (S4)."""
    name = PurePosixPath(str(filename).replace('\\', '/')).name[:200] or 'upload'
    suffix = PurePosixPath(name).suffix.lower()
    if not data:
        raise ImportRefused('the file is empty')
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImportRefused(f'the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB')
    if suffix not in ALLOWED_SUFFIXES:
        raise ImportRefused(f'file type {suffix or "(none)"} is not supported: use PDF, JPG, PNG, CSV, HTML, XML or ZIP')
    kind = sniff(data)
    warnings = []
    expected = {'.pdf': 'pdf', '.jpg': 'jpeg', '.jpeg': 'jpeg', '.png': 'png', '.csv': 'text', '.html': 'html',
                '.htm': 'html', '.xml': 'xml', '.zip': 'zip'}[suffix]
    if kind != expected:
        warnings.append(f'the file name says {suffix} but the content is {kind}; the content was used')
    if kind == 'binary' and suffix == '.csv':
        raise ImportRefused('the CSV is not UTF-8 text')
    if kind == 'zip':
        data, name = _single_member(data, name)
        kind = sniff(data)
    if kind == 'xml':
        return _parse_equibase_xml(data, name, warnings)
    if race_date and kind != 'html':
        warnings.append('the race date entered at upload is used only for saved results pages; this file\'s own dates '
                        'were used')
    if kind == 'text':
        if legacy_kind(data, name) == 'RESULTS_CSV':
            return _parse_results_csv(data, warnings)
        return _parse_card_csv(data, warnings)
    if kind in ('png', 'jpeg'):
        return _parse_image(data, kind, warnings, progress)
    if kind == 'pdf':
        text, pages = _pdf_text(data)
        low = text.lower()
        if not text.strip():
            return _parse_scanned_pdf(data, pages, warnings, progress)
        if 'daily racing form' in low:
            return _parse_drf_pdf(data, pages, warnings, progress)
        if 'equibase.com/premium/pubgpschart.cfm?' in low:
            return _parse_gps_chart_pdf(data, warnings)
        if 'last raced' in low and ('fin' in low or 'final time' in low):
            return _parse_chart_pdf(data, warnings)
        return _unsupported('UNKNOWN', 'UNKNOWN', 'pdf', 'PDF provider not recognised (supported: Daily Racing Form past '
                            'performances and Equibase result charts); nothing was extracted.', warnings)
    if kind == 'html':
        return _parse_saved_html(data, warnings, race_date)
    raise ImportRefused('the file content is not a supported text, XML, PDF or image format')


def _single_member(data: bytes, name: str) -> tuple[bytes, str]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ImportRefused('the ZIP file is damaged') from exc
    with zf:
        members = [i for i in zf.infolist() if not i.is_dir() and not ed._os_metadata(i.filename)]
        if len(members) != 1:
            raise ImportRefused(f'upload one card per ZIP (this ZIP holds {len(members)} files)')
        try:
            inner = ed._check_member(members[0], name)
        except ed.DatasetRefused as exc:
            raise ImportRefused(str(exc)) from exc
        return zf.read(members[0]), inner


# ---------------------------------------------------------------- adapters

def _int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _figure(value):
    """0 and >= 999 are 'not recorded' sentinels in Equibase figures -> unknown."""
    v = _int(value)
    return None if v is None or v <= 0 or v >= 999 else v


def _entry(**kw) -> dict:
    base = {f: None for f in ('program_number', 'post_position', 'horse_name', 'registration_id', 'foaling_year', 'sex',
                              'sire', 'dam', 'weight_lbs', 'morning_line', 'jockey_name', 'jockey_source_id', 'trainer_name',
                              'trainer_source_id', 'equipment', 'medication', 'scratch_indicator')}
    base.update(identity_source='SOURCE_SCOPED', extra={}, pp_lines=[], workouts=[], result=None)
    base.update({k: v for k, v in kw.items()})
    return base


def _parse_equibase_xml(data: bytes, name: str, warnings: list) -> dict:
    try:
        root = ed.parse_xml(data, name)
    except ed.DatasetRefused as exc:
        raise ImportRefused(str(exc)) from exc
    if root.tag == 'EntryRaceCard':
        return _parse_pp_card(data, name, root, warnings)
    if root.tag == 'CHART':
        return _parse_chart(data, name, root, warnings)
    raise ImportRefused(f'XML root <{root.tag}> is not an Equibase past-performance card or result chart')


def _parse_pp_card(data, name, root, warnings) -> dict:
    track, card_date = ed._t(root, 'Track/TrackID').upper(), ed._date(ed._t(root, 'RaceDate'))
    if not track or not card_date:
        raise ImportRefused('the card does not state its track and date')
    member = name
    if not ed.PP_RE.match(name):                                  # renamed upload: name from content, with a warning
        member = f'SIMD{card_date.replace("-", "")}{track}_USA.xml'
        warnings.append(f'file name {name!r} is not an Equibase SIMD name; track and date were taken from the card')
    try:
        card = ed.parse_pp_card(data, member)
    except ed.DatasetRefused as exc:
        raise ImportRefused(str(exc)) from exc
    if card['leaks']:
        warnings.append(f'{card["leaks"]} running line(s)/workout(s) dated on or after the card date were dropped')
    if card['lines_without_registration']:
        warnings.append(f'{card["lines_without_registration"]} running line(s) of horses without a registration ID were skipped')
    by_reg_lines, by_reg_works = {}, {}
    for line in card['lines']:
        by_reg_lines.setdefault(line['registration_id'], []).append(line)
    for w in card['workouts']:
        by_reg_works.setdefault(w['registration_id'], []).append(w)
    sentinels = 0
    races = []
    for r in card['races']:
        entries = []
        for s in (x for x in card['starters'] if x['race_number'] == r['race_number']):
            reg = s['registration_id'] or None
            lines = []
            for ln in by_reg_lines.get(reg, []) if reg else []:
                sf, cr = _figure(ln['speed_figure']), _figure(ln['class_rating'])
                sentinels += (ln['speed_figure'] not in ('', None) and sf is None) + (ln['class_rating'] not in ('', None) and cr is None)
                lines.append({'past_track': ln['pp_track'], 'past_date': ln['pp_date'], 'past_race_number': ln['pp_race_number'],
                              'official_finish': _int(ln['official_finish']), 'speed_figure': sf, 'class_rating': cr,
                              'odds_raw': ln['odds_raw'], 'distance_text': f'{ln["distance_id"]} {ln["distance_unit"]}'.strip(),
                              'surface': ln['surface'], 'track_condition': ln['track_condition'],
                              'comment': ln['short_comment'], 'detail_json': ln['detail_json']})
            works = [{'work_track': w['work_track'], 'work_date': w['work_date'], 'distance_text': w['distance_id'],
                      'timing_raw': w['timing_raw'], 'workout_type': w['workout_type'], 'ranking': w['ranking']}
                     for w in (by_reg_works.get(reg, []) if reg else [])]
            entries.append(_entry(program_number=s['program_number'] or None, post_position=_int(s['post_position']),
                                  horse_name=s['horse_name'] or '(name not printed)', registration_id=reg,
                                  identity_source='SOURCE_FILE_REGISTRATION_ID' if reg else 'SOURCE_SCOPED',
                                  foaling_year=s['foaling_year'], sex=s['sex'] or None, sire=s['sire'] or None,
                                  dam=s['dam'] or None, weight_lbs=_int(s['weight']), morning_line=s['morning_line_odds'] or None,
                                  jockey_name=s['jockey'] or None, jockey_source_id=s['jockey_id'] or None,
                                  trainer_name=s['trainer'] or None, trainer_source_id=s['trainer_id'] or None,
                                  equipment=s['equipment'] or None, medication=s['medication'] or None,
                                  scratch_indicator=s['scratch_indicator'] or None, pp_lines=lines, workouts=works))
        races.append({'race_number': _int(r['race_number']), 'distance_furlongs': ed.furlongs(r['distance_id'], r['distance_unit']),
                      'distance_text': r['distance_published'] or None, 'surface': SURFACES.get((r['surface'] or '').lower(), r['surface'] or None),
                      'race_type': r['race_type'] or None, 'conditions': r['conditions'] or None,
                      'purse_usd': _int(str(r['purse_usd']).split('.')[0]), 'post_time_raw': r['post_time_raw'] or None,
                      'breed': r['breed'] or None, 'entries': entries})
    if sentinels:
        warnings.append(f'{sentinels} speed/class figure(s) were 0 or 999+ ("not recorded") and are stored as unknown')
    complete = card['complete'] == 'Y' and _int(card['number_of_races']) == len(races)
    return {'status': 'PREVIEWED', 'adapter': 'EQUIBASE_PP_XML', 'provider': 'EQUIBASE', 'document_class': 'PRE_RACE_CARD',
            'media_type': 'xml', 'track': card['track'], 'race_date': card['card_date'],
            'completeness': 'COMPLETE' if complete else 'PARTIAL', 'races': races, 'warnings': warnings, 'flags': []}


def _parse_chart(data, name, root, warnings) -> dict:
    track, rdate = ed._t(root, 'TRACK/CODE').upper(), ed._date(root.get('RACE_DATE', ''))
    member = name
    if not ed.CHART_RE.match(name):
        member = f'{track.lower()}{rdate.replace("-", "")}tch.xml'
        warnings.append(f'file name {name!r} is not an Equibase chart name; track and date were taken from the chart')
    try:
        chart = ed.parse_chart(data, member)
    except ed.DatasetRefused as exc:
        raise ImportRefused(str(exc)) from exc
    races = []
    for r in chart['races']:
        d = r['details']
        entries = []
        for e in r['entries']:
            starter = e['runner_status'] == 'STARTER'
            entries.append(_entry(program_number=e.get('program_number') or None, post_position=_int(e.get('post_position')),
                                  horse_name=e['horse'] or '(name not printed)', weight_lbs=_int(e.get('weight')),
                                  jockey_name=e.get('jockey') or None, jockey_source_id=e.get('jockey_key') or None,
                                  trainer_name=e.get('trainer') or None, trainer_source_id=e.get('trainer_key') or None,
                                  scratch_indicator=None if starter else 'NON_RUNNER',
                                  result={'finish_position': _int(e['finish_position']), 'dead_heat': int(e.get('dead_heat') == '1'),
                                          'dq_flag': int(e.get('dq_flag') == '1'), 'final_odds_raw': e.get('odds') or None,
                                          'comment': e.get('comment') or None} if starter else None))
        races.append({'race_number': _int(r['race_number']), 'distance_furlongs': d['distance_furlongs'],
                      'distance_text': f'{d["distance_raw"]} {d["distance_unit"]}'.strip() or None,
                      'surface': d['course_desc'] or d['surface'] or None, 'race_type': d['race_type'] or None,
                      'conditions': d['race_text'] or None, 'purse_usd': _int(str(d['purse']).split('.')[0]),
                      'post_time_raw': d['post_time_raw'] or None, 'breed': d['breed'] or None, 'entries': entries})
    return {'status': 'PREVIEWED', 'adapter': 'EQUIBASE_CHART_XML', 'provider': 'EQUIBASE', 'document_class': 'RESULT_CHART',
            'media_type': 'xml', 'track': chart['track'], 'race_date': chart['race_date'], 'completeness': 'COMPLETE',
            'races': races, 'warnings': warnings + ['result labels are UNVERIFIED until checked against an independent source'],
            'flags': []}


# ---------------------------------------------------------------- PDF and image adapters (Phase 2B)
# DRF pages are read by drf_pp_adapter_v1 (layout-aware; RapidOCR for images and scans). Equibase chart PDFs
# are read by the existing results_parser.extract_results. Both are imported lazily: they need PyMuPDF,
# pdfplumber, pandas or onnxruntime, which the XML and CSV paths do not.

def ocr_available() -> bool:
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _drf():
    import drf_pp_adapter_v1
    return drf_pp_adapter_v1


def _open_image(data: bytes, warnings: list):
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size                                  # header only: checked before decoding
        if width * height > MAX_IMAGE_PIXELS:
            raise ImportRefused(f'the image is {width}x{height} pixels; the limit is {MAX_IMAGE_PIXELS // 10**6} megapixels')
        img.load()
    except ImportRefused:
        raise
    except Exception as exc:                                     # truncated or malformed image
        raise ImportRefused(f'the image could not be read ({type(exc).__name__})') from exc
    if width < 900:
        warnings.append(f'the image is only {width} px wide; OCR misreads more often on low-resolution pages')
    return img


def _parse_image(data: bytes, kind: str, warnings: list, progress=None) -> dict:
    img = _open_image(data, warnings)                # size and integrity are checked with or without OCR installed
    if not ocr_available():
        return _unsupported('UNKNOWN_IMAGE', 'UNKNOWN', kind, 'Image racing forms need OCR, which is not installed '
                            '(optional: pip install -r requirements-ocr.txt). The original is kept; nothing was extracted.',
                            warnings)
    drf = _drf()
    try:
        segments = drf.ocr_segments(img, progress=progress)
    except Exception as exc:                                     # OCR engine failure: report, never guess
        return _unsupported('UNKNOWN_IMAGE', 'UNKNOWN', kind, f'OCR could not read this image ({type(exc).__name__}); '
                            'nothing was extracted.', warnings)
    try:
        return _from_drf(drf.parse_drf(segments, source='OCR'), kind, warnings)
    except drf.NotDrf:
        return _unsupported('UNKNOWN_IMAGE', 'UNKNOWN', kind, 'The image was read with OCR, but it is not recognised as '
                            'a Daily Racing Form past-performance page, the only image form supported so far. '
                            'Nothing was extracted; the original is kept.', warnings)
    except drf.DrfError as exc:
        return _unsupported('DRF', 'PRE_RACE_CARD', kind, f'Daily Racing Form page recognised, but {exc}. Nothing was '
                            'extracted; the original is kept.', warnings)


def _parse_drf_pdf(data: bytes, pages: int, warnings: list, progress=None) -> dict:
    drf = _drf()
    try:
        parsed, _png = drf.parse_pdf(data, progress=progress)
    except drf.DrfError as exc:
        return _unsupported('DRF', 'PRE_RACE_CARD', 'pdf', f'Daily Racing Form PDF ({pages} page(s)) recognised, but its '
                            f'layout could not be read ({exc}); nothing was extracted.', warnings)
    return _from_drf(parsed, 'pdf', warnings)


def _parse_scanned_pdf(data: bytes, pages: int, warnings: list, progress=None) -> dict:
    if not ocr_available():
        return _unsupported('UNKNOWN_SCANNED_PDF', 'UNKNOWN', 'pdf', 'This PDF has no text layer (a scan); it needs OCR, '
                            'which is not installed (optional: pip install -r requirements-ocr.txt).', warnings)
    drf = _drf()
    try:
        parsed, _png = drf.parse_pdf(data, progress=progress)
    except drf.NotDrf:
        return _unsupported('UNKNOWN_SCANNED_PDF', 'UNKNOWN', 'pdf', 'This PDF has no text layer (a scan). Page 1 was read '
                            'with OCR but is not recognised as a Daily Racing Form past-performance page. Scanned '
                            'result charts are not supported (the chart parser needs a text layer). Nothing was '
                            'extracted.', warnings)
    except drf.DrfError as exc:
        return _unsupported('DRF', 'PRE_RACE_CARD', 'pdf', f'Scanned Daily Racing Form page recognised, but {exc}. '
                            'Nothing was extracted.', warnings)
    return _from_drf(parsed, 'pdf', warnings)


def parse_drf_image(data: bytes) -> dict:
    """OCR + DRF adapter for one page image, as the import preview runs it (used by the private-sample check)."""
    parsed = _parse_image(data, sniff(data), [])
    if parsed['status'] != 'PREVIEWED':
        raise ImportRefused(parsed['message'])
    return parsed


def _from_drf(parsed: dict, media: str, warnings: list) -> dict:
    """DRF adapter output (races already carry their printed extras) -> flag form keys, media type, warnings."""
    parsed.pop('pages_read', None)
    parsed['media_type'] = media
    parsed['warnings'] = warnings + parsed['warnings']
    for race in parsed['races']:
        race['entries'] = [_entry(**entry) for entry in race['entries']]
    _attach_flag_keys(parsed)
    return parsed


def _attach_flag_keys(parsed: dict) -> None:
    """Give each adapter flag the form key of the value it concerns (race-0-surface, entry-0-1-jockey_name,
    line-0-1-3-speed_figure) so the review page shows the note beside that input and the save links the
    flag to the stored entry. A flag that names its race (race_i) is matched only within that race."""
    for f in parsed.get('flags') or []:
        m = re.fullmatch(r'horse (.+?)(?: / line (\d{4}-\d{2}-\d{2}))?', f['record'])
        within = [f['race_i']] if isinstance(f.get('race_i'), int) else range(len(parsed['races']))
        if f['record'] == 'race':
            f['key'] = f'race-{within[0]}-{f["field"]}'
        elif m:
            for i in within:
                race = parsed['races'][i]
                j = next((j for j, e in enumerate(race['entries']) if e['horse_name'] == m.group(1)), None)
                if j is None:
                    continue
                lines = race['entries'][j]['pp_lines']
                k = next((k for k, ln in enumerate(lines) if ln['past_date'] == m.group(2)), None) if m.group(2) else None
                f['key'] = f'line-{i}-{j}-{k}-{f["field"]}' if k is not None else f'entry-{i}-{j}-{f["field"]}'
                break


def _num(value):
    """Integer from a parser cell that may arrive as a float (pandas) or text; None when absent."""
    try:
        return None if value is None or value == '' else int(float(value))
    except (TypeError, ValueError):
        return None


def _parse_gps_chart_pdf(data, warnings):
    from equibase_gps_chart_v1 import ChartParseError, parse_chart

    try:
        rows = parse_chart(data)
    except ChartParseError as exc:
        raise ImportRefused(str(exc)) from exc
    first = rows[0]
    entries = []
    finishes = Counter(row['finish_position'] for row in rows if row['runner_status'] == 'STARTER')
    for row in rows:
        scratched = row['runner_status'] == 'NON_RUNNER'
        entries.append(_entry(
            horse_name=row['horse'], program_number=None if scratched else str(row['program_number']),
            scratch_indicator='NON_RUNNER' if scratched else None,
            result=None if scratched else {'finish_position': row['finish_position'],
                                             'dead_heat': int(finishes[row['finish_position']] > 1),
                                             'dq_flag': 0, 'final_odds_raw': None, 'comment': None},
        ))
    race = dict.fromkeys(('distance_furlongs', 'distance_text', 'surface', 'race_type', 'conditions',
                          'purse_usd', 'post_time_raw', 'breed'))
    race.update(race_number=first['race_number'], entries=entries, extra={'source_url': first['source_url']})
    return {'status': 'PREVIEWED', 'adapter': 'EQUIBASE_CHART_PDF', 'provider': 'EQUIBASE',
            'document_class': 'RESULT_CHART', 'media_type': 'pdf', 'track': first['track'],
            'race_date': first['race_date'], 'completeness': 'PARTIAL', 'races': [race], 'flags': [],
            'warnings': warnings + ['Review the official finish order and scratches before saving.']}


def _parse_chart_pdf(data: bytes, warnings: list) -> dict:
    """Equibase result-chart text PDF through the existing results_parser (also used by the Chart verification
    import). Finishes come from the printed row order and are kept only when each row's finish call agrees."""
    import results_parser as rp
    try:
        ex = rp.extract_results(data)
    except ValueError as exc:
        raise ImportRefused(str(exc)) from exc
    if ex.entries.empty:
        return _unsupported('EQUIBASE', 'RESULT_CHART', 'pdf', 'Equibase result-chart PDF detected, but no runner rows '
                            'could be read from this layout; nothing was extracted.', warnings + ex.warnings)
    df = ex.entries
    rows = df.astype(object).where(df.notna(), None).to_dict('records')
    cards = {(r['track'], r['race_date']) for r in rows}
    if len(cards) != 1 or None in next(iter(cards)):
        raise ImportRefused('upload one card per file: the chart PDF states more than one (or no) track and date')
    track, rdate = cards.pop()
    flags, races = [], []
    for meta in ex.races:
        n = meta['race_number']
        page_text = next((p['text'] for p in ex.pages if p['page'] == meta['source_page']), '')
        entries = []
        for r in (x for x in rows if x['race_number'] == n):
            finish = _num(r['finish_position'])
            if finish is None:
                flags.append({'record': f'race {n} / {r["horse"]}', 'field': 'finish_position', 'raw_value': r['finish_call'],
                              'status': 'UNKNOWN', 'note': 'the finish call does not match the printed order; finish '
                              'stored as unknown'})
            odds = r['final_odds']
            entries.append(_entry(program_number=None if _num(r['program_number']) is None else str(_num(r['program_number'])),
                                  post_position=_num(r['post_position']), horse_name=r['horse'], weight_lbs=_num(r['weight_lbs']),
                                  jockey_name=r['jockey'] or None, trainer_name=r['trainer'] or None,
                                  equipment=None if r['equipment'] in (None, '', '-') else r['equipment'],
                                  extra={k: r[k] for k in ('last_raced', 'start_position', 'quarter_call', 'half_call',
                                                           'three_quarter_call', 'stretch_call', 'finish_call')
                                         if r[k] not in (None, '')},
                                  result={'finish_position': finish, 'dead_heat': 0, 'dq_flag': 0,
                                          'final_odds_raw': None if odds is None else f'{float(odds):.2f}',
                                          'comment': r['comments'] or None}))
        scratched = re.search(r'Scratched Horse\(s\):\s*([^\n]+)', page_text)
        for item in (scratched.group(1).split(',') if scratched else []):
            m = re.fullmatch(r'\s*([^()]+?)\s*(?:\(([^)]*)\))?\s*', item)
            if m and m.group(1):
                entries.append(_entry(horse_name=m.group(1), scratch_indicator='NON_RUNNER',
                                      extra={'scratch_reason': m.group(2)} if m.group(2) else {}))
        for word, label in (('disqualif', 'a disqualification'), ('dead heat', 'a dead heat')):
            if word in page_text.lower():
                flags.append({'record': f'race {n}', 'field': 'finish_position', 'raw_value': None, 'status': 'NEEDS_REVIEW',
                              'note': f'the chart mentions {label}; the printed order may differ from the official placing'})
        races.append({'race_number': n, 'distance_furlongs': meta.get('distance_furlongs'), 'distance_text': None,
                      'surface': SURFACES.get((meta.get('surface') or '').lower(), meta.get('surface')),
                      'race_type': meta.get('race_type'), 'conditions': None, 'purse_usd': _num(meta.get('purse_usd')),
                      'post_time_raw': None, 'breed': None, 'entries': entries,
                      'extra': {k: meta[k] for k in ('track_name', 'weather', 'track_condition', 'final_time', 'fractional_times')
                                if meta.get(k)}})
    return {'status': 'PREVIEWED', 'adapter': 'EQUIBASE_CHART_PDF', 'provider': 'EQUIBASE', 'document_class': 'RESULT_CHART',
            'media_type': 'pdf', 'track': track, 'race_date': rdate, 'completeness': 'PARTIAL', 'races': races,
            'warnings': warnings + ex.warnings + [
                'result labels are UNVERIFIED until checked against an independent source',
                'a chart PDF cannot prove it holds every race of the day, so the card is stored as PARTIAL'],
            'flags': flags}


CSV_REQUIRED =('race_date', 'track', 'race_number', 'horse')
CSV_KNOWN = {'post_position', 'program_number', 'jockey', 'trainer', 'morning_line', 'distance_furlongs', 'surface',
             'weight', 'race_type', 'purse', 'sex', 'foaling_year'}
CSV_RESULT_COLUMNS = {'finish_position', 'finish', 'official_finish', 'won', 'final_odds', 'odds', 'win_payoff', 'payoff'}
ML_RE = re.compile(r'^\d{1,3}\s*[-/]\s*\d{1,2}$')
TRACK_RE = re.compile(r'^[A-Z0-9]{2,4}$')


def _parse_card_csv(data: bytes, warnings: list) -> dict:
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ImportRefused('the CSV is not UTF-8 text') from exc
    try:
        reader = csv.DictReader(io.StringIO(text))
        header = [h.strip().lower() for h in (reader.fieldnames or [])]
        rows = [{(k or '').strip().lower(): (v or '').strip() for k, v in r.items() if k is not None} for r in reader]
    except csv.Error as exc:
        raise ImportRefused(f'the CSV is malformed ({exc})') from exc
    missing = [c for c in CSV_REQUIRED if c not in header]
    if missing:
        raise ImportRefused('not a supported racing-card CSV: missing column(s) ' + ', '.join(missing))
    results_cols = sorted(CSV_RESULT_COLUMNS & set(header))
    if results_cols:
        raise ImportRefused('this CSV contains result columns (' + ', '.join(results_cols) + '); a pre-race card cannot '
                            'carry results. A results CSV needs a won or finish_position column; it is then read as an '
                            'unverified result chart.')
    if not rows or len(rows) > 400:
        raise ImportRefused('a card CSV needs 1 to 400 rows')
    tracks, dates = {r['track'].upper() for r in rows}, {r['race_date'] for r in rows}
    if len(tracks) != 1 or len(dates) != 1:
        raise ImportRefused('one card per file: every row must have the same track and race_date')
    track, rdate = tracks.pop(), dates.pop()
    if not TRACK_RE.match(track):
        raise ImportRefused(f'track code {track!r} is not 2-4 letters/digits')
    try:
        date.fromisoformat(rdate)
    except ValueError as exc:
        raise ImportRefused(f'race_date {rdate!r} is not YYYY-MM-DD') from exc
    extra_cols = [h for h in header if h not in CSV_KNOWN and h not in CSV_REQUIRED]
    flags = [{'record': 'card', 'field': c, 'raw_value': None, 'status': 'INFO',
              'note': 'source-supplied value stored as unverified extra data (not a validated feature)'} for c in extra_cols]
    races: dict[int, dict] = {}
    for i, r in enumerate(rows, 2):
        n = _int(r['race_number'])
        if n is None or not 1 <= n <= 20:
            raise ImportRefused(f'row {i}: race_number {r["race_number"]!r} is not 1-20')
        if not r['horse']:
            raise ImportRefused(f'row {i}: horse is empty')
        race = races.setdefault(n, {'race_number': n, 'distance_furlongs': None, 'distance_text': r.get('distance_furlongs') or None,
                                    'surface': None, 'race_type': r.get('race_type') or None, 'conditions': None,
                                    'purse_usd': _int(r.get('purse')), 'post_time_raw': None, 'breed': None, 'entries': []})
        rec = f'race {n} / {r["horse"]}'
        dist = r.get('distance_furlongs', '')
        try:
            df = float(dist) if dist else None
        except ValueError:
            df = None
        if dist and (df is None or not 2 <= df <= 16):
            flags.append({'record': rec, 'field': 'distance_furlongs', 'raw_value': dist, 'status': 'UNKNOWN', 'note': 'not 2-16 furlongs'})
            df = None
        race['distance_furlongs'] = race['distance_furlongs'] if race['distance_furlongs'] is not None else df
        surf = r.get('surface', '')
        if surf:
            norm = SURFACES.get(surf.lower())
            if norm is None:
                flags.append({'record': rec, 'field': 'surface', 'raw_value': surf, 'status': 'NEEDS_REVIEW', 'note': 'unrecognised surface'})
            race['surface'] = race['surface'] or norm
        ml = r.get('morning_line', '')
        if ml and not ML_RE.match(ml):
            flags.append({'record': rec, 'field': 'morning_line', 'raw_value': ml, 'status': 'NEEDS_REVIEW', 'note': 'expected odds like 5-2'})
        post, prog = _int(r.get('post_position')), r.get('program_number') or r.get('post_position') or None
        if prog is None:
            flags.append({'record': rec, 'field': 'program_number', 'raw_value': None, 'status': 'UNKNOWN', 'note': 'no program or post number'})
        race['entries'].append(_entry(program_number=prog, post_position=post, horse_name=r['horse'],
                                      weight_lbs=_int(r.get('weight')), morning_line=ml or None, sex=r.get('sex') or None,
                                      foaling_year=_int(r.get('foaling_year')), jockey_name=r.get('jockey') or None,
                                      trainer_name=r.get('trainer') or None,
                                      extra={c: r.get(c) for c in extra_cols if r.get(c)}))
    warnings.append('card CSV files cannot prove a complete card, so the card is stored as PARTIAL')
    return {'status': 'PREVIEWED', 'adapter': 'CARD_CSV_V1', 'provider': 'CSV_CARD', 'document_class': 'PRE_RACE_CARD',
            'media_type': 'csv', 'track': track, 'race_date': rdate, 'completeness': 'PARTIAL',
            'races': [races[k] for k in sorted(races)], 'warnings': warnings, 'flags': flags}

# ---------------------------------------------------------------- legacy results files (Phase 2D S4)
# The two older imports (licensed results CSV, saved Oaklawn results page) wrote the protected
# retained research databases. These adapters read the
# same files into this development store instead: unverified RESULT_CHART cards, stored PARTIAL, source-scoped
# identities, saved only into an EXISTING schema-v5 development store by a named reviewer (ImportStore.save).
RESULTS_CSV_KEYS = {'won', 'finish_position'}            # a CSV with either is a results file, not a race card
RESULTS_CSV_KNOWN = {'won', 'finish_position', 'program_number', 'post_position', 'jockey', 'trainer', 'distance_furlongs',
                     'surface', 'race_class', 'scratched', 'final_odds', 'odds', 'weight'}


def _csv_table(data: bytes) -> tuple[list[str], list[dict]]:
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ImportRefused('the CSV is not UTF-8 text') from exc
    try:
        reader = csv.DictReader(io.StringIO(text))
        header = [h.strip().lower() for h in (reader.fieldnames or [])]
        rows = [{(k or '').strip().lower(): (v or '').strip() for k, v in r.items() if k is not None} for r in reader]
    except csv.Error as exc:
        raise ImportRefused(f'the CSV is malformed ({exc})') from exc
    return header, rows


def legacy_kind(data: bytes, filename: str) -> str | None:
    """'RESULTS_CSV' or 'SAVED_HTML' when an upload is one of the two legacy results formats, else None. Reads the bytes
    only (no store), so the destination can be checked BEFORE any store is opened, created or upgraded."""
    suffix = PurePosixPath(str(filename).replace('\\', '/')).suffix.lower()
    if not data or len(data) > MAX_UPLOAD_BYTES or suffix not in ALLOWED_SUFFIXES:
        return None
    kind = sniff(data)
    if kind == 'zip':
        try:
            data, _inner = _single_member(data, PurePosixPath(str(filename).replace('\\', '/')).name or 'upload.zip')
        except ImportRefused:
            return None
        kind = sniff(data)
    if kind == 'html':
        return 'SAVED_HTML'
    if kind == 'text':
        try:
            header, _rows = _csv_table(data)
        except ImportRefused:
            return None
        if set(CSV_REQUIRED) <= set(header) and RESULTS_CSV_KEYS & set(header):
            return 'RESULTS_CSV'
    return None


def _result_date(value: str, what: str) -> str:
    try:
        day = date.fromisoformat((value or '').strip())
    except ValueError as exc:
        raise ImportRefused(f'{what} {value!r} is not a date (YYYY-MM-DD)') from exc
    if day > date.today():
        raise ImportRefused(f'{what} {day.isoformat()} is in the future: results cannot exist before the race is run')
    return day.isoformat()


def _surface(raw, record, flags):
    if not raw:
        return None
    norm = SURFACES.get(raw.strip().lower())
    if norm is None:
        flags.append({'record': record, 'field': 'surface', 'raw_value': raw, 'status': 'NEEDS_REVIEW',
                      'note': 'unrecognised surface (kept out of the record)'})
    return norm


def _check_programs(n: int, entries: list) -> None:
    seen = [e['program_number'] for e in entries if e['program_number']]
    doubled = sorted({p for p in seen if seen.count(p) > 1})
    if doubled:
        raise ImportRefused(f'race {n}: program number(s) {", ".join(doubled)} appear more than once, so the records would '
                            'be ambiguous. Nothing was extracted; correct the file and upload it again')


def _parse_results_csv(data: bytes, warnings: list) -> dict:
    """A licensed or approved results CSV (the older 'Results CSV' format): one track and date per file. Values are
    never inferred: a missing finish stays empty, a missing program number is flagged, conflicting finish values and
    races without exactly one winner are refused."""
    header, rows = _csv_table(data)
    if not rows or len(rows) > 400:
        raise ImportRefused('a results CSV needs 1 to 400 rows')
    combos = {(r['track'].upper(), r['race_date']) for r in rows}
    if len(combos) != 1:
        raise ImportRefused(f'one card per file: every row must have the same track and race_date (this file has '
                            f'{len(combos)} track/date combinations). Split it into one file per track and date')
    track, rdate = combos.pop()
    if not TRACK_RE.match(track):
        raise ImportRefused(f'track code {track!r} is not 2-4 letters/digits')
    rdate = _result_date(rdate, 'race_date')
    extra_cols = [h for h in header if h not in RESULTS_CSV_KNOWN and h not in CSV_REQUIRED]
    flags = [{'record': 'card', 'field': c, 'raw_value': None, 'status': 'INFO',
              'note': 'source-supplied value stored as unverified extra data (not a validated feature)'} for c in extra_cols]
    races: dict[int, dict] = {}
    for i, r in enumerate(rows, 2):
        def small(col, lo, hi):
            v = r.get(col, '')
            if not v:
                return None
            x = _int(v)
            if x is None or not lo <= x <= hi:
                raise ImportRefused(f'row {i}: {col} {v!r} is not a whole number {lo}-{hi}')
            return x
        n = small('race_number', 1, 20)
        if n is None:
            raise ImportRefused(f'row {i}: race_number is empty')
        horse = re.sub(r'\s+', ' ', r['horse']).strip()
        if not horse:
            raise ImportRefused(f'row {i}: horse is empty')
        finish, won, scratched = small('finish_position', 1, 30), small('won', 0, 1), small('scratched', 0, 1) or 0
        if won is not None and finish is not None and (won == 1) != (finish == 1):
            raise ImportRefused(f'row {i}: won {won} and finish_position {finish} disagree; nothing is guessed, so correct '
                                'the file and upload it again')
        if scratched and (finish is not None or won == 1):
            raise ImportRefused(f'row {i}: a scratched horse cannot have a finish')
        race = races.setdefault(n, {'race_number': n, 'distance_furlongs': None, 'distance_text': r.get('distance_furlongs') or None,
                                    'surface': None, 'race_type': r.get('race_class') or None, 'conditions': None,
                                    'purse_usd': None, 'post_time_raw': None, 'breed': None, 'entries': []})
        rec = f'race {n} / {horse}'
        dist = r.get('distance_furlongs', '')
        try:
            df = float(dist) if dist else None
        except ValueError:
            df = None
        if dist and (df is None or not 2 <= df <= 16):
            flags.append({'record': rec, 'field': 'distance_furlongs', 'raw_value': dist, 'status': 'UNKNOWN', 'note': 'not 2-16 furlongs'})
            df = None
        race['distance_furlongs'] = race['distance_furlongs'] if race['distance_furlongs'] is not None else df
        race['surface'] = race['surface'] or _surface(r.get('surface', ''), rec, flags)
        prog = r.get('program_number') or None
        if prog is None:
            flags.append({'record': rec, 'field': 'program_number', 'raw_value': None, 'status': 'UNKNOWN',
                          'note': 'no program number: this record is never matched to other files of the race'})
        result = None
        if not scratched:
            result = {'finish_position': finish if finish is not None else (1 if won == 1 else None), 'dead_heat': 0,
                      'dq_flag': 0, 'final_odds_raw': r.get('final_odds') or r.get('odds') or None, 'comment': None}
            if result['finish_position'] is None:
                flags.append({'record': rec, 'field': 'finish_position', 'raw_value': None, 'status': 'INFO',
                              'note': 'not given in the file: left empty, never inferred'})
        race['entries'].append(_entry(program_number=prog, post_position=_int(r.get('post_position')), horse_name=horse,
                                      weight_lbs=_int(r.get('weight')), jockey_name=r.get('jockey') or None,
                                      trainer_name=r.get('trainer') or None,
                                      scratch_indicator='NON_RUNNER' if scratched else None, result=result,
                                      extra={c: r.get(c) for c in extra_cols if r.get(c)}))
    bad = []
    for n, race in sorted(races.items()):
        _check_programs(n, race['entries'])
        starters = [e for e in race['entries'] if e['result'] is not None]
        if sum(1 for e in starters if e['result']['finish_position'] == 1) != 1 or len(starters) < 2:
            bad.append(str(n))
        places = [e['result']['finish_position'] for e in starters if (e['result']['finish_position'] or 0) > 1]
        for p in sorted({p for p in places if places.count(p) > 1}):
            flags.append({'record': f'race {n}', 'field': 'finish_position', 'raw_value': str(p), 'status': 'NEEDS_REVIEW',
                          'note': f'more than one horse finished {p} (a dead heat, or an error in the file)'})
    if bad:
        raise ImportRefused(f'race(s) {", ".join(bad)}: each race needs exactly one winner and at least two runners (a '
                            'dead heat for the win is not supported in this format). Nothing was extracted')
    warnings.extend(['a results CSV cannot prove it holds every race or runner, so the card is stored as PARTIAL',
                     'result labels are UNVERIFIED until checked against an independent source; saving never makes them '
                     'verified or training data'])
    return {'status': 'PREVIEWED', 'adapter': 'LEGACY_RESULTS_CSV_V1', 'provider': 'LICENSED_CSV', 'document_class': 'RESULT_CHART',
            'media_type': 'csv', 'track': track, 'race_date': rdate, 'completeness': 'PARTIAL',
            'races': [races[k] for k in sorted(races)], 'warnings': warnings, 'flags': flags}


def _legacy_html_parser():
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scrapers import horse_results
    return horse_results


HTML_DATE_REQUIRED = 'a saved results page needs its official race date'


def _parse_saved_html(data: bytes, warnings: list, race_date: str | None) -> dict:
    """A saved Oaklawn results page, read by the existing parser (scrapers/horse_results.parse_oaklawn_html) with
    BeautifulSoup's html.parser: nothing is fetched, no script runs, nothing is written by the parser. The official race
    date comes from explicit race-date markup or is entered by the reviewer. Races the parser cannot read are listed, never dropped
    silently; a page the parser would read unfaithfully is refused."""
    hr = _legacy_html_parser()
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(data, 'html.parser')
    headings = [h for h in soup.find_all(['h2', 'h3', 'h4']) if hr.RACE_RE.match(hr._selected_text(h))]
    if not headings:
        return _unsupported('SAVED_HTML', 'RESULT_CHART', 'html', 'This web page is not a saved Oaklawn results page in a '
                            'layout this import can read ("Race N" headings with a Win/Place/Show results table), so nothing '
                            'was extracted; the file is kept unchanged. Nothing is guessed.', warnings)
    dates = {tag.get('content') or tag.get('datetime') for tag in soup.select(
        'meta[name="race-date"][content], time[itemprop="startDate"][datetime]')}
    dates = {value for value in dates if re.fullmatch(r'\d{4}-\d{2}-\d{2}', value or '')}
    if len(dates) == 1 and race_date and race_date not in dates:
        raise ImportRefused('the entered race date differs from the date marked on the saved page')
    if not race_date and len(dates) != 1:
        raise ImportRefused(HTML_DATE_REQUIRED + ': enter the date printed on the page and upload it again')
    rdate = _result_date(race_date or next(iter(dates)), 'the race date')
    date_origin = 'entered by the reviewer at upload' if race_date else 'read from explicit date markup on the saved page'
    numbers = [int(hr.RACE_RE.match(hr._selected_text(h)).group(1)) for h in headings]
    doubled = sorted({n for n in numbers if numbers.count(n) > 1})
    if doubled:
        raise ImportRefused(f'the page shows race {", ".join(map(str, doubled))} more than once, so it cannot be read '
                            'unambiguously. Nothing was extracted')
    stderr = io.StringIO()                                 # the parser reports skipped races on stderr
    from contextlib import redirect_stderr
    with redirect_stderr(stderr):
        rows = hr.parse_oaklawn_html(data, rdate, 'saved results page (uploaded file)')
    by_race: dict[int, list] = {}
    for r in rows:
        by_race.setdefault(r.race_number, []).append(r)
    for heading, n in zip(headings, numbers):              # an "also ran" the parser would drop by its printed name
        if n not in by_race:
            continue
        printed = {r.horse.casefold(): r.program_number for r in by_race[n]}
        section = ''
        for node in hr._race_nodes(heading):
            if node.name in ('h4', 'h5'):
                title = hr._selected_text(node).casefold()
                section = 'also' if 'also rans' in title else 'other' if ('scratch' in title or 'winn' in title
                                                                         or 'connections' in title) else section
            if section != 'also' or node.name != 'li':
                continue
            m = hr.ALSO_RAN_RE.match(hr._selected_text(node))
            if m and m.group(2).casefold() in printed and printed[m.group(2).casefold()] != m.group(1):
                raise ImportRefused(f'race {n}: the "also ran" with number {m.group(1)} has the same printed name as '
                                    f'number {printed[m.group(2).casefold()]}; the page reader would drop one of them, so '
                                    'this page cannot be read faithfully. Nothing was extracted')
    if not by_race:
        raise ImportRefused('no race on this page shows a verifiable winner and at least two horses, so nothing can be '
                            'extracted (the page layout may differ). Nothing was saved')
    flags = [{'record': 'card', 'field': 'race_date', 'raw_value': rdate, 'status': 'INFO',
              'note': date_origin}]
    skipped = [n for n in numbers if n not in by_race]
    for n in skipped:
        flags.append({'record': f'race {n}', 'field': 'results', 'raw_value': None, 'status': 'UNKNOWN',
                      'note': 'not extracted: the page shows no single verifiable winner and two horses for this race'})
    races = []
    for n in sorted(by_race):
        rs = by_race[n]
        entries = [_entry(program_number=r.program_number, horse_name=r.horse, jockey_name=r.jockey, trainer_name=r.trainer,
                          result={'finish_position': r.finish_position, 'dead_heat': 0, 'dq_flag': 0, 'final_odds_raw': None,
                                  'comment': None}) for r in rs]
        _check_programs(n, entries)
        if any(r.finish_position is None for r in rs):
            flags.append({'record': f'race {n}', 'field': 'finish_position', 'raw_value': None, 'status': 'INFO',
                          'note': 'also-rans: finishing places are not printed on the page (left empty, never inferred)'})
        races.append({'race_number': n, 'distance_furlongs': rs[0].distance_furlongs, 'distance_text': None,
                      'surface': _surface(rs[0].surface or '', f'race {n}', flags), 'race_type': rs[0].race_class,
                      'conditions': None, 'purse_usd': None, 'post_time_raw': None, 'breed': None, 'entries': entries})
    if skipped:
        warnings.append(f'race(s) {", ".join(map(str, skipped))} on the page could not be read (no single verifiable winner '
                        'and two horses) and are NOT extracted; they are listed in the review flags')
    warnings.extend(['track OP: this reader handles saved Oaklawn Park results pages only',
                     f'the race date {rdate} was {date_origin}',
                     'places 1-3 are read from the Win/Place/Show table; a saved page cannot prove it holds every race or '
                     'runner, so the card is stored as PARTIAL',
                     'result labels are UNVERIFIED until checked against an independent source; saving never makes them '
                     'verified or training data'])
    return {'status': 'PREVIEWED', 'adapter': 'OAKLAWN_SAVED_HTML_V1', 'provider': 'OAKLAWN_SAVED_HTML',
            'document_class': 'RESULT_CHART', 'media_type': 'html', 'track': 'OP', 'race_date': rdate, 'completeness': 'PARTIAL',
            'races': races, 'warnings': warnings, 'flags': flags}


def counts(parsed: dict) -> dict:
    races = parsed.get('races') or []
    entries = [e for r in races for e in r['entries']]
    return {'races': len(races), 'horses': len(entries), 'pp_lines': sum(len(e['pp_lines']) for e in entries),
            'workouts': sum(len(e['workouts']) for e in entries), 'results': sum(1 for e in entries if e['result']),
            'flags': len(parsed.get('flags') or []), 'warnings': len(parsed.get('warnings') or [])}


# ---------------------------------------------------------------- corrections

def _validate_correction(field: str, value: str):
    value = (value or '').strip()
    if field == 'track':
        if not TRACK_RE.match(value.upper()):
            raise ImportRefused(f'track {value!r} must be 2-4 letters/digits')
        return value.upper()
    if field == 'race_date':
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ImportRefused(f'race date {value!r} must be YYYY-MM-DD') from exc
    if field in ('race_number', 'post_position', 'purse_usd'):
        v = _int(value) if value else None
        if value and v is None or (field == 'race_number' and not (v and 1 <= v <= 20)):
            raise ImportRefused(f'{field.replace("_", " ")} {value!r} is not a valid number')
        return v
    if field in ('distance_furlongs', 'weight_lbs'):
        if not value:
            return None
        try:
            v = float(value)
        except ValueError as exc:
            raise ImportRefused(f'{field.replace("_", " ")} {value!r} is not a number') from exc
        lo, hi = (2, 16) if field == 'distance_furlongs' else (80, 140)
        if not lo <= v <= hi:
            raise ImportRefused(f'{field.replace("_", " ")} {value!r} is outside {lo}-{hi}')
        return v
    if field == 'surface':
        if not value:
            return None
        norm = SURFACES.get(value.lower())
        if not norm:
            raise ImportRefused(f'surface {value!r} must be Dirt, Turf or Synthetic')
        return norm
    if field == 'morning_line':
        if value and not ML_RE.match(value):
            raise ImportRefused(f'morning line {value!r} must look like 5-2')
        return value or None
    if field == 'horse_name':
        if not value or len(value) > 60:
            raise ImportRefused('horse name must be 1-60 characters')
        return value
    if field == 'speed_figure':
        v = _int(value) if value else None
        if value and (v is None or not 0 <= v <= 150):
            raise ImportRefused(f'speed figure {value!r} must be a whole number 0-150, or empty for unknown')
        return v
    if field in ('past_race_number', 'official_finish'):
        v = _int(value) if value else None
        if value and (v is None or not 1 <= v <= 20):
            raise ImportRefused(f'{"past race number" if field == "past_race_number" else "finish"} {value!r} is not 1-20, '
                                'or empty for unknown')
        return v
    if field == 'past_track':
        if value and not re.fullmatch(r'[A-Za-z]{2,4}', value):
            raise ImportRefused(f'past track {value!r} must be 2-4 letters')
        return value or None
    if field == 'odds_raw':
        if value and not re.fullmatch(r'\*?\d{1,3}(\.\d{1,2})?e?', value):
            raise ImportRefused(f'odds {value!r} must look like 3.75 (a leading * marks the favourite)')
        return value or None
    return value[:80] or None


def apply_corrections(parsed: dict, form: dict) -> tuple[dict, list]:
    """Apply reviewed corrections. Form keys: race-<i>-<field>, entry-<i>-<j>-<field>, line-<i>-<j>-<k>-<field>,
    and line-<i>-<j>-<k>-remove / work-<i>-<j>-<k>-remove (value 1) to drop a misread running line or workout.
    Returns (new parse, flags). Only whitelisted fields; the original value is kept in a CORRECTED flag."""
    parsed = json.loads(json.dumps(parsed))
    flags, removals = [], []
    races = parsed['races']
    for key, raw in form.items():
        m = (re.fullmatch(r'(race)-(\d+)-(\w+)', key) or re.fullmatch(r'(entry)-(\d+)-(\d+)-(\w+)', key)
             or re.fullmatch(r'(line|work)-(\d+)-(\d+)-(\d+)-(\w+)', key))
        if not m:
            continue
        kind, idx, field = m.group(1), [int(x) for x in m.groups()[1:-1]], m.group(m.lastindex)
        if kind == 'race':
            i, = idx
            if field not in RACE_FIELDS or i >= len(races):
                continue
            target, rec = (parsed if field in ('track', 'race_date') else races[i]), f'race index {i}'
        else:
            i, j = idx[:2]
            if i >= len(races) or j >= len(races[i]['entries']):
                continue
            entry, rec = races[i]['entries'][j], f'race index {i} / entry {j}'
            if kind == 'entry':
                if field not in ENTRY_FIELDS:
                    continue
                target = entry
            else:
                items = entry['pp_lines' if kind == 'line' else 'workouts']
                k = idx[2]
                if k >= len(items):
                    continue
                rec += f' / {"line" if kind == "line" else "workout"} {k}'
                if field == 'remove':
                    if str(raw).strip() == '1':
                        removals.append((items, k, rec, key))
                    continue
                if kind != 'line' or field not in LINE_FIELDS:
                    continue
                target = items[k]
        old = target.get(field)
        shown = '' if old is None else (f'{old:g}' if isinstance(old, float) else str(old))
        if str(raw).strip() == shown:
            continue
        new = _validate_correction(field, raw)
        if field == 'past_date' and parsed.get('race_date') and new >= parsed['race_date']:
            raise ImportRefused(f'running-line date {new} is not before the card date {parsed["race_date"]}')
        target[field] = new
        flags.append({'record': rec, 'field': field, 'raw_value': None if old is None else str(old),
                      'new_value': None if new is None else str(new), 'status': 'CORRECTED', 'note': 'corrected in review',
                      'key': key})
    for items, k, rec, key in sorted(removals, key=lambda r: -r[1]):   # highest index first keeps the others valid
        gone = items.pop(k)
        label = gone.get('past_date') or gone.get('work_date')
        flags.append({'record': rec, 'field': 'removed', 'raw_value': f'{label} {gone.get("past_track") or gone.get("work_track") or ""}'.strip(),
                      'new_value': None, 'status': 'CORRECTED', 'note': 'removed in review as misread', 'key': key})
    return parsed, flags


# ---------------------------------------------------------------- store

class ImportStore:
    """The development import database. All writes are transactional; nothing is ever updated in place
    except a job's status."""

    def __init__(self, directory: Path | None = None):
        self.dir = Path(directory or dev_dir())
        self.path = self.dir / DB_NAME
        self._guard()

    def _guard(self):
        resolved = self.dir.resolve()
        data_dir = (PROJECT_ROOT / 'data').resolve()
        if not PRODUCTION_WRITES_APPROVED and (resolved == data_dir or data_dir in resolved.parents):
            raise ImportRefused('the development import database may not be placed in the project data/ folder; '
                                'production import writes are not approved')

    def connect(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute('PRAGMA foreign_keys = ON')
            conn.executescript(SCHEMA)
            conn.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', '1'), ('purpose', 'DEVELOPMENT import database')")
            migrate(conn)                     # one transaction: an interrupted upgrade leaves the previous version intact
        except BaseException:
            conn.close()                      # F1: never leave the file open (and locked on Windows) after a failure
            raise
        return conn

    def exists(self) -> bool:
        return self.path.is_file()

    def _read(self):
        """A read-only connection for page rendering and search (S2): it never creates, upgrades or writes the store.
        None when the store does not exist. A store older than v3 is opened the previous way (upgraded), as before."""
        if not self.exists():
            return None
        conn = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA query_only = ON')
        try:
            version = int(conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])
        except (sqlite3.Error, TypeError, ValueError):
            version = 0
        if version < 3:
            conn.close()
            return self.connect()
        return conn

    @contextmanager
    def reading(self):
        conn = self._read()
        try:
            yield conn
        finally:
            if conn is not None:
                conn.close()

    def schema_version(self) -> int | None:
        with self.reading() as conn:
            return None if conn is None else int(conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])

    def corrections_available(self) -> tuple[bool, str]:
        """Corrections are written only to an EXISTING development store already at schema v4. They never create
        the store, upgrade it, or go anywhere else (S2)."""
        version = self.schema_version()
        if version is None:
            return False, 'No development import database exists on this PC, so there is nothing to correct.'
        if version < SCHEMA_VERSION:
            return False, (f'The development import database is at schema v{version}; corrections need v{SCHEMA_VERSION}. '
                           'It is upgraded the next time you import a racing form.')
        return True, ''

    # -- preview
    def legacy_destination(self) -> tuple[bool, str]:
        """Phase 2D S4, read only: may legacy results files (results CSV, saved results page) be saved here? Only into
        an EXISTING store, outside the project, marked as the DEVELOPMENT import database and already at the current
        schema. This check never creates, opens for writing or upgrades anything."""
        root, resolved = PROJECT_ROOT.resolve(), self.dir.resolve()
        if resolved == root or root in resolved.parents:
            return False, 'the development import store may not be inside the project folder'
        if not self.exists():
            return False, (f'no development import store exists at {self.dir}. Results CSVs and saved results pages are '
                           f'saved only into an existing development store at schema v{SCHEMA_VERSION}; this page never '
                           'creates or upgrades one, and creating it needs your separate authorization')
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)) as conn:
                meta = dict(conn.execute('SELECT key, value FROM meta').fetchall())
        except sqlite3.Error as exc:
            return False, f'the development import store could not be read ({type(exc).__name__})'
        if meta.get('purpose') != 'DEVELOPMENT import database':
            return False, 'the store at this location is not marked as the DEVELOPMENT import database'
        version = _int(meta.get('schema_version')) or 0
        if version != SCHEMA_VERSION:
            return False, (f'the development import store is at schema v{version}; results CSVs and saved results pages '
                           f'need v{SCHEMA_VERSION}. Pages, previews and searches never upgrade it')
        return True, str(self.path)

    def _require_legacy_destination(self) -> None:
        ok, why = self.legacy_destination()
        if not ok:
            raise DestinationUnavailable(why + '. Nothing was saved or created.')

    def preview(self, data: bytes, filename: str, progress=None, *, race_date: str | None = None,
                parser=None) -> dict:
        if legacy_kind(data, filename):                    # S4: checked BEFORE any store is opened (never created)
            self._require_legacy_destination()
        race_date = (race_date or '').strip()[:10] or None
        sha = hashlib.sha256(data).hexdigest()
        name = PurePosixPath(str(filename).replace('\\', '/')).name[:200] or 'upload'
        with closing(self.connect()) as conn:
            saved = conn.execute("SELECT job_id FROM import_jobs WHERE file_sha256 = ? AND status = 'SAVED'", (sha,)).fetchone()
            if saved:
                return self._job_row(conn, self._insert_job(conn, sha, name, {'status': 'DUPLICATE', 'adapter': None,
                    'provider': 'DUPLICATE', 'document_class': 'UNKNOWN', 'media_type': sniff(data)},
                    f'This exact file was already imported (job {saved[0]}); nothing new to save.', store=False, data=data))
            try:
                # the date is passed only when entered, so the established call stays unchanged for every other file
                parsed = (parser or detect_and_parse)(
                    data, name, progress, **({'race_date': race_date} if race_date else {}))
            except Exception as exc:                             # refused input, or an extractor failure on this file
                message = str(exc) if isinstance(exc, ImportRefused) else (
                    f'the extractor failed on this file ({type(exc).__name__}); nothing was extracted')
                parsed = {'status': 'REJECTED', 'adapter': None, 'provider': 'UNKNOWN', 'document_class': 'UNKNOWN',
                          'media_type': sniff(data) if data else 'empty'}
                return self._job_row(conn, self._insert_job(conn, sha, name, parsed, message, store=False, data=data))
            if parsed['status'] == 'PREVIEWED':
                parsed['warnings'].extend(self._slot_warnings(conn, parsed))
            return self._job_row(conn, self._insert_job(conn, sha, name, parsed, parsed.get('message'), store=True, data=data))

    @staticmethod
    def _slot_warnings(conn, parsed) -> list[str]:
        """Races in this upload that are already saved from a DIFFERENT file (another scan or format of the same
        form). Nothing is merged: saving links matching entries and records differing values."""
        out = []
        by_number = {}
        for number, job, kind, provider in conn.execute(
                'SELECT DISTINCT r.race_number, c.job_id, c.document_class, c.provider FROM races r JOIN cards c '
                'ON c.card_id = r.card_id WHERE r.track = ? AND r.race_date = ? ORDER BY c.job_id',
                (parsed['track'], parsed['race_date'])):
            by_number.setdefault(number, []).append(f'job {job} ({provider} {kind.replace("_", " ").lower()})')
        for race in parsed['races']:
            if race['race_number'] in by_number:
                jobs = ', '.join(by_number[race['race_number']])
                out.append(f'possible duplicate: race {race["race_number"]} at {parsed["track"]} on {parsed["race_date"]} is '
                           f'already saved from {jobs}. Saving keeps both records; matching entries are linked and '
                           'differing values are recorded as conflicts, never overwritten.')
        return out

    def _insert_job(self, conn, sha, name, parsed, message, *, store: bool, data: bytes) -> int:
        conn.execute('BEGIN IMMEDIATE')
        try:
            if store and data:
                ext = {'pdf': '.pdf', 'png': '.png', 'jpeg': '.jpg', 'xml': '.xml', 'text': '.csv', 'html': '.html'}.get(parsed['media_type'], '.bin')
                stored = self.dir / 'sources' / f'{sha}{ext}'
                if not stored.exists():
                    stored.parent.mkdir(parents=True, exist_ok=True)
                    tmp = stored.with_suffix(stored.suffix + '.part')
                    tmp.write_bytes(data)
                    tmp.replace(stored)
                conn.execute('INSERT OR IGNORE INTO source_files VALUES (?,?,?,?,?,?,?,?)',
                             (sha, name, len(data), parsed['media_type'], parsed['provider'], parsed['document_class'],
                              str(stored.relative_to(self.dir)).replace('\\', '/'), now()))
            elif not conn.execute('SELECT 1 FROM source_files WHERE file_sha256 = ?', (sha,)).fetchone():
                conn.execute('INSERT INTO source_files VALUES (?,?,?,?,?,?,?,?)',
                             (sha, name, len(data), parsed['media_type'], parsed['provider'], parsed['document_class'],
                              '(not stored)', now()))
            body = {key: parsed[key] for key in ('track', 'race_date', 'completeness', 'races', 'flags', 'parser_layout')
                    if key in parsed}
            if parsed['status'] == 'PREVIEWED' and parsed['document_class'] == 'PRE_RACE_CARD':
                from academic_use import DECLARATION_ID, OWNER_DECLARATION

                body['academic_use'] = {'declaration_id': DECLARATION_ID, **OWNER_DECLARATION}
            cur = conn.execute('INSERT INTO import_jobs (file_sha256, original_name, adapter, provider, document_class, status, '
                               'created_utc, parsed_json, counts_json, warnings_json, message) VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                               (sha, name, parsed.get('adapter'), parsed['provider'], parsed['document_class'], parsed['status'],
                                now(), json.dumps(body) if body else None, json.dumps(counts(parsed)) if body else None,
                                json.dumps(parsed.get('warnings') or []), message))
            conn.execute('COMMIT')
            return cur.lastrowid
        except Exception:
            conn.execute('ROLLBACK')
            raise

    # -- read
    def _job_row(self, conn, job_id: int) -> dict:
        row = conn.execute('SELECT * FROM import_jobs WHERE job_id = ?', (job_id,)).fetchone()
        if row is None:
            raise ImportRefused(f'import job {job_id} does not exist')
        job = dict(row)
        job['parsed'] = json.loads(job['parsed_json']) if job['parsed_json'] else None
        job['counts'] = json.loads(job['counts_json']) if job['counts_json'] else {}
        job['warnings'] = json.loads(job['warnings_json'] or '[]')
        job['corrections'] = json.loads(job['corrections_json'] or '[]')
        return job

    def job(self, job_id: int) -> dict:
        with self.reading() as conn:
            if conn is None:
                raise ImportRefused(f'import job {job_id} does not exist')
            return self._job_row(conn, job_id)

    def jobs(self, limit: int = 20) -> list[dict]:
        if not self.exists():
            return []
        with self.reading() as conn:
            kind = ", job_kind, corrects_job_id" if 'job_kind' in {r[1] for r in conn.execute('PRAGMA table_info(import_jobs)')} else ''
            return [{'job_kind': 'IMPORT', 'corrects_job_id': None} | dict(r) | {'counts': json.loads(r['counts_json'] or '{}')}
                    for r in conn.execute(
                'SELECT job_id, original_name, adapter, provider, document_class, status, created_utc, saved_utc, counts_json, '
                f'message{kind} FROM import_jobs ORDER BY job_id DESC LIMIT ?', (limit,))]

    def stats(self) -> dict:
        if not self.exists():
            return {'available': False, 'cards': 0, 'races': 0, 'entries': 0, 'pp_lines': 0, 'workouts': 0, 'results': 0}
        with self.reading() as conn:
            one = lambda sql: conn.execute(sql).fetchone()[0]
            return {'available': True, 'cards': one('SELECT COUNT(*) FROM cards'), 'races': one('SELECT COUNT(*) FROM races'),
                    'entries': one('SELECT COUNT(*) FROM entries'), 'pp_lines': one('SELECT COUNT(*) FROM pp_lines'),
                    'workouts': one('SELECT COUNT(*) FROM workouts'), 'results': one('SELECT COUNT(*) FROM results')}

    # -- background extraction (OCR): explicit uploads only; never started by anything else
    def queue(self, data: bytes, filename: str) -> dict:
        """Register an uploaded file for background extraction. Returns {'job': ...} when nothing needs doing
        (identical bytes already saved, or the upload is refused), else {'task': ..., 'existing': bool}. A file
        already queued or running joins that task instead of starting a second one (unique index)."""
        sha = hashlib.sha256(data).hexdigest()
        name = PurePosixPath(str(filename).replace('\\', '/')).name[:200] or 'upload'
        kind = sniff(data)
        with closing(self.connect()) as conn:
            if conn.execute("SELECT 1 FROM import_jobs WHERE file_sha256 = ? AND status = 'SAVED'", (sha,)).fetchone():
                return {'job': self.preview(data, filename)}                 # instant DUPLICATE job, no OCR
            active = conn.execute("SELECT task_id FROM extraction_tasks WHERE file_sha256 = ? AND status IN "
                                  "('QUEUED','RUNNING')", (sha,)).fetchone()
            if active:
                return {'task': self._task_row(conn, active[0]), 'existing': True}
            self._keep_original(sha, kind, data)
            try:
                task_id = conn.execute('INSERT INTO extraction_tasks (file_sha256, original_name, media_type, status, progress, '
                                       "created_utc) VALUES (?,?,?,'QUEUED','waiting to start',?)",
                                       (sha, name, kind, now())).lastrowid
            except sqlite3.IntegrityError:                               # another request queued it a moment ago
                active = conn.execute("SELECT task_id FROM extraction_tasks WHERE file_sha256 = ? AND status IN "
                                      "('QUEUED','RUNNING')", (sha,)).fetchone()
                return {'task': self._task_row(conn, active[0]), 'existing': True}
            return {'task': self._task_row(conn, task_id), 'existing': False}

    def _keep_original(self, sha: str, kind: str, data: bytes) -> Path:
        ext = {'pdf': '.pdf', 'png': '.png', 'jpeg': '.jpg', 'xml': '.xml', 'text': '.csv', 'html': '.html'}.get(kind, '.bin')
        stored = self.dir / 'sources' / f'{sha}{ext}'
        if not stored.exists():
            stored.parent.mkdir(parents=True, exist_ok=True)
            tmp = stored.with_suffix(stored.suffix + '.part')
            tmp.write_bytes(data)
            tmp.replace(stored)
        return stored

    def run_task(self, task_id: int) -> dict | None:
        """Claim a QUEUED task (atomically: a task runs once even if two runners try) and extract it with
        progress. Returns the task, or None when it was not QUEUED."""
        with closing(self.connect()) as conn:
            claimed = conn.execute("UPDATE extraction_tasks SET status = 'RUNNING', started_utc = ?, progress = 'starting' "
                                   "WHERE task_id = ? AND status = 'QUEUED'", (now(), task_id)).rowcount
            if claimed != 1:
                return None
            task = self._task_row(conn, task_id)

            def progress(stage, step=None, steps=None):
                conn.execute('UPDATE extraction_tasks SET progress = ?, step = ?, steps = ? WHERE task_id = ?',
                             (str(stage)[:120], step, steps, task_id))
            try:
                found = list((self.dir / 'sources').glob(f'{task["file_sha256"]}.*'))
                data = found[0].read_bytes() if found else b''
                if hashlib.sha256(data).hexdigest() != task['file_sha256']:
                    raise ImportRefused('the stored upload is missing or changed; upload the file again')
                job = self.preview(data, task['original_name'], progress=progress)
                conn.execute("UPDATE extraction_tasks SET status = 'DONE', job_id = ?, progress = 'done', finished_utc = ? "
                             "WHERE task_id = ?", (job['job_id'], now(), task_id))
            except Exception as exc:
                conn.execute("UPDATE extraction_tasks SET status = 'FAILED', message = ?, finished_utc = ? WHERE task_id = ?",
                             (f'{type(exc).__name__}: {exc}'[:500], now(), task_id))
            return self._task_row(conn, task_id)

    def mark_interrupted(self, task_id: int) -> None:
        """A QUEUED/RUNNING task that no worker in this process holds (the Studio restarted): it is NOT resumed
        automatically; the user may retry it."""
        with closing(self.connect()) as conn:
            conn.execute("UPDATE extraction_tasks SET status = 'INTERRUPTED', message = 'the Studio stopped before this file "
                         "was read; press Retry to read it again', finished_utc = ? WHERE task_id = ? AND status IN "
                         "('QUEUED','RUNNING')", (now(), task_id))

    def requeue(self, task_id: int) -> dict:
        """Explicit retry of an INTERRUPTED or FAILED task. Refused while the same file has an active task."""
        with closing(self.connect()) as conn:
            try:
                n = conn.execute("UPDATE extraction_tasks SET status = 'QUEUED', progress = 'waiting to start', message = NULL, "
                                 "step = NULL, steps = NULL, started_utc = NULL, finished_utc = NULL WHERE task_id = ? AND "
                                 "status IN ('INTERRUPTED','FAILED')", (task_id,)).rowcount
            except sqlite3.IntegrityError as exc:
                raise ImportRefused('this file is already being read in another task') from exc
            if n != 1:
                raise ImportRefused(f'task {task_id} cannot be retried in its current state')
            return self._task_row(conn, task_id)

    def _task_row(self, conn, task_id: int) -> dict:
        row = conn.execute('SELECT * FROM extraction_tasks WHERE task_id = ?', (task_id,)).fetchone()
        if row is None:
            raise ImportRefused(f'extraction task {task_id} does not exist')
        return dict(row)

    def task(self, task_id: int) -> dict:
        with self.reading() as conn:
            if conn is None:
                raise ImportRefused(f'extraction task {task_id} does not exist')
            return self._task_row(conn, task_id)

    def tasks(self, limit: int = 10) -> list[dict]:
        if not self.exists():
            return []
        with self.reading() as conn:
            return [dict(r) for r in conn.execute('SELECT * FROM extraction_tasks ORDER BY task_id DESC LIMIT ?', (limit,))]

    # -- maintenance: backup and audit (read-only on the store)
    def backup(self, destination: Path) -> Path:
        """A consistent, verified copy of the store (SQLite online backup) into `destination`, never inside the project.

        Phase 2D F2: a backup never overwrites anything. The copy is written into a `.part` file created exclusively
        (O_EXCL), checked (integrity_check; same schema version as the store) and flushed to disk, and only then
        published under a name that cannot be reused: UTC time to the microsecond plus a sequence number, published by
        an operation that fails instead of replacing (a rename on Windows, a new hard link elsewhere). A taken name is
        skipped. On any failure nothing is published, only this call's own unpublished `.part` is removed, existing
        backups stay untouched, and ImportFailed is raised, so correct() and replace() stop before writing anything.
        The store is read through a read-only connection: a missing store is refused, never created."""
        destination = Path(destination)
        if PROJECT_ROOT.resolve() in [destination.resolve(), *destination.resolve().parents]:
            raise ImportRefused('backups of the import database may not be written inside the project folder')
        if not self.exists():
            raise ImportRefused('there is no import database to back up')
        destination.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        for seq in range(BACKUP_NAME_ATTEMPTS):
            final = destination / f'{self.path.stem}_{stamp}_{seq:03d}.sqlite3'
            part = final.with_name(final.name + '.part')
            if final.exists():
                continue
            try:                                          # exclusive reservation: no two callers share a name
                os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0)))
            except FileExistsError:
                continue
            try:
                self._write_verified_backup(part)
                _publish_without_overwrite(part, final)
            except FileExistsError:                       # the final name was taken meanwhile: try the next one
                _remove_own_part(part)
                continue
            except Exception as exc:
                _remove_own_part(part)
                raise ImportFailed(f'the pre-change backup could not be created and verified; nothing was published '
                                   f'and nothing was changed ({type(exc).__name__}: {exc})') from exc
            return final
        raise ImportFailed('no free backup name was found; nothing was written')

    @staticmethod
    def _content(conn) -> dict:
        """Every table's row count: the content fingerprint a backup must reproduce exactly."""
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                                             'ORDER BY name')]
        return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}

    def _write_verified_backup(self, part: Path) -> None:
        with self.reading() as src, closing(sqlite3.connect(part)) as dst:
            src.execute('BEGIN')                          # one read transaction: the copy and the fingerprint share
            expected = self._content(src)                 # a single snapshot (rollback journal, no WAL)
            version = src.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
            src.backup(dst)
            src.execute('COMMIT')
        check = sqlite3.connect(part.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            ok = check.execute('PRAGMA integrity_check').fetchone()[0]
            copied = check.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
            content = self._content(check)
        finally:
            check.close()
        if ok != 'ok' or copied != version or content != expected:
            raise ImportFailed(f'the backup copy failed verification (integrity {ok}; schema {copied} vs {version}; '
                               f'{"same" if content == expected else "different"} table contents)')
        with open(part, 'rb+') as fh:                     # on disk before it is published
            os.fsync(fh.fileno())

    def verify(self) -> dict:
        """Integrity and audit: SQLite integrity and foreign keys, schema version, append-only triggers present,
        stored originals matching their SHA-256, and every SAVED job's recorded counts matching its rows."""
        if not self.exists():
            return {'ok': True, 'empty': True}
        with closing(self.connect()) as conn:
            one = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
            out = {'integrity': one('PRAGMA integrity_check'),
                   'foreign_key_violations': len(conn.execute('PRAGMA foreign_key_check').fetchall()),
                   'schema_version': int(one("SELECT value FROM meta WHERE key = 'schema_version'")),
                   'append_only_triggers': one("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name LIKE "
                                               "'%append_only%'"), 'count_mismatches': [], 'original_mismatches': []}
            for job in conn.execute("SELECT job_id, counts_json FROM import_jobs WHERE status = 'SAVED'"):
                want = json.loads(job['counts_json'] or '{}')
                have = {'races': one('SELECT COUNT(*) FROM races r JOIN cards c ON c.card_id = r.card_id WHERE c.job_id = ?', job[0]),
                        'horses': one('SELECT COUNT(*) FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c '
                                      'ON c.card_id = r.card_id WHERE c.job_id = ?', job[0])}
                if any(want.get(k) != v for k, v in have.items()):
                    out['count_mismatches'].append(job[0])
            # v4 lineage invariants: supersessions only from SAVED corrections; a corrected race's entries all moved
            # with it; at most one current entry per race slot, document class and program number across files
            out['lineage_problems'] = [f'unsaved correction {r[0]}' for r in conn.execute(
                "SELECT DISTINCT k.correction_id FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id "
                "JOIN import_jobs j ON j.job_id = k.job_id WHERE j.status <> 'SAVED'")]
            out['lineage_problems'] += [f'entry {r[0]} left behind by its corrected race' for r in conn.execute(
                "SELECT e.entry_id FROM entries e JOIN supersessions s ON s.record_type = 'race' AND s.old_id = e.race_id "
                "AND s.kind = 'CORRECTED' WHERE NOT EXISTS (SELECT 1 FROM supersessions t WHERE t.record_type = 'entry' "
                "AND t.old_id = e.entry_id)")]
            out['lineage_problems'] += [f'{r[0]}:{r[1]}:{r[2]} {r[3]} program {r[4]}: {r[5]} current entries' for r in conn.execute(
                "SELECT r.track, r.race_date, r.race_number, c.document_class, e.program_number, COUNT(DISTINCT c.card_id) "
                "FROM current_entries ce JOIN entries e ON e.entry_id = ce.entry_id JOIN races r ON r.race_id = e.race_id "
                "JOIN cards c ON c.card_id = r.card_id WHERE e.program_number IS NOT NULL "
                "GROUP BY r.track, r.race_date, r.race_number, c.document_class, e.program_number HAVING COUNT(DISTINCT c.card_id) > 1")]
            for sha, path in conn.execute("SELECT file_sha256, stored_path FROM source_files WHERE stored_path LIKE 'sources/%'"):
                p = self.dir / path
                if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                    out['original_mismatches'].append(sha[:12])
        out['ok'] = (out['integrity'] == 'ok' and not out['foreign_key_violations'] and out['schema_version'] == SCHEMA_VERSION
                     and out['append_only_triggers'] == 2 * len(V3_APPEND_ONLY_TABLES + (V4_APPEND_ONLY_TABLES if out['schema_version'] >= 4 else ())
                                                                 + (V5_APPEND_ONLY_TABLES if out['schema_version'] >= 5 else ()))
                     and not out['count_mismatches']
                     and not out['original_mismatches'] and not out['lineage_problems'])
        return out

    def current_entry_ids(self, as_of: str | None = None) -> set[int]:
        """Read only: the entries current now, or as known strictly before `as_of` (see current_entries_sql)."""
        if not self.exists():
            return set()
        with self.reading() as conn:
            if not has_v4(conn):                      # a v3 store has no corrections: the old rule is exact
                return {r[0] for r in conn.execute('SELECT entry_id FROM entries WHERE duplicate_of IS NULL')}
            return current_entry_ids(conn, as_of)

    def lineage(self, entry_id: int) -> list[dict]:
        """Read only: every version of one runner record (its root and each correction), oldest first, with the
        supersession that replaced it (kind, correction, reviewer, reason, time) or None while it is current."""
        if not self.exists():
            return []
        with self.reading() as conn:
            return self._lineage(conn, entry_id)

    @staticmethod
    def _lineage(conn, entry_id: int) -> list[dict]:
        if not has_v4(conn):                           # v3: every record is its only version
            row = conn.execute('SELECT e.entry_id, e.horse_name, e.identity_key, c.job_id, c.file_sha256 FROM entries e '
                               'JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                               'WHERE e.entry_id = ?', (entry_id,)).fetchone()
            return [dict(row) | {'current': True, 'superseded_by': None}] if row else []
        if True:
            root = conn.execute('SELECT COALESCE(lineage_root_id, entry_id) FROM entries WHERE entry_id = ?', (entry_id,)).fetchone()
            if root is None:
                return []
            current = current_entry_ids(conn)
            out = []
            for e in conn.execute('SELECT e.entry_id, e.horse_name, e.identity_key, c.job_id, c.file_sha256 FROM entries e '
                                  'JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                                  'WHERE COALESCE(e.lineage_root_id, e.entry_id) = ? ORDER BY e.entry_id', (root[0],)):
                s = conn.execute("SELECT s.kind, s.new_id, s.created_utc, k.correction_id, k.reviewer, k.reason FROM supersessions s "
                                 "JOIN corrections k ON k.correction_id = s.correction_id WHERE s.record_type = 'entry' "
                                 'AND s.old_id = ?', (e['entry_id'],)).fetchone()
                out.append(dict(e) | {'current': e['entry_id'] in current, 'superseded_by': dict(s) if s else None})
            return out

    def search_entries(self, query: str, limit: int = 25) -> list[dict]:
        """Imported entries whose printed name or registration ID matches. Each row is its own identity."""
        query = (query or '').strip()[:90]
        if not query or not self.exists():
            return []
        with self.reading() as conn:
            visible = 'e.entry_id IN (SELECT entry_id FROM current_entries)' if has_v4(conn) else 'e.duplicate_of IS NULL'
            return [dict(r) for r in conn.execute(
                'SELECT e.entry_id, e.horse_name, e.identity_key, e.identity_source, e.registration_id, r.track, r.race_date, '
                'r.race_number, c.document_class, c.provider FROM entries e JOIN races r ON r.race_id = e.race_id '
                f'JOIN cards c ON c.card_id = r.card_id WHERE {visible} AND '
                '(e.horse_name LIKE ? ESCAPE \'\\\' COLLATE NOCASE OR e.registration_id = ?) '
                'ORDER BY r.race_date DESC, r.race_number, e.horse_name LIMIT ?',
                ('%' + query.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%', query, limit))]

    def entry_detail(self, entry_id: int) -> dict | None:
        if not self.exists():
            return None
        with self.reading() as conn:
            e = conn.execute('SELECT e.*, r.race_key, r.track, r.race_date, r.race_number, r.distance_furlongs, r.distance_text, '
                             'r.surface, r.race_type, r.purse_usd, r.training_block_reasons, c.document_class, c.provider, '
                             'c.completeness, c.job_id, c.file_sha256, s.original_name FROM entries e '
                             'JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                             'JOIN source_files s ON s.file_sha256 = c.file_sha256 WHERE e.entry_id = ?', (entry_id,)).fetchone()
            if e is None:
                return None
            out = dict(e)
            out['extra'] = json.loads(out.pop('extra_json') or '{}')
            out['training_block_reasons'] = json.loads(out['training_block_reasons'])
            out['pp_lines'] = [dict(r) for r in conn.execute('SELECT * FROM pp_lines WHERE entry_id = ? ORDER BY past_date DESC', (entry_id,))]
            out['workouts'] = [dict(r) for r in conn.execute('SELECT * FROM workouts WHERE entry_id = ? ORDER BY work_date DESC', (entry_id,))]
            res = conn.execute('SELECT * FROM results WHERE entry_id = ?', (entry_id,)).fetchone()
            out['result'] = dict(res) if res else None
            out['conflicts'] = [dict(r) for r in conn.execute(
                'SELECT * FROM conflicts WHERE entry_id = ? OR other_entry_id = ?', (entry_id, entry_id))]
            out['duplicates'] = [r[0] for r in conn.execute('SELECT entry_id FROM entries WHERE duplicate_of = ?', (entry_id,))]
            out['race_extra'] = json.loads(conn.execute('SELECT extra_json FROM races WHERE race_id = ?',
                                                        (out['race_id'],)).fetchone()[0] or '{}')
            out['flags'] = [dict(r) for r in conn.execute(
                'SELECT record, field, raw_value, new_value, status, note, reviewer FROM field_flags WHERE entry_id = ? '
                'ORDER BY flag_id', (entry_id,))]
            out['links'] = [dict(r) for r in conn.execute(
                'SELECT l.link_type, l.basis, l.entry_id, l.other_entry_id, o.horse_name, r.track, r.race_date, r.race_number, '
                'c.document_class, c.provider FROM entry_links l JOIN entries o ON o.entry_id = CASE WHEN l.entry_id = ? '
                'THEN l.other_entry_id ELSE l.entry_id END JOIN races r ON r.race_id = o.race_id JOIN cards c '
                'ON c.card_id = r.card_id WHERE l.entry_id = ? OR l.other_entry_id = ?', (entry_id, entry_id, entry_id))]
            out['reviewer'] = conn.execute('SELECT reviewer FROM import_jobs WHERE job_id = ?', (out['job_id'],)).fetchone()[0]
            # S2: every version of this runner record; which one is current; the import it belongs to
            out['versions'] = self._lineage(conn, entry_id)
            out['current_entry_id'] = next((v['entry_id'] for v in out['versions'] if v['current']), None)
            job = conn.execute('SELECT * FROM import_jobs WHERE job_id = ?', (out['job_id'],)).fetchone()
            out['import_job_id'] = (job['corrects_job_id'] if 'job_kind' in job.keys() and job['job_kind'] == 'CORRECTION'
                                    else out['job_id'])
            return out

    # -- save
    def save(self, job_id: int, form: dict | None = None, reviewer: str | None = None) -> dict:
        """Persist a previewed job in ONE transaction. Idempotent per source file. Rolls back on any error.
        `reviewer` names the person who checked the preview; it is required for OCR-extracted forms."""
        reviewer = re.sub(r'\s+', ' ', reviewer or '').strip() or None
        if reviewer and (len(reviewer) > 60 or not reviewer.isprintable()):
            raise ImportRefused('the reviewer name must be 1-60 printable characters')
        with self.reading() as conn:                       # S4: read only, before anything is opened for writing
            peek = conn.execute('SELECT adapter, status FROM import_jobs WHERE job_id = ?', (job_id,)).fetchone() if conn else None
        if peek and peek[0] in LEGACY_ADAPTERS and peek[1] == 'PREVIEWED':
            self._require_legacy_destination()             # an existing v5 development store, never created or upgraded
            if not reviewer:
                raise ImportRefused('enter your name as reviewer: results files are saved only after a named person has '
                                    'checked the extracted values against the file')
            self.backup(self.dir / 'backups')              # F2: a verified pre-change copy, or nothing is written
        with closing(self.connect()) as conn:
            job = self._job_row(conn, job_id)
            if job['status'] == 'SAVED':
                return {'status': 'ALREADY_SAVED', 'job_id': job_id, 'message': 'This import was already saved.'}
            if job['status'] != 'PREVIEWED':
                raise ImportRefused(f'job {job_id} is {job["status"]} and cannot be saved')
            if job['adapter'] in OCR_ADAPTERS and not reviewer:
                raise ImportRefused('enter your name as reviewer: values read by OCR must be checked against the page '
                                    'by a named person before they are saved')
            done = conn.execute("SELECT job_id FROM import_jobs WHERE file_sha256 = ? AND status = 'SAVED'",
                                (job['file_sha256'],)).fetchone()
            if done:
                conn.execute("UPDATE import_jobs SET status = 'DUPLICATE', message = ? WHERE job_id = ?",
                             (f'already imported as job {done[0]}', job_id))
                return {'status': 'DUPLICATE', 'job_id': done[0], 'message': f'This file was already imported (job {done[0]}).'}
            parsed, corr_flags = apply_corrections(job['parsed'], form or {})
            parsed.update(provider=job['provider'], document_class=job['document_class'])
            for f in corr_flags:
                f['reviewer'] = reviewer
            try:
                conn.execute('BEGIN IMMEDIATE')
                written = self._write(conn, job_id, job['file_sha256'], parsed, corr_flags)
                body = {k: parsed[k] for k in ('track', 'race_date', 'completeness', 'races', 'flags')}
                body.update({k: parsed[k] for k in ('parser_layout', 'academic_use') if k in parsed})
                conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, parsed_json = ?, corrections_json = ?, "
                             "counts_json = ?, message = ?, reviewer = ? WHERE job_id = ?",   # originals kept in the flags
                             (now(), json.dumps(body), json.dumps(corr_flags), json.dumps(written),
                              'saved to the development import database', reviewer, job_id))
                conn.execute('COMMIT')
            except Exception as exc:
                conn.execute('ROLLBACK')
                conn.execute("UPDATE import_jobs SET status = 'FAILED', message = ? WHERE job_id = ?",
                             (f'save rolled back: {type(exc).__name__}: {exc}'[:500], job_id))
                raise ImportFailed(f'the save was rolled back, nothing was written ({type(exc).__name__}: {exc})') from exc
            open_flags = sum(1 for f in parsed.get('flags') or [] if f['status'] in ('NEEDS_REVIEW', 'UNKNOWN'))
            notes = [f'{open_flags} field(s) remain marked for review'] if open_flags else []
            notes += [f'{written[k]} {label}' for k, label in (('duplicates', 'entry(ies) linked as duplicates'),
                      ('conflicts', 'conflicting value(s) recorded'), ('possible_duplicates', 'possible duplicate(s) linked'))
                      if written[k]]
            return {'status': 'SAVED', 'job_id': job_id, 'counts': written,
                    'message': f'Saved {written["races"]} race(s), {written["horses"]} horse(s), {written["pp_lines"]} running '
                               f'line(s), {written["workouts"]} workout(s), {written["results"]} result(s).'
                               + (' ' + '; '.join(notes) + '.' if notes else '')}

    # -- post-save corrections (Phase 2D S2): a new, attributed version; the original is never changed
    @staticmethod
    def _current_version(conn, job_id: int) -> dict:
        """The current version of one SAVED import: its current races (the original races, or the latest correction's
        copies) with their current entries, in a stable order, and a token naming exactly these rows. A correction
        must quote the token it was based on; any later correction changes it (optimistic concurrency)."""
        job = conn.execute('SELECT * FROM import_jobs WHERE job_id = ?', (job_id,)).fetchone()
        if job is None:
            raise ImportRefused(f'import job {job_id} does not exist')
        kind = job['job_kind'] if 'job_kind' in job.keys() else 'IMPORT'
        if job['status'] != 'SAVED' or kind != 'IMPORT':
            raise ImportRefused(f'job {job_id} is not a saved import, so it cannot be corrected')
        v4 = has_v4(conn)
        applied = ("SELECT 1 FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id "
                   "JOIN import_jobs kj ON kj.job_id = k.job_id WHERE kj.status = 'SAVED'")
        if v4:
            races = conn.execute(
                "SELECT r.* FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id "
                "WHERE (j.job_id = ? OR (j.corrects_job_id = ? AND j.job_kind = 'CORRECTION' AND j.status = 'SAVED')) "
                f"AND NOT EXISTS ({applied} AND s.record_type = 'race' AND s.old_id = r.race_id) "
                'ORDER BY COALESCE(r.lineage_root_id, r.race_id)', (job_id, job_id)).fetchall()
        else:
            races = conn.execute('SELECT r.* FROM races r JOIN cards c ON c.card_id = r.card_id WHERE c.job_id = ? '
                                 'ORDER BY r.race_id', (job_id,)).fetchall()
        out = []
        for r in races:
            where = f" AND NOT EXISTS ({applied} AND s.record_type = 'entry' AND s.old_id = e.entry_id)" if v4 else ''
            order = 'COALESCE(e.lineage_root_id, e.entry_id)' if v4 else 'e.entry_id'
            entries = conn.execute(f'SELECT e.* FROM entries e WHERE e.race_id = ?{where} ORDER BY {order}', (r['race_id'],))
            out.append({'race': dict(r), 'entries': [dict(e) for e in entries]})
        token = hashlib.sha256(json.dumps([[r['race']['race_id'], [e['entry_id'] for e in r['entries']]] for r in out])
                               .encode('utf-8')).hexdigest()
        return {'job': dict(job), 'races': out, 'token': token, 'v4': v4}

    def current_version(self, job_id: int) -> dict:
        """Read only (never creates or upgrades the store)."""
        with self.reading() as conn:
            if conn is None:
                raise ImportRefused(f'import job {job_id} does not exist')
            return self._current_version(conn, job_id)

    @staticmethod
    def _diff(version: dict, form: dict) -> tuple[list[dict], dict]:
        """Validate submitted values (form keys race-I-FIELD and entry-I-J-FIELD, as on the review page) against the
        current version. Only correctable fields count; an absent key means unchanged. Returns (differences, values)."""
        diffs, values = [], {}
        for i, rv in enumerate(version['races']):
            r = rv['race']
            for field in CORRECTABLE_RACE_FIELDS:
                key = f'race-{i}-{field}'
                if key in form:
                    try:
                        new = _validate_correction(field, str(form[key]))
                    except ImportRefused as exc:
                        raise ImportRefused(f'race {r["race_number"]}: {exc}') from exc
                    if not _same(r[field], new):
                        values[(i, field)] = new
                        diffs.append({'key': key, 'record': f'race {r["race_number"]}', 'field': field,
                                      'old': r[field], 'new': new})
            for j, e in enumerate(rv['entries']):
                for field in CORRECTABLE_ENTRY_FIELDS:
                    key = f'entry-{i}-{j}-{field}'
                    if key in form:
                        try:
                            new = _validate_correction(field, str(form[key]))
                        except ImportRefused as exc:
                            raise ImportRefused(f'race {r["race_number"]}, {e["horse_name"]}: {exc}') from exc
                        if not _same(e[field], new):
                            values[(i, j, field)] = new
                            diffs.append({'key': key, 'record': f'race {r["race_number"]} · {e["horse_name"]}'
                                          f' (program {e["program_number"] or "?"})', 'field': field, 'old': e[field], 'new': new})
        return diffs, values

    def correction_preview(self, job_id: int, form: dict) -> dict:
        """Read only: the current version and the validated differences the form would make. Raises ImportRefused
        on an invalid value (nothing is written either way)."""
        version = self.current_version(job_id)
        diffs, _values = self._diff(version, form)
        return {'version': version, 'diffs': diffs}

    def duplicate_original(self, job_id: int) -> dict | None:
        with self.reading() as conn:
            row = conn.execute("""SELECT s.job_id, s.adapter FROM import_jobs d JOIN import_jobs s USING (file_sha256)
                WHERE d.job_id = ? AND d.status = 'DUPLICATE' AND s.status = 'SAVED'
                AND s.adapter = 'DRF_PP_PDF_TEXT' AND s.provider = 'DRF'""", (job_id,)).fetchone()
            return dict(row) if row else None

    def drf_reextraction(self, job_id: int) -> dict:
        from drf_reimport_v1 import changes

        job = self.job(job_id)
        if job['status'] != 'SAVED' or job['adapter'] != 'DRF_PP_PDF_TEXT' or job['provider'] != 'DRF':
            raise ImportRefused('re-extraction requires a saved DRF text PDF')
        ok, why = self.corrections_available()
        if not ok:
            raise ImportRefused(why)
        source = self.source_file(job_id)
        try:
            data = source[0].read_bytes() if source else b''
        except OSError as exc:
            raise ImportRefused('the original DRF PDF could not be read') from exc
        if hashlib.sha256(data).hexdigest() != job['file_sha256']:
            raise ImportRefused('the original DRF PDF is missing or changed')
        parsed = detect_and_parse(data, job['original_name'])
        if parsed['status'] != 'PREVIEWED' or parsed.get('parser_layout') != 'DRF_PADDOCK':
            raise ImportRefused('the original PDF could not be read with the positioned DRF layout')
        with self.reading() as conn:
            conn.execute('BEGIN')
            version = self._current_version(conn, job_id)
            diffs, races, entries, lines, workouts = changes(conn, version, parsed)
        token = hashlib.sha256(json.dumps([version['token'], diffs, races, entries, lines, workouts], sort_keys=True)
                               .encode('utf-8')).hexdigest()
        return dict(version=version, diffs=diffs, races=races, entries=entries, lines=lines, workouts=workouts, token=token)

    @staticmethod
    def _person(value: str, what: str, limit: int) -> str:
        value = re.sub(r'\s+', ' ', value or '').strip()
        if not 1 <= len(value) <= limit or not value.isprintable():
            raise ImportRefused(f'{what} must be 1-{limit} printable characters')
        return value

    def _correction_record(self, conn, job_id: int, doc_class: str, payload: dict) -> tuple[int, int, str]:
        """Inside an open transaction: store the correction manifest by SHA-256 (atomically), then its source_files
        row, CORRECTION job (PREVIEWED until the end) and corrections row. Returns (job, correction, sha)."""
        data = json.dumps(payload, sort_keys=True, indent=1, default=str).encode('utf-8')
        sha = hashlib.sha256(data).hexdigest()
        stored = self.dir / 'sources' / f'{sha}.json'
        if not stored.exists():
            stored.parent.mkdir(parents=True, exist_ok=True)
            tmp = stored.with_suffix('.json.part')
            tmp.write_bytes(data)
            tmp.replace(stored)
        created = payload['created_utc']
        conn.execute('INSERT INTO source_files VALUES (?,?,?,?,?,?,?,?)', (sha, f'correction_of_job_{job_id}.json', len(data),
                     'json', 'REVIEW_CORRECTION', doc_class, f'sources/{sha}.json', created))
        cj = conn.execute("INSERT INTO import_jobs (file_sha256, original_name, provider, document_class, status, created_utc, "
                          "job_kind, corrects_job_id) VALUES (?, ?, 'REVIEW_CORRECTION', ?, 'PREVIEWED', ?, 'CORRECTION', ?)",
                          (sha, f'correction_of_job_{job_id}.json', doc_class, created, job_id)).lastrowid
        kid = conn.execute('INSERT INTO corrections (job_id, corrects_job_id, manifest_sha256, reviewer, reason, created_utc) '
                           'VALUES (?,?,?,?,?,?)', (cj, job_id, sha, payload['reviewer'], payload['reason'], created)).lastrowid
        return cj, kid, sha

    def _conflict(self, conn, job_id: int) -> ImportConflict:
        last = conn.execute("SELECT k.reviewer, k.created_utc FROM corrections k JOIN import_jobs j ON j.job_id = k.job_id "
                            "WHERE k.corrects_job_id = ? AND j.status = 'SAVED' ORDER BY k.correction_id DESC LIMIT 1",
                            (job_id,)).fetchone()
        who = f' by {last[0]} at {last[1][:16].replace("T", " ")} UTC' if last else ''
        return ImportConflict(f'this import was corrected{who} after you opened it. Nothing was written: reload the current '
                              'version and apply your change again')

    def _require_original(self, job_id: int) -> None:
        """A correction is built only on intact provenance: the import's stored original must exist and still match
        its SHA-256. Otherwise nothing is written until the store is repaired (verify() reports it)."""
        with self.reading() as conn:
            row = conn.execute('SELECT s.stored_path, s.file_sha256 FROM import_jobs j JOIN source_files s '
                               'ON s.file_sha256 = j.file_sha256 WHERE j.job_id = ?', (job_id,)).fetchone()
        if row and str(row[0]).startswith('sources/'):
            path = self.dir / row[0]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row[1]:
                raise ImportRefused('the original file of this import is missing or changed, so it cannot be corrected '
                                    'until the store is repaired (verify() reports it)')

    def correct(self, job_id: int, form: dict, *, reviewer: str, reason: str, base_token: str,
                drf_token: str | None = None) -> dict:
        """Save a correction of a SAVED import as a new, attributed version (Phase 2D S2), in ONE transaction:
        a SHA-256 correction manifest, a CORRECTION job and card, new rows for every current race and entry (with
        children), append-only supersessions, CORRECTED flags (old and new value, reviewer), then the job is SAVED.
        The original rows and file are never changed. Refused (nothing written) when the store is not an existing
        v4 store, the reviewer or reason is missing, a value is invalid, nothing changed, or the version is stale."""
        reviewer = self._person(reviewer, 'the reviewer name', 60)
        reason = self._person(reason, 'the reason for the correction', 300)
        ok, why = self.corrections_available()
        if not ok:
            raise ImportRefused(why)
        self._require_original(job_id)
        preview = self.drf_reextraction(job_id) if drf_token is not None else self.correction_preview(job_id, form)
        if preview['version']['token'] != base_token:            # stale first: a repeated submission is a conflict
            with self.reading() as rc:
                raise self._conflict(rc, job_id)
        if drf_token is not None and preview['token'] != drf_token:
            raise ImportConflict('the re-extraction proposal changed; review it again')
        if not preview['diffs']:
            raise ImportRefused('nothing was changed: every submitted value equals the current version')
        self.backup(self.dir / 'backups')                      # pre-change copy, outside the project
        conn = self.connect()                                  # an existing v4 store: nothing is created or upgraded
        try:
            conn.execute('BEGIN IMMEDIATE')
            version = self._current_version(conn, job_id)      # re-read under the write lock
            if version['token'] != base_token:
                raise self._conflict(conn, job_id)
            if drf_token is not None:
                diffs, values = preview['diffs'], {}
            else:
                diffs, values = self._diff(version, form)
            job = version['job']
            created = now()
            cj, kid, sha = self._correction_record(conn, job_id, job['document_class'], {
                'schema': 'oaklawn.correction.v1', 'corrects_job_id': job_id, 'original_file_sha256': job['file_sha256'],
                'base_version': base_token, 'changes': diffs, 'reviewer': reviewer, 'reason': reason, 'created_utc': created})
            card = conn.execute('SELECT * FROM cards WHERE job_id = ?', (job_id,)).fetchone()
            card_id = conn.execute('INSERT INTO cards (job_id, file_sha256, provider, document_class, track, race_date, '
                                   'completeness) VALUES (?,?,?,?,?,?,?)', (cj, sha, 'REVIEW_CORRECTION', card['document_class'],
                                   card['track'], card['race_date'], card['completeness'])).lastrowid
            cols = lambda table, skip: [c[1] for c in conn.execute(f'PRAGMA table_info({table})') if c[1] not in skip]
            rcols = cols('races', ('race_id', 'card_id', 'lineage_root_id'))
            ecols = cols('entries', ('entry_id', 'race_id', 'lineage_root_id'))
            children = {t: (k, cols(t, (k, 'entry_id'))) for t, k in (('pp_lines', 'line_id'), ('workouts', 'workout_id'),
                                                                        ('results', 'result_id'))}
            counts = {'races': 0, 'horses': 0, 'pp_lines': 0, 'workouts': 0, 'results': 0, 'corrections': len(diffs)}
            new_entries = {}
            for i, rv in enumerate(version['races']):
                r = rv['race'] | {f: values[(i, f)] for f in CORRECTABLE_RACE_FIELDS if (i, f) in values}
                if drf_token is not None:
                    r.update(preview['races'].get(r['race_id'], {}))
                new_race = conn.execute(f'INSERT INTO races (card_id, lineage_root_id, {", ".join(rcols)}) VALUES '
                                        f'(?, ?, {", ".join("?" * len(rcols))})', (card_id, r['lineage_root_id'] or r['race_id'],
                                        *[r[c] for c in rcols])).lastrowid
                conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                             "VALUES ('race', ?, ?, 'CORRECTED', ?, ?)", (r['race_id'], new_race, kid, created))
                counts['races'] += 1
                for j, e in enumerate(rv['entries']):
                    ev = e | {f: values[(i, j, f)] for f in CORRECTABLE_ENTRY_FIELDS if (i, j, f) in values}
                    if drf_token is not None:
                        ev.update(preview['entries'].get(e['entry_id'], {}))
                    new_entry = conn.execute(f'INSERT INTO entries (race_id, lineage_root_id, {", ".join(ecols)}) VALUES '
                                             f'(?, ?, {", ".join("?" * len(ecols))})', (new_race, e['lineage_root_id'] or e['entry_id'],
                                             *[ev[c] for c in ecols])).lastrowid
                    for table, (_key, ccols) in children.items():
                        rows = [dict(row) for row in conn.execute(f'SELECT * FROM {table} WHERE entry_id = ?', (e['entry_id'],))]
                        if drf_token is not None and table == 'pp_lines':
                            for row in rows:
                                row.update(preview['lines'].get(row[_key], {}))
                        if drf_token is not None and table == 'workouts':
                            rows.extend(dict(work, known_as_of=r['race_date']) for work in
                                        preview['workouts'].get(e['entry_id'], []))
                        for row in rows:
                            conn.execute(f'INSERT INTO {table} (entry_id, {", ".join(ccols)}) VALUES (?, {", ".join("?" * len(ccols))})',
                                         (new_entry, *[row[c] for c in ccols]))
                            counts[table] += 1
                    conn.execute("INSERT INTO supersessions (record_type, old_id, new_id, kind, correction_id, created_utc) "
                                 "VALUES ('entry', ?, ?, 'CORRECTED', ?, ?)", (e['entry_id'], new_entry, kid, created))
                    new_entries[(i, j)] = new_entry
                    counts['horses'] += 1
            for d in diffs:
                m = re.match(r'entry-(\d+)-(\d+)-', d['key'])
                conn.execute('INSERT INTO field_flags (job_id, record, field, raw_value, new_value, status, note, reviewer, '
                             'field_key, entry_id) VALUES (?,?,?,?,?,?,?,?,?,?)',
                             (cj, d['record'], d['field'], None if d['old'] is None else str(d['old']),
                              None if d['new'] is None else str(d['new']), 'CORRECTED', f'post-save correction: {reason}'[:300],
                              reviewer, d['key'], new_entries.get((int(m.group(1)), int(m.group(2)))) if m else None))
            conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, counts_json = ?, corrections_json = ?, "
                         "message = ?, reviewer = ? WHERE job_id = ?",
                         (precise_now(), json.dumps(counts), json.dumps(diffs, default=str),
                          f'correction {kid} of job {job_id}: {len(diffs)} value(s) changed', reviewer, cj))
            conn.execute('COMMIT')
        except ImportRefused:
            conn.execute('ROLLBACK')
            raise
        except Exception as exc:
            conn.execute('ROLLBACK')
            raise ImportFailed(f'the correction was rolled back, nothing was written ({type(exc).__name__}: {exc})') from exc
        finally:
            conn.close()
        return {'status': 'SAVED', 'job_id': job_id, 'correction_job_id': cj, 'correction_id': kid, 'changes': len(diffs),
                'message': f'Correction saved as a new version: {len(diffs)} value(s) changed, reviewed by {reviewer}. '
                           'The original version is kept unchanged in the history.'}

    def replace(self, old_entry_id: int, new_entry_id: int, *, reviewer: str, reason: str) -> dict:
        """RETIRED by Phase 2D F1 (decision F1-2). A replacement linked two stored VERSIONS, so it failed once either
        file had been corrected (F1, F1b). A file choice is now recorded with select(); legacy links stay readable."""
        raise ImportRefused('replacing a record by another file is retired: record the choice with select() '
                            '(Show this file\'s record for this race), which works before or after corrections')

    # -- versioned slot selection (Phase 2D F1, schema v5)
    @staticmethod
    def _selection_state(conn, entry_id: int) -> dict:
        """Read only: the race slot of one record, the file record shown for it now, every file's record for it (each
        with its latest version), the slot's selection history, and a token naming exactly this state."""
        row = conn.execute(
            'SELECT root.entry_id AS root, root.program_number, root.registration_id, rr.track, rr.race_date, rr.race_number, '
            'rc.document_class, rc.file_sha256, rc.job_id, rj.job_kind, rj.status, sf.original_name FROM entries e '
            'JOIN entries root ON root.entry_id = COALESCE(e.lineage_root_id, e.entry_id) JOIN races rr ON rr.race_id = root.race_id '
            'JOIN cards rc ON rc.card_id = rr.card_id JOIN import_jobs rj ON rj.job_id = rc.job_id '
            'JOIN source_files sf ON sf.file_sha256 = rc.file_sha256 WHERE e.entry_id = ?', (entry_id,)).fetchone()
        if row is None:
            raise ImportRefused(f'both records must exist (record {entry_id} does not)')
        slot = {k: row[k] for k in ('track', 'race_date', 'race_number', 'document_class', 'program_number')}
        v5 = has_v5(conn)
        current = current_entry_ids(conn)
        applied = ("SELECT 1 FROM supersessions s JOIN corrections k ON k.correction_id = s.correction_id "
                   "JOIN import_jobs kj ON kj.job_id = k.job_id WHERE kj.status = 'SAVED'")

        def head(root):
            found = conn.execute(f'SELECT e.entry_id FROM entries e WHERE COALESCE(e.lineage_root_id, e.entry_id) = ? '
                                 f"AND NOT EXISTS ({applied} AND ((s.record_type = 'entry' AND s.old_id = e.entry_id) "
                                 "OR (s.record_type = 'race' AND s.old_id = e.race_id))) ORDER BY e.entry_id DESC LIMIT 1",
                                 (root,)).fetchone()
            return found[0] if found else None
        candidates = []
        if slot['program_number']:
            for c in conn.execute(
                    'SELECT root.entry_id AS root, root.registration_id, rc.file_sha256, rc.job_id, sf.original_name, rj.saved_utc '
                    'FROM entries root JOIN races rr ON rr.race_id = root.race_id JOIN cards rc ON rc.card_id = rr.card_id '
                    'JOIN import_jobs rj ON rj.job_id = rc.job_id JOIN source_files sf ON sf.file_sha256 = rc.file_sha256 '
                    "WHERE root.lineage_root_id IS NULL AND rj.job_kind = 'IMPORT' AND rj.status = 'SAVED' AND rr.track = ? "
                    'AND rr.race_date = ? AND rr.race_number = ? AND rc.document_class = ? AND root.program_number = ? '
                    'ORDER BY root.entry_id', (slot['track'], slot['race_date'], slot['race_number'], slot['document_class'],
                                               slot['program_number'])):
                h = head(c['root'])
                candidates.append({'root': c['root'], 'head': h, 'file_sha256': c['file_sha256'], 'job': c['job_id'],
                                   'original_name': c['original_name'], 'registration_id': c['registration_id'],
                                   'saved_utc': c['saved_utc'], 'shown': h in current if h else False})
        shown = next((c for c in candidates if c['shown']), None)
        this = next((c for c in candidates if c['root'] == row['root']), None)
        history, latest = [], None
        if v5 and slot['program_number']:
            history = [dict(r) for r in conn.execute(
                'SELECT l.selection_id, l.chosen_root_entry_id, l.replaces_root_entry_id, l.chosen_file_sha256, '
                'l.replaces_file_sha256, l.supersedes_selection_id, k.reviewer, k.reason, j.saved_utc FROM slot_selections l '
                'JOIN corrections k ON k.correction_id = l.correction_id JOIN import_jobs j ON j.job_id = k.job_id '
                "WHERE j.status = 'SAVED' AND l.track = ? AND l.race_date = ? AND l.race_number = ? AND l.document_class = ? "
                'AND l.program_number = ? ORDER BY l.selection_id', tuple(slot.values()))]
            latest = history[-1]['selection_id'] if history else None
        token = hashlib.sha256(json.dumps([latest, shown and shown['head'], this and this['head']]).encode('utf-8')).hexdigest()
        return {'v5': v5, 'slot': slot,
                'record': {'root': row['root'], 'file_sha256': row['file_sha256'], 'registration_id': row['registration_id']},
                'this': this, 'shown': shown, 'candidates': candidates, 'history': history,
                'latest_selection_id': latest, 'token': token, 'governed': bool(slot['program_number'])}

    def selection_state(self, entry_id: int) -> dict | None:
        """Read only (never creates or upgrades the store). None when there is no store, or a v3 store (no versions)."""
        with self.reading() as conn:
            if conn is None or not has_v4(conn):
                return None
            return self._selection_state(conn, entry_id)

    def selection_preview(self, shown_entry_id: int, chosen_entry_id: int, *, base_token: str) -> dict:
        """Read only: every check select() makes before writing (store version, slot, class, program, file, registration
        IDs, the record shown, the token, intact originals). Returns the state the reviewer confirms; writes nothing."""
        ok, why = self.corrections_available()
        if not ok:
            raise ImportRefused(why)
        state = self.selection_state(chosen_entry_id)
        self._check_selection(state, self.selection_state(shown_entry_id), shown_entry_id, base_token)
        self._require_original(state['this']['job'])
        self._require_original(state['shown']['job'])
        return state

    @staticmethod
    def _check_selection(state: dict, shown_state: dict, shown_entry_id: int, base_token: str | None) -> None:
        """Fixed rules for the two records first (file, race, class, program, registration IDs); then the token, so a
        state changed since the review is a conflict (409), never a refusal; then the rules on the current state.
        base_token None (page rendering) skips the token."""
        a, b, mine, given = state['slot'], shown_state['slot'], state['record'], shown_state['record']
        if mine['root'] != given['root']:
            if mine['file_sha256'] == given['file_sha256']:
                raise ImportRefused('the chosen record must be a saved record from a different imported file')
            if (a['track'], a['race_date'], a['race_number']) != (b['track'], b['race_date'], b['race_number']):
                raise ImportRefused('both records must be for the same race (track, date and race number)')
            if a['document_class'] != b['document_class']:
                raise ImportRefused('a pre-race card and a result chart are never chosen for each other')
            if a['program_number'] != b['program_number']:
                raise ImportRefused('both records must have the same program number (names are never used to match)')
            if mine['registration_id'] and given['registration_id'] and mine['registration_id'] != given['registration_id']:
                raise ImportRefused('different registration IDs are never combined')
        if base_token is not None and state['token'] != base_token:
            raise ImportStore._selection_conflict(state)
        if not state['v5']:
            raise ImportRefused('choosing a file per race slot needs a development store at schema v5')
        if not state['governed']:
            raise ImportRefused('this record has no program number, so it cannot be chosen for a race slot')
        this, shown = state['this'], state['shown']
        if this is None:
            raise ImportRefused('only a record saved from an imported file can be chosen')
        if shown is None:
            raise ImportRefused('no file record is shown for this race slot, so there is nothing to replace')
        if this['root'] == shown['root']:
            raise ImportRefused('this file\'s record is already the one shown for this race slot')
        if this['file_sha256'] == shown['file_sha256']:
            raise ImportRefused('both records come from the same file')
        if this['registration_id'] and shown['registration_id'] and this['registration_id'] != shown['registration_id']:
            raise ImportRefused('different registration IDs are never combined')
        if this['head'] is None:
            raise ImportRefused('the chosen record has no current version (it was retracted or replaced)')
        if shown['head'] != shown_entry_id:
            raise ImportConflict('the record shown for this race slot changed after you opened it. Nothing was written: '
                                 'reload and review again')

    @staticmethod
    def _selection_conflict(state: dict) -> ImportConflict:
        last = state['history'][-1] if state['history'] else None
        who = f' by {last["reviewer"]} at {str(last["saved_utc"])[:16].replace("T", " ")} UTC' if last else ''
        return ImportConflict(f'this race slot was changed{who} after you opened it. Nothing was written: reload the '
                              'current choice and review again')

    def select(self, shown_entry_id: int, chosen_entry_id: int, *, reviewer: str, reason: str, base_token: str) -> dict:
        """Phase 2D F1: a reviewer explicitly chooses which FILE's record is shown for one race slot, document class and
        program number, replacing the record shown now. The choice names the original record (lineage root) of each file,
        so it holds whichever file was saved or corrected first, and the shown version stays that file's latest
        correction. One transaction after a verified pre-change backup (F2): a SHA-256 manifest document, a CORRECTION
        job and correction record (attributed to the shown import), one append-only slot_selections row superseding the
        slot's latest selection. Nothing existing is changed. Never automatic, never by name."""
        reviewer = self._person(reviewer, 'the reviewer name', 60)
        reason = self._person(reason, 'the reason for the choice', 300)
        ok, why = self.corrections_available()
        if not ok:
            raise ImportRefused(why)
        state = self.selection_state(chosen_entry_id)
        self._check_selection(state, self.selection_state(shown_entry_id), shown_entry_id, base_token)
        self._require_original(state['this']['job'])
        self._require_original(state['shown']['job'])
        self.backup(self.dir / 'backups')                      # F2: verified pre-change copy, or nothing happens
        conn = self.connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            state = self._selection_state(conn, chosen_entry_id)   # re-read under the write lock
            self._check_selection(state, self._selection_state(conn, shown_entry_id), shown_entry_id, base_token)
            slot, this, shown = state['slot'], state['this'], state['shown']
            created = precise_now()
            change = {'slot': slot, 'chosen_root': this['root'], 'chosen_file_sha256': this['file_sha256'],
                      'chosen_head': this['head'], 'replaces_root': shown['root'], 'replaces_file_sha256': shown['file_sha256'],
                      'replaces_head': shown['head'], 'supersedes_selection_id': state['latest_selection_id']}
            cj, kid, _sha = self._correction_record(conn, shown['job'], slot['document_class'], {
                'schema': 'oaklawn.selection.v1', 'corrects_job_id': shown['job'], 'selection': change,
                'reviewer': reviewer, 'reason': reason, 'created_utc': created})
            conn.execute('INSERT INTO slot_selections (track, race_date, race_number, document_class, program_number, '
                         'chosen_root_entry_id, chosen_file_sha256, replaces_root_entry_id, replaces_file_sha256, '
                         'supersedes_selection_id, correction_id, created_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                         (slot['track'], slot['race_date'], slot['race_number'], slot['document_class'], slot['program_number'],
                          this['root'], this['file_sha256'], shown['root'], shown['file_sha256'],
                          state['latest_selection_id'], kid, created))
            conn.execute("UPDATE import_jobs SET status = 'SAVED', saved_utc = ?, counts_json = ?, corrections_json = ?, "
                         "message = ?, reviewer = ? WHERE job_id = ?",
                         (precise_now(), json.dumps({'races': 0, 'horses': 0}), json.dumps([change]),
                          f'slot selection: record {this["root"]} chosen over record {shown["root"]}', reviewer, cj))
            conn.execute('COMMIT')
        except ImportRefused:
            conn.execute('ROLLBACK')
            raise
        except sqlite3.IntegrityError as exc:
            conn.execute('ROLLBACK')
            if 'stale' in str(exc):
                raise ImportConflict('another reviewer chose a file for this race slot first. Nothing was written: '
                                     'reload and review again') from exc
            raise ImportRefused(f'the choice was refused: {exc}') from exc
        except Exception as exc:
            conn.execute('ROLLBACK')
            raise ImportFailed(f'the choice was rolled back, nothing was written ({type(exc).__name__}: {exc})') from exc
        finally:
            conn.close()
        return {'status': 'SAVED', 'correction_id': kid, 'correction_job_id': cj,
                'message': f'This race slot now shows the record from {this["original_name"]}, chosen by {reviewer}. '
                           'The earlier choice and every version stay in the history.'}

    def corrections_for(self, job_id: int) -> list[dict]:
        """Read only: the saved corrections of one import, oldest first, with their changes."""
        with self.reading() as conn:
            if conn is None or not has_v4(conn):
                return []
            # F1: a slot selection is recorded as a correction of the import whose record it replaced (kind SELECTION,
            # its message names both records; it changes no value, so it lists no field changes)
            kind = ("CASE WHEN EXISTS (SELECT 1 FROM slot_selections l WHERE l.correction_id = k.correction_id) "
                    "THEN 'SELECTION' ELSE 'CORRECTION' END" if has_v5(conn) else "'CORRECTION'")
            return [dict(r) | {'changes': [] if r['kind'] == 'SELECTION' else json.loads(r['corrections_json'] or '[]')}
                    for r in conn.execute(
                "SELECT k.correction_id, k.job_id AS correction_job_id, k.reviewer, k.reason, k.created_utc, k.manifest_sha256, "
                f"j.corrections_json, j.message, {kind} AS kind FROM corrections k JOIN import_jobs j ON j.job_id = k.job_id "
                "WHERE k.corrects_job_id = ? AND j.status = 'SAVED' ORDER BY k.correction_id", (job_id,))]

    # -- originals
    def source_file(self, job_id: int) -> tuple[Path, str] | None:
        """The stored original of a job (named by SHA-256 inside the store) and its media type, or None."""
        with self.reading() as conn:
            if conn is None:
                return None
            row = conn.execute('SELECT s.stored_path, s.media_type FROM import_jobs j JOIN source_files s '
                               'ON s.file_sha256 = j.file_sha256 WHERE j.job_id = ?', (job_id,)).fetchone()
        if row is None or not re.fullmatch(r'sources/[0-9a-f]{64}\.\w{2,4}', row[0] or ''):
            return None
        path = self.dir / row[0]
        return (path, row[1]) if path.is_file() else None

    def _write(self, conn, job_id, sha, parsed, corr_flags) -> dict:
        track, rdate = parsed['track'], parsed['race_date']
        card_id = conn.execute('INSERT INTO cards (job_id, file_sha256, provider, document_class, track, race_date, completeness) '
                               'VALUES (?,?,?,?,?,?,?)', (job_id, sha, parsed['provider'], parsed['document_class'], track, rdate,
                                                         parsed['completeness'])).lastrowid
        written = {'races': 0, 'horses': 0, 'pp_lines': 0, 'workouts': 0, 'results': 0, 'duplicates': 0, 'conflicts': 0,
                   'possible_duplicates': 0}
        entry_ids = {}
        for i, race in enumerate(parsed['races']):
            n = race['race_number']
            race_id = conn.execute(
                'INSERT INTO races (card_id, race_key, track, race_date, race_number, distance_furlongs, distance_text, surface, '
                'race_type, conditions, purse_usd, post_time_raw, breed, training_block_reasons, extra_json) '
                'VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (card_id, f'{track}:{rdate}:{n}', track, rdate, n, race['distance_furlongs'], race['distance_text'], race['surface'],
                 race['race_type'], race['conditions'], race['purse_usd'], race['post_time_raw'], race['breed'],
                 json.dumps(TRAINING_BLOCK_REASONS), json.dumps(race['extra']) if race.get('extra') else None)).lastrowid
            written['races'] += 1
            for k, e in enumerate(race['entries']):
                identity = (f'REG:{e["registration_id"]}' if e['registration_id']
                            else f'SRC:{sha[:12]}:{n}:{e["program_number"] or k + 1}')
                dup = self._existing_entry(conn, parsed['document_class'], track, rdate, n, e, card_id)
                entry_id = conn.execute(
                    'INSERT INTO entries (race_id, program_number, post_position, horse_name, identity_key, registration_id, '
                    'identity_source, foaling_year, sex, sire, dam, weight_lbs, morning_line, jockey_name, jockey_source_id, '
                    'trainer_name, trainer_source_id, equipment, medication, scratch_indicator, extra_json, duplicate_of) '
                    'VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (race_id, e['program_number'], e['post_position'], e['horse_name'], identity, e['registration_id'],
                     e['identity_source'], e['foaling_year'], e['sex'], e['sire'], e['dam'], e['weight_lbs'], e['morning_line'],
                     e['jockey_name'], e['jockey_source_id'], e['trainer_name'], e['trainer_source_id'], e['equipment'],
                     e['medication'], e['scratch_indicator'], json.dumps(e['extra']) if e['extra'] else None,
                     dup['entry_id'] if dup else None)).lastrowid
                entry_ids[(i, k)] = entry_id
                written['horses'] += 1
                for other_id, link_type, basis in self._name_links(conn, track, rdate, n, e, card_id, parsed['document_class'], dup):
                    conn.execute('INSERT INTO entry_links (entry_id, other_entry_id, link_type, basis, detected_utc) '
                                 'VALUES (?,?,?,?,?)', (entry_id, other_id, link_type, basis, now()))
                    written['possible_duplicates'] += link_type == 'POSSIBLE_DUPLICATE'
                if dup:
                    written['duplicates'] += 1
                    for f in ('horse_name', 'jockey_name', 'trainer_name', 'post_position', 'weight_lbs', 'morning_line'):
                        if dup[f] is not None and e[f] is not None and str(dup[f]) != str(e[f]):
                            conn.execute('INSERT INTO conflicts (entry_id, other_entry_id, field, value, other_value, detected_utc) '
                                         'VALUES (?,?,?,?,?,?)', (entry_id, dup['entry_id'], f, str(e[f]), str(dup[f]), now()))
                            written['conflicts'] += 1
                    mine = (e['result'] or {}).get('finish_position')  # S4: two result files disagreeing on a finish
                    theirs = conn.execute('SELECT finish_position FROM results WHERE entry_id = ?', (dup['entry_id'],)).fetchone()
                    if mine is not None and theirs and theirs[0] is not None and theirs[0] != mine:
                        conn.execute('INSERT INTO conflicts (entry_id, other_entry_id, field, value, other_value, detected_utc) '
                                     'VALUES (?,?,?,?,?,?)', (entry_id, dup['entry_id'], 'finish_position', str(mine),
                                                              str(theirs[0]), now()))
                        written['conflicts'] += 1
                for ln in e['pp_lines']:
                    conn.execute('INSERT INTO pp_lines (entry_id, past_track, past_date, past_race_number, official_finish, '
                                 'speed_figure, class_rating, odds_raw, distance_text, surface, track_condition, comment, '
                                 'detail_json, known_as_of) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                 (entry_id, ln['past_track'], ln['past_date'], ln['past_race_number'], ln['official_finish'],
                                  ln['speed_figure'], ln['class_rating'], ln['odds_raw'], ln['distance_text'], ln['surface'],
                                  ln['track_condition'], ln['comment'], ln['detail_json'], rdate))
                    written['pp_lines'] += 1
                for w in e['workouts']:
                    conn.execute('INSERT INTO workouts (entry_id, work_track, work_date, distance_text, timing_raw, workout_type, '
                                 'ranking, known_as_of) VALUES (?,?,?,?,?,?,?,?)',
                                 (entry_id, w['work_track'], w['work_date'], w['distance_text'], w['timing_raw'],
                                  w['workout_type'], w['ranking'], rdate))
                    written['workouts'] += 1
                if e['result'] is not None:
                    if parsed['document_class'] != 'RESULT_CHART':
                        raise ImportRefused('a pre-race card cannot carry results')
                    r = e['result']
                    conn.execute('INSERT INTO results (entry_id, finish_position, dead_heat, dq_flag, final_odds_raw, comment) '
                                 'VALUES (?,?,?,?,?,?)', (entry_id, r['finish_position'], r['dead_heat'], r['dq_flag'],
                                                          r['final_odds_raw'], r['comment']))
                    written['results'] += 1
        for f in (parsed.get('flags') or []) + corr_flags:
            m = re.match(r'(?:entry|line|work)-(\d+)-(\d+)-', f.get('key') or '')
            conn.execute('INSERT INTO field_flags (job_id, record, field, raw_value, new_value, status, note, reviewer, field_key, '
                         'entry_id) VALUES (?,?,?,?,?,?,?,?,?,?)',
                         (job_id, f['record'], f['field'], f.get('raw_value'), f.get('new_value'), f['status'], f.get('note'),
                          f.get('reviewer'), f.get('key'), entry_ids.get((int(m.group(1)), int(m.group(2)))) if m else None))
        return written

    @staticmethod
    def _name_links(conn, track, rdate, n, e, card_id, document_class, dup):
        """Entries of the SAME race (track, date, number) saved from another file whose printed name matches,
        when no program number links them. Recorded as links for review: never hidden, merged or used as an
        identity (a horse name is not unique across races, but it is within one race)."""
        if dup is not None:
            return []
        key = re.sub(r"[^a-z0-9()]", '', (e['horse_name'] or '').lower())
        rows = conn.execute('SELECT e.entry_id, e.horse_name, e.program_number, c.document_class FROM entries e '
                            'JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id WHERE r.track = ? '
                            'AND r.race_date = ? AND r.race_number = ? AND c.card_id != ? '
                            f'AND {_current_predicate(conn)}',
                            (track, rdate, n, card_id)).fetchall()
        out = []
        for row in rows:
            if not key or re.sub(r"[^a-z0-9()]", '', (row['horse_name'] or '').lower()) != key:
                continue
            if row['document_class'] == document_class:
                if e['program_number'] and row['program_number']:
                    continue                                     # different program numbers: not the same entry
                out.append((row['entry_id'], 'POSSIBLE_DUPLICATE', 'same race and printed name; no shared program number'))
            else:
                out.append((row['entry_id'], 'SAME_RUNNER_OTHER_DOCUMENT',
                            f'same race and printed name in a {row["document_class"].replace("_", " ").lower()}'))
        return out

    @staticmethod
    def _existing_entry(conn, document_class, track, rdate, n, e, card_id):
        """The same race entry (same document class, track, date, race, program number) saved from ANOTHER file.
        This links two records of one race slot; it never joins horse identities."""
        if not e['program_number']:
            return None
        row = conn.execute('SELECT e.* FROM entries e JOIN races r ON r.race_id = e.race_id JOIN cards c ON c.card_id = r.card_id '
                           'WHERE c.document_class = ? AND r.track = ? AND r.race_date = ? AND r.race_number = ? '
                           f'AND e.program_number = ? AND c.card_id != ? AND {_current_predicate(conn)} '
                           'ORDER BY e.entry_id LIMIT 1',
                           (document_class, track, rdate, n, e['program_number'], card_id)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------- background extraction

def needs_background(data: bytes, filename: str) -> bool:
    """Uploads whose extraction runs OCR (images, PDFs without a text layer). They are read by WORKER so the
    browser is not held for a minute; everything else is extracted during the request as before."""
    if not data or len(data) > MAX_UPLOAD_BYTES or not ocr_available():
        return False
    kind = sniff(data)
    if kind in ('png', 'jpeg'):
        return True
    if kind == 'pdf':
        try:
            text, _pages = _pdf_text(data)
        except ImportRefused:
            return False
        return not text.strip()
    return False


class ExtractionWorker:
    """Reads queued uploads one at a time in a daemon thread, so OCR never runs twice at once and never blocks a
    request. It runs ONLY the tasks handed to it by submit(), i.e. a file the user just uploaded or a task the
    user asked to retry. It never scans the database for work, so nothing starts by itself (AUTORUN stays off),
    and a task cut short by a restart waits for the user's Retry."""

    def __init__(self):
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread = None
        self._active = set()

    def submit(self, directory, task_id: int) -> None:
        key = (str(Path(directory).resolve()), int(task_id))
        with self._lock:
            if key in self._active:
                return
            self._active.add(key)
            self._queue.put(key)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name='oaklawn-import-worker')
                self._thread.start()

    def is_active(self, directory, task_id: int) -> bool:
        with self._lock:
            return (str(Path(directory).resolve()), int(task_id)) in self._active

    def wait_idle(self, timeout: float = 600.0) -> bool:
        """For tests and shutdown: True once nothing is queued or running."""
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if not self._active:
                    return True
            time.sleep(0.05)
        return False

    def _run(self):
        while True:
            try:
                key = self._queue.get(timeout=2)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            try:
                ImportStore(Path(key[0])).run_task(key[1])
            except Exception:                                    # run_task records failures on the task itself
                pass
            finally:
                with self._lock:
                    self._active.discard(key)


WORKER = ExtractionWorker()
