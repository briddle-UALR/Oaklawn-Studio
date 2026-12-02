"""Read-only queries over Equibase history and the local import store."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import sys
from pathlib import Path
from track_registry import equibase_path, track_codes, track_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPORT_DB = PROJECT_ROOT / "data" / "horse_results.sqlite"
HISTORY_DB = PROJECT_ROOT / "data" / "race_history.sqlite3"
EQUIBASE_DB = equibase_path()
if str(PROJECT_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import unified_import_v1  # noqa: E402  (racing-form imports; development database outside data/)
IMPORT_DEV_DB = unified_import_v1.db_path()

# name -> (database, table or DERIVED join, label). Dict order is the order shown in Studio.
SOURCES = {
    "equibase": (EQUIBASE_DB, "equibase_results", "Equibase 2023 official charts"),
    "history": (HISTORY_DB, "race_results", "Training history"),
    "imported": (IMPORT_DB, "imported_horse_results", "Manual imports (CSV / saved page)"),
    "imports": (IMPORT_DEV_DB, "import_results", "Racing-form imports (development)"),
}
# "all" is not a database: it is one search over every source above (query_all_sources), shown first.
ALL_SOURCES = "all"
ALL_SOURCES_LABEL = "All sources (one search)"
DEFAULT_SOURCE = ALL_SOURCES
# Sources spread over several tables are read through a join at query time, so the
# database itself gets no views or new tables. Each join stays inside one database.
# Maps name -> (required tables, SELECT).
DERIVED = {
    "equibase_results": (("results_entries", "results_races"), '''SELECT r.race_date,
        r.track_code AS track, r.race_number, e.horse, e.finish_position,
        CASE WHEN e.finish_position = 1 THEN 1 ELSE 0 END AS won, e.program_number,
        e.post_position, e.jockey, e.trainer, r.distance_furlongs, r.surface,
        'EQUIBASE' AS source, e.runner_status, e.registration_id
        FROM results_entries e JOIN results_races r ON r.race_key = e.race_key'''),
    "import_results": (("entries", "races", "cards", "results"), unified_import_v1.SEARCH_SELECT),
}
# Phase 2D S2: a v4 import store (corrections possible) is searched by CURRENT version only; a store without the v4
# structures keeps the join above, which is identical while no correction exists. Reading never upgrades a store.
DERIVED_CURRENT = {"import_results": unified_import_v1.SEARCH_SELECT_CURRENT}
COMMON_FIELDS = ("race_date", "track", "race_number", "horse", "finish_position", "won",
                 "jockey", "trainer", "distance_furlongs", "surface", "source")


def open_readonly(path: Path):
    """The one read-only connection helper for Studio pages (data_access, horse_history).

    URI mode=ro prevents writes and never creates a missing file; query_only also refuses
    writes on the connection itself. Returns None when the database does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = 1")
    return conn


def table_exists(conn, table: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def table_columns(conn, table: str) -> set[str]:
    # table is an internal fixed name, not provided by the client.
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def relation(conn, table: str):
    """FROM-clause fragment for a source table or DERIVED join; None if not present."""
    if table in DERIVED:
        needed, select = DERIVED[table]
        if not all(table_exists(conn, name) for name in needed):
            return None
        if table in DERIVED_CURRENT and unified_import_v1.has_v4(conn):
            select = DERIVED_CURRENT[table]
        return f'({select}) AS "{table}"'
    return f'"{table}"' if table_exists(conn, table) else None


def relation_columns(conn, rel: str) -> set[str]:
    return {col[0] for col in conn.execute(f'SELECT * FROM {rel} LIMIT 0').description}


def _result_filters(filters, columns, *, source=None):
    where, params = [], []
    track = (filters.get('track') or '').strip()
    if track and 'track' in columns:
        codes = track_codes(track)
        if codes:
            where.append('"track" IN (' + ', '.join('?' for _ in codes) + ')')
            params.extend(codes)
        else:
            where.append('0')
    for key, col, op in (('exact_date', 'race_date', '='), ('race_date', 'race_date', '>='),
                         ('to_date', 'race_date', '<='), ('race_number', 'race_number', '=')):
        value = filters.get(key)
        if value and col in columns:
            where.append(f'"{col}" {op} ?')
            params.append(value)
    horse = (filters.get('horse') or '').strip()
    if horse and 'horse' in columns:
        where.append('"horse" LIKE ? ESCAPE \'\\\' COLLATE NOCASE')
        params.append('%' + horse.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%')
    document = filters.get('document_class')
    if document:
        if 'document_class' in columns:
            where.append('document_class = ?')
            params.append(document)
        elif document != ('RESULT_CHART' if source == 'equibase' else 'RESULT_RECORD'):
            where.append('0')
    result = filters.get('has_results')
    if result in ('yes', 'no') and 'finish_position' in columns:
        with_finish = 'finish_position IS NOT NULL'
        if 'won' in columns:
            with_finish = f'({with_finish} OR COALESCE(won, 0) = 1)'
        where.append(with_finish if result == 'yes' else f'NOT ({with_finish})')
    return where, params


def query_results(kind: str, filters: dict, *, limit=30, offset=0):
    if kind not in SOURCES:
        raise ValueError("Unknown result source")
    limit = max(1, min(250, int(limit)))
    offset = max(0, int(offset))
    db_path, table, _ = SOURCES[kind]
    conn = open_readonly(db_path)
    if conn is None:
        return [], 0
    try:
        rel = relation(conn, table)
        if rel is None:
            return [], 0
        cols = relation_columns(conn, rel)
        filters_sql, params = _result_filters(filters, cols, source=kind)
        where = (' WHERE ' + ' AND '.join(filters_sql)) if filters_sql else ''
        count = conn.execute(f'SELECT COUNT(*) FROM {rel}{where}', params).fetchone()[0]
        order = [f'"{x}" DESC' for x in ("race_date", "track", "race_number") if x in cols]
        if 'finish_position' in cols:
            order.append('"finish_position" IS NULL, "finish_position" ASC')
        rows = conn.execute(f'SELECT * FROM {rel}{where} ORDER BY {", ".join(order)} LIMIT ? OFFSET ?',
                            (*params, limit, offset)).fetchall()
        formatted = []
        for row in rows:
            raw = dict(row)
            formatted.append({key:raw.get(key) for key in COMMON_FIELDS} | {
                'program_number': raw.get('program_number'),
                'post_position': raw.get('post_position'),
                'runner_status': raw.get('runner_status'),
                'registration_id': raw.get('registration_id'),
            })
        return formatted, count
    finally:
        conn.close()


# ---- "All sources": one logical search over the separate, unchanged databases -------------------------
# Each source database is ATTACHed read-only to an in-memory connection; nothing is merged or written.
# Names are schema-qualified because tables such as horse_entry_links exist in more than one database.
# key -> (schema alias, source group, SELECT producing the unified columns)
UNIFIED_PARTS = {
    "equibase": ("eq", "A", '''SELECT r.race_date, r.track_code AS track, r.race_number, e.horse,
        CAST(e.program_number AS TEXT) AS program_number, e.post_position, e.finish_position, e.jockey, e.trainer,
        r.distance_furlongs, r.surface, e.runner_status,
        CASE WHEN l.status = 'LINKED' THEN e.registration_id END AS registration_id,
        'EQUIBASE' AS source, 'Official Equibase chart' AS verification, 1 AS priority, NULL AS import_entry_id, 'RESULT_CHART'
        FROM eq.results_entries e JOIN eq.results_races r ON r.race_key = e.race_key
        LEFT JOIN eq.horse_entry_links l ON l.source_table = 'results_entries' AND l.race_key = e.race_key
             AND l.entry_key = e.entry_key'''),
    "history": ("hist", "B", '''SELECT race_date, track, race_number, horse, CAST(program_number AS TEXT), post_position,
        finish_position, jockey, trainer, distance_furlongs, surface, 'STARTER', NULL,
        'HISTORY', 'Training history (reviewed import)', 2, NULL, 'RESULT_RECORD' FROM hist.race_results'''),
    "imports": ("imp", "C", '''SELECT r.race_date, r.track, r.race_number, e.horse_name, CAST(e.program_number AS TEXT),
        e.post_position, res.finish_position, e.jockey_name, e.trainer_name, r.distance_furlongs, r.surface,
        CASE WHEN e.scratch_indicator = 'NON_RUNNER' THEN 'NON_RUNNER' WHEN c.document_class = 'RESULT_CHART'
             THEN 'STARTER' ELSE 'CARD_ENTRY' END, NULL,
        'IMPORT', CASE WHEN c.document_class = 'RESULT_CHART' THEN 'Imported chart (unverified)'
             ELSE 'Imported pre-race card' END || ', ' || c.provider, 4, e.entry_id, c.document_class
        FROM imp.entries e JOIN imp.races r ON r.race_id = e.race_id JOIN imp.cards c ON c.card_id = r.card_id
        LEFT JOIN imp.results res ON res.entry_id = e.entry_id WHERE e.duplicate_of IS NULL'''),
    "imported": ("leg", "C", '''SELECT race_date, track, race_number, horse, CAST(program_number AS TEXT), post_position,
        finish_position, jockey, trainer, distance_furlongs, surface, 'STARTER', NULL,
        'LEGACY_IMPORT', 'Manual import (legacy)', 5, NULL, 'RESULT_RECORD' FROM leg.imported_horse_results'''),
}
# S2: the imports part on a v4 store shows current versions only (same columns, same order); v3 keeps the part above.
UNIFIED_IMPORTS_CURRENT = UNIFIED_PARTS["imports"][2].replace(
    "WHERE e.duplicate_of IS NULL", "WHERE e.entry_id IN (SELECT entry_id FROM imp.current_entries)")
assert UNIFIED_IMPORTS_CURRENT != UNIFIED_PARTS["imports"][2]
UNIFIED_REQUIRED = {"equibase": ("results_entries", "results_races", "horse_entry_links"), "history": ("race_results",),
                    "imports": ("entries", "races", "cards", "results"), "imported": ("imported_horse_results",)}
# Printed-name key for matching ONE race's runners across sources: case, spaces and . ' - , are ignored and a
# country suffix such as (GB) is kept. A display key only, never a horse identity. Plain SQL, so both query
# phases compute exactly the same key.
_NAME_KEY = ("LOWER(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(TRIM(COALESCE(horse, '')), ' ', ''), '''', ''), '.', ''), "
             "'-', ''), ',', ''))")
# A blank or "(name not printed)" runner gets a key that cannot match any other runner. The name key is written ONCE
# (NULLIF/COALESCE instead of CASE ... IN ... ELSE, which evaluated it twice per row); it is never NULL, so the
# result is identical.
SLOT_SQL = (f"COALESCE(NULLIF(NULLIF({_NAME_KEY}, ''), '(namenotprinted)'), '#unnamed#' || source || '#' || "
            "COALESCE(CAST(program_number AS TEXT), '') || '#' || COALESCE(CAST(post_position AS TEXT), '') || '#' || "
            "COALESCE(CAST(finish_position AS TEXT), '') || '#' || COALESCE(import_entry_id, ''))")
MATCH_BASIS = "same race and printed name (display only, not a horse identity)"
UNIFIED_COLUMNS = ("race_date", "track", "race_number", "horse", "program_number", "post_position", "finish_position",
                   "jockey", "trainer", "distance_furlongs", "surface", "runner_status", "registration_id", "source",
                   "verification", "priority", "import_entry_id", "document_class")


def _unified_connection(*, query_only=True):
    """In-memory connection with every available source attached read-only (URI mode=ro: the files can never
    be written or created). Returns (conn, parts used)."""
    conn = sqlite3.connect("file::memory:", uri=True)
    conn.row_factory = sqlite3.Row
    used = []
    for key, (alias, group, select) in UNIFIED_PARTS.items():
        path = Path(SOURCES[key][0])
        if not path.is_file():
            continue
        conn.execute(f"ATTACH DATABASE ? AS {alias}", (path.resolve().as_uri() + "?mode=ro",))
        have = {r[0] for r in conn.execute(f"SELECT name FROM {alias}.sqlite_master WHERE type = 'table'")}
        if all(t in have for t in UNIFIED_REQUIRED[key]):
            if key == "imports" and unified_import_v1.has_v4(conn, alias):
                select = UNIFIED_IMPORTS_CURRENT
            used.append((key, group, select))
    if query_only:
        conn.execute("PRAGMA query_only = 1")
    return conn, used


def _unified_rows(used, where: list, params: list, id_parts: set | None = None) -> tuple[str, list]:
    """UNION ALL of the source parts with the filters applied INSIDE each part (so SQLite filters each source
    before combining) plus the runner-slot key. With `id_parts` (phase 1 only), each row also gets `id_capable`:
    1 when its part can carry a registration ID. Returns (sql, params)."""
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    ctes = ", ".join(f'p{i}({", ".join(UNIFIED_COLUMNS)}) AS ({sel})' for i, (_k, _g, sel) in enumerate(used))
    flag = (lambda i: f", {int(used[i][0] in id_parts)} AS id_capable") if id_parts is not None else (lambda i: "")
    body = " UNION ALL ".join(f"SELECT *, {SLOT_SQL} AS slot{flag(i)} FROM p{i}{clause}" for i in range(len(used)))
    return f"WITH {ctes} {body}", list(params) * len(used)


def _id_capable_parts(conn, used) -> set:
    """Union parts that emit at least one registration ID (checked directly, read-only; EXISTS stops at the first
    one). Only rows of these parts can make IDs conflict, so phase 1 counts them instead of reading every ID."""
    cols = ", ".join(UNIFIED_COLUMNS)
    return {key for key, _g, sel in used
            if conn.execute(f"WITH p({cols}) AS ({sel}) SELECT EXISTS (SELECT 1 FROM p WHERE registration_id IS NOT NULL)").fetchone()[0]}


def query_all_sources(filters: dict, *, limit=30, offset=0):
    """One search over every attached source, paginated, without merging databases.

    A runner seen in several sources is ONE row only when the race (track, date, race number) and the printed
    horse name agree: a race cannot hold two horses of the same name. The highest-priority source represents
    the row; every source is listed with its verification label. Different finishes, program numbers or
    registration IDs for that runner are reported as conflicts, and a program number that names DIFFERENT
    horses in different sources stays two rows, both flagged. Nothing is joined across races, so horses that
    share a name are never combined. Returns (rows, entry_total, race_total)."""
    limit = max(1, min(250, int(limit)))
    offset = max(0, int(offset))
    conn, used = _unified_connection(query_only=False)
    try:
        if not used:
            return [], 0, 0
        where, params = _result_filters(filters, UNIFIED_COLUMNS)
        # Phase 1: one group per runner slot, built once in a TEMP table of the in-memory connection (the
        # attached sources stay mode=ro); then totals and the keys of the requested page only.
        # Registration IDs can conflict only in a slot holding two or more rows from a part that emits IDs, so phase 1
        # counts those rows (no ID read, so SQLite can skip the registration-link join); the IDs of those few slots
        # are counted exactly in _extra_identity_rows.
        base, base_params = _unified_rows(used, where, params, id_parts=_id_capable_parts(conn, used))
        conn.execute(f'CREATE TEMP TABLE slots AS SELECT race_date, track, race_number, slot, MIN(finish_position) AS fmin, '
                     f'MIN(program_number) AS pgm, SUM(id_capable) AS n_id_rows '
                     f'FROM ({base}) GROUP BY race_date, track, race_number, slot', base_params)
        conn.execute("PRAGMA query_only = 1")
        # a slot whose rows carry different registration IDs is shown as one row per ID (+ one for rows without)
        total, races = conn.execute("SELECT COUNT(*), COUNT(DISTINCT race_date || '|' || track || '|' || race_number) "
                                    "FROM slots").fetchone()
        total = (total or 0) + _extra_identity_rows(conn, used, where, params)
        keys = conn.execute('SELECT race_date, track, race_number, slot FROM slots ORDER BY race_date DESC, track, '
                            'race_number, fmin IS NULL, fmin, pgm LIMIT ? OFFSET ?', (limit, offset)).fetchall()
        if not keys:
            return [], int(total), int(races)
        # Phase 2: every source row of the page's races (all slots, so cross-slot conflicts are visible).
        race_keys = sorted({(k[0], k[1], k[2]) for k in keys})
        in_races = "(race_date, track, race_number) IN (VALUES " + ", ".join("(?, ?, ?)" for _ in race_keys) + ")"
        detail_sql, detail_params = _unified_rows(used, where + [in_races], params + [v for k in race_keys for v in k])
        detail = conn.execute(detail_sql, detail_params).fetchall()
        by_slot, by_program = {}, {}
        for r in detail:
            d = dict(r)
            race = (d["race_date"], d["track"], d["race_number"])
            by_slot.setdefault(race + (d["slot"],), []).append(d)
            pgm = (d["program_number"] or "").strip()
            if pgm:          # (race, program) -> source -> printed-name slots that source lists under it
                by_program.setdefault(race + (pgm,), {}).setdefault(d["source"], set()).add(d["slot"])
        out = []
        for key in keys:
            group = sorted(by_slot.get(tuple(key), []), key=lambda d: d["priority"])
            if group:
                out.extend(_display_rows(group, tuple(key), by_program))
        return out, int(total), int(races)
    finally:
        conn.close()


def _extra_identity_rows(conn, used, where: list, params: list) -> int:
    """Display rows beyond one per slot: a slot with n > 1 distinct registration IDs is shown as n rows, plus one when
    some of its rows have no ID. Only slots with two or more rows from an ID-bearing source can qualify; their IDs
    are counted exactly (same rule as before: COUNT(DISTINCT registration_id) > 1)."""
    candidates = conn.execute('SELECT race_date, track, race_number, slot FROM slots WHERE n_id_rows > 1').fetchall()
    if not candidates:
        return 0
    wanted = {tuple(r) for r in candidates}
    race_keys = sorted({(r[0], r[1], r[2]) for r in candidates})
    in_races = "(race_date, track, race_number) IN (VALUES " + ", ".join("(?, ?, ?)" for _ in race_keys) + ")"
    sql, sql_params = _unified_rows(used, where + [in_races], params + [v for k in race_keys for v in k])
    extra = 0
    for r in conn.execute(f'SELECT race_date, track, race_number, slot, COUNT(DISTINCT registration_id), '
                          f'MAX(registration_id IS NULL) FROM ({sql}) GROUP BY race_date, track, race_number, slot', sql_params):
        if tuple(r[:4]) in wanted and r[4] > 1:
            extra += r[4] + r[5] - 1
    return extra


def _display_rows(group: list[dict], key: tuple, by_program: dict) -> list[dict]:
    """One race slot (same race, same printed name) -> display row(s). This is display-level reconciliation
    only: it never creates or changes a horse identity. Rows carrying DIFFERENT registration IDs are different
    horses as far as the data says, so each ID gets its own row, and rows without an ID are kept apart from them
    (nothing says which horse they are); all of these rows are flagged."""
    regs = sorted({d["registration_id"] for d in group if d["registration_id"]})
    if len(regs) > 1:
        parts = [[d for d in group if d["registration_id"] == r] for r in regs]
        parts += [[d for d in group if not d["registration_id"]]]
        note = "same printed name with different registration IDs (" + ", ".join(regs) + "): not combined"
    else:
        parts, note = [group], None
    rows = []
    for part in (p for p in parts if p):
        row = dict(part[0])
        sources, counts = [], {}
        for d in part:
            counts[d["source"]] = counts.get(d["source"], 0) + 1
            if (d["source"], d["verification"]) not in sources:
                sources.append((d["source"], d["verification"]))
        conflicts = [note] if note else []
        for label, field in (("finish", "finish_position"), ("program number", "program_number")):
            values = {str(d[field]).strip() for d in part if d[field] not in (None, "")}
            if len(values) > 1:
                conflicts.append(f"{label}: " + " vs ".join(sorted(values)))
        conflicts += [f"listed {n} times in {src}" for src, n in counts.items() if n > 1]
        # Another SOURCE lists this program number for other horse(s) and not for this one. Two horses under
        # one number inside a single source (a coupled entry such as 1 / 1A) is not a cross-source conflict.
        for pgm in sorted({(d["program_number"] or "").strip() for d in part} - {""}):
            listed = by_program.get(key[:3] + (pgm,), {})
            if any(key[3] not in slots for slots in listed.values()):
                conflicts.append(f"program {pgm} names a different horse in another source")
        part_regs = {d["registration_id"] for d in part if d["registration_id"]}
        row.update(sources=sources, conflicts=conflicts,
                   by_source=[{f: d[f] for f in ("source", "verification", "finish_position", "program_number",
                                                  "registration_id")} for d in part],
                   registration_id=part_regs.pop() if len(part_regs) == 1 else None,   # identity: the source's own ID only
                   match_basis=MATCH_BASIS if len(sources) > 1 else "one source",
                   import_entry_id=next((d["import_entry_id"] for d in part if d["import_entry_id"]), None),
                   won=None if row["finish_position"] is None else int(row["finish_position"] == 1))
        rows.append(row)
    return rows


def unified_status() -> list[dict]:
    """Which sources "All sources" can read right now (missing files or tables are skipped, never created)."""
    conn, used = _unified_connection()
    conn.close()
    ok = {key for key, _group, _sel in used}
    return [{"key": key, "label": SOURCES[key][2], "available": key in ok} for key in UNIFIED_PARTS]


def export_csv(kind: str, filters: dict):
    # cap export to avoid exhausting RAM on huge databases
    if kind == ALL_SOURCES:
        rows, total, _races = query_all_sources(filters, limit=250, offset=0)
        for r in rows:
            r["source"] = ", ".join(name for name, _v in r["sources"])
    else:
        rows, total = query_results(kind, filters, limit=250, offset=0)
    stream = io.StringIO()
    fields = ["race_date","track","race_number","horse","finish_position","won",
              "program_number","post_position","jockey","trainer","distance_furlongs","surface","source","track_name"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(row | {'track_name': track_name(row.get('track'))} for row in rows)
    return stream.getvalue(), total > 250


_SUMMARY_CACHE: dict = {}


def _file_key(path: Path):
    try:
        st = Path(path).stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _cached(name: str, path: Path, compute):
    """Recompute a read-only summary only when its database file changes (size or mtime)."""
    key = (name, Path(path), _file_key(path))
    if key not in _SUMMARY_CACHE:
        _SUMMARY_CACHE[key] = compute()
    return _SUMMARY_CACHE[key]


def _equibase_summary():
    conn = open_readonly(EQUIBASE_DB)
    if conn is None or not table_exists(conn, 'results_races'):
        return {'available': False}
    try:
        races, tracks = conn.execute('SELECT COUNT(*), COUNT(DISTINCT track_code) FROM results_races').fetchone()
        runners = conn.execute('SELECT COUNT(*) FROM results_entries').fetchone()[0]
        return {'available': True, 'races': races, 'runners': runners, 'tracks': tracks}
    finally:
        conn.close()


def historical_counts():
    return _cached('historical', EQUIBASE_DB, _equibase_summary)


def available_outputs(limit=15):
    paths = []
    allowed = {'.csv'}
    for folder in [PROJECT_ROOT / 'output', PROJECT_ROOT / 'models' / 'output']:
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in allowed:
                    paths.append(dict(name=path.name, relative=str(path.relative_to(PROJECT_ROOT)).replace('\\','/'),
                                      size=path.stat().st_size, modified=path.stat().st_mtime))
    return sorted(paths, key=lambda x:x['modified'], reverse=True)[:limit]
