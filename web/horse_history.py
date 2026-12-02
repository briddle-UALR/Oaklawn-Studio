"""Read-only horse search and history for the Oaklawn Studio database page.

Sources, all opened with SQLite mode=ro plus PRAGMA query_only (nothing is written,
indexed or copied):
  data/equibase_2023.sqlite3                          production: charts, PP cards/lines, workouts
  data/staging/equibase_2023_workouts_v1.sqlite3      staged workouts with extra fields
  data/staging/equibase_2023_time_audit_v1.sqlite3    verified decoded times and flags
  data/staging/equibase_2023_enrichment_v1.sqlite3    chart/PP extras, earlier scratches

Identity rules: a horse is one exact registration ID. Names are never used to join
records; horses sharing a name, IDs printed with more than one name, workout-only IDs
and chart entries without an ID are shown as separate, flagged identities.

Time rules: only times the audit marked VALID are shown as trusted decoded values.
Thoroughbred individual finishing times do not exist in the source and are never
estimated. Race winning times and fractions belong to the race leader, not the horse.

The production tables have no index on registration_id for charts or PP cards, so an
in-memory key map is built once per process (a few seconds) from read-only scans.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import unicodedata
from collections import defaultdict
from pathlib import Path

from data_access import open_readonly
from track_registry import equibase_path, source_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / 'data'
DEFAULT_PATHS = {
    'production': equibase_path(),
    'workouts': source_path('staging/equibase_2023_workouts_v1.sqlite3'),
    'time_audit': source_path('staging/equibase_2023_time_audit_v1.sqlite3'),
    'enrichment': source_path('staging/equibase_2023_enrichment_v1.sqlite3'),
}
SEARCH_PAGE = 25
HISTORY_PAGE = 25
MIN_NAME_QUERY = 2

# Course codes as described by the source (workout course_type_desc / chart course_desc).
COURSE_CATEGORY = {'D': 'DIRT', 'F': 'DIRT', 'N': 'DIRT', 'E': 'SYNTHETIC', 'A': 'SYNTHETIC',
                   'T': 'TURF', 'G': 'TURF', 'I': 'TURF', 'O': 'TURF', 'C': 'TURF',
                   'W': 'OTHER', 'B': 'JUMP', 'H': 'JUMP', 'S': 'JUMP'}
SURFACES = ('DIRT', 'TURF', 'SYNTHETIC', 'JUMP', 'OTHER')
WORKOUT_TYPES = {'B': 'Breezing', 'H': 'Handily', 'D': 'Driving'}
TRUSTED = 'VALID'


def _has_table(conn, table: str) -> bool:
    return conn is not None and bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def norm_name(name: str | None) -> str:
    text = unicodedata.normalize('NFKD', name or '').encode('ascii', 'ignore').decode().lower()
    text = re.sub(r"['`.]", '', text)
    return re.sub(r'[^a-z0-9()]+', ' ', text).strip()


def base_name(normalized: str) -> str:
    """Name without a country suffix such as (IRE), used only to flag look-alike identities."""
    return re.sub(r'\s*\([a-z]+\)$', '', normalized).strip()


def _int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _json(value):
    try:
        return json.loads(value) if value else None
    except (TypeError, ValueError):
        return None


def fmt_seconds(seconds) -> str:
    """72.48 -> '1:12.48'; keeps thousandths only when the source has them."""
    if seconds is None:
        return ''
    seconds = float(seconds)
    decimals = 3 if abs(round(seconds, 2) - seconds) > 1e-6 else 2
    minutes, rest = divmod(seconds, 60)
    if not minutes:
        return f'{rest:.{decimals}f}'
    return f'{int(minutes)}:{rest:0{decimals + 3}.{decimals}f}'


def decode_packed_msshh(raw) -> float | None:
    """PP_PACKED_MSShh (verified on TB PP winner times and workouts): 11248 = 1:12.48."""
    value = _int(raw)
    if not value or value < 0:
        return None
    minutes, rest = divmod(value, 10000)
    if rest // 100 >= 60:
        return None
    return round(minutes * 60 + rest / 100, 2)


def distance(distance_id, unit, published=None):
    """(furlongs, label) from a source distance code; F codes are hundredths of furlongs."""
    value = _float(distance_id)
    unit = (unit or '').upper()
    if value is None or value <= 0:
        return None, published or ''
    if unit == 'Y':
        return round(value / 220, 3), published or f'{int(value)}Y'
    if unit == 'M':
        return round(value / 201.168, 3), published or f'{int(value)}m'
    furlongs = round(value / 100, 3)
    return furlongs, published or furlong_label(furlongs)


def furlong_label(furlongs) -> str:
    if furlongs is None:
        return ''
    text = f'{furlongs:g}F'
    if furlongs >= 8:
        miles = furlongs / 8
        sixteenths = round((miles - int(miles)) * 16)
        frac = {0: '', 1: ' 1/16', 2: ' 1/8', 3: ' 3/16', 4: ' 1/4', 5: ' 5/16', 6: ' 3/8', 8: ' 1/2',
                10: ' 5/8', 12: ' 3/4', 14: ' 7/8'}.get(sixteenths)
        if frac is not None and abs(miles * 16 - round(miles * 16)) < 1e-6:
            text += f' ({int(miles)}{frac}M)'
    return text


def surface_category(text=None, course=None, surface=None) -> str:
    if course and course.upper() in COURSE_CATEGORY:
        return COURSE_CATEGORY[course.upper()]
    lowered = (text or '').lower()
    if 'all weather' in lowered or 'synthetic' in lowered:
        return 'SYNTHETIC'
    if 'hurdle' in lowered or 'timber' in lowered or 'steeple' in lowered:
        return 'JUMP'
    if 'turf' in lowered:
        return 'TURF'
    if 'dirt' in lowered:
        return 'DIRT'
    letter = (surface or '').upper()[:1]
    return {'D': 'DIRT', 'T': 'TURF'}.get(letter, 'OTHER' if (text or surface or course) else '')


class Identity:
    __slots__ = ('registration_id', 'names', 'horse_id', 'registered_name', 'foaling_year', 'sex',
                 'country', 'chart_keys', 'card_keys', 'pp_lines', 'workouts', 'haystack')

    def __init__(self, registration_id):
        self.registration_id = registration_id
        self.names = {}            # display name -> set of sources that printed it
        self.horse_id = None
        self.registered_name = None
        self.foaling_year = None
        self.sex = None
        self.country = None
        self.chart_keys = []       # results_entries race keys
        self.card_keys = []        # pp_starters race keys
        self.pp_lines = 0
        self.workouts = 0
        self.haystack = ''

    @property
    def display_name(self):
        if self.registered_name:
            return self.registered_name
        if self.names:
            return max(self.names, key=lambda n: (len(self.names[n]), n))
        return ''

    def add_name(self, name, source):
        if name:
            self.names.setdefault(name, set()).add(source)


class HorseIndex:
    """Registration ID -> source keys, built from read-only scans of production."""

    def __init__(self, conn):
        self.identities: dict[str, Identity] = {}
        self.unresolved: list[dict] = []
        self.jockeys: dict[str, str] = {}
        self.trainers: dict[str, str] = {}
        self.by_base_name: dict[str, set] = defaultdict(set)
        self._build(conn)

    def _get(self, reg):
        ident = self.identities.get(reg)
        if ident is None:
            ident = self.identities[reg] = Identity(reg)
        return ident

    def _build(self, conn):
        intern = sys.intern
        if _has_table(conn, 'horses'):
            for r in conn.execute('SELECT horse_id, registered_name, country, foaling_year, sex, registration_id FROM horses'):
                if not r['registration_id']:
                    continue
                ident = self._get(r['registration_id'])
                ident.horse_id, ident.registered_name = r['horse_id'], r['registered_name']
                ident.foaling_year, ident.sex, ident.country = r['foaling_year'], r['sex'], r['country']
                ident.add_name(r['registered_name'], 'horses table')
        if _has_table(conn, 'results_entries'):
            for r in conn.execute('''SELECT registration_id, race_key, entry_key, horse, horse_id, runner_status,
                                     foaling_year, sex FROM results_entries'''):
                if not r['registration_id']:
                    self.unresolved.append(dict(r))
                    continue
                ident = self._get(r['registration_id'])
                ident.chart_keys.append(intern(r['race_key']))
                ident.add_name(r['horse'], 'official chart')
        if _has_table(conn, 'pp_starters'):
            for r in conn.execute('''SELECT registration_id, race_key, horse_name, foaling_year, sex,
                                     jockey_id, jockey, trainer_id, trainer FROM pp_starters'''):
                if r['jockey_id'] and r['jockey']:
                    self.jockeys.setdefault(r['jockey_id'], r['jockey'])
                if r['trainer_id'] and r['trainer']:
                    self.trainers.setdefault(r['trainer_id'], r['trainer'])
                if not r['registration_id']:
                    continue
                ident = self._get(r['registration_id'])
                ident.card_keys.append(intern(r['race_key']))
                ident.add_name(r['horse_name'], 'PP card')
                if ident.foaling_year is None:
                    ident.foaling_year = r['foaling_year']
                if not ident.sex:
                    ident.sex = r['sex']
        if _has_table(conn, 'pp_lines'):
            for r in conn.execute('SELECT registration_id, COUNT(*) AS n FROM pp_lines GROUP BY registration_id'):
                self._get(r['registration_id']).pp_lines = r['n']
            for ident in self.identities.values():
                if ident.pp_lines and not ident.names:
                    row = conn.execute('SELECT horse_name FROM pp_lines WHERE registration_id=? LIMIT 1',
                                       (ident.registration_id,)).fetchone()
                    ident.add_name(row['horse_name'] if row else None, 'PP line')
        if _has_table(conn, 'pp_workouts'):
            for r in conn.execute('SELECT registration_id, COUNT(*) AS n FROM pp_workouts GROUP BY registration_id'):
                self._get(r['registration_id']).workouts = r['n']
        for ident in self.identities.values():
            normalized = {norm_name(n) for n in ident.names}
            ident.haystack = '|'.join(sorted(normalized)) + '#' + '|'.join(sorted(n.replace(' ', '') for n in normalized))
            for n in normalized:
                self.by_base_name[base_name(n)].add(ident.registration_id)
        for entry in self.unresolved:
            entry['norm'] = norm_name(entry['horse'])

    def flags(self, ident: Identity) -> list[tuple[str, str]]:
        """(code, explanation) pairs describing identity uncertainty; nothing is merged."""
        out = []
        others = set()
        for n in {base_name(norm_name(x)) for x in ident.names}:
            others |= self.by_base_name.get(n, set())
        others.discard(ident.registration_id)
        if others:
            out.append(('SHARED_NAME', f'{len(others)} other registration ID(s) carry the same or a very similar name; they are different horses and are not merged.'))
        if len({norm_name(n) for n in ident.names}) > 1:
            out.append(('MULTIPLE_NAMES', 'This registration ID was printed with more than one name: ' + ', '.join(sorted(ident.names)) + '. Possible source conflict; shown as published.'))
        if ident.horse_id is None:
            if ident.workouts and not ident.chart_keys and not ident.pp_lines:
                out.append(('WORKOUT_ONLY', 'Workouts only: no race line and no production horses-table row.'))
            else:
                out.append(('NO_HORSES_ROW', 'No row in the production horses table; identity comes from PP cards/lines only.'))
        return out

    def ambiguous_with(self, ident: Identity) -> list[str]:
        others = set()
        for n in {base_name(norm_name(x)) for x in ident.names}:
            others |= self.by_base_name.get(n, set())
        others.discard(ident.registration_id)
        return sorted(others)


class HorseHistory:
    def __init__(self, paths: dict | None = None):
        self.paths = {**DEFAULT_PATHS, **(paths or {})}
        self._index = None
        self._index_key = None
        self._lock = threading.Lock()

    # -- connections -------------------------------------------------------------
    def connect(self, name):
        return open_readonly(self.paths[name])

    def available(self) -> bool:
        return Path(self.paths['production']).is_file()

    def index(self) -> HorseIndex | None:
        path = Path(self.paths['production'])
        if not path.is_file():
            return None
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if self._index is None or self._index_key != key:
                conn = open_readonly(path)
                try:
                    self._index = HorseIndex(conn)
                finally:
                    conn.close()
                self._index_key = key
            return self._index

    # -- search ------------------------------------------------------------------
    def search(self, query: str, page: int = 1, per_page: int = SEARCH_PAGE) -> dict:
        query = (query or '').strip()[:90]
        result = {'query': query, 'items': [], 'total': 0, 'page': 1, 'last_page': 1, 'message': ''}
        if not query:
            result['message'] = 'Enter a horse name, part of a name, or a registration ID.'
            return result
        idx = self.index()
        if idx is None:
            result['message'] = 'Production database not found: data/equibase_2023.sqlite3.'
            return result
        hits = []
        exact_id = idx.identities.get(query) or idx.identities.get(query.upper())
        if exact_id:
            hits.append((0, exact_id))
        qn = norm_name(query)
        if len(qn) >= MIN_NAME_QUERY:
            compact = qn.replace(' ', '')
            for ident in idx.identities.values():
                if ident is exact_id:
                    continue
                names, compacts = ident.haystack.split('#', 1)
                if qn in names or compact in compacts:
                    parts = names.split('|')
                    rank = 1 if qn in parts else 2 if any(p.startswith(qn) for p in parts) else 3
                    hits.append((rank, ident))
            unresolved = [u for u in idx.unresolved if qn in u['norm'] or compact in u['norm'].replace(' ', '')]
        else:
            unresolved = []
            if not exact_id:
                result['message'] = f'Name searches need at least {MIN_NAME_QUERY} letters.'
        hits.sort(key=lambda h: (h[0], h[1].display_name.lower(), h[1].foaling_year or 0, h[1].registration_id))
        items = [self._summary(idx, ident, rank == 0) for rank, ident in hits]
        items += [{'kind': 'UNRESOLVED', 'name': u['horse'], 'race_key': u['race_key'], 'entry_key': u['entry_key'],
                   'runner_status': u['runner_status'], 'foaling_year': u['foaling_year'], 'sex': u['sex'],
                   'flags': [('NO_REGISTRATION_ID', 'Official chart entry without a registration ID; not linked to any horse.')]}
                  for u in sorted(unresolved, key=lambda u: (u['norm'], u['race_key']))]
        total = len(items)
        last = max(1, (total + per_page - 1) // per_page)
        page = max(1, min(page, last))
        result.update(items=items[(page - 1) * per_page: page * per_page], total=total, page=page, last_page=last)
        if not total and not result['message']:
            result['message'] = 'No horse matches that name or registration ID.'
        return result

    def _summary(self, idx, ident, exact_id):
        return {'kind': 'HORSE', 'registration_id': ident.registration_id, 'name': ident.display_name,
                'other_names': sorted(n for n in ident.names if n != ident.display_name),
                'foaling_year': ident.foaling_year, 'sex': ident.sex, 'country': ident.country,
                'charts': len(ident.chart_keys), 'cards': len(ident.card_keys), 'pp_lines': ident.pp_lines,
                'workouts': ident.workouts, 'in_horses_table': ident.horse_id is not None,
                'exact_id': exact_id, 'flags': idx.flags(ident)}

    # -- profile -----------------------------------------------------------------
    def profile(self, registration_id: str) -> dict | None:
        idx = self.index()
        if idx is None:
            return None
        ident = idx.identities.get(registration_id)
        if ident is None:
            return None
        prod = self.connect('production')
        try:
            horse = dict(prod.execute('SELECT * FROM horses WHERE registration_id=?', (registration_id,)).fetchone() or {}) \
                if _has_table(prod, 'horses') else {}
            charts = self._chart_rows(prod, sorted(set(ident.chart_keys)), registration_id)
            cards = self._card_rows(prod, sorted(set(ident.card_keys)), registration_id)
            pp_lines = self._pp_lines(prod, registration_id)
        finally:
            prod.close()
        scratches = self._pp_scratches(registration_id)
        races = self._merge_races(charts, pp_lines, cards, scratches, idx)
        workouts = self._workouts(registration_id)
        return {'registration_id': registration_id, 'name': ident.display_name, 'names': ident.names,
                'horse': horse, 'foaling_year': ident.foaling_year, 'sex': ident.sex, 'country': ident.country,
                'flags': idx.flags(ident), 'look_alikes': [self._summary(idx, idx.identities[r], False) for r in idx.ambiguous_with(ident)],
                'pedigree': self._pedigree(cards, charts), 'connections': self._connections(races),
                'races': races, 'workouts': workouts,
                'counts': {'charts': len(charts), 'pp_lines': len(pp_lines), 'cards': len(cards), 'scratches': len(scratches)}}

    def unresolved_entry(self, race_key: str, entry_key: str) -> dict | None:
        """One official chart entry WITHOUT a registration ID. It is checked with a direct primary-key lookup on the
        read-only production database, using exactly the index's definition of "unresolved" (an empty
        registration_id), instead of building the whole horse index (about 4 s on first use). An entry that has a
        registration ID is never shown here; it belongs to that horse's own profile."""
        if not race_key or not entry_key:
            return None
        prod = self.connect('production')
        if prod is None:
            return None
        try:
            if not _has_table(prod, 'results_entries') or prod.execute(
                    "SELECT 1 FROM results_entries WHERE race_key = ? AND entry_key = ? AND COALESCE(registration_id, '') = ''",
                    (race_key, entry_key)).fetchone() is None:
                return None
            rows = [r for r in self._chart_rows(prod, [race_key], None) if r['entry_key'] == entry_key]
        finally:
            prod.close()
        races = self._merge_races(rows, [], [], [], None)      # the index is only needed for PP lines; there are none
        return {'registration_id': None, 'name': rows[0]['horse'] if rows else '', 'names': {},
                'horse': {}, 'foaling_year': rows[0]['foaling_year'] if rows else None, 'sex': rows[0]['sex'] if rows else None,
                'country': None, 'flags': [('NO_REGISTRATION_ID', 'Official chart entry without a registration ID. It is not linked to any horse and other races cannot be attributed to it.')],
                'look_alikes': [], 'pedigree': {}, 'connections': self._connections(races), 'races': races,
                'workouts': {'rows': [], 'available': False, 'note': 'No registration ID, so workouts cannot be attributed.'},
                'counts': {'charts': len(rows), 'pp_lines': 0, 'cards': 0, 'scratches': 0},
                'race_key': race_key, 'entry_key': entry_key}

    # -- race sources -------------------------------------------------------------
    @staticmethod
    def _chunks(keys, size=400):
        for i in range(0, len(keys), size):
            yield keys[i:i + size]

    def _chart_rows(self, prod, keys, registration_id):
        rows, sizes = [], {}
        if not keys or not _has_table(prod, 'results_entries'):
            return rows
        details = _has_table(prod, 'equibase_race_details')
        for chunk in self._chunks(keys):
            marks = ','.join('?' * len(chunk))
            reg_clause = 'AND e.registration_id=?' if registration_id else ''
            params = [*chunk] + ([registration_id] if registration_id else [])
            sql = f'''SELECT e.*, r.track_code, r.race_date, r.race_number, r.distance_furlongs, r.surface AS race_surface,
                      {"d.race_type, d.purse, d.age_restrictions, d.course_desc, d.course_id, d.result_track_condition, d.result_weather, d.result_fractions, d.result_win_time, d.result_pace_json, d.result_class_rating, d.result_footnotes, d.source_member AS chart_member, d.source_sha256 AS chart_sha256, d.breed AS race_breed" if details else "NULL AS race_type"}
                      FROM results_entries e JOIN results_races r ON r.race_key = e.race_key
                      {"LEFT JOIN equibase_race_details d ON d.race_key = e.race_key" if details else ""}
                      WHERE e.race_key IN ({marks}) {reg_clause}'''
            rows += [dict(r) for r in prod.execute(sql, params)]
            for r in prod.execute(f'''SELECT race_key, SUM(runner_status='STARTER') AS starters FROM results_entries
                                      WHERE race_key IN ({marks}) GROUP BY race_key''', chunk):
                sizes[r['race_key']] = r['starters']
        extras, indiv, race_times = self._chart_extras(keys)
        for row in rows:
            row['field_size'] = sizes.get(row['race_key'])
            original = _json(row.get('original_row_json')) or {}
            row['original'] = original
            extra = extras.get((row['race_key'], row.get('program_number') or ''), [])
            row['extra'] = next((x for x in extra if norm_name(x['chart_name']) == norm_name(row['horse'])), extra[0] if extra else None)
            row['indiv_time'] = indiv.get((row['race_key'], row.get('program_number') or '', norm_name(row['horse'])))
            row['race_time_audit'] = race_times.get(row['race_key'])
        return rows

    def _chart_extras(self, keys):
        extras, indiv, race_times = defaultdict(list), {}, {}
        enr = self.connect('enrichment')
        if enr is not None:
            try:
                if _has_table(enr, 'chart_entry_extras'):
                    for chunk in self._chunks(keys):
                        for r in enr.execute(f'SELECT * FROM chart_entry_extras WHERE race_key IN ({",".join("?" * len(chunk))})', chunk):
                            extras[(r['race_key'], r['program_number'] or '')].append(dict(r))
            finally:
                enr.close()
        audit = self.connect('time_audit')
        if audit is not None:
            try:
                for chunk in self._chunks(keys):
                    marks = ','.join('?' * len(chunk))
                    if _has_table(audit, 'individual_times'):
                        for r in audit.execute(f"SELECT * FROM individual_times WHERE source='CHART_FINISH_TIME' AND key1 IN ({marks})", chunk):
                            indiv[(r['key1'], r['key2'] or '', norm_name(r['key3']))] = dict(r)
                    if _has_table(audit, 'race_times'):
                        for r in audit.execute(f'SELECT * FROM race_times WHERE race_key IN ({marks})', chunk):
                            race_times[r['race_key']] = dict(r)
            finally:
                audit.close()
        return extras, indiv, race_times

    def _card_rows(self, prod, keys, registration_id):
        rows = []
        if not keys or not _has_table(prod, 'pp_starters'):
            return rows
        races = _has_table(prod, 'pp_races')
        for chunk in self._chunks(keys):
            sql = f'''SELECT s.*, {"p.race_date, p.race_number, p.breed, p.course_type, p.surface AS race_surface, p.distance_id, p.distance_unit, p.distance_published, p.race_type, p.age_restriction, p.sex_restriction, p.purse_usd, p.max_claim_price, p.grade, p.race_name, p.number_of_runners" if races else "NULL AS race_date"}
                      FROM pp_starters s {"LEFT JOIN pp_races p ON p.race_key = s.race_key" if races else ""}
                      WHERE s.race_key IN ({','.join('?' * len(chunk))}) AND s.registration_id=?'''
            rows += [dict(r) for r in prod.execute(sql, [*chunk, registration_id])]
        return rows

    def _pp_lines(self, prod, registration_id):
        if not _has_table(prod, 'pp_lines'):
            return []
        rows = [dict(r) for r in prod.execute('SELECT * FROM pp_lines WHERE registration_id=?', (registration_id,))]
        if not rows:
            return rows
        extras, indiv, race_times = {}, {}, {}
        enr = self.connect('enrichment')
        if enr is not None:
            try:
                if _has_table(enr, 'pp_line_extras'):
                    for r in enr.execute('SELECT * FROM pp_line_extras WHERE registration_id=?', (registration_id,)):
                        extras[(r['pp_track'], r['pp_date'], int(r['pp_race_number']))] = dict(r)
            finally:
                enr.close()
        audit = self.connect('time_audit')
        if audit is not None:
            try:
                if _has_table(audit, 'individual_times'):
                    for r in audit.execute("SELECT * FROM individual_times WHERE source='PP_TIME_OF_HORSE' AND key1=?", (registration_id,)):
                        indiv[(r['key2'], r['key3'], _int(r['key4']))] = dict(r)
                if _has_table(audit, 'race_times'):
                    keys = [f"{r['pp_track']}:{r['pp_date']}:{r['pp_race_number']}" for r in rows]
                    for chunk in self._chunks(keys):
                        for r in audit.execute(f'SELECT * FROM race_times WHERE race_key IN ({",".join("?" * len(chunk))})', chunk):
                            race_times[r['race_key']] = dict(r)
            finally:
                audit.close()
        for row in rows:
            key = (row['pp_track'], row['pp_date'], int(row['pp_race_number']))
            row['race_key'] = f'{key[0]}:{key[1]}:{key[2]}'
            row['extra'] = extras.get(key)
            row['indiv_time'] = indiv.get(key)
            row['race_time_audit'] = race_times.get(row['race_key'])
            row['detail'] = _json(row.get('detail_json')) or {}
        return rows

    def _pp_scratches(self, registration_id):
        enr = self.connect('enrichment')
        if enr is None:
            return []
        try:
            if not _has_table(enr, 'pp_scratch_details'):
                return []
            return [dict(r) for r in enr.execute('SELECT * FROM pp_scratch_details WHERE registration_id=?', (registration_id,))]
        finally:
            enr.close()

    # -- assembling race history ---------------------------------------------------
    @staticmethod
    def _blank(race_key, date, track, number):
        return {'race_key': race_key, 'date': date, 'track': track, 'race_number': number, 'sources': [],
                'status': '', 'finish': '', 'finish_notes': [], 'field_size': None, 'furlongs': None,
                'distance': '', 'surface': '', 'surface_label': '', 'condition': '', 'race_type': '',
                'race_class': '', 'purse': '', 'claim_price': '', 'win_time': None, 'fractions': [],
                'calls': [], 'beaten_lengths': '', 'speed_rating': '', 'pp_figures': {}, 'odds': '',
                'favorite': False, 'weight': '', 'jockey': '', 'jockey_id': '', 'trainer': '', 'trainer_id': '',
                'owner': '', 'comment': '', 'long_comment': '', 'footnote': '', 'scratch_reason': '',
                'individual_time': None, 'post': '', 'program': '', 'equipment': '', 'medication': '',
                'provenance': [], 'race_name': '', 'grade': ''}

    def _merge_races(self, charts, pp_lines, cards, scratches, idx):
        races = {}

        def get(race_key, date, track, number):
            if race_key not in races:
                races[race_key] = self._blank(race_key, date, track, number)
            return races[race_key]

        for c in charts:
            row = get(c['race_key'], c['race_date'], c['track_code'], c['race_number'])
            self._apply_chart(row, c)
        for p in pp_lines:
            row = get(p['race_key'], p['pp_date'], p['pp_track'], int(p['pp_race_number']))
            self._apply_pp_line(row, p, idx)
        for s in cards:
            row = races.get(s['race_key'])
            if row is None:
                row = get(s['race_key'], s.get('race_date'), s['race_key'].split(':')[0], s.get('race_number'))
                self._apply_card(row, s, full=True)
            else:
                self._apply_card(row, s, full=False)
        for s in scratches:
            key = f"{s['scratch_track']}:{s['scratch_date']}:{_int(s['race_number'])}"
            row = races.get(key)
            if row is None:
                row = get(key, s['scratch_date'], s['scratch_track'], _int(s['race_number']))
                row['status'] = 'SCRATCHED'
                row['finish'] = 'Scratched'
                furlongs, label = distance(s.get('distance_id'), 'F')
                row.update(furlongs=furlongs, distance=label, race_type=s.get('race_type') or '',
                           surface=surface_category(surface=s.get('surface')), surface_label=s.get('surface') or '')
            row['scratch_reason'] = row['scratch_reason'] or s.get('reason') or ''
            row['sources'].append('PP SCRATCH LIST')
            row['provenance'].append(f"PP scratch list, published {s.get('first_seen_as_of')} ({s.get('source_member')})")
        out = list(races.values())
        for row in out:
            row['source_label'] = ' + '.join(dict.fromkeys(row['sources']))
        return out

    @staticmethod
    def _apply_chart(row, c):
        o = c['original']
        row['sources'].append('OFFICIAL CHART')
        starter = c['runner_status'] == 'STARTER'
        row['status'] = 'STARTER' if starter else 'SCRATCHED'
        if starter:
            row['finish'] = str(c['finish_position'])
            if c.get('dead_heat'):
                row['finish_notes'].append('dead heat')
            if o.get('dq_flag') == '1':
                row['finish_notes'].append('disqualified (official placing shown)')
            extra = c.get('extra') or {}
            if extra.get('official_fin') and extra['official_fin'] != str(c['finish_position']):
                row['finish_notes'].append(f"chart official finish field: {extra['official_fin']}")
        else:
            row['finish'] = 'Scratched'
            row['scratch_reason'] = o.get('scratch_reason') or ''
        row['field_size'] = c.get('field_size')
        row['furlongs'] = c.get('distance_furlongs')
        row['distance'] = furlong_label(c.get('distance_furlongs'))
        row['surface_label'] = c.get('course_desc') or c.get('race_surface') or ''
        row['surface'] = surface_category(row['surface_label'])
        row['condition'] = c.get('result_track_condition') or ''
        row['race_type'] = c.get('race_type') or ''
        row['race_class'] = c.get('age_restrictions') or ''
        row['purse'] = c.get('purse') or ''
        row['claim_price'] = o.get('claim_price') or ''
        win = _float(c.get('result_win_time'))
        audit = c.get('race_time_audit') or {}
        if win:
            category = audit.get('category') or 'CHART'
            row['win_time'] = {'seconds': win, 'label': fmt_seconds(win), 'source': 'official chart',
                               'flag': category if category not in ('VALID', 'CHART') else '',
                               'reason': audit.get('reason') or ''}
        row['fractions'] = [fmt_seconds(f) for f in (_float(x) for x in (c.get('result_fractions') or '').split()) if f]
        calls = _json(o.get('points_of_call')) or {}
        for name in ('1', '2', '3', '4', '5', 'FINAL'):
            pos, lengths = (calls.get(name) or ['0', '0'])[:2]
            if _int(pos):
                row['calls'].append({'call': 'Fin' if name == 'FINAL' else name, 'position': pos, 'lengths': lengths})
        if starter and 'FINAL' in calls:
            row['beaten_lengths'] = '0 (winner)' if str(c['finish_position']) == '1' else calls['FINAL'][1]
        row['speed_rating'] = o.get('speed_rating') or ''
        row['odds'] = c.get('odds_raw') or o.get('odds') or ''
        row['weight'] = o.get('weight') or ''
        row['jockey'], row['jockey_id'] = c.get('jockey') or '', o.get('jockey_key') or ''
        row['trainer'], row['trainer_id'] = c.get('trainer') or '', o.get('trainer_key') or ''
        row['owner'] = o.get('owner') or ''
        row['comment'] = o.get('comment') or ''
        row['footnote'] = c.get('result_footnotes') or ''
        row['post'], row['program'] = c.get('post_position') or '', c.get('program_number') or ''
        row['equipment'], row['medication'] = o.get('equip') or '', o.get('meds') or ''
        indiv = c.get('indiv_time')
        if indiv and indiv.get('decoded_seconds') is not None:
            row['individual_time'] = {'seconds': indiv['decoded_seconds'], 'label': fmt_seconds(indiv['decoded_seconds']),
                                      'trusted': indiv['category'] == TRUSTED, 'category': indiv['category'],
                                      'source': 'official chart (QH/MX/AR only)'}
        elif starter:
            row['individual_time'] = {'seconds': None, 'category': (indiv or {}).get('category') or 'NOT_RECORDED',
                                      'reason': (indiv or {}).get('reason') or 'not recorded in the source'}
        row['provenance'].append(f"Official chart {o.get('source_file') or c.get('chart_member') or ''} "
                                 f"(SHA-256 {(o.get('source_sha256') or c.get('chart_sha256') or '')[:12]}), {o.get('source_name') or ''}")

    @staticmethod
    def _apply_pp_line(row, p, idx):
        has_chart = 'OFFICIAL CHART' in row['sources']
        row['sources'].append('PP LINE')
        d = p['detail']
        row['pp_figures'] = {k: v for k, v in (('speed figure', p.get('speed_figure')), ('pace 1', p.get('pace_figure_1')),
                                                ('pace 2', p.get('pace_figure_2')), ('pace 3', p.get('pace_figure_3')),
                                                ('class rating', p.get('class_rating')),
                                                ('speed index', (p.get('extra') or {}).get('speed_index_raw')))
                             if v not in (None, '', '0')}
        row['race_name'] = row['race_name'] or d.get('race_name') or ''
        row['grade'] = row['grade'] or (p.get('extra') or {}).get('grade') or ''
        row['favorite'] = row['favorite'] or p.get('favorite') == 'Y'
        odds = _int(p.get('odds_raw'))
        pp_odds = f'{odds / 100:.2f}' if odds else ''
        row['long_comment'] = d.get('long_comment') or ''
        provenance = f"PP line first published {p['first_seen_as_of']} (sightings {p.get('sightings')}"
        if p.get('conflicts'):
            provenance += f", {p['conflicts']} conflicting version(s) kept in pp_line_versions"
        row['provenance'].append(provenance + ')')
        if has_chart:
            if not row['odds']:
                row['odds'] = pp_odds
            return
        row['status'] = 'STARTER'
        row['finish'] = p.get('official_finish') or ''
        if p.get('dead_heat') == 'Y':
            row['finish_notes'].append('dead heat')
        if p.get('dq') == 'Y':
            row['finish_notes'].append('disqualified (official placing shown)')
        if p.get('claimed') == 'Y':
            row['finish_notes'].append('claimed')
        row['field_size'] = _int(p.get('number_of_starters'))
        row['furlongs'], row['distance'] = distance(p.get('distance_id'), p.get('distance_unit'))
        row['surface'] = surface_category(course=p.get('course_type'), surface=p.get('surface'))
        row['surface_label'] = f"{p.get('surface') or ''}/{p.get('course_type') or ''} (PP codes)"
        row['condition'] = p.get('track_condition') or ''
        row['race_type'] = p.get('race_type') or ''
        row['purse'] = p.get('purse_usd') or ''
        row['claim_price'] = p.get('max_claim_price') if p.get('max_claim_price') not in (None, '', '0', '0.00') else ''
        breed = p.get('breed') or ''
        audit = p.get('race_time_audit') or {}
        if audit.get('decoded_seconds') is not None:
            row['win_time'] = {'seconds': audit['decoded_seconds'], 'label': fmt_seconds(audit['decoded_seconds']),
                               'source': f"PP line, decoded {audit.get('method')}",
                               'flag': audit['category'] if audit['category'] != TRUSTED else '', 'reason': audit.get('reason') or ''}
        elif audit:
            row['win_time'] = {'seconds': None, 'label': '', 'source': 'PP line', 'flag': audit.get('category') or 'MISSING',
                               'reason': audit.get('reason') or ''}
        if breed == 'TB':      # fractions share the verified packed M SS hh encoding of the TB winner time
            row['fractions'] = [fmt_seconds(s) for s in (decode_packed_msshh(f.get('Time')) for f in d.get('fractions', [])
                                                         if f.get('Fraction') != 'W' and f.get('FractionPrint') == 'Y') if s]
        else:
            row['fractions'] = [f"raw {f.get('Time')}" for f in d.get('fractions', [])
                                if f.get('Fraction') != 'W' and f.get('FractionPrint') == 'Y' and f.get('Time') not in ('0', '')]
        for call in d.get('points_of_call', []):
            if call.get('PointOfCallPrint') == 'Y' and _int(call.get('Position')):
                behind = _int(call.get('LengthsBehind'))
                row['calls'].append({'call': {'S': 'Start', 'F': 'Fin'}.get(call['PointOfCall'], call['PointOfCall']),
                                     'position': call['Position'],
                                     'lengths': f'{behind / 100:g}' if behind is not None else ''})
        final = next((c for c in d.get('points_of_call', []) if c.get('PointOfCall') == 'F'), None)
        if final:
            behind = _int(final.get('LengthsBehind')) or 0
            row['beaten_lengths'] = '0 (winner)' if row['finish'] == '1' else f'{behind / 100:g}'
        row['odds'] = pp_odds
        row['weight'] = p.get('weight') or ''
        row['jockey_id'], row['trainer_id'] = p.get('jockey_id') or '', p.get('trainer_id') or ''
        row['jockey'] = idx.jockeys.get(row['jockey_id'], '')
        row['trainer'] = idx.trainers.get(row['trainer_id'], '')
        row['comment'] = p.get('short_comment') or ''
        row['post'], row['program'] = p.get('post_position') or '', p.get('program_number') or ''
        row['equipment'], row['medication'] = p.get('equipment') or '', p.get('medication') or ''
        indiv = p.get('indiv_time')
        if indiv and indiv.get('decoded_seconds') is not None:
            row['individual_time'] = {'seconds': indiv['decoded_seconds'], 'label': fmt_seconds(indiv['decoded_seconds']),
                                      'trusted': indiv['category'] == TRUSTED, 'category': indiv['category'],
                                      'source': f"PP line, decoded {indiv.get('method')}"}
        else:
            row['individual_time'] = {'seconds': None, 'category': (indiv or {}).get('category') or 'NOT_RECORDED',
                                      'reason': (indiv or {}).get('reason') or 'not recorded in the source'}

    @staticmethod
    def _apply_card(row, s, full):
        row['sources'].append('PP CARD ENTRY')
        row['owner'] = row['owner'] or s.get('owner') or ''
        row['race_name'] = row['race_name'] or s.get('race_name') or ''
        row['grade'] = row['grade'] or s.get('grade') or ''
        if not full:
            return
        scratched = (s.get('scratch_indicator') or '').strip() not in ('', 'N')
        row['status'] = 'SCRATCHED' if scratched else 'ENTERED'
        row['finish'] = 'Scratched (card)' if scratched else 'No result in source'
        row['field_size'] = _int(s.get('number_of_runners'))
        row['furlongs'], row['distance'] = distance(s.get('distance_id'), s.get('distance_unit'), s.get('distance_published'))
        row['surface'] = surface_category(course=s.get('course_type'), surface=s.get('race_surface'))
        row['surface_label'] = f"{s.get('race_surface') or ''}/{s.get('course_type') or ''} (PP codes)"
        row['race_type'] = s.get('race_type') or ''
        row['race_class'] = ' '.join(x for x in (s.get('age_restriction'), s.get('sex_restriction')) if x)
        row['purse'] = s.get('purse_usd') or ''
        row['odds'] = f"ML {s['morning_line_odds']}" if s.get('morning_line_odds') else ''
        row['weight'] = s.get('weight') or ''
        row['jockey'], row['jockey_id'] = s.get('jockey') or '', s.get('jockey_id') or ''
        row['trainer'], row['trainer_id'] = s.get('trainer') or '', s.get('trainer_id') or ''
        row['post'], row['program'] = s.get('post_position') or '', s.get('program_number') or ''
        row['equipment'], row['medication'] = s.get('equipment') or '', s.get('medication') or ''
        row['provenance'].append('PP card entry (pre-race card; no official result in the 2023 charts)')

    @staticmethod
    def _pedigree(cards, charts):
        out = {}
        for s in sorted(cards, key=lambda s: s.get('race_date') or '', reverse=True):
            for field in ('sire', 'dam', 'color', 'foaling_area', 'foaling_year', 'sex'):
                if s.get(field) and field not in out:
                    out[field] = s[field]
        for c in charts:
            details = _json((c.get('extra') or {}).get('winners_details_json')) or {}
            if details.get('DAM_SIRE') and 'dam_sire' not in out:
                out['dam_sire'] = details['DAM_SIRE']
            if details.get('BREEDER') and 'breeder' not in out:
                out['breeder'] = details['BREEDER']
            if (details.get('BRED_LOCATION') or {}).get('DESCRIPTION') and 'bred_location' not in out:
                out['bred_location'] = details['BRED_LOCATION']['DESCRIPTION']
        return out

    @staticmethod
    def _connections(races):
        people = {}
        # A row may carry only the name or only the ID of a person; the pairs seen on other rows of
        # this horse connect them so one trainer is not counted twice.
        id_for_name = {(role, row[role]): row[f'{role}_id'] for row in races for role in ('trainer', 'jockey')
                       if row.get(role) and row.get(f'{role}_id')}
        for row in races:
            for role in ('trainer', 'jockey', 'owner'):
                name = row.get(role)
                ident = row.get(f'{role}_id', '') if role != 'owner' else ''
                if not name and not ident:
                    continue
                ident = ident or id_for_name.get((role, name), '')
                key = (role, ident or name)
                entry = people.setdefault(key, {'role': role, 'name': name or f'ID {ident}', 'id': ident, 'races': 0,
                                                'first': row['date'], 'last': row['date']})
                if name and entry['name'].startswith('ID '):
                    entry['name'] = name
                entry['races'] += 1
                entry['first'] = min(entry['first'] or row['date'], row['date'] or entry['first'])
                entry['last'] = max(entry['last'] or row['date'], row['date'] or entry['last'])
        order = {'trainer': 0, 'jockey': 1, 'owner': 2}
        newest_first = sorted(people.values(), key=lambda p: p['last'] or '', reverse=True)
        return sorted(newest_first, key=lambda p: order[p['role']])

    # -- workouts -------------------------------------------------------------------
    def _workouts(self, registration_id):
        staged = self.connect('workouts')
        rows, source = [], ''
        try:
            if _has_table(staged, 'workouts'):
                rows = [dict(r) for r in staged.execute('SELECT * FROM workouts WHERE registration_id=?', (registration_id,))]
                source = 'staging workouts (extra fields)'
        finally:
            if staged is not None:
                staged.close()
        if not source:
            prod = self.connect('production')
            try:
                if _has_table(prod, 'pp_workouts'):
                    rows = [dict(r) for r in prod.execute('SELECT * FROM pp_workouts WHERE registration_id=?', (registration_id,))]
                    source = 'production pp_workouts (core fields only)'
            finally:
                if prod is not None:
                    prod.close()
        decoded = {}
        audit = self.connect('time_audit')
        if audit is not None:
            try:
                if _has_table(audit, 'workout_times'):
                    for r in audit.execute('SELECT * FROM workout_times WHERE registration_id=?', (registration_id,)):
                        decoded[(r['work_track'], r['work_date'], r['distance_id'], r['timing_raw'])] = dict(r)
            finally:
                audit.close()
        out = []
        for w in rows:
            t = decoded.get((w['work_track'], w['work_date'], w['distance_id'], w['timing_raw']))
            unit = w.get('distance_unit') or (t or {}).get('distance_unit')
            furlongs, label = distance(w['distance_id'], unit, w.get('distance_published'))
            if t and t.get('furlongs') is not None:
                furlongs = t['furlongs']
            category = (t or {}).get('category') or 'NOT_AUDITED'
            seconds = (t or {}).get('decoded_seconds')
            course = w.get('course_type') or ''
            out.append({
                'date': w['work_date'], 'track': w['work_track'], 'distance': label, 'furlongs': furlongs,
                'raw_time': w['timing_raw'], 'seconds': seconds,
                'time_label': fmt_seconds(seconds) if seconds is not None else '',
                'trusted': category == TRUSTED, 'category': category, 'reason': (t or {}).get('reason') or '',
                'method': (t or {}).get('method') or '', 'sec_per_furlong': (t or {}).get('sec_per_furlong'),
                'ranking': w.get('ranking') or '', 'ranking_group': w.get('ranking_group') or '',
                'surface': surface_category(w.get('course_type_desc'), course, w.get('surface')),
                'surface_label': w.get('course_type_desc') or course, 'condition': w.get('track_condition') or '',
                'workout_type': w.get('workout_type') or '', 'workout_type_label': WORKOUT_TYPES.get(w.get('workout_type') or '', ''),
                'gate': w.get('gate') or '', 'dog': w.get('dog_indicator') or '', 'rider_type': w.get('rider_type') or '',
                'comment': w.get('comment') or '', 'published': w.get('first_seen_as_of') or '',
                'source_member': w.get('first_seen_member') or '', 'card_sha256': w.get('first_seen_card_sha256') or '',
                'sightings': w.get('sightings'), 'about': w.get('about_distance') or '',
            })
        return {'rows': out, 'available': bool(source), 'source': source, 'audited': audit is not None,
                'note': '' if source else 'Workout tables not found.'}

def parse_filters(args) -> dict:
    kind = args.get('kind', 'all')
    surface = (args.get('surface') or '').upper()
    order = args.get('order', 'desc')
    return {'date_from': (args.get('date_from') or '')[:10], 'date_to': (args.get('date_to') or '')[:10],
            'track': (args.get('track') or '').strip().upper()[:8],
            'surface': surface if surface in SURFACES else '',
            'distance': (args.get('distance') or '').strip()[:8],
            'kind': kind if kind in ('all', 'races', 'workouts') else 'all',
            'order': order if order in ('asc', 'desc') else 'desc'}


def _matches(row, f):
    date = row.get('date') or ''
    if f['date_from'] and date < f['date_from']:
        return False
    if f['date_to'] and date > f['date_to']:
        return False
    if f['track'] and (row.get('track') or '').upper() != f['track']:
        return False
    if f['surface'] and row.get('surface') != f['surface']:
        return False
    if f['distance']:
        want = _float(f['distance'])
        if want is None or row.get('furlongs') is None or abs(row['furlongs'] - want) > 0.01:
            return False
    return True


def filter_page(rows, f, page, per_page=HISTORY_PAGE):
    chosen = sorted((r for r in rows if _matches(r, f)),
                    key=lambda r: (r.get('date') or '', r.get('track') or '', r.get('race_number') or 0),
                    reverse=f['order'] == 'desc')
    last = max(1, (len(chosen) + per_page - 1) // per_page)
    page = max(1, min(page, last))
    return {'rows': chosen[(page - 1) * per_page: page * per_page], 'total': len(chosen), 'all': len(rows),
            'page': page, 'last_page': last}


def distance_options(*row_lists):
    seen = {}
    for rows in row_lists:
        for r in rows:
            if r.get('furlongs') is not None:
                key = f"{round(r['furlongs'], 2):g}"
                seen.setdefault(key, r.get('distance') or key)
    return sorted(seen.items(), key=lambda kv: float(kv[0]))


STORE = HorseHistory()
