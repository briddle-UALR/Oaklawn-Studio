"""Track names and search aliases, resolved to the original database identifiers."""
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata


DATA = Path(__file__).resolve().parents[1] / 'data'
ARCHIVED_DATA = Path(os.environ.get('OneDrive') or Path.home() / 'OneDrive') / 'Desktop' / 'OaklawnTabNet' / 'data'


def source_path(relative):
    """Use existing source files in place. Callers open these databases read-only."""
    local = DATA / relative
    archived = ARCHIVED_DATA / relative
    return archived if not local.is_file() and archived.is_file() else local


def equibase_path():
    configured = os.environ.get('OAKLAWN_EQUIBASE_DB')
    return Path(configured).expanduser() if configured else source_path('equibase_2023.sqlite3')


# Common display names and aliases supplemented from the local Equibase track dictionary.
# Locations: Oaklawn's address, HISA Racing Jurisdictions, and NYRA's racetrack directory.
KNOWN = {
    'OP': ('Oaklawn Park', ('Oak', 'Oaklawn Racing Casino Resort', 'Oaklawn Racing and Gaming', 'Hot Springs Arkansas', 'Hot Springs AR')),
    'CD': ('Churchill Downs', ('Louisville Kentucky', 'Louisville KY')),
    'GP': ('Gulfstream Park', ('Hallandale Beach Florida', 'Hallandale Beach FL')),
    'SA': ('Santa Anita Park', ('Santa Anita', 'Arcadia California', 'Arcadia CA')),
    'KEE': ('Keeneland', ('Keeneland Race Course', 'Lexington Kentucky', 'Lexington KY')),
    'SAR': ('Saratoga Race Course', ('Saratoga', 'Saratoga Springs New York', 'Saratoga Springs NY')),
    'AQU': ('Aqueduct Racetrack', ('Aqueduct', 'The Big A')),
    'BAQ': ('Belmont at the Big A', ('Belmont at Aqueduct',)),
}


def _normalize(value):
    decomposed = unicodedata.normalize('NFKD', value.casefold())
    return ' '.join(re.findall(r'[^\W_]+', ''.join(c for c in decomposed if not unicodedata.combining(c))))


@lru_cache(maxsize=4)
def _catalog(path, stamp):
    rows = {}
    if stamp is not None:
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
                for code, name, aliases in conn.execute('SELECT track_code, name, aliases_json FROM tracks'):
                    try:
                        aliases = json.loads(aliases)
                    except (ValueError, TypeError):
                        aliases = []
                    rows[code] = (name or code, tuple(alias for alias in aliases if isinstance(alias, str) and alias))
        except sqlite3.Error:
            pass
    for code, (name, aliases) in KNOWN.items():
        old_name, old_aliases = rows.get(code, (name, ()))
        rows[code] = (name, tuple(dict.fromkeys((old_name, *old_aliases, *aliases))))
    return rows


def catalog():
    path = equibase_path()
    try:
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        stamp = None
    return _catalog(path, stamp)


def track_name(value):
    code = str(value or '').upper()
    return (KNOWN.get(code) or catalog().get(code, (value or '—', ())))[0]


def track_label(value):
    name = track_name(value)
    return f'{name} ({value})' if value and name != value else name


def track_codes(query, available=None):
    query = query.strip()
    suffix = re.search(r'\(([A-Za-z0-9]{1,8})\)$', query)
    code = (suffix.group(1) if suffix else query).upper()
    allowed = set(available) if available is not None else None
    if code in (KNOWN if allowed is None else allowed):
        return (code,)
    tracks = catalog()
    allowed = set(tracks) if allowed is None else allowed
    if code in allowed:
        return (code,)
    normalized = _normalize(query)
    if not normalized:
        return ()
    exact = tuple(sorted(key for key in allowed if key in tracks and
                         normalized in map(_normalize, (tracks[key][0], *tracks[key][1]))))
    if exact:
        return exact
    matches = tuple(sorted(key for key in allowed if key in tracks and any(
        normalized in text or normalized.replace(' ', '') in text.replace(' ', '')
        for text in map(_normalize, (key, tracks[key][0], *tracks[key][1])))))
    return matches or ((code,) if available is None else ())


def track_suggestions(available=None):
    tracks = catalog()
    labels = []
    for code in (available if available is not None else tracks):
        name = tracks.get(code, (code, ()))[0]
        labels.append(f'{name} ({code})' if name != code else code)
    return sorted(labels, key=str.casefold)
