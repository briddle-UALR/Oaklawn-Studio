"""Read-only inventory of official charts and independent verification needs."""
from __future__ import annotations

import csv
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import racing_multitrack_v1 as mt
import racing_verification_v1 as rv

CHART_STAGING = ROOT / 'data' / 'oaklawn_public' / 'chart_imports_v1' / 'staging'
GPS_URL = 'https://www.equibase.com/premium/pubGpsChart.cfm?CY=USA&DAY=D&DT={m:02d}%2F{d:02d}%2F{y}&RN={n}&TRK={trk}'
GPS_URL_TRACKS = {'OP'}       # pattern confirmed by saved charts only for Oaklawn so far
URL_BASIS = ('Built from the Equibase GPS chart pattern in manifest/approved_sources.csv (confirmed by 2 saved '
             'Oaklawn charts). Not checked: open it yourself in a browser; an Equibase account may be needed.')
MANIFEST_FIELDS = ['race_key', 'race_date', 'track', 'race_number', 'origin', 'horse_count', 'starters', 'non_runners',
                   'official_chart_available', 'official_chart_files',
                   'chart_uploaded_for_verification', 'verification_status', 'acquisition_status',
                   'approved_for_training', 'notes']
CHECKLIST_FIELDS = ['race_date', 'track', 'race_number', 'post_time_local', 'starters', 'needed', 'acquisition_status',
                    'chart_url', 'url_basis', 'saved_filename', 'date_obtained', 'notes']


# ---------------------------------------------------------------- local files

def _csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def staged_charts(staging: Path = CHART_STAGING) -> dict[str, dict]:
    """race_key -> staged Equibase chart (rows + race details), from the existing PDF importer."""
    out = {}
    for horses in sorted(staging.glob('*_HORSES.csv')) if staging.is_dir() else []:
        rows = _csv(horses)
        race_file = horses.with_name(horses.name.replace('_HORSES.csv', '_RACE.csv'))
        race = _csv(race_file)[0] if race_file.is_file() else {}
        if not rows:
            continue
        key = mt.race_key(rows[0]['track'], rows[0]['race_date'], rows[0]['race_number'])
        out[key] = {'rows': rows, 'race': race, 'horses_csv': horses, 'pdf': rows[0].get('source_file', ''),
                    'pdf_sha256': rows[0].get('source_sha256', ''), 'source_url': rows[0].get('source_url', '')}
    return out


# ---------------------------------------------------------------- manifest

def gps_chart_url(key: str) -> str:
    track, d, n = key.split(':')
    if track not in GPS_URL_TRACKS:
        return ''
    y, m, dd = (int(x) for x in d.split('-'))
    return GPS_URL.format(m=m, d=dd, y=y, n=int(n), trk=track)


def _rel(p, root: Path) -> str:
    try:
        return Path(p).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


def build_manifest(conn, charts: dict[str, list[str]], *, chart_hashes: dict[str, str] | None = None) -> list[dict]:
    """charts: race_key -> local official chart files (relative paths)."""
    notes = {}
    chart_hashes = chart_hashes or {}
    status = rv.statuses(conn)
    # A chart counts as uploaded only when it was a full comparison (matched or conflicting).
    # Partial evidence (e.g. a top-3 results page -> INCOMPLETE) leaves the chart still needed.
    uploaded = {k for k, st in status.items() if st in ('MATCHED_PENDING_APPROVAL', 'CONFLICT')}
    if rv.has_table(conn, 'verification_comparisons'):
        for (k,) in conn.execute("SELECT DISTINCT race_key FROM verification_comparisons WHERE outcome='INCOMPLETE'"):
            notes[k] = (notes.get(k, '') + '; ' if notes.get(k) else '') + 'partial evidence (top 3/scratches) agrees; full chart still needed'
    imported = {}
    if rv.has_table(conn, 'results_races'):
        for key, st, nr in conn.execute('''SELECT race_key, SUM(runner_status='STARTER'), SUM(runner_status='NON_RUNNER')
                                           FROM results_entries GROUP BY race_key'''):
            imported[key] = (st, nr)
    rows = []
    for key, d, n, origin in rv.archive_race_keys(conn):
        st, nr = imported.get(key, (0, 0))
        same_source = bool(chart_hashes.get(key) and chart_hashes[key] in rv.archived_source_hashes(conn, key))
        rows.append(_manifest_row(key, origin, st, nr, charts.get(key, []), key in uploaded,
                                  status.get(key, 'UNVERIFIED'), notes.get(key, ''), same_source=same_source))
    for key in sorted(set(charts) - {r['race_key'] for r in rows}):
        rows.append(_manifest_row(key, 'LOCAL_CHART_ONLY', '', '', charts[key], key in uploaded, 'NOT_ARCHIVED',
                                  notes.get(key, '')))
    return rows


def _manifest_row(key, origin, starters, non_runners, chart_files, uploaded, status, note, *, same_source=False):
    track, d, n = key.split(':')
    if status == 'APPROVED':
        acq = 'DONE'
    elif same_source and not uploaded:
        acq = 'NEEDS_INDEPENDENT_SOURCE'   # archived from the chart itself
    elif uploaded:
        acq = 'UPLOADED'
    elif chart_files:
        acq = 'ON_FILE_NOT_UPLOADED' if origin != 'LOCAL_CHART_ONLY' else 'CHART_ONLY_NOT_ARCHIVED'
    else:
        acq = 'NEEDED'
    total = (int(starters) + int(non_runners)) if str(starters) != '' else ''
    return {'race_key': key, 'race_date': d, 'track': track, 'race_number': int(n), 'origin': origin,
            'horse_count': total, 'starters': starters, 'non_runners': non_runners,
            'official_chart_available': 'yes' if chart_files else 'no', 'official_chart_files': ' | '.join(chart_files),
            'chart_uploaded_for_verification': 'yes' if uploaded else 'no', 'verification_status': status,
            'acquisition_status': acq, 'approved_for_training': 'yes' if status == 'APPROVED' else 'no', 'notes': note}


def build_checklist(manifest: list[dict], times: dict[str, str] | None = None) -> list[dict]:
    times = times or {}
    out = []
    for m in manifest:
        if m['acquisition_status'] in ('DONE', 'UPLOADED', 'CHART_ONLY_NOT_ARCHIVED'):
            continue
        if m['acquisition_status'] == 'NEEDS_INDEPENDENT_SOURCE':
            needed, url, basis = 'Independent official chart from a different source', '', ''
        elif m['acquisition_status'] == 'ON_FILE_NOT_UPLOADED':
            needed, url, basis = 'Upload the chart already on file: ' + m['official_chart_files'], '', 'Already on disk.'
        else:
            url = gps_chart_url(m['race_key'])
            needed, basis = 'Official Equibase chart (GPS chart PDF), printed/saved by hand', URL_BASIS if url else 'No confirmed link pattern for this track.'
        out.append({'race_date': m['race_date'], 'track': m['track'], 'race_number': m['race_number'],
                    'post_time_local': times.get(m['race_key'], ''), 'starters': m['starters'], 'needed': needed,
                    'acquisition_status': m['acquisition_status'], 'chart_url': url, 'url_basis': basis,
                    'saved_filename': '', 'date_obtained': '', 'notes': m['notes']})
    return out


def csv_text(fields: list[str], rows: list[dict]) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def live(conn, *, root: Path = ROOT, staging: Path = CHART_STAGING) -> tuple[list[dict], list[dict]]:
    """Fast manifest + checklist (no PDF reading) for Oaklawn Studio."""
    staged = staged_charts(staging)
    charts = {key: [_rel(chart['horses_csv'].parent.parent / 'pdf' / chart['pdf'], root)]
              for key, chart in staged.items()}
    hashes = {key: chart['pdf_sha256'] for key, chart in staged.items()}
    times = dict(conn.execute('SELECT race_key, post_time_local FROM results_races')) if rv.has_table(conn, 'results_races') else {}
    manifest = build_manifest(conn, charts, chart_hashes=hashes)
    return manifest, build_checklist(manifest, times)
