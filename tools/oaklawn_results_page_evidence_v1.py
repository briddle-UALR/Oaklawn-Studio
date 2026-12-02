#!/usr/bin/env python3
"""Use the locally saved Oaklawn results pages as partial, track-official verification evidence.

data/oaklawn_public/results_html/<date>.html are saved copies of oaklawn.com results pages
(win/place/show and scratches only; no full finishing order). They provide separate evidence and
of the Equibase charts. Nothing is fetched: the pages are re-parsed with the existing
tools/stage_oaklawn_results_v2.py, and the regenerated labels must equal
results_labels_review_v2.csv before anything is used.

Each race becomes a chart with its top three starters (positions 1-3) and its scratches, sent
through racing_verification_batch_v1 as source type TRACK_OFFICIAL. Because it lists only part
of the field, a full agreement is recorded as INCOMPLETE and never changes a race's status; any
disagreement on the top three or the scratches is recorded as CONFLICT. Races whose labels are
not fully matched are skipped. Each row carries the results page's own SHA-256.

    python tools/oaklawn_results_page_evidence_v1.py            # dry run on a temporary copy
    python tools/oaklawn_results_page_evidence_v1.py --commit   # backed-up write to the archive
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'tools', ROOT / 'web', ROOT / 'models'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PUBLIC = ROOT / 'data' / 'oaklawn_public'
HTML_DIR = PUBLIC / 'results_html'
LABELS = PUBLIC / 'results_labels_review_v2.csv'
POSITION = {'WIN': 1, 'PLACE': 2, 'SHOW': 3}


def _read(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def regenerated_labels(root: Path = ROOT) -> list[dict]:
    """Re-parse the saved pages with the existing parser into a scratch folder."""
    import stage_oaklawn_results_v2 as st
    from contextlib import redirect_stdout
    from io import StringIO
    with tempfile.TemporaryDirectory() as tmp:
        with redirect_stdout(StringIO()):
            st.run(root, HTML_DIR, PUBLIC / 'overnight_entries_review_v5.csv', Path(tmp))
        return _read(Path(tmp) / 'results_labels_review_v2.csv')


def evidence_files(labels: list[dict], html_dir: Path = HTML_DIR) -> tuple[list[tuple[str, bytes]], dict]:
    """One JSON chart per racing date; skipped races are reported, never guessed."""
    by_race = defaultdict(list)
    for r in labels:
        by_race[(r['race_date'], int(r['race_number']))].append(r)
    files, report = [], {'races': 0, 'skipped': []}
    per_date = defaultdict(list)
    for (day, n), rows in sorted(by_race.items()):
        statuses = Counter(r['result_status'] for r in rows)
        if any(r['match_status'] != 'SOURCE_MATCHED_REVIEW' for r in rows) or statuses.get('NOT_REPORTED') \
                or any(statuses.get(k) != 1 for k in POSITION):
            report['skipped'].append({'race': f'OP:{day}:{n}', 'why': dict(statuses)})
            continue
        page = html_dir / f'{day}.html'
        sha = hashlib.sha256(page.read_bytes()).hexdigest()
        for r in rows:
            if r['result_status'] in POSITION:
                status, pos = 'STARTER', POSITION[r['result_status']]
            elif r['result_status'] == 'SCRATCH':
                status, pos = 'SCRATCHED', ''
            else:
                continue                      # also-rans: finishing position not published on the page
            per_date[day].append({'race_date': day, 'track': 'OP', 'race_number': n, 'horse': r['horse'],
                                  'program_number': r['program_number'], 'runner_status': status, 'finish_position': pos,
                                  'source_name': 'OAKLAWN_RESULTS_PAGE (saved copy)', 'source_url': r['source_url'],
                                  'source_file': f'results_html/{day}.html', 'source_sha256': sha,
                                  'permission_note': 'locally saved copy used read-only; not fetched'})
        report['races'] += 1
    for day, rows in sorted(per_date.items()):
        files.append((f'oaklawn_results_page_{day}.json', json.dumps({'rows': rows}, indent=1).encode()))
    return files, report


def apply(conn, files, root: Path, store: Path | None = None) -> dict:
    import racing_verification_batch_v1 as vb
    return vb.process_batch(conn, files, source_type='TRACK_OFFICIAL',
                            description='Oaklawn results pages (win/place/show + scratches), saved copies in data/oaklawn_public/results_html',
                            uploaded_by='results-page evidence tool', root=root, store=store)


def summarize(report: dict) -> dict:
    out = Counter()
    conflicts = []
    for f in report['files']:
        for r in f.get('races', []):
            out[r['outcome']] += 1
            if r['outcome'] == 'CONFLICT':
                conflicts.append({'race': r['race_key'], 'differences': r['differences']})
    return {'outcomes': dict(out), 'conflicts': conflicts, 'files': {f['filename']: f['outcome'] for f in report['files']}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--commit', action='store_true')
    a = ap.parse_args(argv)
    if a.commit:                                 # Phase 2D protected-write guard: refused before anything is read
        import protected_write_guard_v1 as _pwg
        message = _pwg.refusal('Results-page evidence (--commit)', PUBLIC.parent / 'oaklawn_public.sqlite3')
        if message:
            print('refused:', message)
            return 2
    fresh, saved = regenerated_labels(), _read(LABELS)
    key = lambda r: json.dumps(r, sort_keys=True)
    if Counter(map(key, fresh)) != Counter(map(key, saved)):
        print('[STOPPED] results_labels_review_v2.csv does not match a fresh parse of results_html; nothing used.')
        return 2
    print(f'[CHECKED] {len(saved)} labels match a fresh parse of {len(list(HTML_DIR.glob("*.html")))} saved pages')
    files, prep = evidence_files(saved)
    print(f'[PREPARED] {prep["races"]} races; skipped {len(prep["skipped"])}: {prep["skipped"]}')
    db = PUBLIC.parent / 'oaklawn_public.sqlite3'
    if a.commit:
        from verification_data import writer
        with writer('results_page_evidence') as conn:
            report = apply(conn, files, ROOT)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'copy.sqlite3'
            with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as s, closing(sqlite3.connect(copy)) as d:
                s.backup(d)
            with closing(sqlite3.connect(copy)) as conn:
                report = apply(conn, files, Path(tmp), store=Path(tmp) / 'store')
                conn.commit()
    print(json.dumps(summarize(report), indent=2, default=str))
    print('[COMMITTED]' if a.commit else '[DRY RUN on a temporary copy] add --commit to record the evidence')
    return 0


if __name__ == '__main__':
    sys.exit(main())
