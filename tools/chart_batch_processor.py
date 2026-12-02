#!/usr/bin/env python3
"""Process already-downloaded horse racing charts, offline, into a staging review table.

NEVER accesses racing websites. NEVER modifies race_results or models.
The user must verify all finishes against original charts before importing to training.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

STAGING_DDL = '''
CREATE TABLE IF NOT EXISTS official_chart_batch_files (
 sha256 TEXT PRIMARY KEY, filename TEXT NOT NULL, local_path TEXT NOT NULL,
 size_bytes INTEGER NOT NULL, pages INTEGER, text_characters INTEGER,
 extracted_horses INTEGER NOT NULL, identified_races INTEGER NOT NULL,
 status TEXT NOT NULL, notes TEXT NOT NULL, processed_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS official_chart_batch_horses (
 sha256 TEXT NOT NULL, race_date TEXT, track TEXT, race_number INTEGER,
 horse TEXT, program_number INTEGER, finish_position INTEGER,
 jockey TEXT, trainer TEXT, distance_furlongs REAL, surface TEXT,
 final_odds REAL, source_page INTEGER, review_status TEXT NOT NULL,
 raw_row_json TEXT NOT NULL,
 PRIMARY KEY(sha256, source_page, race_date, track, race_number, program_number, horse)
);
'''


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_pdf(path):
    import pymupdf
    document = pymupdf.open(stream=path, filetype='pdf') if isinstance(path, bytes) else pymupdf.open(str(path))
    with document as pdf:
        if not pdf.is_pdf:
            raise ValueError('not a PDF')
        texts = [p.get_text('text', sort=True) for p in pdf]
        return len(pdf), '\n'.join(texts)


def as_native(v):
    # Pandas and numpy scalar conversion; leave JSON valid and readable.
    if v is None:
        return None
    try:
        import pandas as pd
        if pd.isna(v):
            return None
    except (ValueError, TypeError):
        pass
    if hasattr(v, 'item'):
        return v.item()
    return v


def parse_label(name):
    m = re.search(r'(?:Oaklawn|OP)[_-]?(20\d{2}-\d{2}-\d{2})[_-]?(?:Race|R)[_-]?(\d{1,2})', name, re.I)
    if not m:
        return None, None
    try:
        return datetime.strptime(m.group(1), '%Y-%m-%d').date().isoformat(), int(m.group(2))
    except ValueError:
        return None, None


def validate_race_rows(records):
    # Structural cues are REVIEW FLAGS only; even a clean-looking race might be missing entrants.
    reasons = []
    if not records:
        return ['no horse rows parsed']
    if len(records) < 3:
        reasons.append(f'only {len(records)} horses parsed')
    positions = [r.get('finish_position') for r in records]
    pgms = [r.get('program_number') for r in records]
    horses = [str(r.get('horse') or '').strip().casefold() for r in records]
    if any(p is None for p in positions):
        reasons.append('some finishing positions are missing/uncertain')
    elif sorted(positions) != list(range(1, len(positions)+1)):
        reasons.append('finishing positions not contiguous (possible scratch/DQ/dead heat/layout issue)')
    if any(p is None for p in pgms) or len(set(pgms)) != len(pgms):
        reasons.append('program numbers missing or repeated')
    if not all(horses) or len(set(horses)) != len(horses):
        reasons.append('horse names missing or repeated')
    if any(r.get('race_date') is None or not r.get('track') or r.get('race_number') is None for r in records):
        reasons.append('race identity incomplete')
    return reasons


def use_backup(db_path, backup_dir):
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup_path = backup_dir / f'race_history_before_chart_batch_{timestamp}.sqlite3'
    with sqlite3.connect(db_path) as src, sqlite3.connect(backup_path) as dest:
        src.backup(dest)
    print('SQLite backup:', backup_path)


# OAKLAWN_CSV_LOCK_FALLBACK_V1
CSV_OUTPUTS = {}


def write_csv(path, fields, items):
    """Write a normal report or fall back to a new copy if Excel locks it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(target):
        with target.open('w', encoding='utf-8-sig', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(items)

    try:
        save(path)
        actual = path
    except PermissionError:
        # Excel/OneDrive may deny writes to a CSV opened by the user.
        # NEVER close Excel, overwrite another file, or discard extracted rows.
        alternative_dir = path.parent / 'unlocked_exports'
        alternative_dir.mkdir(parents=True, exist_ok=True)
        suffix = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        actual = alternative_dir / f'{path.stem}_{suffix}{path.suffix}'
        save(actual)
        print(f'LOCKED CSV: {path.name} (left untouched)')
        print(f'NEW REVIEW COPY: {actual}')
    CSV_OUTPUTS[path.name] = actual
    return actual



def run(project, folder, force=False, backup=True):
    project = Path(project).expanduser().resolve()
    folder = Path(folder).expanduser().resolve() if folder else project / 'data' / 'official_race_charts'
    db_path = project / 'data' / 'race_history.sqlite3'
    import protected_write_guard_v1 as _pwg      # Phase 2D: the training-history database is protected
    _pwg.assert_writable(db_path, action='Chart batch into race_history.sqlite3')
    _pwg.assert_writable(folder, action='Chart batch folder')
    if not db_path.is_file():
        raise RuntimeError(f'Existing SQLite database not found: {db_path}. Nothing created.')
    folder.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(p for p in folder.rglob('*.pdf') if p.is_file())
    export = folder / 'batch_processing'
    export.mkdir(parents=True, exist_ok=True)
    texts = export / 'extracted_text'
    texts.mkdir(parents=True, exist_ok=True)
    print(f'Existing database: {db_path}')
    print(f'Local PDF folder: {folder}')
    print(f'PDF files found: {len(pdfs)}')
    if not pdfs:
        print('No PDFs to process. Save official charts as PDF into this folder, then run again.')
        return
    try:
        sys.path.insert(0, str(project / 'tools'))
        from results_parser import extract_results
    except ImportError as exc:
        raise RuntimeError(f'Could not import tools/results_parser.py: {exc}. Use the project virtual environment.') from exc
    if backup:
        use_backup(db_path, project / 'data' / 'backups')
    n_new = n_skipped = n_failed = 0
    with sqlite3.connect(db_path) as cx:
        cx.executescript(STAGING_DDL)
        known = {row[0] for row in cx.execute('SELECT sha256 FROM official_chart_batch_files')}
        for path in pdfs:
            try:
                data = path.read_bytes()
                if not data.startswith(b'%PDF-'):
                    raise ValueError('not a PDF document')
                digest = hashlib.sha256(data).hexdigest()
                if digest in known and not force:
                    n_skipped += 1
                    print('UNCHANGED:', path.name)
                    continue
                pages, text = read_pdf(path)
                (texts / f'{digest[:24]}.txt').write_text(text, encoding='utf-8')
                warnings = []
                entries = []
                races = []
                try:
                    result = extract_results(data)
                    warnings.extend(result.warnings)
                    races = result.races
                    entries = [{k: as_native(v) for k, v in row.items()} for row in result.entries.to_dict('records')]
                except Exception as exc:
                    warnings.append(f'parser exception: {type(exc).__name__}: {exc}')
                if not entries:
                    # Fallback for the GPS print-to-PDF layout. Uses saved local file text only.
                    from gps_chart_parser import extract_gps_entries
                    gps_entries, gps_races, gps_warnings = extract_gps_entries(text)
                    if gps_entries:
                        entries = gps_entries
                        races = gps_races
                        print(f'GPS FORMAT PARSED: {path.name} | {len(entries)} horse rows')
                    warnings.extend(gps_warnings)
                filename_date, filename_race = parse_label(path.name)
                if filename_date and races and any(r.get('race_date') != filename_date for r in races):
                    warnings.append('PDF race date disagrees with filename')
                if filename_race and races and all(r.get('race_number') != filename_race for r in races):
                    warnings.append('PDF race number disagrees with filename')
                if len(text.strip()) < 150:
                    warnings.append('PDF has little extractable text (possibly image-only or dynamic print)')
                grouped = defaultdict(list)
                for entry in entries:
                    group = (entry.get('race_date'), entry.get('track'), entry.get('race_number'))
                    grouped[group].append(entry)
                for group, rr in grouped.items():
                    reasons = validate_race_rows(rr)
                    if reasons:
                        warnings.append(f'{group}: ' + '; '.join(reasons))
                # Every extracted entry needs independent chart/starting-field review.
                status = 'REVIEW_CANDIDATE_ROWS' if entries else 'NO_HORSE_ROWS_PARSED'
                if any('disagrees' in w for w in warnings):
                    status = 'CHECK_PDF_IDENTITY'
                note = ' | '.join(dict.fromkeys(warnings))[:1800]
                cx.execute('''INSERT OR REPLACE INTO official_chart_batch_files
                    (sha256,filename,local_path,size_bytes,pages,text_characters,
                     extracted_horses,identified_races,status,notes,processed_utc)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                    (digest,path.name,str(path),len(data),pages,len(text),len(entries),len(races),status,note,now()))
                cx.execute('DELETE FROM official_chart_batch_horses WHERE sha256=?', (digest,))
                for item in entries:
                    cx.execute('''INSERT OR REPLACE INTO official_chart_batch_horses
                        (sha256,race_date,track,race_number,horse,program_number,finish_position,
                         jockey,trainer,distance_furlongs,surface,final_odds,source_page,review_status,raw_row_json)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                        (digest,item.get('race_date'),item.get('track'),item.get('race_number'),
                         item.get('horse'),item.get('program_number'),item.get('finish_position'),
                         item.get('jockey'),item.get('trainer'),item.get('distance_furlongs'),
                         item.get('surface'),item.get('final_odds'),item.get('source_page'),
                         'MANUAL_REVIEW_REQUIRED',json.dumps(item,ensure_ascii=False,default=str)))
                cx.commit()
                known.add(digest)
                n_new += 1
                print(f'PROCESSED: {path.name} | pages {pages} | horses {len(entries)} | {status}')
            except Exception as exc:
                n_failed += 1
                print(f'ERROR: {path.name} | {type(exc).__name__}: {exc}', file=sys.stderr)
        file_rows = [dict(zip(['sha256','filename','local_path','size_bytes','pages','text_characters','extracted_horses','identified_races','status','notes','processed_utc'],row)) for row in cx.execute(
            'SELECT sha256,filename,local_path,size_bytes,pages,text_characters,extracted_horses,identified_races,status,notes,processed_utc FROM official_chart_batch_files ORDER BY filename')]
        horse_rows = [dict(zip(['sha256','race_date','track','race_number','horse','program_number','finish_position','jockey','trainer','distance_furlongs','surface','final_odds','source_page','review_status'],row)) for row in cx.execute(
            'SELECT sha256,race_date,track,race_number,horse,program_number,finish_position,jockey,trainer,distance_furlongs,surface,final_odds,source_page,review_status FROM official_chart_batch_horses ORDER BY race_date,track,race_number,finish_position,horse')]
        raw_rows = cx.execute(
            'SELECT sha256, raw_row_json FROM official_chart_batch_horses ORDER BY race_date,track,race_number,finish_position,horse'
        ).fetchall()
        traincount = cx.execute('SELECT COUNT(*) FROM race_results').fetchone()[0]
    write_csv(export / 'PDF_PROCESSING_REPORT.csv', ['sha256','filename','local_path','size_bytes','pages','text_characters','extracted_horses','identified_races','status','notes','processed_utc'], file_rows)
    write_csv(export / 'HORSES_EXTRACTED_REVIEW_ONLY.csv', ['sha256','race_date','track','race_number','horse','program_number','finish_position','jockey','trainer','distance_furlongs','surface','final_odds','source_page','review_status'], horse_rows)
    # Preserve all fields the existing chart parser provides for detailed review.
    full = []
    full_columns = ['sha256', 'review_status']
    for digest, raw in raw_rows:
        row = json.loads(raw)
        row['sha256'] = digest
        row['review_status'] = 'MANUAL_REVIEW_REQUIRED'
        for k in row:
            if k not in full_columns:
                full_columns.append(k)
        full.append(row)
    write_csv(export / 'ALL_EXTRACTED_COLUMNS_REVIEW_ONLY.csv', full_columns, full)
    race_groups = defaultdict(list)
    for row in horse_rows:
        race_groups[(row['sha256'], row['race_date'], row['track'], row['race_number'])].append(row)
    race_audit = []
    for (digest, racedate, track, number), horses in sorted(race_groups.items(), key=lambda i: str(i[0])):
        reasons = validate_race_rows(horses)
        race_audit.append({
            'sha256': digest, 'race_date': racedate, 'track': track, 'race_number': number,
            'parsed_horses': len(horses),
            'parsed_finish_positions': sum(h['finish_position'] is not None for h in horses),
            'structural_flags': '; '.join(reasons),
            'review_status': 'MANUAL_REVIEW_REQUIRED',
        })
    write_csv(export / 'RACES_NEEDING_REVIEW.csv', ['sha256','race_date','track','race_number',
        'parsed_horses','parsed_finish_positions','structural_flags','review_status'], race_audit)
    total = Counter(r['status'] for r in file_rows)
    print('\n=== BATCH SUMMARY ===')
    print('PDFs processed this run:', n_new)
    print('Existing PDFs skipped:', n_skipped)
    print('PDFs with errors:', n_failed)
    print('Total chart files in catalog:', len(file_rows))
    print('Extracted horses awaiting verification:', len(horse_rows))
    print('Chart statuses:', dict(total))
    print('Unchanged race_results training rows:', traincount)
    print('Review files (actual saved locations):')
    for csv_path in CSV_OUTPUTS.values():
        print(' ', csv_path)
    print('No rows added to race_results; no model trained.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',required=True)
    p.add_argument('--folder',help='optional local folder holding saved PDFs')
    p.add_argument('--force', action='store_true', help='reprocess already recorded PDFs')
    p.add_argument('--no-backup', action='store_true', help='skip automatic SQLite backup')
    a=p.parse_args()
    try:
        run(a.project,a.folder,force=a.force,backup=not a.no_backup)
    except (RuntimeError, OSError, sqlite3.DatabaseError) as exc:
        print('BATCH STOPPED:', exc,file=sys.stderr)
        sys.exit(1)


if __name__=='__main__':
    main()
