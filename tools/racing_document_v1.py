#!/usr/bin/env python3
"""Racing-document classification, card-to-result matching and prediction readiness (V2.11).

Read-only over the development import database (tools/unified_import_v1.py); the only thing written is an append-only
side table of reviewer classification corrections (document_labels.sqlite3, next to the import database). The import
schema, saved records and original files are never changed.

Classification looks at what was EXTRACTED, not at the file format:
  PRE_RACE_FORM       pre-race information (morning lines, past-performance lines, workouts, a card adapter) and NO
                      finishing positions for the target race
  POST_RACE_RESULTS   finishing positions for the target race and no card-only information
  COMBINED            both
  UNKNOWN_INCOMPLETE  neither, nothing extracted, or no track/date: needs manual review
Winners of EARLIER races inside past-performance lines are history, never a result of the target race.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import unified_import_v1 as ui

LABELS = {'PRE_RACE_FORM': 'Pre-race form', 'POST_RACE_RESULTS': 'Post-race results', 'COMBINED': 'Combined document',
          'UNKNOWN_INCOMPLETE': 'Unknown or incomplete'}
CARD_ADAPTERS = {'EQUIBASE_PP_XML', 'DRF_PP_PDF_TEXT', 'DRF_PP_OCR', 'CARD_CSV_V1'}
STATUSES = ('Awaiting results', 'Results received', 'Awaiting verification', 'Verified', 'Incomplete', 'Conflicting records')
LABELS_DB = 'document_labels.sqlite3'


class ClassificationRefused(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- classification
def _finish(value):
    try:
        position = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return position if position > 0 else None


def classify(job: dict) -> dict:
    """Content-based label with the evidence behind it. `job` is an import job as returned by ImportStore.job()."""
    parsed = job.get('parsed') or {}
    races = parsed.get('races') or []
    entries = [e for r in races for e in r.get('entries', [])]
    results = [e for e in entries if e.get('result') and _finish(e['result'].get('finish_position')) is not None]
    # Results CSV retains source-supplied morning lines as unverified extras.
    morning = sum(bool(str(e.get('morning_line') or (e.get('extra') or {}).get('morning_line') or '').strip())
                  for e in entries)
    lines = sum(len(e.get('pp_lines') or []) for e in entries)
    works = sum(len(e.get('workouts') or []) for e in entries)
    history_wins = sum(1 for e in entries for line in (e.get('pp_lines') or []) if _finish(line.get('official_finish')) == 1)
    card_adapter = job.get('adapter') in CARD_ADAPTERS
    pre = bool(morning or lines or works or card_adapter)
    evidence = []
    if results:
        evidence.append(f'{len(results)} finishing position(s) for the target race')
    if morning:
        evidence.append(f'{morning} morning line(s)')
    if lines:
        evidence.append(f'{lines} past-performance line(s)')
    if works:
        evidence.append(f'{works} workout(s)')
    if card_adapter:
        evidence.append('read as a race card')
    if history_wins:
        evidence.append(f'{history_wins} earlier-race win(s) inside past-performance lines: history, not this race\'s result')
    missing = [k for k in ('track', 'race_date') if not parsed.get(k)]
    reviewable = job.get('status') in ('PREVIEWED', 'SAVED') and bool(entries) and not missing
    if not reviewable:
        reason = (f'job status {job.get("status")}' if job.get('status') not in ('PREVIEWED', 'SAVED')
                  else 'no horses extracted' if not entries else f'missing {" and ".join(missing)}')
        return {'label': 'UNKNOWN_INCOMPLETE', 'evidence': evidence + [reason], 'reviewable': False,
                'results': len(results), 'pre_race': pre,
                'history_wins': history_wins}
    label = 'COMBINED' if results and pre else 'POST_RACE_RESULTS' if results else 'PRE_RACE_FORM' if pre else 'UNKNOWN_INCOMPLETE'
    if label == 'UNKNOWN_INCOMPLETE':
        evidence.append('neither results nor pre-race information found')
    return {'label': label, 'evidence': evidence, 'reviewable': True, 'results': len(results), 'pre_race': pre,
            'history_wins': history_wins}


def validate_manual(auto: dict, label: str) -> None:
    """A reviewer may correct the label, but not into one the extracted content contradicts."""
    if label not in LABELS:
        raise ClassificationRefused('unknown document type')
    if not auto['reviewable']:
        raise ClassificationRefused('classification corrections require extracted entries, track and date')
    if label == 'PRE_RACE_FORM' and (auto['results'] or not auto['pre_race']):
        raise ClassificationRefused('a pre-race form needs card evidence and must be free of target-race finishes')
    if label in ('POST_RACE_RESULTS', 'COMBINED') and not auto['results']:
        raise ClassificationRefused('no finishing positions for the target race were extracted, so it cannot be marked as '
                                    'results; winners inside past-performance lines are earlier races')
    if label == 'COMBINED' and not auto['pre_race']:
        raise ClassificationRefused('no pre-race information (morning lines, past-performance lines or workouts) was '
                                    'extracted, so it cannot be a combined document')


class DocumentLabels:
    """Append-only reviewer corrections. The automatic label is never overwritten; the latest correction is shown."""

    def __init__(self, directory: Path):
        self.path = Path(directory).resolve() / LABELS_DB

    def _connect(self):
        if self.path.is_symlink():
            raise ClassificationRefused('the document classification store must be a local file')
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            conn.executescript('''CREATE TABLE IF NOT EXISTS labels (label_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL,
                              file_sha256 TEXT NOT NULL, auto_label TEXT NOT NULL, manual_label TEXT NOT NULL, reviewer TEXT NOT NULL,
                              reason TEXT, created_utc TEXT NOT NULL);
                              CREATE TRIGGER IF NOT EXISTS labels_no_update BEFORE UPDATE ON labels BEGIN SELECT RAISE(ABORT, 'append-only'); END;
                              CREATE TRIGGER IF NOT EXISTS labels_no_delete BEFORE DELETE ON labels BEGIN SELECT RAISE(ABORT, 'append-only'); END;
                              CREATE INDEX IF NOT EXISTS labels_job_file ON labels (job_id, file_sha256, label_id);''')
        except BaseException:
            conn.close()
            raise
        return conn

    def record(self, job: dict, label: str, reviewer: str, reason: str = '') -> None:
        reviewer = re.sub(r'\s+', ' ', reviewer or '').strip()
        if not reviewer or len(reviewer) > 60 or not reviewer.isprintable():
            raise ClassificationRefused('enter your name (1-60 characters) to correct a document type')
        auto = classify(job)
        validate_manual(auto, label)
        reason = (reason or '').strip()
        if len(reason) > 300:
            raise ClassificationRefused('the reason must be 300 characters or fewer')
        with closing(self._connect()) as conn:
            conn.execute('INSERT INTO labels (job_id, file_sha256, auto_label, manual_label, reviewer, reason, created_utc) '
                         'VALUES (?,?,?,?,?,?,?)', (job['job_id'], job['file_sha256'], auto['label'], label, reviewer,
                                                    reason, datetime.now(timezone.utc).isoformat(timespec='seconds')))

    def latest(self, job_id: int, file_sha256: str) -> dict | None:
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute('SELECT * FROM labels WHERE job_id = ? AND file_sha256 = ? ORDER BY label_id DESC LIMIT 1',
                               (job_id, file_sha256)).fetchone()
            return dict(row) if row else None


def effective(job: dict, labels: DocumentLabels) -> dict:
    auto = classify(job)
    allowed = []
    for label in LABELS:
        try:
            validate_manual(auto, label)
        except ClassificationRefused:
            continue
        allowed.append(label)
    manual = labels.latest(job['job_id'], job['file_sha256'])
    label = manual['manual_label'] if manual and manual['manual_label'] in allowed else auto['label']
    return dict(auto, auto_label=auto['label'], label=label, manual=manual, allowed=allowed,
                manual_applied=bool(manual and manual['manual_label'] in allowed), display=LABELS[label])


# ---------------------------------------------------------------------------------------------- race board
def _ro(path: Path):
    conn = sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _norm(name: str) -> str:
    return ''.join(c for c in str(name or '').casefold() if c.isalnum())


def _program_name(entry):
    program = str(entry.get('program_number') or '').strip().upper()
    name = _norm(entry['horse_name'])
    return (program, name) if program and name and name != 'namenotprinted' else None


def _scratched(entry):
    return str(entry.get('scratch_indicator') or '').strip().upper() in {'Y', 'YES', '1', 'S', 'SCR', 'SCRATCHED', 'NON_RUNNER'}


def match_entries(card: list[dict], chart: list[dict]) -> dict:
    """Match unique registration IDs first, then unique program/name pairs with compatible identity evidence."""
    matched_card, matched_chart, pairs = set(), set(), []
    for key, how in ((lambda e: e.get('registration_id'), 'registration ID'),
                     (_program_name, 'program number and name (unverified)')):
        card_keys = Counter(map(key, card))
        chart_keys = Counter(map(key, chart))
        by_key = {key(c): c for c in chart}
        for e in card:
            value = key(e)
            if not value or card_keys[value] != 1 or chart_keys[value] != 1 or e['entry_id'] in matched_card:
                continue
            other = by_key[value]
            if other['entry_id'] in matched_chart:
                continue
            if e.get('registration_id') and other.get('registration_id') and e['registration_id'] != other['registration_id']:
                continue
            matched_card.add(e['entry_id'])
            matched_chart.add(other['entry_id'])
            pairs.append({'card': e, 'result': other, 'how': how})
    return {'pairs': pairs, 'verified': sum(p['how'] == 'registration ID' for p in pairs),
            'unverified': sum(p['how'] != 'registration ID' for p in pairs),
            'card_only': [e for e in card if e['entry_id'] not in matched_card],
            'chart_only': [e for e in chart if e['entry_id'] not in matched_chart]}


def race_board(db_path: Path) -> list[dict]:
    """One row per (track, date, race number) across saved cards and charts, with its status and match summary.
    Prediction features come only from the card side; outcomes only from the result side."""
    if not Path(db_path).exists():
        return []
    labels = DocumentLabels(Path(db_path).parent)
    with closing(_ro(db_path)) as conn:
        conn.execute('BEGIN')  # one snapshot of the development store, including reviewed selections
        races = [dict(r) for r in conn.execute(
            '''SELECT r.race_id, r.track, r.race_date, r.race_number, r.distance_furlongs, r.distance_text, r.surface, r.race_type,
                      c.document_class, c.job_id, j.original_name
               FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id
               ORDER BY r.race_date DESC, r.track, r.race_number, r.race_id''')]
        doc_labels = {}
        for row in conn.execute('SELECT job_id, file_sha256, status, adapter, parsed_json FROM import_jobs WHERE status = ?',
                                ('SAVED',)):
            if row['parsed_json']:
                job = dict(row) | {'parsed': json.loads(row['parsed_json'])}
                doc_labels[row['job_id']] = effective(job, labels)['display']
        entries = defaultdict(list)
        for e in conn.execute(f'''SELECT e.entry_id, e.race_id, e.program_number, e.horse_name, e.registration_id, e.scratch_indicator,
                                         e.morning_line, e.post_position, e.weight_lbs, res.finish_position, res.verification_status
                                  FROM entries e LEFT JOIN results res ON res.entry_id = e.entry_id
                                  WHERE {ui._current_predicate(conn)} ORDER BY e.entry_id'''):
            entries[e['race_id']].append(dict(e))
        conflicts = defaultdict(int)
        for row in conn.execute('SELECT e.race_id, COUNT(*) FROM conflicts x JOIN entries e ON e.entry_id = x.entry_id GROUP BY e.race_id'):
            conflicts[row[0]] += row[1]
    slots = defaultdict(lambda: {'cards': [], 'charts': []})
    for r in races:
        slots[(r['track'], r['race_date'], r['race_number'])]['cards' if r['document_class'] == 'PRE_RACE_CARD' else 'charts'].append(r)
    board = []
    for (track, race_date, number), s in slots.items():
        card = [{k: v for k, v in e.items() if k not in ('finish_position', 'verification_status')}
                for r in s['cards'] for e in entries[r['race_id']]]
        chart = [{k: v for k, v in e.items() if k not in ('morning_line', 'post_position', 'weight_lbs')}
                 for r in s['charts'] for e in entries[r['race_id']]]
        starters = [e for e in chart if not _scratched(e)]
        card_races = [r for r in s['cards'] if entries[r['race_id']]]
        chart_races = [r for r in s['charts'] if entries[r['race_id']]]
        n_conflicts = sum(conflicts[r['race_id']] for r in s['cards'] + s['charts'])
        match = match_entries(card, chart) if card and chart else None
        unfinished = [e for e in starters if _finish(e['finish_position']) is None]
        has_results = len(starters) > len(unfinished)
        unmatched_starters = [e for e in match['chart_only'] if not _scratched(e)] if match else []
        if n_conflicts:
            status = 'Conflicting records'
        elif s['charts'] and (not has_results or unfinished or unmatched_starters):
            status = 'Incomplete'
        elif chart and all(e['verification_status'] == 'VERIFIED' for e in starters):
            status = 'Verified'
        elif chart and card:
            status = 'Awaiting verification'
        elif chart:
            status = 'Results received'
        else:
            status = 'Awaiting results' if card else 'Incomplete'
        first = (card_races or chart_races or s['cards'] or s['charts'])[0]
        missing_card = []
        if card:
            missing_card = [label for value, label in (('distance_furlongs', 'distance'), ('surface', 'surface'))
                            if not first[value]]
            missing_card += [label for value, label in (('post_position', 'post position'), ('weight_lbs', 'weight'),
                                                        ('morning_line', 'morning line')) if any(not e[value] for e in card)]
        documents = {r['job_id']: {'job_id': r['job_id'], 'name': r['original_name'], 'label': doc_labels.get(r['job_id'])}
                     for r in s['cards'] + s['charts']}
        scratched = [e for e in chart if _scratched(e)]
        if match:
            scratched += [e for e in match['card_only'] if _scratched(e)]
        board.append({'track': track, 'race_date': race_date, 'race_number': number, 'status': status,
                      'kind': 'completed' if has_results else 'pre-race', 'has_card': bool(card), 'has_chart': bool(s['charts']),
                      'card_entries': len(card), 'result_entries': len(starters) - len(unfinished), 'conflicts': n_conflicts,
                      'match': match, 'scratched': scratched, 'unmatched_starters': unmatched_starters,
                      'distance': first.get('distance_text'), 'surface': first.get('surface'), 'race_type': first.get('race_type'),
                      'documents': sorted(documents.values(), key=lambda d: d['job_id']), 'missing_card': missing_card})
    return board


# ------------------------------------------------------------------------------- feature requirements (audit)
SOURCE_LABELS = {
    'card': 'Printed on the race card for this horse or race',
    'card_record': "Lifetime record printed on the card",
    'printed_history': 'Past-performance lines and workouts printed on the card',
    'card_field': 'Comparisons with the other horses on the same card',
    'identity': 'Verified identity across documents (registration ID)',
    'chart_history': 'Official charts of all earlier races (jockey, trainer, post-position records)'}
CARD = {'post_position', 'actual_weight', 'horse_age', 'is_female', 'is_intact_male', 'blinkers', 'lasix', 'morning_line_implied',
        'ml_known', 'ml_missing', 'apprentice_allowance', 'class_rating_today', 'class_rating_today_v2', 'class_rating_today_missing',
        'distance_furlongs', 'field_size', 'is_dirt', 'is_turf', 'is_synthetic', 'log_purse', 'log_claim_price', 'is_claiming',
        'is_maiden', 'is_stakes', 'is_allowance', 'is_route', 'is_jump_race', 'is_graded_stakes', 'female_only_race', 'is_oaklawn',
        'surface_unknown', 'claiming_price_missing'}
CARD_RECORD = {'past_starts', 'past_wins', 'career_win_pct', 'career_win_smoothed', 'surface_starts', 'surface_win_pct',
               'surface_win_smoothed', 'first_time_starter', 'hist_first_time_starter'}
IDENTITY = {'history_known', 'hist_unverified', 'hist_has_lines', 'hist_starts_without_lines'}


def feature_source(col: str) -> str:
    if col in CARD or col.startswith('cat_'):
        return 'card'
    if col in CARD_RECORD:
        return 'card_record'
    if col in IDENTITY:
        return 'identity'
    if (col.startswith(('jockey_', 'trainer_', 'oaklawn_', 'cf_post_bias', 'post_bias')) or col in ('track_post_cell_lt_100',)
            or col.startswith(('cf_jockey', 'cf_trainer')) or col in ('jockey_unknown', 'trainer_unknown')):
        return 'chart_history'
    if col.startswith('cf_'):
        return 'card_field'
    return 'printed_history'


AVAILABLE_FROM_FORMS = {  # possible source coverage, independent of extractor or feature builder compatibility
    'Equibase XML card': {'card', 'card_record', 'printed_history', 'card_field', 'identity'},
    'DRF page (text or OCR)': {'card', 'printed_history', 'card_field'},
    'Race-card CSV': {'card'}}


def model_audit(model_features: dict[str, list[str]]) -> list[dict]:
    """Group model requirements and identify features outside the richest single-form source."""
    out = []
    for name, cols in model_features.items():
        by_source = defaultdict(list)
        for c in cols:
            by_source[feature_source(c)].append(c)
        needs = set(by_source)
        coverage = {form: sum(len(by_source[s]) for s in needs & have) for form, have in AVAILABLE_FROM_FORMS.items()}
        best_form = max(coverage, key=coverage.get)
        missing = {SOURCE_LABELS[s]: by_source[s] for s in sorted(needs - AVAILABLE_FROM_FORMS[best_form])}
        out.append({'model': name, 'features': len(cols), 'coverage': coverage, 'missing': missing})
    return out
