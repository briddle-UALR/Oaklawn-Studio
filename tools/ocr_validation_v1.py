"""Offline OCR validation harness for Daily Racing Form pages (Phase 2D S5A).

    python tools/ocr_validation_v1.py --references REFS.csv --page PAGE.png [--page PAGE2.pdf ...] [--out DIR]

Compares what the CURRENT extraction pipeline (unified_import_v1.detect_and_parse -> drf_pp_adapter_v1, unchanged)
reads from user-supplied pages against reference values a person checked on the printed page
(docs/OCR_REFERENCE_TEMPLATE.csv, docs/OCR_REFERENCE_ENTRY_GUIDE.md).

Safety:
- Offline only: no network, no browser, no script execution, no model training.
- No store or database is opened or written. Pages and reference files must be OUTSIDE the project folder (private
  scans and transcribed licensed values never enter the repository).
- Reports hold counts and REDACTED value shapes only (letters -> a/A, digits -> 9), never the printed values. They are
  written only with --out, to a new folder outside the project; nothing is overwritten.

Matching never uses horse names:
- races by track, race date and race number
- entries by printed program number when BOTH the reference and the extraction have one for every entry of the race,
  otherwise by the horse block's position in the race (reading order)
- running lines and workouts by their printed date within the matched entry

A wrong alignment therefore shows up as wrong values, never as a silent match. Only CHECKED reference rows are
measured. Fewer than three real CHECKED pages: REAL OCR BENCHMARK PENDING, and no real-world accuracy is claimed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

HARNESS_VERSION = 'ocr_validation_v1'
MIN_REAL_PAGES = 3
COLUMNS = ('source_kind', 'document_sha256', 'page_id', 'page_number', 'track', 'race_date', 'race_number', 'entry_position',
           'program_number', 'line_date', 'record', 'field', 'value', 'value_status', 'printed_or_derived',
           'reference_status', 'checked_by', 'check_method', 'notes')
FIELDS = {                                   # record -> field -> kind; every field is one the page prints
    'race': {'distance_text': 'text', 'race_type': 'text', 'purse_usd': 'number'},
    'entry': {'horse_name': 'text', 'program_number': 'text', 'post_position': 'number', 'jockey_name': 'text',
              'trainer_name': 'text', 'weight_lbs': 'number', 'morning_line': 'text', 'sire': 'text', 'dam': 'text'},
    'running_line': {'past_track': 'text', 'past_race_number': 'number', 'distance_text': 'text', 'speed_figure': 'number',
                     'official_finish': 'number', 'odds_raw': 'text'},
    'workout': {'work_track': 'text', 'distance_text': 'text', 'timing_raw': 'text', 'ranking': 'text'},
}
SOURCE_KINDS = {'REAL_PAGE', 'SYNTHETIC'}
VALUE_STATUSES = {'VALUE', 'BLANK', 'UNREADABLE'}
REFERENCE_STATUSES = {'CHECKED', 'UNCHECKED'}
PRINTED = {'PRINTED', 'DERIVED'}
MONTHS = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6, 'jly': 7, 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10,
          'nov': 11, 'dec': 12}
IGNORED_PUNCTUATION = ".,'’"           # text normalization ignores these (documented)


class HarnessError(ValueError):
    """The references, pages or output location cannot be used; nothing was evaluated or written."""


# ------------------------------------------------------------------ normalization (documented, applied to both sides)
def norm_text(value) -> str:
    """NFKC, case-insensitive, whitespace collapsed, the characters . , ' and the right quote ignored. Never maps one
    letter or digit to another (O/0, l/1, S/5 stay different)."""
    s = unicodedata.normalize('NFKC', str(value))
    s = ''.join(ch for ch in s if ch not in IGNORED_PUNCTUATION)
    return re.sub(r'\s+', ' ', s).strip().casefold()


def norm_number(value):
    """A number with $ , and spaces removed; None when it is not a number (then it never matches)."""
    s = re.sub(r'[\s$,]', '', str(value))
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def norm_date(value) -> str | None:
    """YYYY-MM-DD, M/D/YYYY or a DRF date like 09Apr11 -> ISO; None when not a valid date."""
    s = str(value).strip()
    try:
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', s):
            return date.fromisoformat(s).isoformat()
        m = re.fullmatch(r'(\d{1,2})/(\d{1,2})/(\d{4})', s)
        if m:
            return date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
        m = re.fullmatch(r'(\d{1,2})([A-Za-z]{3})(\d{2})', s)
        if m and m.group(2).lower() in MONTHS:
            return date(2000 + int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))).isoformat()
    except ValueError:
        return None
    return None


def normalized(kind: str, value):
    return norm_number(value) if kind == 'number' else norm_text(value)


def shape(value) -> str:
    """A redacted shape: letters -> a/A, digits -> 9, other characters kept; at most 24 characters."""
    out = ''.join('9' if c.isdigit() else ('A' if c.isupper() else 'a') if c.isalpha() else c for c in str(value))
    return out[:24] + ('...' if len(out) > 24 else '')


def error_category(kind: str, expected: str, got: str) -> str:
    if normalized(kind, expected) == normalized(kind, got) and normalized(kind, got) is not None:
        return 'normalization-only difference (case, spacing, punctuation, number format)'
    e, g = str(expected), str(got)
    if kind == 'number':
        return 'wrong number' if norm_number(g) is not None else 'non-numeric value for a numeric field'
    if len(e) == len(g):
        diffs = [(a, b) for a, b in zip(e, g) if a != b]
        if len(diffs) == 1:
            a, b = diffs[0]
            if a.isdigit() != b.isdigit():
                return 'letter/digit confusion (one character)'
            return 'one character misread'
        return 'several characters misread'
    if g and (e.startswith(g) or e.endswith(g)):
        return 'truncated value'
    if e and (g.startswith(e) or g.endswith(e)):
        return 'extra characters'
    return 'different value'


# ------------------------------------------------------------------ input checks
def _outside_project(path: Path, what: str) -> Path:
    resolved = Path(path).resolve()
    root = PROJECT_ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise HarnessError(f'{what} must be outside the project folder (private pages, reference answers and reports '
                           f'never enter the repository): {path}')
    return resolved


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_references(path: Path) -> list[dict]:
    """Read and validate a reference CSV. Refuses (HarnessError) anything ambiguous; never guesses a key."""
    path = _outside_project(path, 'the reference file')
    try:
        text = path.read_bytes().decode('utf-8-sig')
    except (OSError, UnicodeDecodeError) as exc:
        raise HarnessError(f'the reference file cannot be read as UTF-8 text ({type(exc).__name__})') from exc
    try:
        reader = csv.DictReader(io.StringIO(text))
        header = [h.strip() for h in reader.fieldnames or []]
        rows = [{(k or '').strip(): (v if v is not None else '').strip() for k, v in r.items() if k is not None} for r in reader]
    except csv.Error as exc:
        raise HarnessError(f'the reference file is malformed CSV ({exc})') from exc
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise HarnessError('the reference file lacks column(s): ' + ', '.join(missing))
    if not rows:
        raise HarnessError('the reference file has no rows')
    seen, out = set(), []
    for i, r in enumerate(rows, 2):
        def bad(msg):
            raise HarnessError(f'reference row {i}: {msg}')
        for col, allowed in (('source_kind', SOURCE_KINDS), ('value_status', VALUE_STATUSES),
                             ('reference_status', REFERENCE_STATUSES), ('printed_or_derived', PRINTED)):
            if r[col] not in allowed:
                bad(f'{col} must be one of {", ".join(sorted(allowed))} (got {r[col]!r})')
        if not re.fullmatch(r'[0-9a-f]{64}', r['document_sha256']):
            bad('document_sha256 must be the 64-character SHA-256 of the page file')
        if r['record'] not in FIELDS:
            bad(f'record must be one of {", ".join(FIELDS)}')
        if r['field'] not in FIELDS[r['record']]:
            bad(f'field {r["field"]!r} is not a printed field of a {r["record"]} '
                f'(allowed: {", ".join(FIELDS[r["record"]])})')
        race_date = norm_date(r['race_date'])
        if not race_date or not re.fullmatch(r'[A-Z0-9]{2,4}', r['track'].upper()) or not r['race_number'].isdigit():
            bad('track, race_date and race_number must identify the race as printed')
        page_number = r['page_number']
        if page_number and not page_number.isdigit():
            bad('page_number must be a whole number')
        position = None
        if r['record'] != 'race':
            if not r['entry_position'].isdigit() or int(r['entry_position']) < 1:
                bad('entry_position (the horse block\'s position in the race, 1 = first) is required; horse names are '
                    'never used to match entries')
            position = int(r['entry_position'])
        line_date = None
        if r['record'] in ('running_line', 'workout'):
            line_date = norm_date(r['line_date'])
            if not line_date:
                bad('line_date (the printed date of the running line or workout) is required')
            if line_date >= race_date:
                bad('a running line or workout dated on or after the race is later information; it cannot be part of a '
                    'pre-race page (future-data leakage)')
        if r['value_status'] == 'VALUE' and not r['value']:
            bad('value_status VALUE needs a value (use BLANK for a field the page leaves empty)')
        if r['value_status'] != 'VALUE' and r['value']:
            bad(f'value_status {r["value_status"]} must have an empty value')
        if r['reference_status'] == 'CHECKED' and (not r['checked_by'] or not r['check_method']):
            bad('a CHECKED row needs checked_by and check_method (who checked it, and how)')
        key = (r['document_sha256'], r['track'].upper(), race_date, int(r['race_number']), position,
               r['program_number'] or None, line_date, r['record'], r['field'])
        if key in seen:
            bad('duplicate reference for the same document, race, entry, line and field')
        seen.add(key)
        out.append(dict(r, track=r['track'].upper(), race_date=race_date, race_number=int(r['race_number']),
                        entry_position=position, program_number=r['program_number'] or None, line_date=line_date,
                        kind=FIELDS[r['record']][r['field']], row=i))
    return out


# ------------------------------------------------------------------ extraction (the current pipeline, unchanged)
def current_pipeline(data: bytes, name: str) -> dict:
    """The current extraction: unified_import_v1.detect_and_parse (no store; DRF pages go to drf_pp_adapter_v1)."""
    import unified_import_v1 as ui
    return ui.detect_and_parse(data, name)


def _flags_index(parsed: dict) -> set:
    """{(race index, extracted record label, field)} for the extraction's own NEEDS_REVIEW / UNKNOWN flags."""
    return {(f.get('race_i'), f.get('record'), f.get('field')) for f in parsed.get('flags') or []
            if f.get('status') in ('NEEDS_REVIEW', 'UNKNOWN')}


def _flagged(flags, race_i, entry, record, field, line_date=None) -> bool:
    """True when the extraction itself marked this value uncertain or unknown. A flag names its record by the extracted
    entry's OWN label (drf_pp_adapter_v1: "horse <name>", "horse <name> / line <date>"), so it is looked up on that same
    extracted entry only: never matched to a reference or to another source by name."""
    rec = f'horse {entry.get("horse_name")}'
    if record == 'entry':
        keys = [(rec, field)]
    elif record == 'running_line':
        keys = [(f'{rec} / line {line_date}', field), (rec, 'running_lines')]
        keys += [(rec, 'pp_finish')] if field == 'official_finish' else []
    else:
        keys = [(rec, 'workouts')]
    return any((ri, r, f) in flags for ri in (race_i, None) for r, f in keys)


# ------------------------------------------------------------------ evaluation
def _new_counts():
    return Counter()


def evaluate(references: list[dict], pages: list[tuple[str, bytes]], extractor=current_pipeline) -> dict:
    """Compare extractions of `pages` ([(file name, bytes)]) with `references`. Deterministic; reads nothing else."""
    docs = {}
    for name, data in pages:
        sha = sha256_bytes(data)
        if sha in docs:
            raise HarnessError(f'the same page file was given twice ({name})')
        docs[sha] = {'name': name, 'data': data}
    by_doc = defaultdict(list)
    for r in references:
        by_doc[r['document_sha256']].append(r)
    totals, by_kind, by_record, by_field = _new_counts(), defaultdict(_new_counts), defaultdict(_new_counts), defaultdict(_new_counts)
    categories, examples = Counter(), defaultdict(list)
    documents, leaks = [], 0
    for sha in sorted(set(docs) | set(by_doc)):
        refs = sorted(by_doc.get(sha, []), key=lambda r: r['row'])
        doc = {'document': sha[:12], 'source_kind': sorted({r['source_kind'] for r in refs}) or ['(no references)'],
               'pages': sorted({r['page_id'] for r in refs if r['page_id']}), 'reference_rows': len(refs),
               'status': 'EVALUATED', 'reason': None, 'counts': _new_counts()}
        documents.append(doc)
        counts = doc['counts']
        checked = [r for r in refs if r['reference_status'] == 'CHECKED']
        counts['unchecked_excluded'] += len(refs) - len(checked)
        totals['unchecked_excluded'] += len(refs) - len(checked)
        if sha not in docs:
            doc.update(status='NOT_SUPPLIED', reason='no page file with this SHA-256 was given')
            counts['document_not_supplied'] += len(checked)
            totals['document_not_supplied'] += len(checked)
            continue
        if not refs:
            doc.update(status='NO_REFERENCES', reason='a page file was given but no reference row names its SHA-256')
            continue
        try:
            parsed = extractor(docs[sha]['data'], docs[sha]['name'])
        except Exception as exc:                                  # damaged or unreadable page: reported, never guessed
            parsed = {'status': 'FAILED', 'message': f'{type(exc).__name__}: {exc}'}
        if parsed.get('status') != 'PREVIEWED' or parsed.get('provider') != 'DRF':
            reason = parsed.get('message') or f'not read as a DRF page (status {parsed.get("status")}, provider ' \
                                              f'{parsed.get("provider")})'
            doc.update(status='EXTRACTION_FAILED', reason=str(reason)[:300])
            counts['document_failed'] += len(checked)
            totals['document_failed'] += len(checked)
            continue
        flags = _flags_index(parsed)
        races = {}
        for i, race in enumerate(parsed.get('races') or []):
            key = (str(parsed.get('track') or '').upper(), norm_date(parsed.get('race_date') or ''), race.get('race_number'))
            if key in races:
                races[key] = None                                 # ambiguous: two races with one key
            else:
                races[key] = (i, race)
        card_date = norm_date(parsed.get('race_date') or '')
        for race in parsed.get('races') or []:                    # later information must never be on a pre-race card
            for e in race.get('entries') or []:
                if e.get('result') is not None:
                    leaks += 1
                for ln in e.get('pp_lines') or []:
                    leaks += bool(card_date and ln.get('past_date') and ln['past_date'] >= card_date)
                for w in e.get('workouts') or []:
                    leaks += bool(card_date and w.get('work_date') and w['work_date'] >= card_date)
        referenced_entries = defaultdict(set)
        for r in checked:
            outcome, expected_raw, got_raw, flagged = _compare(r, races, flags)
            for bucket in (totals, counts, by_kind[r['kind']], by_record[r['record']], by_field[f'{r["record"]}.{r["field"]}']):
                bucket[outcome] += 1
                bucket['checked'] += 1
                if outcome in ('INCORRECT', 'MISSING', 'EXTRA'):
                    bucket[f'{outcome}_{"flagged" if flagged else "unflagged"}'] += 1
                if r['printed_or_derived'] == 'DERIVED':
                    bucket['derived_rows'] += 1
            if outcome in ('INCORRECT', 'NORMALIZED'):
                cat = error_category(r['kind'], expected_raw, got_raw)
                categories[cat] += 1
                if len(examples[cat]) < 3:
                    examples[cat].append({'field': f'{r["record"]}.{r["field"]}', 'reference_shape': shape(expected_raw),
                                          'extracted_shape': shape(got_raw), 'flagged': flagged})
            elif outcome in ('MISSING', 'EXTRA') or outcome.startswith('NO_'):
                categories[outcome.lower().replace('_', ' ')] += 1
            if r['record'] != 'race':
                referenced_entries[(r['track'], r['race_date'], r['race_number'])].add(r['entry_position'])
        for key, positions in referenced_entries.items():         # extracted entries no reference row covers
            found = races.get(key)
            if found:
                extra = len(found[1].get('entries') or []) - len(positions)
                if extra > 0:
                    counts['unreferenced_extracted_entries'] += extra
                    totals['unreferenced_extracted_entries'] += extra
    real_pages = sorted({d['document'] for d in documents if d['status'] == 'EVALUATED' and 'REAL_PAGE' in d['source_kind']
                         and d['counts']['checked']})
    synthetic = any('SYNTHETIC' in d['source_kind'] for d in documents)
    if len(real_pages) >= MIN_REAL_PAGES:
        benchmark = f'REAL OCR BENCHMARK: {len(real_pages)} independently checked real pages'
    else:
        benchmark = (f'REAL OCR BENCHMARK PENDING: {len(real_pages)} checked real page(s) evaluated, at least '
                     f'{MIN_REAL_PAGES} needed. Real-world OCR accuracy: NOT MEASURED')
    return {'harness': HARNESS_VERSION, 'benchmark_status': benchmark, 'real_pages_evaluated': len(real_pages),
            'contains_synthetic': synthetic, 'leakage_values': leaks,
            'totals': _summary(totals), 'by_field_kind': {k: _summary(v) for k, v in sorted(by_kind.items())},
            'by_record': {k: _summary(v) for k, v in sorted(by_record.items())},
            'by_field': {k: _summary(v) for k, v in sorted(by_field.items())},
            'documents': [dict(d, counts=_summary(d['counts'])) for d in documents],
            'error_categories': dict(sorted(categories.items())), 'redacted_examples': dict(sorted(examples.items()))}


def _compare(r, races, flags):
    """One CHECKED reference row -> (outcome, expected raw, extracted raw, extraction flagged it)."""
    found = races.get((r['track'], r['race_date'], r['race_number']))
    if found is None:
        return ('NO_RACE_MATCH' if (r['track'], r['race_date'], r['race_number']) not in races else 'AMBIGUOUS_RACE'), '', '', False
    race_i, race = found
    if r['record'] == 'race':
        got = race.get(r['field'])
        return _outcome(r, got, False)
    entries = race.get('entries') or []
    by_program = {e.get('program_number') for e in entries}
    if r['program_number'] and entries and None not in by_program and len(by_program) == len(entries):
        match = [e for e in entries if str(e.get('program_number')) == r['program_number']]
        entry = match[0] if len(match) == 1 else None
    else:                                                         # position in the race, in reading order
        entry = entries[r['entry_position'] - 1] if r['entry_position'] <= len(entries) else None
    if entry is None:
        return 'NO_ENTRY_MATCH', '', '', False
    flagged = _flagged(flags, race_i, entry, r['record'], r['field'], r['line_date'])
    if r['record'] == 'entry':
        return _outcome(r, entry.get(r['field']), flagged)
    items = entry.get('pp_lines' if r['record'] == 'running_line' else 'workouts') or []
    date_key = 'past_date' if r['record'] == 'running_line' else 'work_date'
    match = [x for x in items if x.get(date_key) == r['line_date']]
    if len(match) != 1:
        return ('NO_LINE_MATCH' if not match else 'AMBIGUOUS_LINE'), '', '', flagged
    return _outcome(r, match[0].get(r['field']), flagged)


def _outcome(r, got, flagged):
    has = got is not None and str(got).strip() != ''
    if r['value_status'] == 'UNREADABLE':
        return ('UNREADABLE_REFERENCE', '', str(got) if has else '', flagged)
    if r['value_status'] == 'BLANK':
        return ('CORRECT_BLANK' if not has else 'EXTRA'), '', str(got) if has else '', flagged
    if not has:
        return 'MISSING', r['value'], '', flagged
    if str(got).strip() == r['value']:
        return 'EXACT', r['value'], str(got), flagged
    a, b = normalized(r['kind'], r['value']), normalized(r['kind'], got)
    if a is not None and a == b:
        return 'NORMALIZED', r['value'], str(got), flagged
    return 'INCORRECT', r['value'], str(got), flagged


def _rate(n, d):
    return {'n': n, 'of': d, 'rate': round(n / d, 4) if d else None}


def _summary(c: Counter) -> dict:
    """Rates always come with their numerator and denominator."""
    values = c['EXACT'] + c['NORMALIZED'] + c['INCORRECT'] + c['MISSING']
    blanks = c['CORRECT_BLANK'] + c['EXTRA']
    match_failures = sum(c[k] for k in ('NO_RACE_MATCH', 'AMBIGUOUS_RACE', 'NO_ENTRY_MATCH', 'NO_LINE_MATCH', 'AMBIGUOUS_LINE'))
    return {
        'checked_rows': c['checked'], 'value_rows': values, 'blank_rows': blanks,
        'exact_match': _rate(c['EXACT'], values),
        'normalized_match': _rate(c['EXACT'] + c['NORMALIZED'], values),
        'matched_only_after_normalization': c['NORMALIZED'],
        'incorrect': _rate(c['INCORRECT'], values), 'incorrect_unflagged': c['INCORRECT_unflagged'],
        'missing': _rate(c['MISSING'], values), 'missing_flagged_abstention': c['MISSING_flagged'],
        'missing_unflagged': c['MISSING_unflagged'],
        'coverage': _rate(values - c['MISSING'], values),
        'blank_correct': _rate(c['CORRECT_BLANK'], blanks), 'extra_values_where_blank': c['EXTRA'],
        'unreadable_in_reference_excluded': c['UNREADABLE_REFERENCE'],
        'match_failures': match_failures,
        'match_failures_by_kind': {k: c[k] for k in ('NO_RACE_MATCH', 'AMBIGUOUS_RACE', 'NO_ENTRY_MATCH', 'NO_LINE_MATCH',
                                                      'AMBIGUOUS_LINE') if c[k]},
        'unchecked_excluded': c['unchecked_excluded'], 'document_not_supplied': c['document_not_supplied'],
        'document_failed': c['document_failed'], 'unreferenced_extracted_entries': c['unreferenced_extracted_entries'],
        'derived_rows': c['derived_rows'],
    }


# ------------------------------------------------------------------ output
def render_markdown(report: dict) -> str:
    t = report['totals']

    def r(x):
        return f'{x["n"]} of {x["of"]}' + (f' ({x["rate"]:.1%})' if x['rate'] is not None else ' (no rows)')
    lines = [f'# OCR validation report ({report["harness"]})', '', f'**{report["benchmark_status"]}**', '']
    if report['contains_synthetic']:
        lines += ['Contains SYNTHETIC pages: those rows test the harness, they do not measure real OCR accuracy.', '']
    lines += ['| Measure | Result |', '|---|---|',
              f'| Checked reference rows | {t["checked_rows"]} (value rows {t["value_rows"]}, blank rows {t["blank_rows"]}) |',
              f'| Exact match | {r(t["exact_match"])} |', f'| Normalized match | {r(t["normalized_match"])} |',
              f'| Matched only after normalization | {t["matched_only_after_normalization"]} |',
              f'| Incorrect | {r(t["incorrect"])}; unflagged: {t["incorrect_unflagged"]} |',
              f'| Missing | {r(t["missing"])}; flagged (abstained): {t["missing_flagged_abstention"]}; '
              f'unflagged: {t["missing_unflagged"]} |',
              f'| Coverage | {r(t["coverage"])} |',
              f'| Blank fields left blank | {r(t["blank_correct"])}; extra values: {t["extra_values_where_blank"]} |',
              f'| Race/entry/line matching failures | {t["match_failures"]} {t["match_failures_by_kind"] or ""} |',
              f'| Unreadable in the reference (excluded) | {t["unreadable_in_reference_excluded"]} |',
              f'| Unchecked rows (excluded) | {t["unchecked_excluded"]} |',
              f'| Later information on the pre-race card | {report["leakage_values"]} |', '',
              '## By field kind', '', '| Kind | Exact | Normalized | Incorrect | Missing |', '|---|---|---|---|---|']
    for k, v in report['by_field_kind'].items():
        lines.append(f'| {k} | {r(v["exact_match"])} | {r(v["normalized_match"])} | {r(v["incorrect"])} | {r(v["missing"])} |')
    lines += ['', '## Documents', '', '| Document | Kind | Status | Checked rows | Exact | Match failures |', '|---|---|---|---|---|---|']
    for d in report['documents']:
        c = d['counts']
        lines.append(f'| {d["document"]} | {", ".join(d["source_kind"])} | {d["status"]}{": " + d["reason"] if d["reason"] else ""} '
                     f'| {c["checked_rows"]} | {r(c["exact_match"])} | {c["match_failures"]} |')
    lines += ['', '## Error categories (redacted shapes: letters a/A, digits 9)', '']
    for cat, n in report['error_categories'].items():
        ex = '; '.join(f'{e["field"]}: {e["reference_shape"]} vs {e["extracted_shape"]}' + (' (flagged)' if e['flagged'] else '')
                       for e in report['redacted_examples'].get(cat, []))
        lines.append(f'- {cat}: {n}' + (f' (e.g. {ex})' if ex else ''))
    return '\n'.join(lines) + '\n'


def write_report(report: dict, out_dir: Path) -> list[Path]:
    """Write report.json and report.md into a NEW folder outside the project; never overwrites."""
    out_dir = _outside_project(out_dir, 'the report folder')
    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    for name, text in (('report.json', json.dumps(report, indent=1, sort_keys=True, default=str)),
                       ('report.md', render_markdown(report))):
        with open(out_dir / name, 'x', encoding='utf-8') as fh:
            fh.write(text)
        written.append(out_dir / name)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--references', type=Path, required=True, help='reference CSV (outside the project)')
    ap.add_argument('--page', type=Path, action='append', required=True, help='a page file (outside the project); repeat')
    ap.add_argument('--out', type=Path, help='a NEW folder outside the project for report.json and report.md')
    a = ap.parse_args(argv)
    try:
        refs = load_references(a.references)
        pages = [(p.name, _outside_project(p, 'a page file').read_bytes()) for p in a.page]
        report = evaluate(refs, pages)
        if a.out:
            write_report(report, a.out)
    except (HarnessError, OSError) as exc:
        print(f'refused: {exc}')
        return 2
    print(render_markdown(report))
    return 0


if __name__ == '__main__':
    sys.exit(main())
