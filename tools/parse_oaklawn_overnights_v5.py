"""V5: Parse locally extracted Oaklawn *overnight entries* text to review-only CSV.

Does not fetch websites, modify SQLite, train models, or create race results.
Run after tools/oaklawn_pdf_collector.py --inspect.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, date, timezone
from pathlib import Path

BASE = Path('data/oaklawn_public')
DATE = re.compile(r'\b(?:MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAY|SATURDAY|SUNDAY),\s*([A-Z]+)\s*(\d{1,2}),\s*(20\d{2})\b', re.I)
# Real cards: previous-entries/ordinal can be combined, or the year can join
# a race at a page break; e.g. 62nd = 6+2nd and 20268th = 2026+8th.
# Also-eligible summary annotations are allowed before a race heading.
# Extracted PDFs join the PREVIOUS race's entry count to the next race's
# ordinal WITHOUT a space: 62nd = 6 (entries in race 1) + 2nd (race 2),
# 103rd = 10 (entries in race 2) + 3rd (race 3). The same happens in
# the second page (69th = 6 + 9th). Do not interpret these as races 62/103.
# Require the numbered race header and a Post time, excluding extra races.
RACE = re.compile(
    r"(?P<ordinal_token>\d{1,7})(?P<ordinal_suffix>st|nd|rd|th)\s+Race\.\s*"
    r"(?:\((?P<race_code>[^)]*)\))?\s*Post\s*"
    r"(?P<post_time>\d{1,2}:\d{2}\s*[AP]M)\s*(?P<race_type>[^\r\n]*)",
    re.I,
)
RACE_CANDIDATE = re.compile(r"\d{1,7}(?:st|nd|rd|th)\s+Race\.", re.I)


def decode_race_header(match, expected_number=None, previous_entries=None):
    """Split joined ``103rd`` into ``10`` + ``3rd`` safely.

    For future cards the race number may have two digits (e.g. ``1010th``
    = 10 entries + the 10th race). Select a split only if it has the correct
    ordinal suffix; use card sequence and preceding entry count to disambiguate.
    """
    token = match.group('ordinal_token')
    suffix = match.group('ordinal_suffix').lower()
    valid = []
    for width in (1, 2):
        if len(token) < width:
            continue
        n = int(token[-width:])
        prefix = token[:-width]
        prior = int(prefix) if prefix else None
        if not (1 <= n <= 25):
            continue
        ordinal = ('th' if 10 <= n % 100 <= 20 else
                   {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th'))
        if suffix == ordinal:
            valid.append((n, prior))
    if not valid:
        return None
    if expected_number is not None:
        preferred = [v for v in valid if v[0] == expected_number]
        if preferred:
            valid = preferred
    if previous_entries is not None:
        preferred = [v for v in valid if v[1] is None or v[1] == previous_entries]
        if preferred:
            valid = preferred
    # Unexpected/ambiguous numbers are still reported as suspect downstream.
    return valid[0]


KNOWN_CARD_TOTALS = {'2026-04-26': (9, 74), '2026-04-30': (10, 101), '2026-05-02': (13, 154)}
KNOWN_RACE_COUNTS = {'2026-04-25': 11, '2026-05-01': 12}

HORSE = re.compile(r"^\s*(\d{1,2}[a-z]?)\s+(.+?)\s+(\((?:L|L1|LX|S|M|B|A)[^)]*\)\s*)+['\u2019](\d{2})\s+([FGHCMR])\s+(.+)$", re.I)
# Some rows append a stakes (S) label to a performance rating, e.g. PISTOL 77(S).
HORSE_FALLBACK = re.compile(r"^\s*(\d{1,2}[a-z]?)\s+(.+?)\s+['\u2019](\d{2})\s+([FGHCMR])\s+(.+)$", re.I)
# Riders can carry a local preference marker immediately after their initials,
# e.g. De La Cruz, W(2), Asmussen, K(1), Mendoza, A(2). This is NOT a
# second rider, assigned weight, result or position.
WEIGHT = re.compile(r'(?<!\d)(\*{0,3}\d{3})\s+([A-Za-z][A-Za-z .\-\u2019\']{0,34},\s*[A-Za-z]{1,3})(?:\((\d{1,2})\))?\s+(.+)$')
# Keep the literal source spelling. "A R.Rodriguez" and "Von Hemel DK"
# appear verbatim in the five cards; do not silently expand abbreviations.
TRAINER = re.compile(
    r"(?P<trainer>(?:A\s+R\.Rodriguez|Von\s+Hemel\s+DK|"
    r"(?:Van Berg|Witt II|Stall, Jr\.|De La Cruz|[A-Za-z][A-Za-z.'’\-]*),\s*[A-Z]{1,3}))\s*$",
    re.I,
)
PURSE = re.compile(r'\bPurse\s+\$\s*([\d,]+)', re.I)
DIST = re.compile(r'\b(\d+(?:\s+\d+/\d+)?|\d+/\d+)\s+(Mile|Miles|Furlong|Furlongs)\b', re.I)
CLAIM = re.compile(r'\$\s*(\d{1,3}(?:,\d{3})+|\d+)')
YEAR = re.compile(r"(?:'|\u2019)(\d{2})")
RACE_COLS = ('race_date','track','race_number','race_code','post_time','race_type','purse_usd','distance_furlongs','race_conditions','entries_parsed','source_url','status','issues')
ENTRY_COLS = ('race_date','track','race_number','program_number','horse','reported_rating','foaling_year','sex_code','claim_price_usd','assigned_weight_lbs','jockey','jockey_parenthetical_note','trainer','owner','raw_entry','source_url','status','issues')


def furlongs(amt: str, unit: str) -> str:
    from fractions import Fraction
    q = sum((Fraction(part) for part in amt.split()), Fraction(0))
    if unit.lower().startswith('mile'):
        q *= 8
    return str(round(float(q),3)).rstrip('0').rstrip('.') if q.denominator != 1 else str(q.numerator)


def parse_horse(line: str, race_date: str, number: int, source_url: str) -> dict | None:
    m = HORSE.match(line) or HORSE_FALLBACK.match(line)
    if not m:
        return None
    post, pre_name, born_yy, sex, detail = m.group(1,2,4,5,6) if m.re is HORSE else (m.group(1),m.group(2),m.group(3),m.group(4),m.group(5))
    # performance/equipment annotations immediately before the year are not names
    horse_rating_part = re.sub(r'\s*\((?:L|L1|LX|S|M|B|A)[^)]*\)\s*$', '', pre_name, flags=re.I).strip()
    horse_rating_part = re.sub(r'\s*\(S\)\s*$', '', horse_rating_part, flags=re.I).strip()
    issues = []
    rating = ''
    rm = re.search(r'\s+(\d{1,3})$', horse_rating_part)
    if rm:
        rating = rm.group(1)
        horse = horse_rating_part[:rm.start()].strip()
    else:
        horse = horse_rating_part
        if re.search(r'[A-Za-z]\d{1,3}$', horse):
            issues.append('Possible rating joined to horse name: check source PDF')
    if not post.isdigit():
        issues.append('Coupled entry identifier on race card; verify program number')
    # For fallback cases there can still be literal blinkers/equipment notes.
    horse = re.sub(r'\s*\((?:L|L1|LX|S)\)\s*$', '', horse, flags=re.I).strip()
    dm = WEIGHT.search(detail)
    jockey = owner = trainer = assigned = jockey_note = ''
    before_weight = detail
    if dm:
        assigned = dm.group(1).lstrip('*')
        jockey = re.sub(r'\s+', ' ', dm.group(2)).strip()
        jockey_note = dm.group(3) or ''
        remaining = dm.group(4).strip()
        tm = TRAINER.search(remaining)
        if tm:
            trainer = tm.group('trainer').strip()
            owner = remaining[:tm.start()].strip()
        else:
            owner = remaining
            issues.append('Trainer split uncertain; verify PDF')
        before_weight = detail[:dm.start()].strip()
    else:
        issues.append('Weight/jockey boundary not found; verify PDF')
    claim = CLAIM.search(before_weight)
    price = int(claim.group(1).replace(',','')) if claim else ''
    if not horse or not jockey or not assigned:
        issues.append('Missing important entry field')
    foaling_year = 2000 + int(born_yy)
    if foaling_year > int(race_date[:4]):
        issues.append('Future foaling year; verify PDF')
    return {'race_date':race_date,'track':'Oaklawn Park','race_number':number,
        'program_number':int(post) if post.isdigit() else post.lower(),'horse':horse,'reported_rating':rating,
        'foaling_year':foaling_year,'sex_code':sex.upper(),'claim_price_usd':price,
        'assigned_weight_lbs':assigned,'jockey':jockey,'jockey_parenthetical_note':jockey_note,
        'trainer':trainer,'owner':owner,
        'raw_entry':line.strip(),'source_url':source_url,'status':'NEEDS_HUMAN_REVIEW',
        'issues':'; '.join(issues)}


def parse_text(raw: str, source_url: str = '') -> tuple[list[dict],list[dict],dict]:
    """Fail conservatively: do not invent dates, winners, placings or unknown values."""
    markers = list(RACE.finditer(raw))
    # Look *only before the first card race* so an Extra Races For Thursday date
    # cannot be mistaken for the card date.
    header_date = DATE.search(raw[:markers[0].start()]) if markers else None
    if not header_date:
        return [],[],{'error':'Race-day header/date not recognized; nothing saved'}
    try:
        race_day = datetime.strptime(' '.join(header_date.groups()),'%B %d %Y').date().isoformat()
    except ValueError:
        return [],[],{'error':'Invalid race-day date; nothing saved'}
    races, runners, anomalies = [], [], []
    for index, m in enumerate(markers):
        header = decode_race_header(m, expected_number=(races[-1]['race_number']+1 if races else 1),
                                    previous_entries=(races[-1]['entries_parsed'] if races else None))
        if header is None:
            anomalies.append('Invalid ordinal in race heading: ' + m.group('ordinal_token') + m.group('ordinal_suffix'))
            continue
        number, joined_count = header
        if races and number != races[-1]['race_number'] + 1:
            anomalies.append(f'Race heading sequence breaks at {number}; prior race {races[-1]["race_number"]}')
        if not races and number != 1:
            anomalies.append(f'First race heading is {number} rather than 1')
        if races:
            prior_count = races[-1]['entries_parsed']
            # A page header can concatenate the card year with an ordinal:
            # e.g. 'APRIL 30, 20268th Race'. 2026 is not an entry count.
            if joined_count is not None and joined_count >= 100:
                joined_count = None
            if joined_count is not None and joined_count != prior_count:
                anomalies.append(f'Race {number}: joined count {joined_count} disagrees with prior parsed entry count {prior_count}')
        elif joined_count is not None:
            anomalies.append(f'Race {number}: unexpected joined count at first race header: {joined_count}')
        end = markers[index+1].start() if index+1<len(markers) else len(raw)
        chunk = raw[m.end():end]
        # Exclude the supplementary race conditions and other administrative text.
        chunk = re.split(r'(?m)^\s*(?:Off Races:|Extra Races For|X1\s+EXTRA RACE|\*\*\*CONDITION ADDITION:)',chunk,maxsplit=1,flags=re.I)[0]
        block_lines = chunk.splitlines()
        # Page headers can appear between races and are not horse rows.
        horse_rows = []
        for line in block_lines:
            ent = parse_horse(line, race_day, number, source_url)
            if ent:
                horse_rows.append(ent)
        # Race line may have data after 'Post', with punctuation; never treat it as a finisher.
        race_text = ' '.join([m.group('race_type')] + block_lines[:8])
        pm = PURSE.search(race_text)
        dist = DIST.search(race_text)
        issue = []
        if not pm: issue.append('Purse not recognized')
        if not dist: issue.append('Distance not recognized')
        if not horse_rows: issue.append('No entry rows found')
        if len(set(e['program_number'] for e in horse_rows))!=len(horse_rows):
            issue.append('Repeated program numbers: inspect source')
        conditions = ' '.join(ln.strip() for ln in block_lines if re.match(r'^\s*(?:For|AN OVERNIGHT STAKES)',ln,re.I))[:600]
        races.append({'race_date':race_day,'track':'Oaklawn Park','race_number':number,
            'race_code':m.group('race_code') or '', 'post_time':re.sub(r'\s+','',m.group('post_time')).upper(),
            'race_type':m.group('race_type').strip(),'purse_usd':int(pm.group(1).replace(',','')) if pm else '',
            'distance_furlongs':furlongs(dist.group(1),dist.group(2)) if dist else '',
            'race_conditions':conditions,'entries_parsed':len(horse_rows),
            'source_url':source_url,'status':'NEEDS_HUMAN_REVIEW','issues':'; '.join(issue)})
        runners.extend(horse_rows)
    if not races or not runners:
        return [],[],{'error':'No complete race/entry structure recognized; no outputs saved', 'race_headers':len(markers)}
    nums = [r['race_number'] for r in races]
    if len(set(nums)) != len(nums):
        anomalies.append('Duplicate race numbers: inspect input')
    if nums and nums != sorted(nums):
        anomalies.append('Race headings out of order: inspect PDF text')
    missing = sorted(set(range(1, max(nums) + 1)) - set(nums)) if nums else []
    if missing:
        anomalies.append('Missing race numbers: ' + ', '.join(map(str, missing)))
    day_races = KNOWN_RACE_COUNTS.get(race_day)
    if day_races is not None and len(races) != day_races:
        anomalies.append(f'Expected {day_races} race sections for {race_day}, got {len(races)}')
    expected = KNOWN_CARD_TOTALS.get(race_day)
    if expected and (len(races), len(runners)) != expected:
        anomalies.append(f'{race_day} card count mismatch: expected {expected[0]} races/{expected[1]} entries, got {len(races)}/{len(runners)}')
    if len(raw) > 12000 and len(races) < 4:
        anomalies.append('Suspiciously few recognized race headers for long PDF text')
    report = {'race_date':race_day,'races':len(races),'entries':len(runners),
              'entry_rows_with_warnings':sum(bool(r['issues']) for r in runners),
              'races_with_warnings':sum(bool(r['issues']) for r in races),
              'issues':anomalies, 'complete': not anomalies,
              'expected_races':expected[0] if expected else None,
              'expected_entries':expected[1] if expected else None,
              'recognized_headers':len(markers),
              'raw_race_heading_candidates':len(RACE_CANDIDATE.findall(raw)),
              'training_rows_added':0,'results_rows_added':0,
              'review_only':True,'is_finished_results':False}
    return races,runners,report


def sources(base: Path, input_path: Path | None):
    if input_path:
        if not input_path.is_file(): raise FileNotFoundError(input_path)
        return [(input_path,'')]
    index = base/'pdf_inspection.csv'
    if not index.is_file(): raise FileNotFoundError(f'Missing {index}. First run tools/oaklawn_pdf_collector.py --inspect')
    with index.open(encoding='utf-8-sig', newline='') as fh:
        records=[r for r in csv.DictReader(fh) if r.get('kind')=='overnight']
    targets=[]
    for row in records:
        relative=Path(row['text_file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe pdf_inspection.csv text_file path')
        target = base/relative
        if not target.is_file(): raise FileNotFoundError(target)
        targets.append((target,row.get('source_url','')))
    if not targets: raise ValueError('No overnight PDFs have been extracted yet.')
    return targets


def write_csv(path,cols,records):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=cols);w.writeheader();w.writerows(records)
    tmp.replace(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description='Offline PDF-text to review-only Oaklawn race-card CSV')
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--diagnose',action='store_true', help='Inspect headings/counts without changing CSVs')
    parsed=parser.parse_args(argv)
    all_races,all_entries, reports=[],[],[]
    incomplete = False
    for path,source in sources(parsed.base,parsed.input):
        r,e,report=parse_text(path.read_text(encoding='utf-8-sig'),source)
        reports.append({'input':str(path),**report})
        print(f'[PARSED] {path} | races={len(r)} | entries={len(e)} | {report.get("error", "ok")}')
        print('[RACE SECTIONS] ' + ', '.join(str(item['race_number'])+':'+str(item['entries_parsed']) for item in r))
        print(f'[HEADER AUDIT] {report.get("raw_race_heading_candidates", 0)} candidate headings; {report.get("recognized_headers", 0)} complete headings')
        if report.get('issues'):
            for issue in report['issues']: print('[INCOMPLETE] ' + issue)
            incomplete = True
        if report.get('error'): incomplete = True
        all_races.extend(r);all_entries.extend(e)
    print('[QUALITY] ' + str(sum(bool(e['issues']) for e in all_entries)) + ' rows with parser-review warnings; ' + str(sum(bool(e['jockey_parenthetical_note']) for e in all_entries)) + ' rider parenthetical notes preserved.')
    if parsed.diagnose:
        print('[READ-ONLY] No CSVs, databases, or models were modified.')
        return 0 if all_races and not incomplete else 2
    if incomplete or not all_races or not all_entries:
        print('[STOP] INCOMPLETE source detected: existing CSVs preserved. Run --diagnose and review raw PDF text.')
        return 2
    # Multiple overnight PDFs can overlap: retain one identity per day/race/horse/program.
    races = list({(r['race_date'],r['race_number']):r for r in all_races}.values())
    entries = list({(r['race_date'],r['race_number'],r['program_number'],r['horse'].casefold()):r for r in all_entries}.values())
    parsed.base.mkdir(parents=True,exist_ok=True)
    race_file=parsed.base/'overnight_races_review_v5.csv'
    entry_file=parsed.base/'overnight_entries_review_v5.csv'
    write_csv(race_file,RACE_COLS,races)
    write_csv(entry_file,ENTRY_COLS,entries)
    report_file=parsed.base/'overnight_parse_report_v5.json'
    report_file.write_text(json.dumps({'sources':reports,'total_races':len(races),'total_entries':len(entries),
         'generated_utc':datetime.now(timezone.utc).isoformat(),
         'training_rows_added':0,'results_rows_added':0,'review_only':True},indent=2),encoding='utf-8')
    print(f'[REVIEW RACES] {race_file}: {len(races)}')
    print(f'[REVIEW ENTRIES] {entry_file}: {len(entries)}')
    print(f'[REPORT] {report_file}')
    print('[SAFE] No inferred finishing positions; no database/model changes.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
