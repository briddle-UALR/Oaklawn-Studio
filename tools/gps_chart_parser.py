"""Offline, conservative extraction of user-saved Equibase GPS chart print-to-PDF text.

This is *not* an official data feed. GPS chart expressly labels itself unofficial.
Results go to existing chart batch staging table for MANUAL REVIEW, not race_results.
No network access or chart downloads.
"""
from __future__ import annotations
from datetime import datetime
import re

TIME = r'(?:\d+:)?\d{1,2}\.\d{2}'
# Printed Equibase table duplicates the leading final time and the program/place IDs.
ROW = re.compile(rf'^\s*(?P<overall>{TIME})\s*(?P=overall)\s+(?P<program_dup>\d{{2,4}})\s+(?P<remaining>.+?)\s*$')
DETAIL = re.compile(r'^\s*(?P<place>\d{1,2})(?P=place)\s+\((?P<post>\d{1,2})\)\((?P=post)\)\s+(?P<remaining>.+?)\s*$')
HORSE_TIMES = re.compile(rf'^(?P<horse>.+?)\s+(?P<times>(?:{TIME}\s+){{2,}}{TIME})\s*$')
HEADER = re.compile(r'(?im)^\s*(?P<track>[A-Z][A-Z ]+?)\s+-\s+(?P<date>[A-Za-z]{3,9}\s+\d{1,2},\s*20\d{2})\s+-\s+Race\s+(?P<race>\d+)\b')
DISTANCE = re.compile(r'(?im)^\s*(?P<distance>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:Furlongs?|Miles?)\s+On\s+The\s+(?P<surface>Dirt|Turf|Synthetic)\b')
WORDS = { 'One':1, 'Two':2,'Three':3, 'Four':4, 'Five':5, 'Six':6,'Seven':7,'Eight':8,'Nine':9,'Ten':10, 'Eleven':11,'Twelve':12, 'Thirteen':13, 'Fourteen':14,'Fifteen':15,'Sixteen':16 }


def get_race_id(text):
    header = HEADER.search(text)
    if not header:
        return None, ['GPS printed chart race header not found']
    try:
        date = datetime.strptime(header.group('date'), '%b %d, %Y').date().isoformat()
    except ValueError:
        try:
            date = datetime.strptime(header.group('date'), '%B %d, %Y').date().isoformat()
        except ValueError:
            return None, ['GPS printed chart has unrecognized race date']
    full_track = ' '.join(header.group('track').split()).upper()
    # OP only; other track identities must be reviewed rather than silently mislabeled.
    if full_track != 'OAKLAWN PARK':
        return None, [f'GPS parser currently accepts only OAKLAWN PARK, got {full_track!r}']
    return dict(race_date=date, track='OP', race_number=int(header.group('race'))), []


def get_trainer_map(text):
    m = re.search(r'(?is)\bTrainers\s*:\s*(.*?)\bOwners\s*:', text)
    if not m:
        return {}
    raw = re.sub(r'\s+', ' ', m.group(1)).strip()
    pieces = list(re.finditer(r'(?<!\d)(\d{1,2})\s*-\s*', raw))
    result = {}
    for i, item in enumerate(pieces):
        stop = pieces[i+1].start() if i+1 < len(pieces) else len(raw)
        name = raw[item.end():stop].strip(' ,;')
        if name:
            result[int(item.group(1))] = name
    return result


def get_race_conditions(text):
    result = {'distance_furlongs': None, 'surface': None, 'track_condition': None}
    match = DISTANCE.search(text)
    if match:
        unit_string = match.group('distance')
        n = WORDS.get(unit_string.split()[0])
        if n is not None:
            # Printed GPS table examples are simple 'Six Furlongs'; complex fractional
            # distances must be reviewed and not guessed.
            if ' Mile' in match.group(0):
                result['distance_furlongs'] = float(n*8)
            elif 'Furlong' in match.group(0):
                result['distance_furlongs'] = float(n)
        result['surface'] = match.group('surface')
    m = re.search(r'(?i)\bWeather\s*:\s*(.*?)\s+Track\s*:\s*([A-Za-z ]+?)\s+Off\s+at\s*:', text)
    if m:
        result['track_condition'] = m.group(2).strip()
    return result


def extract_gps_entries(text: str):
    """Return (rows, identified races, warnings). No filesystem, network or DB writes.

    Designed for PyMuPDF page.get_text('text', sort=True) from printed GPS pages.
    Reject ambiguous records instead of inventing missing fields.
    """
    if not re.search(r'(?i)\b(?:POINTS OF CALL|Cumulative time|GPS chart data)\b', text):
        return [], [], ['PDF not recognized as an Equibase GPS chart']
    race, warnings = get_race_id(text)
    if race is None:
        return [], [], warnings
    trainer_map = get_trainer_map(text)
    cond = get_race_conditions(text)
    race_header = re.search(r'\bRACE\s*#\s*\d+\b', text, re.I)
    table_start = re.search(r'(?i)\bCONDENSE VIEW\b', text)
    table_end = re.search(r'(?im)^\s*Fractional\b', text)
    if not table_start or not table_end or table_end.start() <= table_start.end():
        warnings.append('Printed GPS finishing table markers missing')
        return [], [race], warnings
    portion = text[table_start.end():table_end.start()]
    lines = portion.splitlines()
    rows = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        main = ROW.match(line)
        if not main:
            idx += 1
            continue
        horse_match = HORSE_TIMES.match(main.group('remaining'))
        if not horse_match:
            warnings.append(f'GPS row name/splits not parsed near {line[:70]!r}')
            idx += 1
            continue
        if idx+1 >= len(lines):
            warnings.append(f'GPS jockey/place line missing after {line[:55]!r}')
            break
        next_line = lines[idx+1].strip()
        detail = DETAIL.match(next_line)
        if not detail:
            warnings.append(f'GPS jockey/place line unrecognized near {next_line[:80]!r}')
            idx += 1
            continue
        place = int(detail.group('place'))
        post = int(detail.group('post'))
        program_dup = main.group('program_dup')
        if program_dup != str(post)*2:
            warnings.append(f'Program number discrepancy for {horse_match.group("horse")}: {program_dup} vs post {post}')
            idx += 2
            continue
        jockey_and_calls = detail.group('remaining')
        # PDF output separates the jockey and ordinal calls by multi-space gap.
        jmatch = re.match(r'^(.+?)\s{2,}\d+(?:\s|$)', jockey_and_calls)
        if not jmatch:
            warnings.append(f'Jockey/call sequence ambiguous for {horse_match.group("horse")}')
            idx += 2
            continue
        jockey = jmatch.group(1).strip()
        horse = horse_match.group('horse').strip()
        splits = horse_match.group('times').split()
        if not horse or not jockey or not 1 <= place <= 30 or not 1 <= post <= 30:
            warnings.append(f'Malformed GPS row for {horse!r}')
            idx += 2
            continue
        rows.append({
            **race, **cond, 'horse':horse, 'program_number':post, 'finish_position':place,
            'jockey':jockey, 'trainer':trainer_map.get(post), 'final_odds':None,
            'source_page':2, 'gps_horse_final_time':splits[-1],
            'gps_race_final_time':main.group('overall'), 'gps_fractional_times':splits[:-1],
            'gps_call_positions_raw': jockey_and_calls[jmatch.end(1):].strip(),
            'source_type':'EQUIBASE_GPS_PRINTED_PDF',
            'result_status':'UNOFFICIAL_GPS_CHART_MANUAL_REVIEW',
        })
        idx += 2
    positions = [r['finish_position'] for r in rows]
    if len(rows) < 3:
        warnings.append(f'Only {len(rows)} GPS horse rows recognized; review chart')
    if len(set(positions)) != len(positions) or sorted(positions) != list(range(1, len(rows)+1)):
        warnings.append('GPS finishing positions are incomplete or noncontiguous')
    if len(set(r['program_number'] for r in rows)) != len(rows):
        warnings.append('GPS program numbers repeat')
    if rows and not trainer_map:
        warnings.append('GPS trainer list not recognized; trainers may be blank')
    return rows, [race], warnings
