"""Read an official Oaklawn Equibase GPS chart for independent verification."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import date, datetime
from urllib.parse import parse_qs, urlsplit

from chart_batch_processor import read_pdf
from gps_chart_parser import extract_gps_entries


class ChartParseError(ValueError):
    pass


def safe_group(rows):
    if not rows: return "empty CSV"
    keys = [(r['race_date'], r['track'], str(r['race_number'])) for r in rows]
    if len(set(keys)) != 1: return "multiple race identities in one CSV"
    track_date,track,number = keys[0]
    if date.fromisoformat(track_date).isoformat() != track_date or not track or not number.isdigit():
        return "missing or invalid race identity"
    names = [str(r.get('horse','')).strip().casefold() for r in rows]
    if not all(names) or len(names) != len(set(names)):
        return "blank or duplicate horse name"
    starters = [r for r in rows if r.get('runner_status','').strip().upper() == 'STARTER']
    nrs = [r for r in rows if r.get('runner_status','').strip().upper() == 'NON_RUNNER']
    if len(starters) + len(nrs) != len(rows) or not starters:
        return "unknown runner status or no starters"
    winner = [r for r in rows if str(r.get('is_winner','')).strip() == '1']
    if len(winner) != 1 or winner[0] not in starters:
        return "expected exactly one starter marked winner (first-place dead heats require manual review)"
    if str(winner[0].get('finish_position', '')).strip() != '1':
        return "winner finish position is not 1"
    positions = []
    for r in starters:
        n = str(r.get('finish_position','')).strip()
        if not n.isdigit() or int(n) < 1:
            return "starter missing numeric finish position"
        positions.append(int(n))
    for r in nrs:
        if str(r.get('finish_position','')).strip() or str(r.get('is_winner','')).strip() not in ('', '0'):
            return "non-runner has finish position or winner flag"
    # Standard competition ranking, e.g. 1,2,3,4,5,6,7,7.
    counts = Counter(positions)
    expected = 1
    for p in sorted(counts):
        if p != expected: return "gap/inconsistent finish ranking"
        expected += counts[p]
    return ""


def parse_chart(data: bytes) -> list[dict]:
    try:
        _, text = read_pdf(data)
    except (ValueError, RuntimeError) as exc:
        raise ChartParseError(f'Unreadable chart PDF: {exc}') from exc

    url = re.search(r'https://www\.equibase\.com/premium/pubGpsChart\.cfm\?\S+', text)
    if not url:
        raise ChartParseError('Expected an official Equibase GPS chart with a printed chart URL')
    if re.search(r'\bdisqualif(?:ied|ication)\b', text, re.I):
        raise ChartParseError('The GPS chart mentions a disqualification. Use the official result XML for exact placings.')
    source_url = url.group()
    rows, races, warnings = extract_gps_entries(text)
    if len(races) != 1 or not rows:
        raise ChartParseError('; '.join(warnings) or 'No horse rows parsed')

    race = races[0]
    query = {k: v[0] for k, v in parse_qs(urlsplit(source_url).query).items()}
    try:
        url_date = datetime.strptime(query.get('DT', ''), '%m/%d/%Y').date().isoformat()
        url_race = int(query.get('RN', ''))
    except ValueError as exc:
        raise ChartParseError('The chart URL has no readable date and race number') from exc
    if (race['race_date'], race['race_number'], query.get('TRK')) != (url_date, url_race, 'OP'):
        raise ChartParseError('The chart header disagrees with the Oaklawn chart URL')

    race_list = re.search(r'Go to Race:\s*([\d |]+)', text)
    listed = {int(value) for value in re.findall(r'\d+', race_list[1])} if race_list else set()
    listed.add(url_race)
    if listed != set(range(1, len(listed) + 1)):
        raise ChartParseError('The printed race list is incomplete')

    meta = {'race_date': url_date, 'track': 'OP', 'race_number': url_race,
            'source_name': 'EQUIBASE_GPS_CHART', 'source_url': source_url,
            'source_sha256': hashlib.sha256(data).hexdigest()}
    horses = [dict(meta, horse=r['horse'], runner_status='STARTER', finish_position=r['finish_position'],
                   is_winner=int(r['finish_position'] == 1), program_number=r['program_number']) for r in rows]
    scratches = re.search(r'Scratched Horse\(s\):\s*(.+)', text)
    if scratches:
        for item in scratches[1].split(','):
            name = re.sub(r'\s*\([^)]*\)\s*$', '', item).strip()
            horses.append(dict(meta, horse=name, runner_status='NON_RUNNER', finish_position='', is_winner=''))
    problem = safe_group(horses)
    if problem:
        raise ChartParseError(problem)
    programs = [r['program_number'] for r in rows]
    if len(set(programs)) != len(programs):
        raise ChartParseError('Repeated program numbers')
    return horses
