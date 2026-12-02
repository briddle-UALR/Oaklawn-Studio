"""Positioned DRF Paddock-font text PDFs, with provider-specific ratings."""
from __future__ import annotations

from datetime import date
from fractions import Fraction
import json
import re

from drf_pp_adapter_v1 import CONDITIONS, DrfError, _flag, _header, assemble, seg

MAX_TEXT_PAGES = 48
PROGRAM_FONT = 'HelveticaExt15002400'
HORSE_FONT = 'PaddockExt8001000-Bold'
MONTH = dict(zip('âáàßÜÞÛÝæåäã', range(1, 13)))
MONTH_GLYPH = '[' + ''.join(MONTH) + ']'
PAST = re.compile(rf'(\d{{1,2}})({MONTH_GLYPH})(\d{{2}})[=-](\d{{1,2}})')
WORK_DATE = re.compile(rf'(\d{{1,2}})\s*({MONTH_GLYPH})\s*(\d{{2}})')
WORK = re.compile(r'\s*(?P<track>[A-Za-z0-9]{2,5}?)(?:tr\.t)?\s*[úê]?\s*(?P<distance>\d{1,2}[ô]?)f\s*'
                  r'(?:[a-z]{2,3}\s+)?(?P<time>\d?:\d{2}(?:[¦§¨©]|\.\d{2})?)\s+'
                  r'(?P<type>[A-Z]g?)\s+(?P<rank>\d{1,3}/\d{1,3})(?=\s|$|ò)')
FIFTH = str.maketrans({'¦': ' 1/5', '§': ' 2/5', '¨': ' 3/5', '©': ' 4/5'})
FOOTER = re.compile(r'^([A-Z0-9]{2,4}), race (\d{1,2}), page:(\d{1,3})$', re.M)
TRACK_CONDITION = re.compile(rf'^([A-Za-z0-9]{{2,5}}?)\s*({CONDITIONS})(?:[sS])?(?![A-Za-z0-9])')
PRINTED_TRACK = re.compile(r'^([A-Za-z0-9]{2,5})(?=\s|$)')
MILE_DISTANCES = {'1': '1 mi', '1Â': '1 1/16 mi', '1°': '1 1/8 mi', '1±': '1 3/16 mi',
                  '1²': '1 1/4 mi', '1´': '1 3/8 mi', '1¶': '1 1/2 mi', '1¸': '1 5/8 mi',
                  '1º': '1 3/4 mi', '1¬¥': '1 mi 70 yd'}
HEADER_FRACTIONS = {'ô': '1/2', '½': '1/2', '¼': '1/4', '¾': '3/4', 'Â': '1/16', '°': '1/8',
                    '±': '3/16', '²': '1/4', '´': '3/8', '¶': '1/2', '¸': '5/8', 'º': '3/4'}
HEADER_DISTANCE = re.compile(r'(?P<whole>\d{1,2})\s*(?P<fraction>[ô½¼¾Â°±²´¶¸º]|\d/[1-9]\d?)?\s*'
                             r'(?P<unit>Miles?|Furlongs?)\b', re.I)
POST_TIME = re.compile(r'^Post time:\s*(\d{1,2}:[0-5]\d(?:\s+(?:AM|PM))?(?:\s+[A-Z]{2,4})?)\b', re.I)
DEMOGRAPHICS = re.compile(r'\b([cfghmr])(?:\.|\(\d{2}\.\d{2}\.\d{2}\))\s+(\d{1,2})\s+'
                          r'\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\)')


def _printed_header(text, track_name):
    if not track_name:
        return {}
    lines = text.splitlines()
    title = re.compile(rf'^\s*{re.escape(track_name)}\s+', re.I)
    for i, line in enumerate(lines):
        heading = title.match(line)
        distance = HEADER_DISTANCE.match(line[heading.end():]) if heading else None
        if distance:
            break
    else:
        return {}
    tail = lines[i + 1:]
    cut = next((j for j, line in enumerate(tail) if POST_TIME.match(line)), None)
    beyer_par = None
    if cut is None:
        # The first-page distance is still usable if the text layer lacks a post-time boundary.
        tail, post_time = [], None
    else:
        post_time = POST_TIME.match(tail[cut])[1]
        par = re.search(r'^Beyer par:\s*(NA|[-−]?\d{1,3})\s*$', '\n'.join(tail[cut:cut + 8]), re.M)
        beyer_par = par[1] if par else None
        tail = tail[:cut]
    fraction = distance['fraction'] or ''
    fraction = HEADER_FRACTIONS.get(fraction, fraction)
    amount = int(distance['whole']) + (Fraction(fraction) if fraction else 0)
    miles = distance['unit'].lower().startswith('mile')
    unit = ('Mile' if amount == 1 else 'Miles') if miles else ('Furlong' if amount == 1 else 'Furlongs')
    clean_distance = ' '.join(part for part in (distance['whole'], fraction, unit) if part)
    class_and_conditions = ' '.join([line[heading.end() + distance.end():].strip(), *map(str.strip, tail)])
    # Track-record times are printed between the distance and race class.
    record_time = re.match(r'^\s*\((\d{1,2}:\d{2}[^)]*)\)\s*', class_and_conditions)
    if record_time:
        class_and_conditions = class_and_conditions[record_time.end():]
    explicit_surface = re.match(r'^(?:on\s+(?:the\s+)?)?(Dirt|Turf|Synthetic)\b\s*', class_and_conditions, re.I)
    surface = explicit_surface[1].title() if explicit_surface else None
    if explicit_surface:
        class_and_conditions = class_and_conditions[explicit_surface.end():]
    purse = re.search(r'\bPurse\s*\$([0-9][0-9,]*)', class_and_conditions, re.I)
    printed_class = class_and_conditions[:purse.start()].strip() if purse else ''
    conditions = class_and_conditions[purse.end():].strip() if purse else ''
    class_code = re.sub(r'^[çÐË\s]+', '', printed_class)
    kind = next((label for regex, label in (
        (r'Md\s+Sp\s+Wt\b', 'Maiden Special Weight'), (r'Md\s+\d', 'Maiden Claiming'),
        (r'Clm\b', 'Claiming'), (r'Alw\s+\d+s\b', 'Starter Allowance'),
        (r'Alw\b', 'Allowance'), (r'OC\b', 'Optional Claiming'), (r'Rhp\b', 'Rhp'),
    ) if re.match(regex, class_code, re.I)), None)
    if not kind and class_code and re.search(r'\bIn Allowance Stakes\b', conditions, re.I):
        kind = 'Stakes'
    claims = {int(x.replace(',', '')) for x in re.findall(r'Claiming Price\s+\$([0-9,]+)', conditions, re.I)}
    fields = {'distance_furlongs': float(amount * (8 if miles else 1)), 'distance_text': clean_distance,
              'distance_printed': distance[0], 'post_time_raw': post_time, 'race_class_printed': printed_class or None,
              'track_record_time_printed': record_time[1] if record_time else None, 'beyer_par_printed': beyer_par,
              'surface': surface, 'race_type': kind, 'conditions': conditions or None,
              'class_code': class_code.split(' THE ', 1)[0] if class_code else None,
              'purse_usd': int(purse[1].replace(',', '')) if purse else None,
              'claiming_price_usd': next(iter(claims)) if len(claims) == 1 else None}
    return fields


def matches(page):
    names = {f[3].split('+')[-1] for f in page.get_fonts()}
    return {PROGRAM_FONT, HORSE_FONT} <= names and 'Daily Racing Form' in page.get_text()


def _rows(page):
    scale = 612 / page.rect.width
    raw = page.get_text('rawdict')
    spans = sorted((s for b in raw['blocks'] for line in b.get('lines', []) for s in line['spans']),
                   key=lambda s: s['origin'][1])
    rows = []
    for s in spans:
        chars = [(c['origin'][0] * scale, c['bbox'][2] * scale, c['c']) for c in s['chars']]
        value = ''.join(c for _, _, c in chars).strip()
        if not value:
            continue
        x, y = (v * scale for v in s['origin'])
        if not rows or y - rows[-1][0] > 0.7:
            rows.append((y, []))
        rows[-1][1].append((x, value, s['font'], s['bbox'], chars))
    return [(y, sorted(items, key=lambda item: item[0])) for y, items in rows]


def _date(day, month, year):
    try:
        return date(2000 + int(year), MONTH[month], int(day)).isoformat()
    except ValueError:
        return None


def _text(items, lo=0, hi=612):
    return ' '.join(t for x, t, *_ in items if lo <= x < hi)


def _past_columns(items):
    # The historical jockey identifies the layout independently of the Beyer cell.
    # The right-aligned finish digits keep their positions when adjacent calls share a text span.
    jockey = next((x for x, _, font, *_ in items if font == 'PaddockExt620925' and 288 < x < 323), None)
    if jockey is None:
        return None, None, None
    shift = 26.08 if jockey > 310 else 0
    right = 282.15 + shift
    call_chars = sorted((start, end, char) for _, _, font, _, chars in items if font == 'PaddockExt650925'
                        for start, end, char in chars)
    finish_digits = ''.join(c for x, end, c in call_chars
                            if right - 5.5 <= x < right and end <= right + 0.3 and c in '0123456789')
    finish_dash = any(c == '-' and abs(x - right) < 0.8 for x, _, c in call_chars)
    field = ''.join(c for x, _, c in call_chars if 216.4 + shift <= x < 230.2 + shift).strip()
    roster = re.fullmatch(r'\d{1,2}/(\d{1,2})', field)
    finish = int(finish_digits) if finish_digits else None
    if finish is not None and (not roster or not 1 <= finish <= int(roster[1])):
        finish = None
    beyer_right = 215.66 + shift
    speed = next((t for x, t, font, _, chars in items if 0 <= beyer_right - x <= 14
                  and font in ('PaddockExt850925-Bold', 'Times-Roman')
                  and abs(max(end for _, end, c in chars if c.strip()) - beyer_right) < 0.5), None)
    return (finish if finish is not None else '-' if finish_dash else None), speed, int(roster[1]) if roster else None


def _past_distance(items):
    # Off-track symbols can make the track, condition, and distance share a span.
    tokens = ' '.join(t for x, t, font, *_ in items if 42 < x < 79 and font == 'PaddockExt600925').split()
    token = tokens[-1] if tokens else ''
    approximate = token.startswith('Í')
    token = token.removeprefix('Í')
    if re.fullmatch(r'\d+(?:[ô½¼¾])?f|\d+-QH', token):
        distance = token.replace('ô', '½')
    else:
        distance = MILE_DISTANCES.get(token)
    return ('about ' if approximate else '') + distance if distance else None


def _history(items, match):
    day = _date(*match.groups()[:3])
    printed_track = _text(items, 39, 65)
    track = TRACK_CONDITION.match(printed_track)
    fallback = PRINTED_TRACK.match(printed_track) if not track else None
    track_code, condition = track.groups() if track else (fallback[1] if fallback else None, None)
    if not day or not track_code:
        return None
    finish, speed, field_size = _past_columns(items)
    pos = finish if isinstance(finish, int) else None
    beyer = int(speed.replace('−', '-')) if speed and re.fullmatch(r'[−-]?\d{1,3}', speed) else None
    detail = {'speed_source': 'DRF Beyer Speed Figure'}
    if field_size is not None:
        detail['printed_field_size'] = field_size
    if speed is not None:
        detail['beyer_printed'] = speed
    if finish == '-':
        detail['finish_printed'] = finish
    if pos is not None:
        detail['finish_source'] = 'printed running-line finish (DRF)'
    line = {'past_track': track_code, 'past_date': day, 'past_race_number': int(match[4]), 'official_finish': pos,
            'speed_figure': beyer, 'class_rating': None, 'odds_raw': None,
            'distance_text': _past_distance(items),
            'surface': None, 'track_condition': condition, 'comment': None, 'detail_json': json.dumps(detail)}
    return line, finish, speed


def _workouts(body, entry, known, flags, rec):
    starts = list(WORK_DATE.finditer(body))
    for i, day_match in enumerate(starts):
        stop = starts[i + 1].start() if i + 1 < len(starts) else len(body)
        work = WORK.match(body, day_match.end(), stop)
        day = _date(*day_match.groups())
        if not work or not day:
            _flag(flags, rec, 'workouts', body[day_match.start():stop].strip(), 'NEEDS_REVIEW',
                  'printed workout could not be read')
        elif day >= known:
            _flag(flags, rec, 'workouts', day, 'INFO', 'printed workout excluded by the before-card-date requirement')
        else:
            entry['workouts'].append({'work_track': work['track'], 'work_date': day,
                                      'distance_text': work['distance'].replace('ô', '½') + 'f',
                                      'timing_raw': work['time'].translate(FIFTH), 'workout_type': work['type'],
                                      'ranking': work['rank']})


def _dated_rows(rows, entry, known, flags):
    rec = 'horse ' + entry['horse_name']
    for _, items in rows:
        anchor = _text(items, 0, 38)
        pp = PAST.match(anchor)
        if pp:
            history = _history(items, pp)
            if not history or history[0]['past_date'] >= known:
                _flag(flags, rec, 'running_lines', None, 'NEEDS_REVIEW', 'a printed line could not be dated before this race')
                continue
            line, finish, speed = history
            for field, printed in (('official_finish', finish), ('speed_figure', speed)):
                if line[field] is None:
                    unavailable = printed in ('-', '—')
                    _flag(flags, f'{rec} / line {line["past_date"]}', field, printed,
                          'UNKNOWN' if unavailable else 'NEEDS_REVIEW',
                          'DRF printed a dash' if unavailable else 'printed value could not be verified in its column')
            entry['pp_lines'].append(line)
            if line['distance_text'] is None:
                _flag(flags, f'{rec} / line {line["past_date"]}', 'distance_text', None, 'NEEDS_REVIEW',
                      'printed distance could not be identified')
        if anchor.startswith('WORKS:'):
            _workouts(_text(items), entry, known, flags, rec)
        if anchor.startswith('TRAINER:'):
            entry['extra']['trainer_splits_printed'] = _text(items)


def _connection(text):
    match = re.search(r'\(|\b\d{4}:', text)
    if not match:
        return text.strip(), ''
    return text[:match.start()].strip(), text[match.start():].replace('(>)', '(—)')


def _entry(name, program, program_y, block, known, flags):
    rec = 'horse ' + name
    extra = {}
    entry = {'horse_name': name, 'program_number': program, 'post_position': None, 'identity_source': 'SOURCE_SCOPED',
             'extra': extra, 'pp_lines': [], 'workouts': [], 'result': None}
    for y, items in block:
        left, middle, right = _text(items, 0, 185), _text(items, 185, 385), _text(items, 383, 481)
        if program_y < y < program_y + 15:
            odds = re.match(r'^(\d{1,3}-\d{1,3})\b', left)
            if odds:
                entry['morning_line'] = odds[1]
        if right.startswith('Life '):
            extra['lifetime_printed'] = right
        demographics = DEMOGRAPHICS.search(middle) if program_y - 25 < y < program_y else None
        if demographics:
            entry['sex'] = demographics[1].upper()
            extra['age_printed'] = int(demographics[2])
            extra['demographics_printed'] = middle
        pace = re.fullmatch(r'TimeformUS Pace:\s*Early\s+(\d{1,3})\s+Late\s+(\d{1,3})', left)
        if pace:
            extra['timeformus_early_pace'], extra['timeformus_late_pace'] = map(int, pace.groups())
        for label, key in (('Own:', 'owner'), ('Sire:', 'sire'), ('Dam:', 'dam'), ('Br:', 'breeder')):
            text = left if key == 'owner' else middle
            if text.startswith(label) and text[len(label):].strip():
                (entry if key in ('sire', 'dam') else extra)[key] = text[len(label):].strip()
        if middle.startswith('Tr:'):
            entry['trainer_name'], extra['trainer_current_printed'] = _connection(middle[3:].strip())
        jockey = ' '.join(t for x, t, font, *_ in items if x < 185 and font == 'PaddockExt700925-Bold')
        if jockey and '(' in jockey:
            entry['jockey_name'], extra['jockey_current_printed'] = _connection(jockey)
        weight_text = ' '.join(t for x, t, font, *_ in items if 346 <= x < 383 and font == 'PaddockExt10001100-Bold')
        weight = re.fullmatch(r'[û÷]?\s*L?\s*(1[0-3]\d)', weight_text)
        if weight:
            entry['weight_lbs'] = int(weight[1])
    for key in ('morning_line', 'jockey_name', 'trainer_name', 'weight_lbs'):
        if key not in entry:
            _flag(flags, rec, key, None, 'UNKNOWN', 'no unambiguous printed value in the expected column')
    _dated_rows(block, entry, known, flags)
    return entry


def parse(doc, progress=None):
    if len(doc) > MAX_TEXT_PAGES:
        raise DrfError(f'the DRF text PDF exceeds the {MAX_TEXT_PAGES}-page limit')
    pages, previous_race, previous_entry, key = [], None, None, None
    seen_programs = set()
    for index, page in enumerate(doc, 1):
        if progress:
            progress(f'reading page {index} of {len(doc)}', index - 1, len(doc))
        text = page.get_text()
        footer = FOOTER.search(text)
        if not footer or int(footer[3]) != index:
            raise DrfError(f'page {index} has no matching numbered DRF footer')
        race = int(footer[2])
        rows = _rows(page)
        footer_y = next((y for y, items in rows if any(t.startswith(footer[0]) for _, t, *_ in items)),
                        float('inf'))
        heads = [(y, t) for y, items in rows for x, t, font, *_ in items if 30 <= x < 78 and font == HORSE_FONT]
        programs = [(y, t) for y, items in rows for x, t, font, *_ in items if x < 38 and font == PROGRAM_FONT]
        if len(heads) != len(programs) or (not heads and race != previous_race):
            raise DrfError(f'page {index} has unmatched horse and program columns')
        first_horse = heads[0][0] - 8 if heads else footer_y
        flags = []
        scale = 1200 / page.rect.width
        header = _header([seg(t, 1.0, *bbox, scale) for y, items in rows if y < min(95, first_horse - 1)
                          for _, t, _, bbox, _ in items], flags)
        if not header or header['track'] != footer[1] or (key and key != (footer[1], header['race_date'])):
            raise DrfError(f'page {index} disagrees with the card track or date')
        key = (footer[1], header['race_date'])
        new_race = race != previous_race
        if previous_race is not None and race not in (previous_race, previous_race + 1):
            raise DrfError(f'page {index} has a non-contiguous race footer')
        if new_race:
            seen_programs.clear()
            printed = _printed_header(text, header['track_name'])
            for field, value in printed.items():
                if value is not None or field in ('claiming_price_usd', 'class_code'):
                    header[field] = value
            flags = [f for f in flags if printed.get(f['field']) is None]
        header['race_number'] = race
        flags = [f for f in flags if f['field'] != 'race_number'] if new_race else []
        if not new_race:
            _dated_rows([(y, r) for y, r in rows if y < first_horse], previous_entry, key[1], flags)
        entries = []
        for i, ((y, name), (num_y, program)) in enumerate(zip(heads, programs, strict=True)):
            if not 0 <= num_y - y <= 15 or not re.fullmatch(r'[1-9]\d?[A-Z]?', program) or program in seen_programs:
                raise DrfError(f'page {index} has an ambiguous program number or horse block')
            seen_programs.add(program)
            end = heads[i + 1][0] - 8 if i + 1 < len(heads) else footer_y
            block = [(ry, r) for ry, r in rows if y - 8 <= ry < end]
            entries.append(_entry(name, program, num_y, block, key[1], flags))
        pages.append({'page': index, 'header': header if new_race else None, 'footer': (race, index), 'entries': entries,
                      'flags': flags, 'warnings': [], 'orphan_lines': 0})
        previous_race = race
        if entries:
            previous_entry = entries[-1]
    parsed = assemble(pages, source='PDF_TEXT') | {'parser_layout': 'DRF_PADDOCK'}
    omitted = sum(f['field'] == 'workouts' and f['status'] == 'INFO' for f in parsed['flags'])
    if omitted:
        parsed['warnings'].append(f'{omitted} printed workout(s) dated on or after the card date were excluded')
    return parsed
