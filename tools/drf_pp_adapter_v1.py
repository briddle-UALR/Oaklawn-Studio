"""Daily Racing Form past-performance adapter (Phases 2B-2C): layout-aware, OCR-assisted, review-first.

Input is a list of positioned text segments per page, from either a PDF text layer (PyMuPDF words, with each
character's position and font size) or OCR (RapidOCR boxes with per-character boxes). Coordinates are
normalised to a 1200-unit page width. The DRF layout is read on its own terms; it is never forced into the
Equibase layout:
  header          provider line, track and date "(m/d/yyyy)", large race number, class code, distance,
                  race type, purse, claiming price, conditions (only on the first page of a race)
  footer          "race N, page:K", used to attach continuation pages to their race
  horse block     name, Own:, age/sex, Sire:, Dam:, Br:, Tr:, jockey line, today's weight
  running lines   one per row, anchored on "ddMonyy-nTrk": date, race number, track, condition, distance,
                  then the call columns (speed figure, post, start, 1st call, 2nd call, stretch, finish)
                  located by character position, jockey, weight/equipment/odds, field size
  workouts        the WORKS: line(s)
Never guessed: a finish whose column cannot be located or whose digits are ambiguous (10+ runners), a running
line whose date cannot be read (reported, not saved), an unreadable number, a page that belongs to no race.
Uncertain values are flagged NEEDS_REVIEW; missing ones UNKNOWN. Pages never make a race COMPLETE: the result
is a PARTIAL pre-race card, and no result for the target race is ever extracted.
"""
from __future__ import annotations

import io
import json
import re
import threading
from datetime import date
from statistics import median

NORM_WIDTH = 1200.0
OCR_TARGET_WIDTH = 3000       # page width OCR reads, in pixels (2.5x of a 1200-px photo; measured best, sec. 3 of report)
OCR_MAX_PIXELS = 25_000_000   # enlarged page cap
MAX_PDF_PAGES = 24
MONTHS = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6, 'jly': 7, 'jul': 7, 'aug': 8, 'sep': 9,
          'oct': 10, 'nov': 11, 'dec': 12}
TRACKS = {'belmontpark': ('BEL', 'Belmont Park'), 'aqueduct': ('AQU', 'Aqueduct'), 'saratoga': ('SAR', 'Saratoga'),
          'oaklawnpark': ('OP', 'Oaklawn Park'), 'churchilldowns': ('CD', 'Churchill Downs'), 'keeneland': ('KEE', 'Keeneland'),
          'gulfstreampark': ('GP', 'Gulfstream Park'), 'santaanita': ('SA', 'Santa Anita'), 'delmar': ('DMR', 'Del Mar'),
          'monmouthpark': ('MTH', 'Monmouth Park'), 'parxracing': ('PRX', 'Parx Racing'), 'philadelphiapark': ('PHA', 'Philadelphia Park')}
RACE_TYPES = [('ALLOWANCEOPTIONALCLAIMING', 'Allowance Optional Claiming'), ('MAIDENSPECIALWEIGHT', 'Maiden Special Weight'),
              ('MAIDENCLAIMING', 'Maiden Claiming'), ('STARTERALLOWANCE', 'Starter Allowance'),
              ('OPTIONALCLAIMING', 'Optional Claiming'), ('ALLOWANCE', 'Allowance'), ('CLAIMING', 'Claiming'),
              ('STAKES', 'Stakes'), ('HANDICAP', 'Handicap')]
CONDITIONS = 'fst|gd|sly|my|fm|yl|sf|hy|wf|frz|sl'
HALF = chr(0xBD)                       # the 1/2 glyph printed in DRF distances
LINE_RE = re.compile(r'^(\d{1,2}?)([A-Z0][a-z0]{2})(\d{2})-?(\d{1,2})([A-Z][A-Za-z]{1,2}?)(' + CONDITIONS + r')[sS]?([0-9' + HALF + r']{1,3}f?|1)?')
WORK_RE = re.compile(rf'(Jan|Feb|Mar|Apr|May|Jun|Jly|Jul|Aug|Sep|Oct|Nov|Dec)(\d{{1,2}})([A-Z][a-z]{{1,2}})'
                     rf'(?:tr\.?t?\.?)?(\d{{1,2}})f?({CONDITIONS})?')
WORK_RANK_RE = re.compile(r'([BHDG])g?(\d{1,3}/\d{1,3})')
ODDS_RE = re.compile(r'L(1[0-3]\d)([a-z]{0,3})(\*?)(\d{1,3}\.\d{2})((?:e(?![a-z]))?)')   # "e" = coupled entry, not a comment's first letter
FOOTER_RE = re.compile(r'race(\d{1,2}),?page:?(\d{1,3})')
CALL_COLUMNS = ('speed_figure', 'post', 'start', 'call_1', 'call_2', 'stretch', 'finish')
CALLS_X = (395, 480)                   # where the speed-figure column starts (normalised x)


class DrfError(ValueError):
    pass


class NotDrf(DrfError):
    """The page is not a Daily Racing Form page at all (as opposed to a DRF page whose layout is unreadable)."""


def compact(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


# OCR emits full-width punctuation for some glyphs; map it to ASCII once, where segments are made.
FULLWIDTH = str.maketrans({chr(0xFF08): '(', chr(0xFF09): ')', chr(0xFF1A): ':', chr(0xFF0C): ',', chr(0xFF0E): '.',
                           chr(0xFF0F): '/', chr(0x2019): "'", chr(0x2013): '-', chr(0x2014): '-'})


def seg(text, conf, x0, y0, x1, y1, scale=1.0) -> dict:
    return {'text': str(text).translate(FULLWIDTH), 'conf': round(float(conf), 3), 'x0': x0 * scale, 'y0': y0 * scale,
            'x1': x1 * scale, 'y1': y1 * scale}


# ---------------------------------------------------------------- token sources

def segments_from_pdf_page(page) -> list[dict]:
    """PyMuPDF page -> positioned segments (words joined while the horizontal gap is small), each carrying its
    characters as (char, x0, x1, superscript) where superscript = a smaller font than the segment's body."""
    scale = NORM_WIDTH / page.rect.width
    words = sorted(page.get_text('words'), key=lambda w: (round(w[1] * scale / 4), w[0]))
    out, cur = [], None
    for x0, y0, x1, y1, text, *_ in words:
        if cur and abs(y0 * scale - cur['y0']) < 4 and -2 < x0 * scale - cur['x1'] < 9:   # only rightward neighbours
            cur['text'] += ' ' + text
            cur['x1'], cur['y1'] = x1 * scale, max(cur['y1'], y1 * scale)
        else:
            cur = seg(text, 1.0, x0, y0, x1, y1, scale)
            out.append(cur)
    chars = []
    for block in page.get_text('rawdict').get('blocks', []):
        for line in block.get('lines', []):
            for span in line.get('spans', []):
                for ch in span.get('chars', []):
                    if ch['c'].strip():
                        bx0, by0, bx1, by1 = (v * scale for v in ch['bbox'])
                        chars.append((ch['c'], bx0, bx1, (by0 + by1) / 2, span['size']))
    for s in out:
        mine = sorted((c for c in chars if s['x0'] - 1 <= (c[1] + c[2]) / 2 <= s['x1'] + 1 and s['y0'] - 4 <= c[3] <= s['y1'] + 2),
                      key=lambda c: c[1])
        if mine:
            body = max(c[4] for c in mine)
            s['chars'] = [(c[0], c[1], c[2], c[4] < 0.8 * body) for c in mine]
            s['sizes_known'] = True
    return out


_ENGINE, _ENGINE_LOCK = None, threading.Lock()


def _engine():
    """One RapidOCR engine per process, created on first use. The size cap is lifted so the page is read at
    the resolution prepared here (the default 2000-px cap halved the effective resolution)."""
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR(max_side_len=12000)
    return _ENGINE


def ocr_segments(image, progress=None) -> list[dict]:
    """OCR a page image (PIL) in ONE pass at about 3000 px page width, without the angle classifier (printed
    forms are upright; the classifier only lost lines), returning per-character boxes. Measured on the reference
    sample: 36/36 running-line anchors in ~35 s, against 34/36 in ~73 s for the earlier two-pass method.
    One OCR at a time per process (the engine is shared). Requires rapidocr-onnxruntime."""
    import numpy as np
    from PIL import Image
    img = image.convert('RGB')
    scale = max(1.0, min(3.0, OCR_TARGET_WIDTH / img.width))
    scale = min(scale, (OCR_MAX_PIXELS / (img.width * img.height)) ** 0.5)
    big = img if abs(scale - 1.0) < 0.01 else img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    norm = NORM_WIDTH / big.width
    with _ENGINE_LOCK:
        if progress:
            progress('reading the page with OCR')
        res, _ = _engine()(np.asarray(big), use_cls=False, return_word_box=True)
        # The large race number in the header is not detected at full scale; read the top band once more at the
        # original size and keep only boxes that the main pass did not cover (about 1 s).
        band_h = max(1, img.height // 8)
        top, _ = _engine()(np.asarray(img.crop((0, 0, img.width, band_h))), use_cls=False)
    out = []
    covered = [(min(p[0] for p in r[0]) * norm, min(p[1] for p in r[0]) * norm, max(p[0] for p in r[0]) * norm,
                max(p[1] for p in r[0]) * norm) for r in res or []]
    k = NORM_WIDTH / img.width
    for box, text, conf in top or []:
        xs, ys = [p[0] * k for p in box], [p[1] * k for p in box]
        cand = seg(text, conf, min(xs), min(ys), max(xs), max(ys))
        if not any(_overlap(cand, {'x0': a, 'y0': b, 'x1': c, 'y1': d}) > 0.3 for a, b, c, d in covered):
            out.append(cand)
    for item in res or []:
        box, text, conf = item[0], item[1], item[2]
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        s = seg(text, conf, min(xs), min(ys), max(xs), max(ys), norm)
        boxes, chars = (item[3], item[4]) if len(item) > 4 else ([], [])
        if boxes and len(boxes) == len(chars):
            pairs = [(c, b) for c, b in zip(chars, boxes) if c.strip()]
        else:
            pairs = list(zip([c for c in chars if c.strip()], boxes))
            if len(pairs) != len(boxes):
                pairs = []
        if pairs:
            s['chars'] = [(str(c).translate(FULLWIDTH), min(p[0] for p in b) * norm, max(p[0] for p in b) * norm, False)
                          for c, b in pairs]
        out.append(s)
    return sorted(out, key=lambda s: (s['y0'], s['x0']))


def _overlap(a, b) -> float:
    ix = max(0.0, min(a['x1'], b['x1']) - max(a['x0'], b['x0']))
    iy = max(0.0, min(a['y1'], b['y1']) - max(a['y0'], b['y0']))
    area = min((a['x1'] - a['x0']) * (a['y1'] - a['y0']), (b['x1'] - b['x0']) * (b['y1'] - b['y0'])) or 1.0
    return ix * iy / area


def is_drf(segments: list[dict]) -> bool:
    return any('dailyracingform' in compact(s['text']).lower() for s in segments)


# ---------------------------------------------------------------- parsing

def parse_drf(segments: list[dict], *, source: str) -> dict:
    """One page -> normalised parse (same shape as unified_import_v1 adapters) with review flags."""
    if not is_drf(segments):
        raise NotDrf('not a Daily Racing Form page')
    return assemble([parse_page(segments, source=source, page_no=1)], source=source)


def parse_page(segments: list[dict], *, source: str, page_no: int, card_date_hint: str | None = None) -> dict:
    """One page -> its header (or None), footer (race, page) (or None), horse entries, flags and warnings.
    Never raises for a page without horses: assemble() decides what the page belongs to. A continuation page
    has no header date; `card_date_hint` (the previous header's date) dates its workouts and ages."""
    flags, warnings = [], []
    ocr = source == 'OCR'
    owns = sorted((s for s in segments if compact(s['text']).lower().startswith('own:') and s['x0'] < 150), key=lambda s: s['y0'])
    flat_all = compact(' '.join(s['text'] for s in segments)).lower()
    fm = FOOTER_RE.search(flat_all)
    footer = (int(fm.group(1)), int(fm.group(2))) if fm else None
    top = (owns[0]['y0'] - 40) if owns else min((s['y0'] for s in segments if LINE_RE.match(compact(s['text']))), default=10**6)
    header = [s for s in segments if s['y0'] < top]
    hdr = _header(header, flags)
    page = {'page': page_no, 'header': hdr, 'footer': footer, 'entries': [], 'flags': flags, 'warnings': warnings,
            'orphan_lines': 0, 'source': source}
    if not owns:
        return page
    card_date = hdr['race_date'] if hdr else card_date_hint
    page['card_date'] = card_date
    footer_y = min((s['y0'] for s in segments if re.search(r'copyright|race\d+,pag', compact(s['text']).lower())), default=10**6)
    names = []
    for own in owns:
        cand = [s for s in segments if s['x0'] < 130 and 0 < own['y0'] - s['y0'] < 45 and _looks_like_name(s['text'])]
        if not cand:
            warnings.append(f'a horse block at y={own["y0"]:.0f} has no readable horse name; it was skipped')
            continue
        names.append((max(cand, key=lambda s: (s['y1'] - s['y0'], s['conf'])), own))
    if names:   # running lines above the first horse belong to a horse on an earlier page
        page['orphan_lines'] = sum(1 for s in segments if s['x0'] < 130 and (hdr is None or s['y0'] > top)
                                   and s['y0'] < names[0][0]['y0'] - 2 and LINE_RE.match(compact(s['text'])))
    cols = _column_anchors(segments)
    page['columns'] = cols
    for i, (name, own) in enumerate(names):
        bottom = names[i + 1][0]['y0'] - 2 if i + 1 < len(names) else footer_y
        block = [s for s in segments if name['y0'] - 2 <= s['y0'] < bottom]
        page['entries'].append(_horse(name, own, block, card_date, flags, warnings, ocr, cols))
    return page


def assemble(pages: list[dict], *, source: str) -> dict:
    """Pages -> races. A page with a race header starts that race (or continues it if the header repeats); a
    page without one continues the race named in its footer, or is reported and skipped. All races must share
    one track and date (one card per file). Horses are never moved between races or invented."""
    multi = len(pages) > 1
    flags, warnings, races = [], [], []
    current = None
    for p in pages:
        tag = f'page {p["page"]}: ' if multi else ''
        warnings.extend(tag + w for w in p['warnings'])
        hdr = p['header']
        if hdr:
            key = (hdr['track'], hdr['race_date'], hdr['race_number'])
            if current is not None and key == current['key']:
                warnings.append(f'{tag}repeats the header of race {key[2]}; read as a continuation of that race')
            else:
                current = {'key': key, 'hdr': hdr, 'entries': [], 'pages': [], 'flags': []}
                races.append(current)
                for f in p['flags']:
                    if f['record'] == 'race':
                        current['flags'].append(f)
        elif p['footer'] and current is not None and p['footer'][0] == current['key'][2]:
            pass                                                     # continuation page of the current race
        else:
            if p['entries'] or p['orphan_lines']:
                why = ('its footer names race %d' % p['footer'][0]) if p['footer'] else 'it has no footer'
                warnings.append(f'{tag}has horse sections but no race header, and {why}: it does not continue the race '
                                f'on the previous page, so NOTHING was extracted from it')
                flags.append({'record': f'page {p["page"]}', 'field': 'page', 'raw_value': None, 'status': 'NEEDS_REVIEW',
                              'note': 'page not assigned to any race; its horses were not saved'})
            continue
        current['pages'].append(p['page'])
        if p['orphan_lines']:
            warnings.append(f'{tag}{p["orphan_lines"]} running line(s) at the top belong to a horse on an earlier page '
                            'and were NOT saved')
            current['flags'].append({'record': 'race', 'field': 'running_lines', 'raw_value': None, 'status': 'NEEDS_REVIEW',
                                     'note': f'{p["orphan_lines"]} line(s) at the top of page {p["page"]} were not attached '
                                             'to any horse'})
        if not hdr and p['entries']:
            p_date = current['hdr']['race_date']                     # continuation page: re-check against ITS race
            for e in p['entries']:
                kept = [ln for ln in e['pp_lines'] if ln['past_date'] < p_date]
                if len(kept) != len(e['pp_lines']):
                    warnings.append(f'{tag}{e["horse_name"]}: {len(e["pp_lines"]) - len(kept)} running line(s) not before '
                                    'the card date were dropped')
                e['pp_lines'] = kept
                e['workouts'] = [w for w in e['workouts'] if w['work_date'] < p_date]
        names = {e['horse_name'].lower() for e in current['entries']}
        for e in p['entries']:
            if e['horse_name'].lower() in names:
                warnings.append(f'{tag}{e["horse_name"]} already appeared earlier in race {current["key"][2]}; this '
                                'second section was NOT saved')
                continue
            current['entries'].append(e)
        current['flags'].extend(f for f in p['flags'] if f['record'] != 'race')
    races = [r for r in races if r['entries']]
    if not races:
        if not any(p['header'] for p in pages):
            raise DrfError('the page header has no race date "(m/d/yyyy)"')
        raise DrfError('no horse blocks ("Own:") were found on the page')
    cards = {(r['key'][0], r['key'][1]) for r in races}
    if len(cards) > 1:
        raise DrfError('the pages cover more than one track or date; upload one card per file')
    out_races = []
    for i, r in enumerate(races):
        hdr = r['hdr']
        for f in r['flags']:
            f['race_i'] = i
            flags.append(f)
        if not hdr.get('surface'):
            flags.append({'record': 'race', 'field': 'surface', 'raw_value': None, 'status': 'UNKNOWN', 'race_i': i,
                          'note': 'the DRF header states the distance but not the surface; confirm in review'})
        out_races.append({'race_number': hdr['race_number'], 'distance_furlongs': hdr['distance_furlongs'],
                          'distance_text': hdr['distance_text'], 'surface': hdr.get('surface'), 'race_type': hdr['race_type'],
                          'conditions': hdr['conditions'], 'purse_usd': hdr['purse_usd'], 'post_time_raw': hdr.get('post_time_raw'),
                          'breed': None,
                          'entries': r['entries'],
                          'extra': {k: v for k, v in (('track_name', hdr['track_name']), ('class_code', hdr['class_code']),
                                                      ('claiming_price_usd', hdr['claiming_price_usd']),
                                                      ('distance_printed', hdr.get('distance_printed')),
                                                      ('race_class_printed', hdr.get('race_class_printed')),
                                                      ('track_record_time_printed', hdr.get('track_record_time_printed')),
                                                      ('beyer_par_printed', hdr.get('beyer_par_printed')),
                                                      ('pages', ', '.join(map(str, r['pages'])) if multi else None))
                                    if v is not None}})
    ocr = source == 'OCR'
    track, card_date = races[0]['key'][0], races[0]['key'][1]
    warnings.append('DRF pages are a PARTIAL pre-race card: no result for the race(s) is extracted, and the pages cannot '
                    'prove that every horse in a race is present')
    if any(ln['official_finish'] is not None for r in out_races for e in r['entries'] for ln in e['pp_lines']):
        warnings.append('running-line finishes are the printed finish of PAST races, read from the finish column; a later '
                        'disqualification is not reflected')
    if ocr:
        warnings.append('values were read by OCR; every flagged field must be checked against the page before saving')
    return {'status': 'PREVIEWED', 'adapter': 'DRF_PP_OCR' if ocr else 'DRF_PP_PDF_TEXT', 'provider': 'DRF',
            'document_class': 'PRE_RACE_CARD', 'track': track, 'race_date': card_date, 'completeness': 'PARTIAL',
            'races': out_races, 'warnings': warnings, 'flags': flags, 'pages_read': len(pages)}


def _looks_like_name(text: str) -> bool:
    t = text.strip()
    return bool(re.fullmatch(r"[A-Z][A-Za-z'. ]{2,30}", t)) and not t.lower().startswith(('own', 'sire', 'dam', 'br', 'tr'))


def _flag(flags, record, field, raw, status, note):
    flags.append({'record': record, 'field': field, 'raw_value': None if raw is None else str(raw), 'status': status, 'note': note})


def _header(header, flags) -> dict | None:
    """The race header, or None when the page has none (a continuation page)."""
    text = ' '.join(s['text'] for s in header)
    flat = compact(text)
    m = re.search(r'([A-Za-z]+)\((\d{1,2})/(\d{1,2})/(\d{4})\)', flat)
    if not m:
        return None
    out = {'track': None, 'track_name': None, 'race_date': None, 'race_number': None, 'class_code': None,
           'distance_furlongs': None, 'distance_text': None, 'race_type': None, 'purse_usd': None,
           'claiming_price_usd': None, 'conditions': None}
    try:
        out['race_date'] = date(int(m.group(4)), int(m.group(2)), int(m.group(3))).isoformat()
    except ValueError as exc:
        raise DrfError(f'the header date {m.group(0)} is not a valid date') from exc
    key = next((k for k in TRACKS if k in flat.lower()), None)
    if key:
        out['track'], out['track_name'] = TRACKS[key]
    else:
        out['track'] = 'UNK'
        _flag(flags, 'race', 'track', m.group(1), 'NEEDS_REVIEW', 'track name not in the adapter\'s track list; enter the code')
    nums = [s for s in header if re.fullmatch(r'\d{1,2}', compact(s['text'])) and s['x0'] < 200]
    if nums:
        big = max(nums, key=lambda s: s['y1'] - s['y0'])
        out['race_number'] = int(compact(big['text']))
        if big['conf'] < 0.9:
            _flag(flags, 'race', 'race_number', big['text'], 'NEEDS_REVIEW', f'low OCR confidence {big["conf"]:.2f}')
    else:
        _flag(flags, 'race', 'race_number', None, 'UNKNOWN', 'the race number was not readable')
    cls = re.search(r'\b(OC|AOC|Alw|ALW|Clm|CLM|MdSpWt|MSW|Md|Stk|Hcp|Str)\s?\d[\w/.]*', text)
    out['class_code'] = compact(cls.group(0)) if cls else None
    d = re.search(r'(\d{1,2})(' + HALF + '|1/2)?(?:Furlongs?|FURLONGS)', flat)
    if d:
        out['distance_furlongs'] = int(d.group(1)) + (0.5 if d.group(2) else 0)
        out['distance_text'] = d.group(1) + (HALF if d.group(2) else '') + ' Furlongs'
    else:
        miles = re.search(r'(1(?:1/16|1/8|1/4|1/2)?|One(?:AndOne\w+)?)Miles?', flat, re.I)
        out['distance_text'] = miles.group(0) if miles else None
        _flag(flags, 'race', 'distance_furlongs', out['distance_text'], 'NEEDS_REVIEW' if miles else 'UNKNOWN',
              'distance not read as furlongs; confirm in review')
    # The race type is printed in capitals; the conditions repeat words such as "Optional Claiming" in title
    # case, so match case-sensitively (a title-case match would be a guess).
    caps = re.sub(r'(?<=[A-Z])0|0(?=[A-Z]{2})', 'O', flat)          # OCR reads O as 0 inside capitals
    rt = next((label for k, label in RACE_TYPES if k in caps), None)
    out['race_type'] = rt
    if not rt:
        _flag(flags, 'race', 'race_type', None, 'UNKNOWN', 'the race-type line was not readable')
    elif not any(k in flat for k, label in RACE_TYPES if label == rt):
        _flag(flags, 'race', 'race_type', rt, 'NEEDS_REVIEW', 'read after correcting OCR 0/O confusion')
    p = re.search(r'Pur[sS]e([$S])([0-9,]{4,})', flat)
    out['purse_usd'] = int(p.group(2).replace(',', '')) if p else None
    if not p:
        _flag(flags, 'race', 'purse_usd', None, 'UNKNOWN', 'the purse was not readable')
    elif p.group(1) == 'S':
        _flag(flags, 'race', 'purse_usd', out['purse_usd'], 'NEEDS_REVIEW', 'OCR read the $ sign as S')
    cp = re.findall(r'ClaimingPrice\$([\d,]+)', flat)
    out['claiming_price_usd'] = int(cp[-1].replace(',', '')) if cp else None
    cond = [s['text'] for s in header if s['x0'] > 150 and s['x1'] < 960 and len(compact(s['text'])) > 25]
    out['conditions'] = ' '.join(cond)[:600] or None
    return out


def _value_after(block, prefix):
    pattern = re.compile(r'\s*'.join(map(re.escape, prefix)), re.I)     # tolerant of spaces OCR put inside "Sire:"
    for s in block:
        c = s['text'].strip()
        m = pattern.match(c)
        if m:
            return c[m.end():].strip(' :'), s
    return None, None


def _fix_o(text: str) -> tuple[str, bool]:
    """OCR reads O as 0 inside words. Only a 0 between letters is changed (R0SE -> ROSE)."""
    fixed = re.sub(r'(?<=[A-Za-z])0(?=[A-Za-z]|$)|^0(?=[a-z])', 'O', text)
    return fixed, fixed != text


def _joined_words(text: str) -> bool:
    """A value whose words OCR seems to have run together: a lower-to-upper join ("SilverMoon"), or a long
    value with no space at all."""
    return bool(re.search(r'[a-z][A-Z]', text)) or (' ' not in text and len(text) > 10)


# ---------------------------------------------------------------- call columns (character positions)

def _row_call_chars(row: list[dict], start_x: float) -> list[tuple]:
    """Characters of a running line from the speed-figure column rightwards, across all of the row's segments
    (a text PDF stores each call column as its own word; OCR usually one box). Duplicates removed."""
    seen, out = set(), []
    for s in row:
        for c in s.get('chars') or []:
            key = (c[0], round(c[1], 1))
            if c[1] >= start_x - 1 and key not in seen:
                seen.add(key)
                out.append(c)
    return sorted(out, key=lambda c: c[1])


def _call_groups(chars: list[tuple]) -> list[list[tuple]] | None:
    """Call characters split into column groups by the gaps between them: [[(char, x0, x1, sup)], ...]. A
    superscript (beaten lengths) sits flush against its position digit, so it stays in that digit's group.
    Stops at the jockey name (the first upper-case letter). None when character positions are not available."""
    if not chars:
        return None
    widths = sorted(c[2] - c[1] for c in chars if c[2] > c[1])
    width = widths[len(widths) // 2] if widths else 5.0
    groups = []
    for c in chars:
        if c[0].isupper() and not c[3]:
            break
        if groups and c[1] - groups[-1][-1][2] <= 0.6 * width:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def _column_anchors(segments) -> list[float] | None:
    """The page's call-column positions: the median start of each group over the running lines whose calls
    split into exactly the 7 expected columns. None when fewer than 3 lines qualify."""
    starts = []
    for a in segments:
        if a['x0'] < 130 and LINE_RE.match(compact(a['text'])):
            row = [s for s in segments if abs(s['y0'] - a['y0']) < 7]
            calls = next((s for s in sorted(row, key=lambda s: s['x0'])
                          if CALLS_X[0] < s['x0'] < CALLS_X[1] and re.match(r'^\d', compact(s['text']))), None)
            g = _call_groups(_row_call_chars(row, calls['x0'])) if calls else None
            if g and len(g) == len(CALL_COLUMNS):
                starts.append([grp[0][1] for grp in g])
    if len(starts) < 3:
        return None
    return [median(col) for col in zip(*starts)]


COLUMN_TOLERANCE = 3.5    # normalised units (about half a character): position columns are left-aligned


def _assign_columns(groups, cols) -> list | None:
    """Groups -> the 7 call columns. With the page's column positions known, every position column (post to
    finish) must START on its column: a group that starts elsewhere is not a position (measured: when OCR loses a
    position digit, the superscript left behind starts ~6 units right) and that column becomes None (unknown).
    Without column positions, only exactly 7 groups are mapped, in order. A group that fits no column, or two
    groups on one column, make the row unreadable (None) rather than guessed."""
    if not groups:
        return None
    if not cols:
        return list(groups) if len(groups) == len(CALL_COLUMNS) else None
    tol = min(b - a for a, b in zip(cols, cols[1:])) / 2
    out = [None] * len(CALL_COLUMNS)
    for g in groups:
        k = min(range(len(cols)), key=lambda i: abs(cols[i] - g[0][1]))
        if abs(cols[k] - g[0][1]) > tol:
            if k == 0 or g[0][1] < cols[1] - tol:                 # the speed figure is right-aligned: it may start early
                k = 0
            else:
                return None
        if out[k] is not None:
            return None
        out[k] = g
    for k in range(1, len(out)):
        if out[k] is not None and abs(out[k][0][1] - cols[k]) > COLUMN_TOLERANCE:
            out[k] = None                                         # not on its column: unknown, never shifted
    return out


def _finish(group, field_size, sizes_known) -> tuple[int | None, str]:
    """Finish position from the finish column group. With font sizes (text PDF) the position is the digits before
    the superscript. From OCR the superscript cannot be told apart, so only a single leading digit is accepted,
    and only when the field has fewer than 10 runners (otherwise "1" may begin 10-14)."""
    text = ''.join(c[0] for c in group)
    if not text[:1].isdigit():
        return None, f'the finish column reads {text!r}, not a position'
    if sizes_known and any(c[3] for c in group):
        digits = re.match(r'\d+', ''.join(c[0] for c in group if not c[3]) or '')
        pos = int(digits.group(0)) if digits else None
    elif sizes_known:
        pos = int(re.match(r'\d+', text).group(0)) if len(group) == 1 or not text[1:2].isdigit() else None
        if pos is None:
            return None, f'the finish column reads {text!r} and no superscript is marked'
    else:
        if field_size is None:
            return None, 'the field size was not read, so a 10+ position cannot be ruled out'
        if field_size >= 10 and text[0] == '1' and len(text) > 1:
            return None, f'{field_size} runners: "{text}" may begin with 10-14'
        pos = int(text[0])
    if pos is None or pos < 1 or (field_size and pos > field_size):
        return None, f'finish {text!r} is not a position within the field of {field_size}'
    return pos, ''


# ---------------------------------------------------------------- horse blocks

def _horse(name, own, block, card_date, flags, warnings, ocr, cols=None) -> dict:
    horse = name['text'].strip()
    rec = f'horse {horse}'
    if name['conf'] < 0.9:
        _flag(flags, rec, 'horse_name', horse, 'NEEDS_REVIEW', f'low OCR confidence {name["conf"]:.2f}')
    elif ocr and re.search(r'[a-z][A-Z]', horse):           # "AnotherExample": OCR joined two words
        _flag(flags, rec, 'horse_name', horse, 'NEEDS_REVIEW', 'OCR may have dropped the spaces between words')
    anchors = []
    for s in block:
        m = LINE_RE.match(compact(s['text']))
        if m and s['x0'] < 130:
            anchors.append((s, m))
    head_bottom = min((a[0]['y0'] for a in anchors), default=name['y0'] + 90) - 2
    head = [s for s in block if s['y0'] < head_bottom]
    entry = {'program_number': None, 'post_position': None, 'horse_name': horse, 'registration_id': None,
             'identity_source': 'SOURCE_SCOPED', 'foaling_year': None, 'sex': None, 'sire': None, 'dam': None,
             'weight_lbs': None, 'morning_line': None, 'jockey_name': None, 'jockey_source_id': None, 'trainer_name': None,
             'trainer_source_id': None, 'equipment': None, 'medication': None, 'scratch_indicator': None,
             'extra': {}, 'pp_lines': [], 'workouts': [], 'result': None}
    for s in head:
        m = re.match(r'^([A-Za-z]{1,3}\.(?:/[A-Za-z]{1,3}\.)?)\s*([hgcfmr])\.\s*(\d{1,2})', s['text'].replace(' ', ''))
        if m and 330 < s['x0'] < 480:
            entry['extra']['age_sex'] = f'{m.group(1)} {m.group(2)}. {m.group(3)}'
            entry['sex'] = m.group(2)
            entry['foaling_year'] = int(card_date[:4]) - int(m.group(3)) if card_date else None
    for field, prefix, cut in (('sire', 'Sire:', '('), ('dam', 'Dam:', '('), ('trainer_name', 'Tr:', '('), ('owner', 'Own:', None),
                               ('breeder', 'Br:', None)):
        value, s = _value_after(head, prefix)
        if value is None:
            _flag(flags, rec, field, None, 'UNKNOWN', f'"{prefix}" was not readable')
            continue
        value = value.split(cut)[0].strip() if cut else value
        value = re.sub(r'(?<=[A-Za-z.])\(', ' (', value)    # DRF prints "Farm (Ky)"; OCR drops that space
        if field in ('sire', 'dam', 'trainer_name'):
            entry[field] = value
        else:
            entry['extra'][field] = value
        if ocr and _joined_words(value):
            _flag(flags, rec, field, value, 'NEEDS_REVIEW', 'OCR may have dropped the spaces between words')
        elif s['conf'] < 0.9:
            _flag(flags, rec, field, value, 'NEEDS_REVIEW', f'low OCR confidence {s["conf"]:.2f}')
    jock = next((s for s in head if s['x0'] < 130 and s['y0'] > own['y0']
                 and re.match(r"^[A-Z0][A-Z0 .'\-]{1,30}\(\d", re.sub(r'\s*\(\s*', '(', s['text']))), None)
    if jock:
        raw = re.split(r'\(', jock['text'])[0].strip()
        fixed, changed = _fix_o(raw)
        entry['jockey_name'] = fixed
        if changed or (ocr and ' ' not in fixed):
            _flag(flags, rec, 'jockey_name', raw, 'NEEDS_REVIEW', 'OCR letter/space uncertainty (O/0, missing spaces)')
    else:
        _flag(flags, rec, 'jockey_name', None, 'UNKNOWN', "today's jockey line was not readable")
    weight = next((int(m.group(1)) for s in head if 640 < s['x0'] < 780 for m in [re.match(r'^L(1[0-3]\d)', compact(s['text']))] if m), None)
    entry['weight_lbs'] = weight
    if weight is None:
        _flag(flags, rec, 'weight_lbs', None, 'UNKNOWN', "today's weight was not readable")
    cp = next((compact(s['text']) for s in head if re.fullmatch(r'\$[\d,]{5,9}', compact(s['text'])) and 280 < s['x0'] < 420), None)
    if cp:
        entry['extra']['claim_price'] = cp
    # running lines
    rows_seen, missing, finishes_from_ocr = set(), 0, 0
    for s, m in anchors:
        line = _running_line(s, m, block, rec, flags, ocr, cols)
        if line is None:
            missing += 1
            continue
        if card_date and line['past_date'] >= card_date:
            warnings.append(f'{horse}: a running line dated {line["past_date"]} is not before the card date and was dropped')
            rows_seen.add(round(s['y0']))          # read and deliberately dropped: not an unreadable line
            continue
        entry['pp_lines'].append(line)
        finishes_from_ocr += ocr and line['official_finish'] is not None
        rows_seen.add(round(s['y0']))
    calls = [s for s in block if CALLS_X[0] < s['x0'] < CALLS_X[1] and re.match(r'^\d{3,}', compact(s['text'])) and s['y0'] >= head_bottom]
    orphan = [c for c in calls if all(abs(c['y0'] - y) > 7 for y in rows_seen)]
    if orphan or missing:
        n = len(orphan) + missing
        _flag(flags, rec, 'running_lines', None, 'NEEDS_REVIEW',
              f'{n} running line(s) on the page could not be read (date or track unreadable) and were NOT saved')
        warnings.append(f'{horse}: {n} running line(s) could not be read and were not saved')
    if finishes_from_ocr:
        _flag(flags, rec, 'pp_finish', finishes_from_ocr, 'NEEDS_REVIEW',
              f'{finishes_from_ocr} past finish position(s) read by OCR from the finish column (the digit before the '
              'superscript lengths); check them against the page')
    # workouts
    works = [s for s in block if compact(s['text']).upper().replace('0', 'O').startswith('WORKS')]
    for w in works:
        row = ' '.join(x['text'] for x in sorted((x for x in block if abs(x['y0'] - w['y0']) < 7 and x['x0'] >= w['x0']),
                                                key=lambda x: x['x0']))
        entry['workouts'].extend(_workouts(compact(row), card_date))
    if entry['workouts'] and ocr:
        _flag(flags, rec, 'workouts', len(entry['workouts']), 'NEEDS_REVIEW',
              'workout times include superscript fifths that OCR merges; times are kept raw for review')
    if not works:
        _flag(flags, rec, 'workouts', None, 'UNKNOWN', 'the WORKS line was not readable')
    return entry


def _running_line(anchor, m, block, rec, flags, ocr, cols=None) -> dict | None:
    mon = m.group(2).replace('0', 'o').lower()
    if mon not in MONTHS:
        return None
    try:
        past = date(2000 + int(m.group(3)), MONTHS[mon], int(m.group(1))).isoformat()
    except ValueError:
        return None
    row = sorted((s for s in block if abs(s['y0'] - anchor['y0']) < 7), key=lambda s: s['x0'])
    line = {'past_track': m.group(5), 'past_date': past, 'past_race_number': int(m.group(4)), 'official_finish': None,
            'speed_figure': None, 'class_rating': None, 'odds_raw': None, 'distance_text': m.group(7),
            'surface': None, 'track_condition': m.group(6), 'comment': None, 'detail_json': None}
    detail = {}
    lrec = f'{rec} / line {past}'
    if line['distance_text'] and re.fullmatch(r'\d1f', line['distance_text']):
        _flag(flags, lrec, 'distance_text', line['distance_text'], 'NEEDS_REVIEW', 'OCR may have read a 1/2 glyph as 1')
    tail = next((s for s in reversed(row) if s['x1'] > 1100), None)
    fm = re.search(r'(\d{1,2})$', compact(tail['text'])) if tail else None
    field_size = int(fm.group(1)) if fm and 2 <= int(fm.group(1)) <= 14 else None
    if field_size:
        detail['field_size'] = field_size
    calls = next((s for s in row if CALLS_X[0] < s['x0'] < CALLS_X[1] and re.match(r'^\d', compact(s['text']))), None)
    if calls:
        columns = _assign_columns(_call_groups(_row_call_chars(row, calls['x0'])), cols)
        sizes_known = any(s.get('sizes_known') for s in row)
        speed = columns[0] if columns else None
        stext = ''.join(c[0] for c in speed) if speed else ''
        if re.fullmatch(r'\d{2,3}', stext) and 0 < int(stext) <= 140:
            line['speed_figure'] = int(stext)                 # its own column: no 2-vs-3-digit ambiguity
        else:
            digits = re.match(r'^(\d+)', compact(calls['text'])).group(1)
            if not ocr and ' ' in calls['text']:
                fig = int(calls['text'].split()[0]) if calls['text'].split()[0].isdigit() else None
            elif digits[0] == '1' and len(digits) >= 3 and 100 <= int(digits[:3]) <= 130:
                fig = int(digits[:3])
                _flag(flags, lrec, 'speed_figure', digits[:3], 'NEEDS_REVIEW', 'leading 1: could be a 3-digit figure or a 2-digit figure')
            elif digits[0] not in '01' and len(digits) >= 2:
                fig = int(digits[:2])
            else:
                fig = None
                _flag(flags, lrec, 'speed_figure', digits[:3], 'UNKNOWN', 'speed figure not separable from the calls')
            line['speed_figure'] = fig
        if columns:
            detail['calls'] = [None if g is None else ''.join(c[0] for c in g) for g in columns]
            if columns[-1] is not None:
                pos, why = _finish(columns[-1], field_size, sizes_known)
                line['official_finish'] = pos
                if pos is None:
                    _flag(flags, lrec, 'official_finish', detail['calls'][-1], 'UNKNOWN', why)
            else:
                _flag(flags, lrec, 'official_finish', None, 'UNKNOWN',
                      'no position starts on the finish column of this line (a digit may have been lost)')
        else:
            _flag(flags, lrec, 'official_finish', None, 'UNKNOWN', 'the call columns could not be separated')
        jm = re.search(r'([A-Z][A-Za-z.]+(?:\s?[A-Z][A-Za-z.]*)*)$', calls['text'].strip())
        if jm:
            detail['jockey_raw'] = jm.group(1)
        if calls['conf'] < 0.85:
            _flag(flags, lrec, 'speed_figure', line['speed_figure'], 'NEEDS_REVIEW', f'low OCR confidence {calls["conf"]:.2f}')
    else:
        _flag(flags, lrec, 'speed_figure', None, 'UNKNOWN', 'the speed-figure/calls column was not read for this line')
    joined, bounds = '', []
    for s in (s for s in row if s['x0'] > CALLS_X[0]):
        if joined:
            bounds.append(len(joined))
        joined += compact(s['text'])
    om = ODDS_RE.search(joined)
    if om:
        line['odds_raw'] = f'{om.group(3)}{om.group(4)}{om.group(5)}'
        detail |= {'weight': int(om.group(1)), 'equipment': om.group(2)}
        # Overlapping OCR boxes can repeat a digit where they meet ("L119b3" + "3.75" -> 33.75): a box boundary
        # inside the odds number means its digits are not certain.
        if any(om.start(4) < b < om.end(4) for b in bounds):
            _flag(flags, lrec, 'odds_raw', line['odds_raw'], 'NEEDS_REVIEW',
                  'two OCR boxes meet inside these odds; a digit may be duplicated or lost')
    else:
        _flag(flags, lrec, 'odds_raw', None, 'UNKNOWN', 'weight/odds column not readable')
    if line['official_finish'] is not None:
        detail['finish_source'] = 'printed running-line finish (DRF)'
    line['detail_json'] = json.dumps(detail, sort_keys=True) if detail else None
    return line


def _workouts(text: str, card_date: str | None) -> list[dict]:
    if not card_date:
        return []
    card = date.fromisoformat(card_date)
    starts = list(WORK_RE.finditer(text))
    out = []
    for i, m in enumerate(starts):
        month, day = MONTHS[m.group(1).lower()], int(m.group(2))
        year = card.year if (month, day) < (card.month, card.day) else card.year - 1
        try:
            wd = date(year, month, day)
        except ValueError:
            continue
        if wd >= card:
            continue
        rest = text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        rank = WORK_RANK_RE.search(rest)
        timing = rest[:rank.start()] if rank else rest[:10]
        out.append({'work_track': m.group(3), 'work_date': wd.isoformat(), 'distance_text': f'{m.group(4)}f',
                    'timing_raw': timing or None, 'workout_type': rank.group(1) if rank else None,
                    'ranking': rank.group(2) if rank else None})
    return out


# ---------------------------------------------------------------- entry points

def parse_pdf(data: bytes, progress=None) -> tuple[dict, bytes | None]:
    """DRF PDF, every page (text layer where present, OCR for scanned pages). Returns (parse, page-1 preview PNG).
    Raises NotDrf when page 1 is not a DRF page (checked before any further page is read), DrfError otherwise."""
    import pymupdf
    import drf_paddock_pdf_v1 as paddock
    doc = pymupdf.open(stream=data, filetype='pdf')
    total = doc.page_count
    if total and paddock.matches(doc[0]):
        return paddock.parse(doc, progress), doc[0].get_pixmap(dpi=110).tobytes('png')
    if total > MAX_PDF_PAGES:
        raise DrfError(f'the PDF has {total} pages; split it into files of at most {MAX_PDF_PAGES} pages')
    pages, any_ocr, hint = [], False, None
    for i, page in enumerate(doc, 1):
        if progress:
            progress(f'reading page {i} of {total}', i - 1, total)
        segments = segments_from_pdf_page(page)
        source = 'PDF_TEXT'
        if not compact(' '.join(s['text'] for s in segments)):
            segments = ocr_segments(_render(page), progress=None)
            source, any_ocr = 'OCR', True
        if i == 1 and not is_drf(segments):
            raise NotDrf('not a Daily Racing Form page')
        pages.append(parse_page(segments, source=source, page_no=i, card_date_hint=hint))
        hint = pages[-1]['header']['race_date'] if pages[-1]['header'] else hint
    if progress:
        progress('assembling races', total, total)
    return assemble(pages, source='OCR' if any_ocr else 'PDF_TEXT'), doc[0].get_pixmap(dpi=110).tobytes('png')


def parse_image(data: bytes, progress=None) -> tuple[dict, bytes]:
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    img.load()
    parsed = parse_drf(ocr_segments(img, progress=progress), source='OCR')
    return parsed, data


def _render(page):
    """A scanned page rendered at about OCR_TARGET_WIDTH pixels wide."""
    import pymupdf
    from PIL import Image
    zoom = OCR_TARGET_WIDTH / page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    return Image.open(io.BytesIO(pix.tobytes('png')))
