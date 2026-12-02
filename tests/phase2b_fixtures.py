"""Synthetic racing-form documents for the Phase 2B import tests. Every name and value here is invented; only
the LAYOUT follows the public conventions of a Daily Racing Form past-performance page and an Equibase result
chart, so the adapters can be exercised without any licensed material. Coordinates are page points."""
import io

NORM = 612 / 1200          # drf_pp_adapter_v1 normalises to a 1200-unit page width; Letter is 612 pt wide

# Running-line call columns as DRF prints them: speed figure, post, start, 1st call, 2nd call, stretch, finish, each
# position followed by its beaten lengths as a superscript ("^" marks it here), then the jockey.
DRF_HORSES = [
    {'name': 'Synthetic Starlight', 'own': 'Own: Example Stable LLC', 'age_sex': 'B. h. 6',
     'sire': 'Sire: Imaginary Sire (Placeholder)', 'dam': 'Dam: Pretend Dam (Nobody)', 'br': 'Br: Test Farm (Ky)',
     'tr': 'Tr: Trainer Alpha (12 2 1 3 .17)', 'jockey': 'RIDER A (88 14 12 9 .16)', 'weight': 'L 121',
     'lines': [('25Nov10-5Aqu fst 6f', '92 2 1 1^hd 1^1 1^2 1^2 RiderA', 'L119b 3.75', 'clear late 6'),
               ('28Oct10-8Bel fst 6f', '88 3 2 2^1 2^2 2^2 2^3 RiderA', 'L120b 2.90', 'no match 7')],
     'works': 'WORKS: Apr30 Bel 4f fst :48 B 5/20 Apr23 Bel 5f fst 1:01 H 3/9'},
    {'name': 'Another Example', 'own': 'Own: Invented Racing', 'age_sex': 'Ch. g. 5',
     'sire': 'Sire: Made Up (Fiction)', 'dam': 'Dam: Not Real (Unknown)', 'br': 'Br: Nowhere Farm (NY)',
     'tr': 'Tr: Trainer Bravo (8 1 2 0 .12)', 'jockey': 'RIDER B (40 5 6 7 .13)', 'weight': 'L 123',
     'lines': [('08Apr11-8Aqu fst 6f', '86 5 4 3^1 3^2 3^2 3^2 RiderB', 'L121 3.85', 'even 5'),
               ('07May11-3Bel fst 6f', '90 1 1 1^1 1^1 1^1 1^1 RiderB', 'L121 1.10', 'future line 6')],   # after the card date
     'works': 'WORKS: Mar04 Aqu 4f fst :49 B 9/30'},
]
DRF_TRUTH = {'track': 'BEL', 'race_date': '2011-05-06', 'race_number': 8, 'distance_furlongs': 6.0, 'purse_usd': 54000,
             'race_type': 'Allowance Optional Claiming', 'names': ['Synthetic Starlight', 'Another Example'],
             'speed': {'Synthetic Starlight': [92, 88], 'Another Example': [86]}, 'workouts': {'Synthetic Starlight': 2,
             'Another Example': 1}, 'weights': {'Synthetic Starlight': 121, 'Another Example': 123},
             'finish': {'Synthetic Starlight': [1, 2], 'Another Example': [3]}}
CALL_X = (400, 425, 447, 470, 495, 520, 545)   # normalised x of the seven call columns; the jockey follows at 575


def horse(name, *, lines=(), works='WORKS: Mar04 Aqu 4f fst :49 B 9/30', jockey='RIDER C (10 1 1 1 .10)'):
    """A further synthetic horse section for multi-page tests."""
    return {'name': name, 'own': 'Own: Invented Owner', 'age_sex': 'B. g. 4', 'sire': 'Sire: Some Sire (X)',
            'dam': 'Dam: Some Dam (Y)', 'br': 'Br: Some Breeder (Ky)', 'tr': 'Tr: Trainer Charlie (1 0 0 0 .00)',
            'jockey': jockey, 'weight': 'L 120', 'works': works,
            'lines': list(lines) or [('01Mar11-4Aqu fst 6f', '80 4 3 4^1 4^2 3^1 2^1 RiderC', 'L120 5.10', 'rallied 8')]}


def _put_calls(page, x_norm, y_norm, calls):
    """Draw the call columns; the part after "^" is a smaller, raised superscript."""
    tokens = calls.split()
    for k, tok in enumerate(tokens[:7]):
        base, _, sup = tok.partition('^')
        x = CALL_X[k] * NORM
        page.insert_text((x, y_norm * NORM), base, fontsize=7)
        if sup:
            import pymupdf
            page.insert_text((x + pymupdf.get_text_length(base, fontsize=7), y_norm * NORM - 2.2), sup, fontsize=4.2)
    if len(tokens) > 7:
        page.insert_text((575 * NORM, y_norm * NORM), ' '.join(tokens[7:]), fontsize=7)


def _drf_page(doc, horses, *, header=True, header_date='(5/6/2011)', race=8, footer=None, extra_text='', orphan_lines=()):
    page = doc.new_page(width=612, height=792)
    put = lambda x, y, text, size=7: page.insert_text((x * NORM, y * NORM), text, fontsize=size)
    if header:
        put(20, 30, 'Daily Racing Form  Synthetic Past Performances')
        put(20, 50, f'Belmont Park {header_date}')
        put(20, 95, str(race), size=26)
        put(200, 50, 'OC 35k/N3L 6 Furlongs')
        put(200, 66, 'ALLOWANCE OPTIONAL CLAIMING Purse $54,000 Claiming Price $35,000')
        put(200, 82, 'For Three Year Olds And Upward Which Have Never Won Three Races Synthetic')
        if extra_text:
            put(200, 98, extra_text)
    y = 170 if header else 60
    for anchor, calls, odds, comment in orphan_lines:            # lines continuing a horse from the previous page
        put(20, y, anchor)
        _put_calls(page, 400, y, calls)
        put(650, y, odds)
        put(1065, y, comment)
        y += 16
    if orphan_lines:
        y += 30
    for h in horses:
        put(20, y, h['name'], size=10)
        put(20, y + 22, h['own'])
        put(400, y + 22, h['age_sex'])
        put(400, y + 36, h['sire'])
        put(400, y + 50, h['dam'])
        put(400, y + 64, h['br'])
        put(400, y + 78, h['tr'])
        put(20, y + 40, h['jockey'])
        put(700, y + 40, h['weight'])
        ly = y + 100
        for anchor, calls, odds, comment in h['lines']:
            put(20, ly, anchor)
            _put_calls(page, 400, ly, calls)
            put(650, ly, odds)
            put(1065, ly, comment)
            ly += 16
        put(20, ly + 6, h['works'])
        y = ly + 60
    race_no, page_no = footer or (race, 1)
    put(20, 1500, f'Copyright synthetic test page. race {race_no}, page:{page_no}')
    return page


def drf_pdf(horses=DRF_HORSES, *, header_date='(5/6/2011)', extra_text='') -> bytes:
    """A one-page text-layer PDF laid out like a DRF past-performance page."""
    import pymupdf
    doc = pymupdf.open()
    _drf_page(doc, horses, header_date=header_date, extra_text=extra_text)
    return doc.tobytes()


def drf_multipage_pdf(pages) -> bytes:
    """pages: list of dicts with the keyword arguments of _drf_page plus 'horses'."""
    import pymupdf
    doc = pymupdf.open()
    for spec in pages:
        spec = dict(spec)
        _drf_page(doc, spec.pop('horses'), **spec)
    return doc.tobytes()


def render_png(pdf: bytes, dpi=200) -> bytes:
    import pymupdf
    return pymupdf.open(stream=pdf, filetype='pdf')[0].get_pixmap(dpi=dpi).tobytes('png')


def render_jpeg(pdf: bytes, dpi=200) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.open(io.BytesIO(render_png(pdf, dpi))).convert('RGB').save(buf, 'JPEG', quality=92)
    return buf.getvalue()


def scanned_pdf(pdf: bytes, dpi=200) -> bytes:
    """The same pages as an image-only PDF (no text layer), as a scanner would produce."""
    import pymupdf
    src = pymupdf.open(stream=pdf, filetype='pdf')
    doc = pymupdf.open()
    for page_in in src:
        page = doc.new_page(width=612, height=792)
        page.insert_image(page.rect, stream=page_in.get_pixmap(dpi=dpi).tobytes('png'))
    return doc.tobytes()


CHART_ROWS = [  # last raced, pgm, horse (jockey), wgt, m/e, pp, start, 1/4, 1/2, 3/4, str, fin, odds, comments
    ('5Feb25 3OP2', '3', 'Synthetic Winner (Rider, Alpha)', '120', 'b', '3', '1', '11', '12', '13', '14', '16', '2.50', 'drew off'),
    ('---', '1', 'Synthetic Second (Rider, Bravo)', '120', '-', '1', '3', '31', '32', '21', '23', '24', '1.20*', 'gamely'),
    ('9Jan25 5OP4', '2', 'Synthetic Third (Rider, Charlie)', '118', '-', '2', '2', '2hd', '21', '32', '35', '37', '8.40', 'tired'),
]
CHART_COLUMNS = [('Pgm', 70), ('Horse', 95), ('Wgt', 260), ('M/E', 285), ('PP', 310), ('Start', 330), ('1/4', 355),
                 ('1/2', 380), ('3/4', 405), ('Str', 430), ('Fin', 455), ('Odds', 485), ('Comments', 520)]


def chart_pdf(rows=CHART_ROWS, *, date='March 1, 2025', race=9, footnote='') -> bytes:
    """A one-page text PDF laid out like an Equibase result chart (read by tools/results_parser)."""
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    put = lambda x, y, text, size=7: page.insert_text((x, y), text, fontsize=size)
    put(20, 30, f'OAKLAWN PARK - {date} - Race {race}', size=9)
    put(20, 42, 'MAIDEN CLAIMING - Thoroughbred')
    put(20, 54, 'FOR MAIDENS, THREE YEARS OLD AND UPWARD. Synthetic conditions.')
    put(20, 66, 'Distance: Six Furlongs On The Dirt')
    put(20, 78, 'Purse: $30,000')
    put(20, 90, 'Weather: Clear Track: Fast')
    put(20, 110, 'Last')
    put(38, 110, 'Raced')
    for label, x in CHART_COLUMNS:
        put(x, 110, label)
    put(115, 110, 'Name (Jockey)')
    y = 124
    for row in rows:
        put(20, y, row[0])
        for (label, x), value in zip(CHART_COLUMNS, row[1:]):
            put(x, y, value)
        y += 12
    put(20, y + 10, 'Fractional Times: 22.50 45.10 Final Time: 1:10.20')
    put(20, y + 24, 'Trainers: 3 - Trainer One; 1 - Trainer Two; 2 - Trainer Three')
    put(20, y + 36, 'Scratched Horse(s): Synthetic Scratch (Vet)')
    if footnote:
        put(20, y + 48, footnote)
    return doc.tobytes()
