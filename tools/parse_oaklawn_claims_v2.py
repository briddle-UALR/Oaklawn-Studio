"""Parse Oaklawn PDF collector text export into REVIEW-ONLY claims transactions.

No internet access, no database modifications, no model training.
Uses exact text exports produced by tools/oaklawn_pdf_collector.py --inspect.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('data/oaklawn_public')
HEAD = re.compile(
    r'(?m)^\s*(?P<date>\d{2}/\d{2}/\d{4})[ \t]+(?P<horse>[^\n]{1,100}?)'
    r'\((?P<sex>[a-zA-Z])\)[ \t]*(?P<birth>\d{4})[ \t]+Claimed[ \t]+from[ \t]+',
    re.I,
)
DETAIL = re.compile(r'(?m)^\s*(?P<race>\d{1,2})[ \t]+\$[ \t]*(?P<price>\d{1,3}(?:,\d{3})*|\d+)[ \t]+by[ \t]+')
PAGE = re.compile(r'(?m)^--- PAGE (\d+) ---\s*$')
COLS = ('claim_date','track','horse','sex_code','foaling_year','race_number','claim_price_usd',
        'old_owner','old_trainer','new_owner','new_trainer','shakes','pdf_page',
        'source_url','status','issues','evidence_text')


def cleanup(s: str) -> str:
    # The old parser flattened each page into one string before it removed
    # column labels. On boundaries, that produced fake trainers such as
    # "Trainer Shakes". Remove only actual complete page header/footer lines.
    s = re.sub(r'(?m)^\s*--- PAGE \d+ ---\s*$', '\n', s)
    s = re.sub(r'(?m)^\s*Claims Report\s*$', '\n', s)
    s = re.sub(r'(?m)^\s*Oaklawn Park\s+As of .*?Page \d+ of \d+\s*$', '\n', s)
    s = re.sub(r'(?m)^\s*Date\s+Horse\s+Old Owner/Trainer\s*$', '\n', s)
    s = re.sub(r'(?m)^\s*Race #\s+Claim Price\s+New Owner/Trainer\s+Shakes\s*$', '\n', s)
    s = re.sub(r'(?m)^\s*Total Claims:\s*[\d,]+\s+Total Amount:\s*\$[\d,]+\s*$', '\n', s)
    return re.sub(r'\s+', ' ', s).strip()


def split_owner_trainer(value: str) -> tuple[str,str]:
    a,b = value.rsplit('/', 1) if '/' in value else (value, '')
    return (a.strip(), b.strip())


def parse_text(raw: str, source_url: str = '') -> tuple[list[dict],dict]:
    """Only parse positively matched record layouts, flag rather than fabricate missing fields."""
    if not raw.strip():
        return [], {'matched_headers':0,'parsed_rows':0,'needs_review':0,'issues':['Input text is empty']}
    head_matches = list(HEAD.finditer(raw))
    page_marks = [(m.start(),int(m.group(1))) for m in PAGE.finditer(raw)]
    rows = []
    incomplete = []
    for i,m in enumerate(head_matches):
        end = head_matches[i+1].start() if i+1 < len(head_matches) else len(raw)
        body = raw[m.end():end]
        page = max([num for pos,num in page_marks if pos < m.start()] or [1])
        # Remove page-footers/headers if they bleed into a paragraph.
        match = DETAIL.search(body)
        if not match:
            incomplete.append({'page':page,'horse':m.group('horse').strip(),'reason':'race/price/buyer line not recognized'})
            continue
        former = cleanup(body[:match.start()])
        buyer = cleanup(body[match.end():])
        # A terminal integer is usually the reported shakes count; can be absent.
        shakes_match = re.search(r'(?:\s|(?<=[A-Za-z.]))(\d{1,2})\s*$', buyer)
        shakes = ''
        if shakes_match and 0 <= int(shakes_match.group(1)) <= 99:
            shakes = shakes_match.group(1)
            buyer = buyer[:shakes_match.start(1)].strip()
        old_owner,old_trainer = split_owner_trainer(former)
        new_owner,new_trainer = split_owner_trainer(buyer)
        issues = []
        # Numeric shakes digits can be misplaced *within* a trainer name by
        # PDF text extraction. Only fix two names that are printed elsewhere
        # clearly in this SAME report; retain a warning, and never assume a
        # shakes count from the embedded digit.
        documented_names = {'Matt1 A.Shirer': 'Matt A.Shirer',
                            'Ernie1 Witt II': 'Ernie Witt II'}
        if new_trainer in documented_names:
            issues.append('Trainer name contains a misplaced numeral in source text; corrected using another occurrence; verify PDF')
            new_trainer = documented_names[new_trainer]
        if not all((former, old_owner, old_trainer, new_owner, new_trainer)):
            issues.append('Owner/trainer delimiter missing or blank')
        if not shakes:
            issues.append('Shakes not reported or not recognized')
        try:
            dt = datetime.strptime(m.group('date'), '%m/%d/%Y').date()
            born = int(m.group('birth'))
            race = int(match.group('race'))
            price = int(match.group('price').replace(',',''))
            if not (1 <= race <= 20): issues.append('Unusual race number')
            if not (1000 <= price <= 2_000_000): issues.append('Unusual claim price')
            if not (2000 <= born <= dt.year): issues.append('Unusual foaling year')
        except ValueError as exc:
            incomplete.append({'page':page,'horse':m.group('horse').strip(),'reason':f'Invalid numeric/date field: {exc}'})
            continue
        if not former or not buyer:
            issues.append('Unrecognized owner/buyer detail')
        row = {'claim_date':dt.isoformat(),'track':'Oaklawn Park','horse':m.group('horse').strip(),
               'sex_code':m.group('sex').lower(),'foaling_year':born,
               'race_number':race,'claim_price_usd':price,'old_owner':old_owner,
               'old_trainer':old_trainer,'new_owner':new_owner,'new_trainer':new_trainer,
               'shakes':shakes,'pdf_page':page,'source_url':source_url,
               'status':'NEEDS_HUMAN_REVIEW', 'issues':'; '.join(issues),
               'evidence_text':re.sub(r'\s+',' ',m.group(0)+body).strip()[:1500]}
        rows.append(row)
    # One claim could be repeated in text concatenation; do not duplicate its transaction.
    unique = {}
    for row in rows:
        k=(row['claim_date'],row['horse'].casefold(),row['race_number'],row['claim_price_usd'])
        if k in unique:
            incomplete.append({'page':row['pdf_page'],'horse':row['horse'],'reason':'Duplicate transaction in source text'})
            continue
        unique[k] = row
    rows=list(unique.values())
    summary = {'matched_headers':len(head_matches),'parsed_rows':len(rows),
               'needs_review':len(rows),'rows_with_warnings':sum(bool(r['issues']) for r in rows),
               'unparsed_headers':incomplete,
               'training_rows_added':0,'review_only':True}
    if not head_matches:
        summary['issues']=['No claim row headers recognized. Do not import; inspect text layout.']
    return rows,summary


def resolve_input(base: Path, input_path: Path | None) -> tuple[Path,str]:
    if input_path is not None:
        if not input_path.is_file(): raise FileNotFoundError(str(input_path))
        return input_path,''
    inspection=base/'pdf_inspection.csv'
    if not inspection.is_file():
        raise FileNotFoundError(f'{inspection} not found. Run oaklawn_pdf_collector.py --inspect first.')
    with inspection.open(encoding='utf-8-sig',newline='') as f:
        entries=[r for r in csv.DictReader(f) if r.get('kind')=='claims']
    if not entries:
        raise ValueError('No claims report in pdf_inspection.csv')
    record=entries[0]
    txt_relative=Path(record.get('text_file',''))
    if txt_relative.is_absolute() or '..' in txt_relative.parts:
        raise ValueError('Unsafe text file path in inspection CSV')
    path=base/txt_relative
    if not path.is_file(): raise FileNotFoundError(str(path))
    return path, record.get('source_url','')


def main(argv=None):
    ap=argparse.ArgumentParser(description='Offline claims PDF TEXT to human-review-only CSV. No DB/model writes.')
    ap.add_argument('--base',type=Path,default=BASE)
    ap.add_argument('--input',type=Path,help='Optional explicit PDF text export .txt path')
    ap.add_argument('--out',type=Path,help='Optional output CSV path')
    args=ap.parse_args(argv)
    text_path,url = resolve_input(args.base,args.input)
    content=text_path.read_text(encoding='utf-8-sig')
    rows,report=parse_text(content,url)
    report.update({'source_text':str(text_path),'source_url':url,
                   'generated_utc':datetime.now(timezone.utc).isoformat(timespec='seconds')})
    if not rows:
        print('[STOP] No reliable rows parsed. Existing files untouched.')
        print('[TEXT PREVIEW] First 20 lines for layout diagnosis:')
        print('\n'.join(content.splitlines()[:20]))
        print(json.dumps(report,indent=2))
        return 1
    total_match = re.search(r'Total Claims:\s*([\d,]+)\s+Total Amount:\s*\$([\d,]+)',content,re.I)
    if total_match:
        expected_count,expected_sum=[int(v.replace(',','')) for v in total_match.groups()]
        actual_sum=sum(int(row['claim_price_usd']) for row in rows)
        report.update({'source_total_claims':expected_count,'source_total_usd':expected_sum,
                       'parsed_total_usd':actual_sum})
        if len(rows)!=expected_count or actual_sum!=expected_sum:
            print(f'[STOP] Parsed claims/total amount do not match PDF totals: {len(rows)}/{actual_sum} vs {expected_count}/{expected_sum}. Existing files untouched.')
            return 2
    target=args.out or (args.base/'claims_review_v2.csv')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(target.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)
    report_file=target.parent/'claims_parse_report_v2.json'
    report_file.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'[REVIEW CSV] {target} ({len(rows)} rows)')
    print(f'[PARSER REPORT] {report_file}')
    print(f'[REVIEW FLAGS] {report["rows_with_warnings"]} rows; unmatched headers: {len(report["unparsed_headers"])}')
    print('[SAFE] Training rows added: 0; PDFs and databases unchanged.')
    return 0


if __name__=='__main__':
    sys.exit(main())
