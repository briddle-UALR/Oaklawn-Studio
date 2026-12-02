"""Read *locally saved* Oaklawn results HTML, join against verified V5 entry cards.

Review-only. No network requests, no database writes, no training, no guessed finish order.
Finish positions 1,2,3 are assigned ONLY when the source podium lists exactly three
unambiguously matched horse names in their printed order. A scratch gets no label.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag

DATES={"2026-04-25":11,"2026-04-26":9,"2026-04-30":10,"2026-05-01":12,"2026-05-02":13}
OBS_FIELDS=("race_date","race_number","horse","program_number","result_status","finish_position_known","winner_label","match_status","source_url","source_evidence")
RACE_FIELDS=("race_date","race_number","entry_count","results_rows","also_rans","scratches","matched_entries","unmatched_entry_count","unmatched_source_count","winner_matches","issues","source_url")


def tokens(text):
    s=unicodedata.normalize("NFKD",str(text or "")).encode("ascii","ignore").decode("ascii").upper()
    return re.sub(r"[^A-Z0-9]+", " ", s).strip()


def heading_number(tag):
    if not isinstance(tag,Tag) or tag.name not in ("h2","h3","h4","h5","h6"):
        return None
    s=tag.get_text(" ",strip=True)
    # E.g., 'Race 8 (Majestic Overnight S.)' is a valid race heading.
    m=re.fullmatch(r"\s*Race\s*#?\s*(\d{1,2})(?:\s*\([^)]{1,140}\))?\s*",s,re.I)
    return int(m.group(1)) if m else None


def race_text(header):
    """Flatten actual text nodes between race headings (not dependent on HTML tables)."""
    out=[]
    for item in header.next_elements:
        if isinstance(item,Tag) and item is not header and heading_number(item) is not None:
            break
        if isinstance(item,NavigableString) and item.parent and item.parent.name not in ("script","style","noscript","svg"):
            s=" ".join(str(item).split())
            if s:out.append(s)
    return " ".join(out)


def sections(text):
    # Actual Oaklawn results have: Results | Win | Place | Show, 3 podium rows,
    # Also Rans, Scratches, then Wager Type / Winning Connections.
    header=re.search(r"\bResults\s+Win\s+Place\s+Show\b",text,re.I)
    also=re.search(r"\bAlso\s+Rans?\b",text,re.I)
    scratch=re.search(r"\bScratches?\b",text,re.I)
    wager=re.search(r"\bWager\s+Type\b|\bWinning\s+Connections\b",text,re.I)
    problems=[]
    if header is None:problems.append("Results/Win/Place/Show header not recognized")
    if also is None:problems.append("Also Rans section not recognized")
    if scratch is None:problems.append("Scratches section not recognized")
    if header and also and not header.end()<=also.start():problems.append("Results and Also Rans sections out of order")
    if also and scratch and not also.end()<=scratch.start():problems.append("Also Rans and Scratches out of order")
    if scratch and wager and not scratch.end()<=wager.start():problems.append("Scratches and wager sections out of order")
    podium=text[header.end():also.start()] if header and also and header.end()<=also.start() else ""
    rans=text[also.end():scratch.start()] if also and scratch and also.end()<=scratch.start() else ""
    end=scratch.end() if scratch else 0
    scratches=text[end:wager.start()] if scratch and wager and end<=wager.start() else text[end:] if scratch else ""
    # Some pages have a blank/no-runners group.
    return {"podium":podium,"rans":rans,"scratches":scratches,"issues":problems}


def parse_result_html(html):
    soup=BeautifulSoup(html,"html.parser")
    headers=[tag for tag in soup.find_all(["h2","h3","h4","h5","h6"]) if heading_number(tag) is not None]
    result={};issues=[]
    for h in headers:
        num=heading_number(h)
        if num in result:
            issues.append(f"Duplicate Race {num} heading; day must be reviewed")
            # Mark its first copy invalid as well.
            result[num]["issues"].append("Duplicate race heading")
            continue
        result[num]=sections(race_text(h))
    if not result:issues.append("No race headings found in saved HTML")
    return result,issues


def find_horses(segment, entries):
    """Identify exact *whole horse names*; longer matching spans win over nested ones.

    Return [(idx, evidence),...], issues; never match arbitrary fuzzy surnames.
    """
    text=tokens(segment)
    matches=[]
    for i,row in enumerate(entries):
        name=tokens(row.get("horse",""))
        if not name:continue
        reg=re.compile(r"(?<![A-Z0-9])"+re.escape(name)+r"(?![A-Z0-9])")
        for m in reg.finditer(text):
            matches.append((m.start(),m.end(),i))
    matches.sort(key=lambda m: (-(m[1]-m[0]),m[0]))
    accepted=[];issues=[]
    for start,end,i in matches:
        collisions=[m for m in accepted if start<m[1] and end>m[0]]
        if collisions:
            # Most common: overlapping names e.g. SPEED vs SPEED BIAS; we
            # keep the longer name, but signal a collision for manual review.
            if any(m[2]!=i for m in collisions):
                issues.append(f"Overlapping horse names in result text: {entries[i]['horse']}")
            continue
        accepted.append((start,end,i))
    accepted.sort(key=lambda m:m[0])
    found=[];seen=set()
    for start,end,i in accepted:
        if i in seen:
            issues.append(f"Horse mentioned more than once in a section: {entries[i]['horse']}")
            continue
        seen.add(i)
        evidence=text[max(0,start-35):min(len(text),end+70)]
        found.append((i,evidence))
    return found,issues


def stage_one(day,number,raw,entries,url):
    problems=list(raw['issues'])
    podium,pi=find_horses(raw['podium'],entries)
    others,oi=find_horses(raw['rans'],entries)
    scratched,si=find_horses(raw['scratches'],entries)
    problems.extend(pi+oi+si)
    statuses={}
    # Never infer 1st/2nd/3rd unless all three distinct podium names found.
    podium_complete=(len(podium)==3 and not pi and not raw['issues'])
    if not podium_complete:problems.append(f"Need exactly three identifiable podium finishers; found {len(podium)}")
    for pos,(idx,ev) in enumerate(podium):
        if idx in statuses:
            problems.append(f"Duplicate result runner: {entries[idx]['horse']}")
            continue
        statuses[idx]=( ('WIN','PLACE','SHOW')[pos] if podium_complete and pos<3 else 'PODIUM_UNVERIFIED',ev)
    for status,items in [('ALSO_RAN',others),('SCRATCH',scratched)]:
        for idx,ev in items:
            if idx in statuses:
                problems.append(f"Horse appears in multiple result categories: {entries[idx]['horse']}")
                statuses[idx]=('CONFLICT_UNVERIFIED',ev)
                continue
            statuses[idx]=(status,ev)
    if len(podium)+len(others)+len(scratched)!=len(entries):
        problems.append(f"Result categories cover {len(statuses)}/{len(entries)} scheduled entries")
    winner_hits=sum(1 for stat,_ in statuses.values() if stat=='WIN')
    if winner_hits !=1:problems.append(f"Expected exactly one source-matched winner; got {winner_hits}")
    labels=[]
    for idx,entry in enumerate(entries):
        status,evidence=statuses.get(idx,('NOT_REPORTED',''))
        pos={'WIN':'1','PLACE':'2','SHOW':'3'}.get(status,'')
        label='1' if status=='WIN' else '0' if status in ('PLACE','SHOW','ALSO_RAN') else ''
        labels.append({'race_date':day,'race_number':str(number),'horse':entry['horse'],
                       'program_number':entry['program_number'],'result_status':status,
                       'finish_position_known':pos,'winner_label':label,
                       'match_status':'SOURCE_MATCHED_REVIEW' if status in ('WIN','PLACE','SHOW','ALSO_RAN','SCRATCH') else 'UNMATCHED_REVIEW',
                       'source_url':url,'source_evidence':evidence[:300]})
    audit={'race_date':day,'race_number':str(number),'entry_count':len(entries),
           'results_rows':len(podium),'also_rans':len(others),'scratches':len(scratched),
           'matched_entries':len(statuses),'unmatched_entry_count':len(entries)-len(statuses),
           'unmatched_source_count':len(pi)+len(oi)+len(si),'winner_matches':winner_hits,
           'issues':'; '.join(dict.fromkeys(problems)),'source_url':url}
    return labels,audit


def read_csv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,fields,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def verify_date(html,day):
    soup=BeautifulSoup(html,'html.parser')
    h=soup.find('h1')
    title=h.get_text(' ',strip=True) if h else soup.title.get_text(' ',strip=True) if soup.title else ''
    m=re.search(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(20\d{2})\b',title,re.I)
    if not m:return 'Page title does not display an unambiguous race date'
    got=datetime.strptime(f'{m.group(1).title()} {m.group(2)} {m.group(3)}','%B %d %Y').strftime('%Y-%m-%d')
    return None if got==day else f'Page title date mismatch: expected {day}, got {got}'


def run(root,html_dir,entries_file,out_dir,diagnose=False,dates=None):
    if not entries_file.is_file():raise SystemExit(f'Missing V5 entry CSV: {entries_file}')
    entries=read_csv(entries_file)
    required={'race_date','race_number','horse','program_number'}
    if not entries or not required.issubset(entries[0]):raise SystemExit('Entries CSV missing required fields')
    by_race=defaultdict(list)
    for e in entries:by_race[(e['race_date'],int(e['race_number']))].append(e)
    all_labels=[];all_audits=[];page_problems=[]
    for day,expected in (dates or DATES).items():
        path=html_dir/(day+'.html')
        url='https://oaklawn.com/equibase/results/'+day
        if not path.is_file():
            page_problems.append(f'{day}: missing results HTML: {path}');print(f'[MISSING] {day}: {path}');continue
        html=path.read_text(encoding='utf-8-sig',errors='replace')
        wrong=verify_date(html,day)
        if wrong:
            page_problems.append(f'{day}: {wrong}; skipped to prevent bad labels')
            print(f'[REJECT PAGE] {day}: {wrong}');continue
        found,issues=parse_result_html(html)
        page_problems.extend(day+': '+x for x in issues)
        if sorted(found)!=list(range(1,expected+1)):
            page_problems.append(f'{day}: race headings do not match expected 1–{expected}: {sorted(found)}')
        joined=0;bad=0;winners=0
        for num,source in sorted(found.items()):
            local=by_race.get((day,num))
            if not local:
                page_problems.append(f'{day}: race {num}: no matching entry card records')
                continue
            labels,audit=stage_one(day,num,source,local,url)
            all_labels.extend(labels);all_audits.append(audit)
            joined+=len(labels);bad+=bool(audit['issues']);winners+=audit['winner_matches']
        print(f'[RESULTS V2] {day}: races={len(found)}/{expected} entries={joined} matched_winners={winners} races_to_review={bad}')
    warnings=sum(bool(x['issues']) for x in all_audits)
    nwin=sum(row['winner_label']=='1' for row in all_labels)
    missing=sum(row['result_status']=='NOT_REPORTED' for row in all_labels)
    print(f'[V2 SUMMARY] {len(all_audits)} races | {len(all_labels)} scheduled entries | {nwin} source-matched winners | {warnings} race warnings | {missing} unreported statuses')
    for p in page_problems:print('[PAGE WARNING]',p)
    if diagnose:print('[READ ONLY] No files/databases/models changed')
    else:
        out_dir.mkdir(parents=True,exist_ok=True)
        write_csv(out_dir/'results_labels_review_v2.csv',OBS_FIELDS,all_labels)
        write_csv(out_dir/'results_race_audit_v2.csv',RACE_FIELDS,all_audits)
        (out_dir/'results_stage_summary_v2.json').write_text(json.dumps({'race_count':len(all_audits),'entry_count':len(all_labels),
            'matched_winners':nwin,'race_review_warnings':warnings,'unreported_statuses':missing,
            'page_warnings':page_problems,'training_approved':False,'database_modified':False},indent=2),encoding='utf-8')
        print('[SAVED REVIEW] results_labels_review_v2.csv | results_race_audit_v2.csv | results_stage_summary_v2.json')
    print('[SAFE] No DB/model/training changes; scratches and unresolved runners have blank winner labels.')
    return 0 if not warnings and not page_problems else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--html-dir',type=Path)
    p.add_argument('--entries',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--diagnose',action='store_true')
    args=p.parse_args()
    base=args.root/'data'/'oaklawn_public'
    raise SystemExit(run(args.root,args.html_dir or base/'results_html',args.entries or base/'overnight_entries_review_v5.csv',args.out or base,args.diagnose))

if __name__=='__main__':main()
