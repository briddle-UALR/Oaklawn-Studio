#!/usr/bin/env python3
"""Create a provenance-preserving, pre-race feature review table for OaklawnTabNet.

No packages, network access, DB writes, or training. Inputs are strict review CSVs.
Only an allowlist of pre-race card columns reaches the exported feature file.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

BASE = Path('data/oaklawn_public')
DEFAULT_ENTRIES = BASE / 'overnight_entries_review_v5_ledbetter_fixed.csv'
DEFAULT_RACES = BASE / 'overnight_races_review_v5.csv'
DEFAULT_ALL_RESULTS = BASE / 'ledbetter_results_review' / 'results_labels_review_v2.csv'
DEFAULT_STARTERS = BASE / 'ledbetter_results_review' / 'starter_labels_review.csv'
DEFAULT_OUT = BASE / 'model_inputs_review_v1'

ENTRY_REQUIRED = {'race_date','race_number','program_number','horse','reported_rating','foaling_year',
                  'sex_code','claim_price_usd','assigned_weight_lbs','jockey','trainer'}
RACE_REQUIRED = {'race_date','race_number','race_code','post_time','race_type','purse_usd',
                 'distance_furlongs','entries_parsed'}
RESULT_REQUIRED = {'race_date','race_number','program_number','horse','result_status','winner_label'}
STARTER_STATUSES = {'WIN','PLACE','SHOW','ALSO_RAN'}
ALL_STATUSES = STARTER_STATUSES | {'SCRATCH'}
FEATURE_COLS = [
    'race_date','track','race_number','program_number','horse',  # IDs, not model features
    'race_code','post_time', 'race_type',  # pre-race race information
    'purse_usd','distance_furlongs','scheduled_entry_count',
    'reported_rating','foaling_year','horse_age_years','sex_code',
    'claim_price_usd','assigned_weight_lbs','jockey','trainer',
    'winner_label', # target only, never predictive input
]
NUMERIC_CANDIDATES = ['purse_usd','distance_furlongs','scheduled_entry_count','reported_rating',
                      'foaling_year','horse_age_years','claim_price_usd','assigned_weight_lbs']
CAT_CANDIDATES = ['race_type','sex_code','jockey','trainer']

class ValidationError(Exception):
    pass

def normalize_name(value: str) -> str:
    # Typographic normalization only; never fuzzy-match distinct horses.
    value = value.replace('’', "'").replace('‘', "'")
    return ' '.join(value.strip().upper().split())

def read_csv(path: Path, required: set[str], label: str) -> list[dict]:
    if not path.is_file():
        raise ValidationError(f'Missing {label}: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        missing = sorted(required - cols)
        if missing:
            raise ValidationError(f'{label} missing columns: {missing}')
        rows = list(reader)
    if not rows:
        raise ValidationError(f'{label} contains no rows: {path}')
    return rows

def race_key(row: dict) -> tuple[str,str]:
    ds = str(row.get('race_date') or '').strip()
    no = str(row.get('race_number') or '').strip()
    try:
        date.fromisoformat(ds)
        number = int(no)
        if str(number) != no or not 1 <= number <= 30:
            raise ValueError('bad race number')
    except ValueError:
        raise ValidationError(f'Invalid race date/number: {ds!r} / {no!r}')
    return (ds, str(number))

def runner_key(row: dict) -> tuple[str,str,str,str]:
    ds,no = race_key(row)
    post = str(row.get('program_number') or '').strip().lower()
    name = normalize_name(row.get('horse') or '')
    if not re.fullmatch(r'\d{1,2}[a-z]?', post) or not name:
        raise ValidationError(f'Invalid program/horse: {post!r}/{name!r} on {ds} race {no}')
    return (ds,no,post,name)

def indexed(rows: list[dict], f, label: str):
    lookup = {}
    for row in rows:
        k = f(row)
        if k in lookup:
            raise ValidationError(f'Duplicate key in {label}: {k}')
        lookup[k] = row
    return lookup

def numeric(val: str, label: str, *, mandatory=False, minimum=None, maximum=None) -> str:
    s = str(val or '').strip()
    if not s:
        if mandatory:
            raise ValidationError(f'Missing required numeric value: {label}')
        return ''
    try:
        n = float(s)
    except ValueError:
        raise ValidationError(f'Non-numeric value {label}: {s!r}')
    if not (-float('inf') < n < float('inf')):
        raise ValidationError(f'Nonfinite number {label}: {s}')
    if (minimum is not None and n < minimum) or (maximum is not None and n > maximum):
        raise ValidationError(f'Out-of-range {label}: {s}')
    return s

def validate_label(row: dict, context: str):
    status = (row.get('result_status') or '').strip()
    target = (row.get('winner_label') or '').strip()
    if status not in ALL_STATUSES:
        raise ValidationError(f'Unresolved/invalid result status in {context}: {status!r}')
    expected = '1' if status == 'WIN' else ('0' if status in STARTER_STATUSES else '')
    if target != expected:
        raise ValidationError(f'Winner label/status mismatch in {context}: {status!r} / {target!r}')

def build(entries_rows, race_rows, results_rows, starter_rows):
    entries = indexed(entries_rows, runner_key, 'overnight entries')
    races = indexed(race_rows, race_key, 'race cards')
    results = indexed(results_rows, runner_key, 'all results')
    starters = indexed(starter_rows, runner_key, 'starter labels')
    if set(entries) != set(results):
        missing = list(set(entries)-set(results))[:4]
        extra = list(set(results)-set(entries))[:4]
        raise ValidationError(f'Entry/results keys differ: missing results={missing}, extra results={extra}')
    if {race_key(x) for x in entries_rows} != set(races):
        raise ValidationError('Entry/race-card coverage differs')

    expected_starters = {k for k,r in results.items() if r['result_status'].strip() in STARTER_STATUSES}
    if set(starters) != expected_starters:
        raise ValidationError(f'Starter keys mismatch: missing={list(expected_starters-set(starters))[:3]}, extra={list(set(starters)-expected_starters)[:3]}')
    by_race_all = Counter(race_key(row) for row in entries_rows)
    by_race_winners = Counter()
    for key,row in results.items():
        validate_label(row, str(key))
        if row['result_status'].strip() == 'WIN':
            by_race_winners[race_key(row)] += 1
    if any(by_race_winners[r] != 1 for r in races):
        raise ValidationError(f'Not exactly one source-matched winner for every race: {[(k,by_race_winners[k]) for k in races if by_race_winners[k]!=1][:5]}')
    for k,row in starters.items():
        validate_label(row, str(k))
        if row['result_status'].strip() != results[k]['result_status'].strip() or row['winner_label'].strip() != results[k]['winner_label'].strip():
            raise ValidationError(f'Starter/full results disagree: {k}')

    for rk,card in races.items():
        n = int(numeric(card['entries_parsed'], f'{rk} scheduled entries', mandatory=True,minimum=1,maximum=50))
        if n != by_race_all[rk]:
            raise ValidationError(f'Race-card entry-count mismatch {rk}: card={n} rows={by_race_all[rk]}')

    output=[]
    for key in sorted(starters):
        entry = entries[key]
        r = races[race_key(entry)]
        for field in ('jockey','trainer','sex_code'):
            if not (entry.get(field) or '').strip():
                raise ValidationError(f'Missing pre-race field {field} for {key}')
        weight = numeric(entry['assigned_weight_lbs'],f'{key} assigned_weight_lbs',mandatory=True,minimum=80,maximum=155)
        fy_str = numeric(entry['foaling_year'],f'{key} foaling_year',mandatory=True,minimum=1990,maximum=2030)
        fy = int(fy_str)
        age = int(key[0][:4])-fy
        if not 2 <= age <= 20:
            raise ValidationError(f'Implausible race-day horse age {age} for {key}')
        purse = numeric(r['purse_usd'],f'{key} purse_usd',mandatory=True,minimum=0,maximum=20000000)
        distance = numeric(r['distance_furlongs'],f'{key} distance_furlongs',mandatory=True,minimum=2,maximum=30)
        claim = numeric(entry['claim_price_usd'],f'{key} claim_price_usd',minimum=0,maximum=2000000)
        rating = numeric(entry['reported_rating'],f'{key} reported_rating',minimum=0,maximum=200)
        output.append({
            'race_date':key[0],'track':entry.get('track') or 'Oaklawn Park',
            'race_number':key[1],'program_number':entry['program_number'].strip(),
            'horse':normalize_name(entry['horse']),
            'race_code':(r.get('race_code') or '').strip(),
            'post_time':(r.get('post_time') or '').strip(),
            'race_type':(r.get('race_type') or '').strip(),
            'purse_usd':purse,'distance_furlongs':distance,
            'scheduled_entry_count':str(by_race_all[race_key(entry)]),
            'reported_rating':rating,'foaling_year':fy_str,'horse_age_years':str(age),
            'sex_code':entry['sex_code'].strip(),'claim_price_usd':claim,
            'assigned_weight_lbs':weight,'jockey':entry['jockey'].strip(),
            'trainer':entry['trainer'].strip(),
            'winner_label':starters[key]['winner_label'].strip(),
        })
    status_counts = dict(sorted(Counter(x['result_status'].strip() for x in results_rows).items()))
    summary={
        'source_races':len(races),'scheduled_entries':len(entries),
        'reported_starters':len(output),'scratches_excluded':status_counts.get('SCRATCH',0),
        'winner_labels':sum(int(x['winner_label']) for x in output),
        'nonwinner_labels':sum(x['winner_label']=='0' for x in output),
        'race_dates':sorted({k[0] for k in races}),
        'result_status_counts':status_counts,
        'missing_pre_race_values':{col:sum(not r[col] for r in output) for col in NUMERIC_CANDIDATES+CAT_CANDIDATES},
        'feature_columns':list(FEATURE_COLS),
        'model_numeric_candidates':NUMERIC_CANDIDATES,
        'model_categorical_candidates':CAT_CANDIDATES,
        'metadata_not_predictors':['race_date','track','race_number','program_number','horse','race_code','post_time'],
        'target_only':'winner_label',
        'excluded_post_race_columns':['result_status','finish_position_known','match_status','source_url','source_evidence'],
        'cautions':[
            'This CSV is a review artifact, not an active model training set.',
            'reported_rating is copied from pre-race overnight source and its meaning has not been verified.',
            'Scheduled_entry_count may include scratched/also-eligible horses; it is not post-scratch field size.',
            'Historical outcomes need licensed use and chronological evaluation before training.',
            'Race conditions and surface are not structured here; do not infer them.',
        ],
    }
    return output,summary

def run(args):
    entries=read_csv(args.entries, ENTRY_REQUIRED,'corrected overnight entries')
    races=read_csv(args.races,RACE_REQUIRED,'overnight race cards')
    results=read_csv(args.results,RESULT_REQUIRED,'complete results')
    starters=read_csv(args.starters,RESULT_REQUIRED,'starter labels')
    rows,summary=build(entries,races,results,starters)
    print(f"[FEATURE JOIN] {summary['source_races']} races | {summary['scheduled_entries']} scheduled | {summary['reported_starters']} starters | {summary['winner_labels']} winners | {summary['scratches_excluded']} scratches excluded")
    print('[NULLS] '+json.dumps(summary['missing_pre_race_values'],sort_keys=True))
    print('[NO LEAKAGE] No result statuses, finish positions, result evidence or source page text in exported features.')
    if args.diagnose:
        print('[READ ONLY] All joins and labels verified; no output files written.')
        return 0
    args.out.mkdir(parents=True,exist_ok=True)
    features_path=args.out/'pre_race_features_review_v1.csv'
    summary_path=args.out/'pre_race_feature_audit_v1.json'
    # Never overwrite an existing audit or results with ambiguous incoming values.
    if features_path.exists() or summary_path.exists():
        raise ValidationError(f'Output files already exist in {args.out}. Choose a new --out directory, do not overwrite a validated dataset.')
    with features_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FEATURE_COLS,extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'[SAVED FEATURES] {features_path}')
    print(f'[SAVED REPORT] {summary_path}')
    print('[SAFE] Source CSVs, PDF/HTML, databases and active models unchanged. Model training rows added: 0.')
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entries',type=Path,default=DEFAULT_ENTRIES)
    p.add_argument('--races',type=Path,default=DEFAULT_RACES)
    p.add_argument('--results',type=Path,default=DEFAULT_ALL_RESULTS)
    p.add_argument('--starters',type=Path,default=DEFAULT_STARTERS)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--diagnose',action='store_true')
    args=p.parse_args()
    try:
        return run(args)
    except ValidationError as e:
        print('[STOP] '+str(e),file=sys.stderr)
        return 2

if __name__=='__main__':
    sys.exit(main())
