"""Decode and audit Equibase 2023 time values into a STAGING DB (data/staging/equibase_2023_time_audit_v1.sqlite3).

Raw values are never changed: every row keeps raw_value verbatim next to decoded_seconds, the method used and a
category. decoded_seconds is NULL whenever the encoding is not confidently known. Nothing is estimated.

Encodings (verified 2026-10-27 against the local source data; no Equibase spec is available locally - the XML only
references the external schema http://ifd.equibase.com/schema/simulcast.xsd, which was not fetched):
  PP_PACKED_MSShh   PP-feed race times (fraction 'W') and workout Timing: digits M SS hh, i.e. 11821 = 1:18.21 = 78.21 s;
                    values < 10000 are SS hh (5080 = 50.80 s). Verified: PP 'W' time decoded this way equals the official
                    chart WIN_TIME for 20,933 of 20,955 matched 2023 races (plain hundredths: 2,020). Workouts: 0 of
                    302k values fall in 6000-9999, the gap packed M SS hh predicts (plain hundredths cannot produce it).
                    This applies to TB and AR races (AR: 52 of 52 chart WIN_TIMEs agree).
  PP_PACKED_MSSfff  QH / MX race times (fraction 'W') and PP Start/TimeOfHorse: thousandths below 60 s (55453 = 55.453 s),
                    M SS fff from 60 s up (101820 = 1:01.820 = 61.82 s); 60000-99999 is impossible and left undecoded.
                    Verified: QH 5,729 of 5,738 and MX 456+ chart WIN_TIMEs agree (chart rounds to hundredths), including
                    >= 60 s races; TimeOfHorse vs chart FINISH_TIME for the same horse and race: 39,986 of 39,987 agree.
  CHART_SECONDS     Chart FINISH_TIME: decimal seconds as printed (55.589).
  Placeholders: 99999 / 999999 (PP) and 99.999 (chart) - the same value appears in both feeds for the same runs.

Categories: VALID, MISSING (0 / not recorded), PLACEHOLDER, UNCERTAIN_ENCODING, SUSPICIOUS (decoded, but outside the
distance-dependent range), CONFLICT_WITH_CHART (PP race time differs from the official chart), NO_DISTANCE (decoded,
range not checkable).
Ranges, seconds per furlong: race winner 9.5-16.0; individual finisher 9.5-20.0 (beaten/eased horses run slower);
workout 10.5-18.0. Distance: unit F -> id/100 furlongs, Y -> id/220, M (metres) -> id/201.168.

Usage: python tools/equibase_2023_time_audit_v1.py run --part pp|workouts|all
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'staging' / 'equibase_2023_time_audit_v1.sqlite3'
EQ = ROOT / 'data' / 'equibase_2023.sqlite3'
ENR = ROOT / 'data' / 'staging' / 'equibase_2023_enrichment_v1.sqlite3'
WK = ROOT / 'data' / 'staging' / 'equibase_2023_workouts_v1.sqlite3'
PROTECTED = {'equibase_2023.sqlite3', 'oaklawn_public.sqlite3', 'race_history.sqlite3', 'horse_results.sqlite'}
PLACEHOLDERS = {99999, 999999}
RANGES = {'RACE': (9.5, 16.0), 'INDIVIDUAL': (9.5, 20.0), 'WORKOUT': (10.5, 18.0)}
METHODS = [
    ('PP_PACKED_MSShh', 'seconds', 'M SS hh digits; <10000 = SS hh', 'PP W vs chart WIN_TIME 20933/20955; workout 6000-9999 gap'),
    ('PP_PACKED_MSSfff', 'seconds', '<60000: value/1000; >=100000: M SS fff',
     'QH/MX PP W vs chart WIN_TIME 5729/5738 QH (incl. >=60 s); TimeOfHorse vs chart FINISH_TIME 39986/39987'),
    ('CHART_SECONDS', 'seconds', 'decimal seconds as printed', 'printed with 3 decimals in chart XML'),
    ('NONE', None, 'not decoded', 'encoding not verified or value is a placeholder / zero'),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS decoding_methods(method TEXT PRIMARY KEY, unit TEXT, rule TEXT, evidence TEXT);
CREATE TABLE IF NOT EXISTS runs(run_id INTEGER PRIMARY KEY AUTOINCREMENT, part TEXT, started_utc TEXT, ended_utc TEXT,
  status TEXT, stats_json TEXT);
CREATE TABLE IF NOT EXISTS individual_times(source TEXT, key1 TEXT, key2 TEXT, key3 TEXT, key4 TEXT, breed TEXT,
  distance_id TEXT, distance_unit TEXT, furlongs REAL, raw_value TEXT, decoded_seconds REAL, unit TEXT, method TEXT,
  category TEXT, sec_per_furlong REAL, reason TEXT, PRIMARY KEY(source, key1, key2, key3, key4));
CREATE TABLE IF NOT EXISTS race_times(race_key TEXT PRIMARY KEY, breed TEXT, distance_id TEXT, distance_unit TEXT,
  furlongs REAL, pp_raw_value TEXT, decoded_seconds REAL, unit TEXT, method TEXT, chart_win_time TEXT, category TEXT,
  sec_per_furlong REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS workout_times(registration_id TEXT, work_track TEXT, work_date TEXT, distance_id TEXT,
  timing_raw TEXT, distance_unit TEXT, furlongs REAL, decoded_seconds REAL, unit TEXT, method TEXT, category TEXT,
  sec_per_furlong REAL, reason TEXT, PRIMARY KEY(registration_id, work_track, work_date, distance_id, timing_raw));
CREATE TABLE IF NOT EXISTS association_checks(check_name TEXT PRIMARY KEY, compared INTEGER, agree INTEGER,
  disagree INTEGER, detail TEXT);
"""


def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def ro(p):
    return sqlite3.connect(f'file:{p.as_posix()}?mode=ro', uri=True)


def furlongs(did, unit):
    try:
        d = float(did)
    except (TypeError, ValueError):
        return None
    if d <= 0:
        return None
    return {'F': d / 100, 'Y': d / 220, 'M': d / 201.168}.get((unit or '').upper())


def packed_hh(v: int):
    """M SS hh -> seconds; None if the SS field is impossible."""
    if v < 10000:
        return v / 100 if v < 6000 else None
    ss = (v // 100) % 100
    return (v // 10000) * 60 + (v % 10000) / 100 if ss < 60 else None


def packed_fff(v: int):
    """thousandths below 60 s, M SS fff from 60 s; None if impossible."""
    if v < 60000:
        return v / 1000
    if v < 100000:
        return None
    ss = (v // 1000) % 100
    return (v // 100000) * 60 + (v % 100000) / 1000 if ss < 60 else None


def judge(sec, f, kind):
    if sec is None:
        return None, None, None
    if not f:
        return 'NO_DISTANCE', None, 'distance unknown; range not checked'
    spf = sec / f
    lo, hi = RANGES[kind]
    if spf < lo or spf > hi:
        return 'SUSPICIOUS', round(spf, 3), f'{spf:.2f} s/furlong outside {lo}-{hi} for {kind.lower()}'
    return 'VALID', round(spf, 3), None


def open_db():
    import protected_write_guard_v1 as _pwg      # Phase 2D: the staging databases in data/staging are protected too
    _pwg.assert_writable(DB, action='Equibase time-audit staging')
    if DB.name in PROTECTED:
        raise PermissionError(DB)
    c = sqlite3.connect(DB)
    c.executescript(SCHEMA)
    c.executemany('INSERT OR REPLACE INTO decoding_methods VALUES(?,?,?,?)', METHODS)
    c.commit()
    return c


def part_pp(c, stats):
    eq = ro(EQ)
    # distance/breed per PP race (same race appears on many cards; values are race attributes)
    dist = {}
    for t, d, rn, br, did, du in eq.execute('SELECT pp_track,pp_date,pp_race_number,breed,distance_id,distance_unit FROM pp_lines'):
        dist.setdefault(f'{t}:{d}:{int(rn)}', (br, did, du))
    for rk, br, did, du in eq.execute('SELECT race_key,breed,distance_raw,distance_unit FROM equibase_race_details'):
        dist.setdefault(rk, (br, did, du))
    # ---- race-level winner time from PP lines, compared with official chart WIN_TIME where both exist
    win = {rk: wt for rk, wt in eq.execute('SELECT race_key,result_win_time FROM equibase_race_details')}
    for rk, wt in ro(ENR).execute('SELECT race_key,win_time_raw FROM chart_race_extras WHERE in_production=0'):
        win.setdefault(rk, wt)  # non-TB official chart times (staging extras of the same chart files)
    seen = set()
    c.execute('DELETE FROM race_times')
    for t, d, rn, dj in eq.execute('SELECT pp_track,pp_date,pp_race_number,detail_json FROM pp_lines'):
        rk = f'{t}:{d}:{int(rn)}'
        if rk in seen:
            continue
        seen.add(rk)
        fr = {x.get('Fraction'): x.get('Time') for x in json.loads(dj or '{}').get('fractions', [])}
        raw = (fr.get('W') or '').strip()
        br, did, du = dist.get(rk, (None, None, None))
        f = furlongs(did, du)
        sec, method, cat, spf, why = None, 'NONE', None, None, None
        if raw in ('', '0'):
            cat, why = 'MISSING', 'no winner time on PP line'
        elif not raw.isdigit():
            cat, why = 'UNCERTAIN_ENCODING', 'non-numeric'
        elif int(raw) in PLACEHOLDERS:
            cat, why = 'PLACEHOLDER', 'placeholder value'
        else:
            fff = (br or '').upper() in ('QH', 'MX')
            sec = packed_fff(int(raw)) if fff else packed_hh(int(raw))
            if sec is None:
                cat, why = 'UNCERTAIN_ENCODING', 'impossible value for the breed encoding'
            else:
                method = 'PP_PACKED_MSSfff' if fff else 'PP_PACKED_MSShh'
                cat, spf, why = judge(sec, f, 'RACE')
                cw = win.get(rk)
                if cw not in (None, '', '0') and abs(float(cw) - sec) > (0.0051 if fff else 0.011):
                    cat, why = 'CONFLICT_WITH_CHART', f'PP {sec:.2f}s vs chart {cw}'
        c.execute('INSERT INTO race_times VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                  (rk, br, did, du, f, raw or None, sec, 'seconds' if sec is not None else None, method, win.get(rk), cat,
                   spf, why))
        stats[f'race_{cat}'] += 1
    c.commit()
    # ---- individual times: PP TimeOfHorse (enrichment) and chart FINISH_TIME
    en = ro(ENR)
    c.execute('DELETE FROM individual_times')
    for reg, t, d, rn, br, raw, st in en.execute('SELECT registration_id,pp_track,pp_date,pp_race_number,breed,'
                                                 'time_of_horse_raw,time_of_horse_status FROM pp_line_extras'):
        rk = f'{t}:{d}:{int(rn)}'
        _, did, du = dist.get(rk, (None, None, None))
        f = furlongs(did, du)
        sec, method, cat, spf, why = None, 'NONE', None, None, None
        if st != 'RECORDED':
            cat, why = 'MISSING', st
        elif not (raw or '').isdigit():
            cat, why = 'UNCERTAIN_ENCODING', 'non-numeric'
        elif int(raw) in PLACEHOLDERS:
            cat, why = 'PLACEHOLDER', 'placeholder value (chart prints 99.999)'
        else:
            sec = packed_fff(int(raw))
            if sec is None:
                cat, why = 'UNCERTAIN_ENCODING', '60000-99999 or SS >= 60: impossible in M SS fff'
            else:
                method = 'PP_PACKED_MSSfff'
                cat, spf, why = judge(sec, f, 'INDIVIDUAL')
        c.execute('INSERT OR REPLACE INTO individual_times VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                  ('PP_TIME_OF_HORSE', reg, t, d, str(rn), br, did, du, f, raw, sec,
                   'seconds' if sec is not None else None, method, cat, spf, why))
        stats[f'pp_individual_{cat}'] += 1
    for rk, pn, nm, raw, st, br in en.execute(
            'SELECT x.race_key,x.program_number,x.chart_name,x.finish_time_raw,x.finish_time_status,r.breed '
            'FROM chart_entry_extras x JOIN chart_race_extras r USING(race_key)'):
        _, did, du = dist.get(rk, (None, None, None))
        f = furlongs(did, du)
        sec, method, cat, spf, why = None, 'NONE', None, None, None
        if st != 'RECORDED':
            cat, why = 'MISSING', st
        else:
            try:
                v = float(raw)
            except ValueError:
                v = None
            if v is None:
                cat, why = 'UNCERTAIN_ENCODING', 'non-numeric'
            elif abs(v - 99.999) < 1e-9:
                cat, why = 'PLACEHOLDER', 'placeholder value 99.999'
            else:
                sec, method = v, 'CHART_SECONDS'
                cat, spf, why = judge(sec, f, 'INDIVIDUAL')
        c.execute('INSERT OR REPLACE INTO individual_times VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                  ('CHART_FINISH_TIME', rk, pn, nm, '', br, did, du, f, raw, sec,
                   'seconds' if sec is not None else None, method, cat, spf, why))
        stats[f'chart_individual_{cat}'] += 1
    c.commit()
    # ---- trainer / jockey association: PP line IDs vs official chart IDs for the same horse and race
    pp_ids = {}
    for reg, t, d, rn, j, tr in eq.execute("SELECT registration_id,pp_track,pp_date,pp_race_number,jockey_id,trainer_id "
                                           "FROM pp_lines WHERE pp_date>='2023-01-01'"):
        pp_ids[(reg, f'{t}:{d}:{int(rn)}')] = (j or '', tr or '')
    cnt = Counter()
    for rk, reg, js in eq.execute("SELECT race_key,registration_id,original_row_json FROM results_entries "
                                  "WHERE runner_status='STARTER'"):
        p = pp_ids.get((reg, rk))
        if not p:
            continue
        r = json.loads(js)
        for name, a, b in (('jockey', p[0], r.get('jockey_key') or ''), ('trainer', p[1], r.get('trainer_key') or '')):
            if a and b:
                cnt[f'{name}_compared'] += 1
                cnt[f'{name}_agree'] += a.strip() == b.strip()
    for name in ('jockey', 'trainer'):
        n, a = cnt[f'{name}_compared'], cnt[f'{name}_agree']
        c.execute('INSERT OR REPLACE INTO association_checks VALUES(?,?,?,?,?)',
                  (f'{name}_id_pp_line_vs_chart', n, a, n - a, 'same registration_id and race_key; chart = official'))
    c.commit()
    stats.update(cnt)


def part_workouts(c, stats):
    w = ro(WK)
    c.execute('DELETE FROM workout_times')
    rows = []
    for reg, t, d, did, raw, du in w.execute('SELECT registration_id,work_track,work_date,distance_id,timing_raw,'
                                             'distance_unit FROM workouts'):
        f = furlongs(did, du)
        sec, method, cat, spf, why = None, 'NONE', None, None, None
        if raw in ('', '0', None):
            cat, why = 'MISSING', 'ZERO_NOT_RECORDED'
        elif not raw.isdigit():
            cat, why = 'UNCERTAIN_ENCODING', 'non-numeric'
        elif int(raw) in PLACEHOLDERS:
            cat, why = 'PLACEHOLDER', 'placeholder value'
        else:
            sec = packed_hh(int(raw))
            if sec is None:
                cat, why = 'UNCERTAIN_ENCODING', 'not a valid M SS hh value'
            else:
                method = 'PP_PACKED_MSShh'
                cat, spf, why = judge(sec, f, 'WORKOUT')
        rows.append((reg, t, d, did, raw, du, f, sec, 'seconds' if sec is not None else None, method, cat, spf, why))
        stats[f'workout_{cat}'] += 1
    c.executemany('INSERT OR REPLACE INTO workout_times VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)', rows)
    c.commit()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--part', choices=['pp', 'workouts', 'all'], default='all')
    a = ap.parse_args(argv)
    c = open_db()
    run = c.execute('INSERT INTO runs(part,started_utc,status) VALUES(?,?,?)', (a.part, utcnow(), 'RUNNING')).lastrowid
    c.commit()
    stats = Counter()
    if a.part in ('pp', 'all'):
        part_pp(c, stats)
    if a.part in ('workouts', 'all'):
        part_workouts(c, stats)
    c.execute('UPDATE runs SET ended_utc=?,status=?,stats_json=? WHERE run_id=?',
              (utcnow(), 'DONE', json.dumps(stats, sort_keys=True), run))
    c.commit()
    c.close()
    print(json.dumps(stats, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
