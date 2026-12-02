"""Field-completeness audit of full-field racing data (read-only over every database it touches).

Inputs (all opened mode=ro):
  data/equibase_2023.sqlite3                          official 2023 charts + PP cards (production)
  data/staging/equibase_2023_enrichment_v1.sqlite3    extra XML fields (individual times, ...)
  data/staging/historical_collection_v1.sqlite3       Wikipedia stakes rows (PARTIAL: top 3 at most)

Definitions (nothing is converted or estimated):
  * "recorded" timing = a non-zero value printed in the source; 0 means the source did not time it.
  * Chart FRACTION_1..5 / WIN_TIME are RACE-LEVEL leader times at distance-dependent calls
    (e.g. 6f: 1/4, 1/2, 5/8 miles; routes: 1/4, 1/2, 3/4, mile). They are never per-horse times.
  * Point-of-call LENGTHS are stored raw exactly as charted; their meaning is not converted to times.
  * A "complete" starter line needs: official finish, post, final odds, jockey, trainer, weight,
    at least one point-of-call position, final-call lengths and a non-zero speed rating.
    A "complete" race needs every starter complete plus win time, first fraction, distance,
    surface and track condition.

Usage: python tools/fullfield_completeness_v1.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / 'data' / 'equibase_2023.sqlite3'
ENR = ROOT / 'data' / 'staging' / 'equibase_2023_enrichment_v1.sqlite3'
WIKI = ROOT / 'data' / 'staging' / 'historical_collection_v1.sqlite3'
ZERO = {'', '0', '0.0', '0.00', '0.000', None}


def ro(p: Path) -> sqlite3.Connection:
    return sqlite3.connect(f'file:{p.as_posix()}?mode=ro', uri=True)


def nz(v) -> bool:
    return v not in ZERO and str(v).strip() not in ZERO


def pct(n, d) -> float | None:
    return round(100.0 * n / d, 2) if d else None


def audit() -> dict:
    eq = ro(EQ)
    out: dict = {}
    # ---------------------------------------------------------------- race level (official 2023 charts)
    races = {}
    for rk, track, date, wt, fr, pace, cr, cond, dist, surf, purse, rtype in eq.execute(
            'SELECT r.race_key, r.track_code, r.race_date, d.result_win_time, d.result_fractions, d.result_pace_json, '
            'd.result_class_rating, d.result_track_condition, d.distance_furlongs, d.surface, d.purse, d.race_type '
            'FROM results_races r JOIN equibase_race_details d USING(race_key)'):
        f = (fr or '').split()
        pace = json.loads(pace or '{}')
        races[rk] = dict(track=track, year=date[:4], win_time=nz(wt), f1=len(f) > 0 and nz(f[0]),
                         f2=len(f) > 1 and nz(f[1]), f3=len(f) > 2 and nz(f[2]), f4=len(f) > 3 and nz(f[3]),
                         pace=any(nz(v) for k, v in pace.items() if k != 'PAR_TIME'), class_rating=nz(cr),
                         condition=bool(cond), distance=bool(dist), surface=bool(surf), purse=nz(purse),
                         race_type=bool(rtype), starters=0, complete_starters=0)
    rf = Counter()
    for r in races.values():
        for k in ('win_time', 'f1', 'f2', 'f3', 'f4', 'pace', 'class_rating', 'condition', 'distance', 'surface',
                  'purse', 'race_type'):
            rf[k] += r[k]
    out['races_total'] = len(races)
    out['race_fields'] = {k: {'n': v, 'pct': pct(v, len(races))} for k, v in sorted(rf.items())}

    # ---------------------------------------------------------------- per-horse (starters) in those charts
    ml = {(rk, pn): nz(o) for rk, pn, o in eq.execute('SELECT race_key, program_number, morning_line_odds FROM pp_starters')}
    indiv = {}
    if ENR.exists():
        en = ro(ENR)
        for rk, pn, nm, st in en.execute('SELECT race_key, program_number, chart_name, finish_time_status FROM chart_entry_extras'):
            indiv[(rk, pn, nm)] = st
    ef, status = Counter(), Counter()
    n_start = 0
    for rk, rs, js in eq.execute('SELECT race_key, runner_status, original_row_json FROM results_entries'):
        status[rs] += 1
        if rs != 'STARTER':
            continue
        n_start += 1
        e = json.loads(js)
        poc = json.loads(e.get('points_of_call') or '{}')
        calls = {k: v for k, v in poc.items() if k != 'FINAL'}
        fin_call = poc.get('FINAL') or ['', '']
        flags = {
            'official_finish': bool(e.get('finish_position')), 'post_position': bool(e.get('post_position')),
            'start_position_gate': nz(e.get('start_position')), 'final_odds': nz(e.get('odds')),
            'morning_line_odds': ml.get((rk, e.get('program_number')), False), 'weight': nz(e.get('weight')),
            'jockey': bool(e.get('jockey')), 'trainer': bool(e.get('trainer')), 'comment': bool(e.get('comment')),
            'registration_id': bool(e.get('registration_id')),
            'point_of_call_positions': any(nz(v[0]) for v in calls.values()),
            'final_call_lengths_raw': len(fin_call) > 1 and fin_call[1] not in ('', None),
            'speed_rating': nz(e.get('speed_rating')),
            'individual_time_recorded': indiv.get((rk, e.get('program_number'), e.get('chart_name'))) == 'RECORDED',
            'dq_flagged': e.get('dq_flag') == '1', 'dead_heat': e.get('dead_heat') == '1',
        }
        for k, v in flags.items():
            ef[k] += v
        complete = all(flags[k] for k in ('official_finish', 'post_position', 'final_odds', 'jockey', 'trainer',
                                          'weight', 'point_of_call_positions', 'final_call_lengths_raw', 'speed_rating'))
        ef['complete_running_line'] += complete
        r = races.get(rk)
        if r:
            r['starters'] += 1
            r['complete_starters'] += complete
    out['runner_status'] = dict(status)
    out['starters_total'] = n_start
    out['entry_fields'] = {k: {'n': v, 'pct': pct(v, n_start)} for k, v in sorted(ef.items())}
    complete_races = sum(1 for r in races.values() if r['starters'] and r['starters'] == r['complete_starters']
                         and r['win_time'] and r['f1'] and r['distance'] and r['surface'] and r['condition'])
    out['complete_races'] = {'n': complete_races, 'pct': pct(complete_races, len(races))}
    by_track = defaultdict(Counter)
    for r in races.values():
        t = by_track[(r['track'], r['year'])]
        t['races'] += 1
        t['no_win_time'] += not r['win_time']
        t['no_fraction_1'] += not r['f1']
    out['race_timing_gaps_by_track'] = sorted(
        ([k[0], k[1], v['races'], v['no_win_time'], v['no_fraction_1']] for k, v in by_track.items()
         if v['no_win_time'] or v['no_fraction_1']), key=lambda x: -x[3])
    out['op_2023'] = dict(by_track.get(('OP', '2023'), {}))

    # ---------------------------------------------------------------- PP running lines (prior races, 2018-2023)
    toh = {}
    if ENR.exists():
        for k1, k2, k3, k4, st in en.execute('SELECT registration_id, pp_track, pp_date, pp_race_number, '
                                             'time_of_horse_status FROM pp_line_extras'):
            toh[(k1, k2, k3, k4)] = st
    pf, by_year, op_year = Counter(), defaultdict(Counter), defaultdict(Counter)
    n_pp = 0
    for reg, trk, d, rn, sf, p1, cr, fin, dj in eq.execute(
            'SELECT registration_id, pp_track, pp_date, pp_race_number, speed_figure, pace_figure_1, class_rating, '
            'official_finish, detail_json FROM pp_lines'):
        n_pp += 1
        det = json.loads(dj or '{}')
        fr = {x.get('Fraction'): x.get('Time') for x in det.get('fractions', [])}
        pocs = det.get('points_of_call', [])
        flags = {'official_finish': nz(fin), 'speed_figure': nz(sf), 'pace_figure_1': nz(p1), 'class_rating': nz(cr),
                 'race_final_time': nz(fr.get('W')), 'race_fraction_1': nz(fr.get('1')),
                 'point_of_call_positions': any(nz(p.get('Position')) and p.get('PointOfCall') not in ('S', 'F')
                                                for p in pocs),
                 'final_lengths_behind_raw': any(p.get('PointOfCall') == 'F' and p.get('LengthsBehind') not in (None, '')
                                                 for p in pocs),
                 'individual_time_recorded': toh.get((reg, trk, d, rn)) == 'RECORDED'}
        for k, v in flags.items():
            pf[k] += v
        y = by_year[d[:4]]
        y['lines'] += 1
        y['final_time'] += flags['race_final_time']
        y['fraction_1'] += flags['race_fraction_1']
        y['speed_figure'] += flags['speed_figure']
        y['individual_time'] += flags['individual_time_recorded']
        if trk == 'OP':
            o = op_year[d[:4]]
            o['lines'] += 1
            o['final_time'] += flags['race_final_time']
            o['speed_figure'] += flags['speed_figure']
    out['pp_lines_total'] = n_pp
    out['pp_fields'] = {k: {'n': v, 'pct': pct(v, n_pp)} for k, v in sorted(pf.items())}
    out['pp_by_year'] = {k: dict(v) for k, v in sorted(by_year.items())}
    out['pp_op_by_year'] = {k: dict(v) for k, v in sorted(op_year.items())}
    w = eq.execute('SELECT COUNT(*), COUNT(DISTINCT registration_id), SUM(timing_raw NOT IN ("", "0")), '
                   'MIN(work_date), MAX(work_date) FROM pp_workouts').fetchone()
    out['workouts'] = {'rows': w[0], 'horses': w[1], 'with_time': w[2], 'from': w[3], 'to': w[4]}
    if ENR.exists():
        out['enrichment'] = {
            'chart_races': en.execute('SELECT COUNT(*), SUM(in_production) FROM chart_race_extras').fetchone(),
            'finish_time_status_tb_production': en.execute(
                'SELECT x.finish_time_status, COUNT(*) FROM chart_entry_extras x JOIN chart_race_extras r USING(race_key) '
                'WHERE r.in_production=1 GROUP BY 1').fetchall(),
            'finish_time_status_by_breed': en.execute(
                'SELECT r.breed, x.finish_time_status, COUNT(*) FROM chart_entry_extras x JOIN chart_race_extras r '
                'USING(race_key) GROUP BY 1,2').fetchall(),
            'time_of_horse_by_breed': en.execute(
                'SELECT breed, time_of_horse_status, COUNT(*) FROM pp_line_extras GROUP BY 1,2').fetchall(),
            'pp_line_extras': en.execute('SELECT COUNT(*) FROM pp_line_extras').fetchone()[0],
            'speed_index_present': en.execute('SELECT COUNT(*) FROM pp_line_extras WHERE speed_index_raw IS NOT NULL '
                                              "AND speed_index_raw NOT IN ('0','')").fetchone()[0],
            'last_pp_links': en.execute('SELECT COUNT(*) FROM chart_entry_extras WHERE last_pp_date IS NOT NULL').fetchone()[0],
            'pp_scratch_details': en.execute('SELECT COUNT(*) FROM pp_scratch_details').fetchone()[0],
            'exotic_wager_races': en.execute('SELECT COUNT(*) FROM chart_race_extras WHERE exotic_wagers_json IS NOT NULL').fetchone()[0],
            'refusals': en.execute('SELECT COUNT(*) FROM refusals').fetchone()[0],
            'runs': en.execute('SELECT run_id, status, stats_json FROM runs').fetchall(),
        }
    if WIKI.exists():
        wk = ro(WIKI)
        out['wikipedia_partial'] = {
            'rows': wk.execute('SELECT COUNT(*) FROM stakes_results').fetchone()[0],
            'race_years': wk.execute('SELECT COUNT(DISTINCT race_name_key||"|"||race_year||"|"||division) FROM stakes_results').fetchone()[0],
            'by_position': wk.execute('SELECT finish_position, COUNT(*) FROM stakes_results GROUP BY 1').fetchall(),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    res = audit()
    text = json.dumps(res, indent=1, default=str)
    if a.json:
        Path(a.json).write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
