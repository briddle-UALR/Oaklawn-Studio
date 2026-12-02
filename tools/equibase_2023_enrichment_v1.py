"""Extract the Equibase 2023 XML fields that equibase_dataset_v1 does not keep, into a STAGING database.

Source: the two archives already delivered to the user (automation/inbox/equibase_dataset/), read-only.
Their SHA-256 must match the archives recorded in data/equibase_2023.sqlite3 (equibase_archives),
so the extra fields come from exactly the files production was built from. Nothing is downloaded.

What is added (raw strings kept verbatim; nothing is converted, estimated or filled in):
  chart_race_extras   per race:  run-up / temporary rail distance, DTV, wind, sealed track, WPS pool,
                                 raw FRACTION_1..5 + WIN_TIME (RACE-LEVEL leader times, not per horse),
                                 earning splits, claims, voided claims, exotic wager payoffs
  chart_entry_extras  per horse: FINISH_TIME (INDIVIDUAL time as printed; status says whether it was
                                 recorded), LAST_PP reference, SHOW_PAYOFF2, jockey/trainer type, winner pedigree
  chart_scratch_extras per scratch: LAST_PP reference
  pp_line_extras      per prior-race line: TimeOfHorse (individual), TimerType, SpeedIndex, RaceRating,
                                 EarningsUSA, AvailableMoney, run-up/rail distance, weather, wind, off-turf,
                                 stakes indicator, grade, non-betting, coupled finish, chute start
  pp_scratch_details  prior scratches printed on PP cards (only those dated BEFORE the card)
  missing_reasons     documented reason for every NULL timing value

Leakage rules (same as the importer): a PP line or scratch dated on/after its card date is refused;
PP lines keep the values as FIRST published (cards processed oldest first, first sighting wins).

Production databases are never written: equibase_2023.sqlite3 is attached with mode=ro.

Usage:
  python tools/equibase_2023_enrichment_v1.py extract  [--db data/staging/equibase_2023_enrichment_v1.sqlite3]
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import equibase_dataset_v1 as ed  # noqa: E402
import racing_multitrack_v1 as mt  # noqa: E402

STAGING_DB = ROOT / 'data' / 'staging' / 'equibase_2023_enrichment_v1.sqlite3'
EQUIBASE_DB = ROOT / 'data' / 'equibase_2023.sqlite3'
PROTECTED = {'equibase_2023.sqlite3', 'oaklawn_public.sqlite3', 'race_history.sqlite3', 'horse_results.sqlite'}
ZERO_TIMES = {'', '0', '0.0', '0.00', '0.000'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_utc TEXT, ended_utc TEXT,
  status TEXT, stats_json TEXT);
CREATE TABLE IF NOT EXISTS source_archives(archive_sha256 TEXT PRIMARY KEY, path TEXT, kind TEXT,
  matches_production INTEGER, verified_utc TEXT);
CREATE TABLE IF NOT EXISTS chart_race_extras(race_key TEXT PRIMARY KEY, breed TEXT, in_production INTEGER,
  runup_dist_raw TEXT, rail_dist_raw TEXT, dtv_raw TEXT, wind_direction TEXT, wind_speed_raw TEXT, sealed TEXT,
  wps_pool_raw TEXT, fraction_1_raw TEXT, fraction_2_raw TEXT, fraction_3_raw TEXT, fraction_4_raw TEXT,
  fraction_5_raw TEXT, win_time_raw TEXT, fraction_scope TEXT DEFAULT 'RACE_LEVEL_LEADER',
  earning_splits_json TEXT, claims_json TEXT, voided_claims_json TEXT, exotic_wagers_json TEXT,
  source_member TEXT, source_sha256 TEXT, as_of_date TEXT);
CREATE TABLE IF NOT EXISTS chart_entry_extras(race_key TEXT, program_number TEXT, chart_name TEXT,
  official_fin TEXT, finish_time_raw TEXT, finish_time_status TEXT, time_scope TEXT DEFAULT 'INDIVIDUAL_HORSE',
  last_pp_track TEXT, last_pp_date TEXT, last_pp_race_number TEXT, last_pp_official_finish TEXT,
  show_payoff2_raw TEXT, jockey_type TEXT, trainer_type TEXT, winners_details_json TEXT,
  source_member TEXT, source_sha256 TEXT, PRIMARY KEY(race_key, program_number, chart_name));
CREATE TABLE IF NOT EXISTS chart_scratch_extras(race_key TEXT, horse TEXT, reason TEXT, last_pp_track TEXT,
  last_pp_date TEXT, last_pp_race_number TEXT, last_pp_official_finish TEXT, source_member TEXT,
  PRIMARY KEY(race_key, horse));
CREATE TABLE IF NOT EXISTS pp_line_extras(registration_id TEXT, pp_track TEXT, pp_date TEXT, pp_race_number INTEGER,
  first_seen_as_of TEXT, breed TEXT, time_of_horse_raw TEXT, time_of_horse_status TEXT,
  time_scope TEXT DEFAULT 'INDIVIDUAL_HORSE', timer_type TEXT, speed_index_raw TEXT, race_rating_raw TEXT,
  earnings_usa_raw TEXT, available_money_raw TEXT, runup_distance_raw TEXT, temp_rail_distance_raw TEXT,
  temperature_raw TEXT, weather TEXT, wind_direction TEXT, wind_speed_raw TEXT, off_turf TEXT, stakes_indicator TEXT,
  grade TEXT, nonbetting TEXT, coupled_finish TEXT, chute_start TEXT, sealed TEXT, foreign_rating_raw TEXT,
  source_member TEXT, sightings INTEGER DEFAULT 1,
  PRIMARY KEY(registration_id, pp_track, pp_date, pp_race_number));
CREATE TABLE IF NOT EXISTS pp_scratch_details(registration_id TEXT, scratch_track TEXT, scratch_date TEXT,
  race_number TEXT, reason_code TEXT, reason TEXT, surface TEXT, distance_id TEXT, race_type TEXT,
  first_seen_as_of TEXT, source_member TEXT, PRIMARY KEY(registration_id, scratch_track, scratch_date, race_number));
CREATE TABLE IF NOT EXISTS missing_reasons(code TEXT PRIMARY KEY, meaning TEXT);
CREATE TABLE IF NOT EXISTS refusals(id INTEGER PRIMARY KEY AUTOINCREMENT, member TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS pp_cards_done(label TEXT PRIMARY KEY, card_date TEXT, run_id INTEGER, done_utc TEXT);
"""

MISSING = {
    'ZERO_NOT_RECORDED': 'The source field is present but holds 0: the chart/PP did not record this time.',
    'ABSENT_IN_SOURCE': 'The source XML has no such element for this record.',
    'RECORDED': 'A non-zero value is printed in the source.',
    'NOT_A_STARTER': 'Scratched/non-runner: no running data exists.',
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def time_status(el, path: str) -> tuple[str | None, str]:
    node = el.find(path) if el is not None else None
    if node is None:
        return None, 'ABSENT_IN_SOURCE'
    v = (node.text or '').strip()
    return (v or None), ('ZERO_NOT_RECORDED' if v in ZERO_TIMES else 'RECORDED')


def children_json(el) -> str | None:
    """Element subtree -> JSON (leaf text only), for small repeated blocks such as wagers or claims."""
    if el is None or not len(el):
        return None

    def conv(e):
        if not len(e):
            return (e.text or '').strip()
        d = dict(e.attrib)
        for c in e:
            d.setdefault(c.tag, []).append(conv(c))
        return {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in d.items()}
    return json.dumps(conv(el), sort_keys=True)


def last_pp(e) -> tuple:
    lp = e.find('LAST_PP')
    if lp is None or not len(lp):
        return None, None, None, None
    return (ed._t(lp, 'TRACK/CODE').upper() or None, ed._t(lp, 'RACE_DATE') or None,
            ed._t(lp, 'RACE_NUMBER') or None, ed._t(lp, 'OFL_FINISH') or None)


def open_staging(path: Path) -> sqlite3.Connection:
    import protected_write_guard_v1 as _pwg      # Phase 2D: the staging databases in data/staging are protected too
    _pwg.assert_writable(path, action='Equibase enrichment staging')
    if path.name in PROTECTED:
        raise PermissionError(f'Refusing to write to protected database {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f'file:{path.as_posix()}', uri=True)
    conn.executescript(SCHEMA)
    conn.executemany('INSERT OR IGNORE INTO missing_reasons VALUES(?,?)', MISSING.items())
    conn.execute(f"ATTACH DATABASE 'file:{EQUIBASE_DB.as_posix()}?mode=ro' AS eq")
    return conn


def verify_archives(conn) -> dict[str, Path]:
    prod = {sha: kind for sha, kind in conn.execute('SELECT archive_sha256, kind FROM eq.equibase_archives')}
    found = {}
    for p in sorted(ed.INBOX.glob('*.zip')):
        sha = ed.file_sha256(p)
        conn.execute('INSERT OR REPLACE INTO source_archives VALUES(?,?,?,?,?)',
                     (sha, str(p.relative_to(ROOT)).replace('\\', '/'), prod.get(sha), int(sha in prod), utcnow()))
        if sha in prod:
            found[prod[sha]] = p
    conn.commit()
    if set(found) != {'CHARTS', 'PPS'}:
        raise SystemExit(f'Archives matching production not found (have {sorted(found)}); refusing to extract.')
    return found


def iter_xml(archive: Path, order=None):
    """(label, bytes) for every XML in the archive, recursing into nested ZIPs (importer's safety checks).
    Members are read lazily; `order` sorts the outer members by name first."""
    with zipfile.ZipFile(archive) as zf:
        infos = ed._members(zf, archive.name)
        if order:
            infos.sort(key=lambda i: order(i.filename))
        for info in infos:
            blob = ed._read(zf, info)
            if info.filename.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(blob)) as inner:
                    for i in ed._members(inner, info.filename):
                        yield f'{info.filename}!{i.filename}', ed._read(inner, i)
            elif info.filename.lower().endswith('.xml'):
                yield info.filename, blob


def extract_charts(conn, archive: Path, stats: Counter) -> None:
    prod_races = {r[0] for r in conn.execute('SELECT race_key FROM eq.results_races')}
    # a member is committed as a unit, so its sha being present means it is complete (resume after interruption)
    done_sha = {r[0] for r in conn.execute('SELECT DISTINCT source_sha256 FROM chart_race_extras')}
    for label, data in iter_xml(archive):
        if ed.sha256(data) in done_sha:
            stats['chart_members_already_done'] += 1
            continue
        try:
            root = ed.parse_xml(data, label)
            track = mt.add_track(ed._t(root, 'TRACK/CODE'), ed._t(root, 'TRACK/NAME'))  # as the importer does
            rdate = ed._date(root.get('RACE_DATE', ''))
        except Exception as exc:  # recorded, never silently skipped
            conn.execute('INSERT INTO refusals(member,reason) VALUES(?,?)', (label, str(exc)[:500]))
            stats['chart_refused'] += 1
            continue
        sha = ed.sha256(data)
        member = PurePosixPath(label.split('!')[-1]).name
        for race in root.findall('RACE'):
            rk = mt.race_key(track, rdate, race.get('NUMBER', '').strip())
            fr = {i: ed._t(race, f'FRACTION_{i}') or None for i in range(1, 6)}
            conn.execute(
                'INSERT OR IGNORE INTO chart_race_extras(race_key,breed,in_production,runup_dist_raw,rail_dist_raw,dtv_raw,'
                'wind_direction,wind_speed_raw,sealed,wps_pool_raw,fraction_1_raw,fraction_2_raw,fraction_3_raw,'
                'fraction_4_raw,fraction_5_raw,win_time_raw,earning_splits_json,claims_json,voided_claims_json,'
                'exotic_wagers_json,source_member,source_sha256,as_of_date) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (rk, ed._t(race, 'BREED'), int(rk in prod_races), ed._t(race, 'RUNUPDIST') or None,
                 ed._t(race, 'RAILDIST') or None, ed._t(race, 'DTV') or None, ed._t(race, 'WIND_DIRECTION') or None,
                 ed._t(race, 'WIND_SPEED') or None, ed._t(race, 'SEALED') or None, ed._t(race, 'WPS_POOL') or None,
                 fr[1], fr[2], fr[3], fr[4], fr[5], ed._t(race, 'WIN_TIME') or None,
                 children_json(race.find('EARNING_SPLITS')), children_json(race.find('CLAIMED')),
                 children_json(race.find('VOIDED_CLAIMS')), children_json(race.find('EXOTIC_WAGERS')),
                 member, sha, rdate))
            stats['chart_races'] += 1
            for e in race.findall('ENTRY'):
                ft, st = time_status(e, 'FINISH_TIME')
                conn.execute('INSERT OR IGNORE INTO chart_entry_extras VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                             (rk, ed._t(e, 'PROGRAM_NUM'), ed._t(e, 'NAME'), ed._t(e, 'OFFICIAL_FIN'), ft, st,
                              'INDIVIDUAL_HORSE', *last_pp(e), ed._t(e, 'SHOW_PAYOFF2') or None,
                              ed._t(e, 'JOCKEY/TYPE') or None, ed._t(e, 'TRAINER/TYPE') or None,
                              children_json(e.find('WINNERS_DETAILS')), member, sha))
                stats['chart_entries'] += 1
                stats[f'finish_time_{st}'] += 1
            for s in race.findall('SCRATCH'):
                conn.execute('INSERT OR IGNORE INTO chart_scratch_extras VALUES(?,?,?,?,?,?,?,?)',
                             (rk, ed._t(s, 'NAME'), ed._t(s, 'REASON') or None, *last_pp(s), member))
                stats['chart_scratches'] += 1
        conn.commit()


def pp_card_date(label: str) -> str | None:
    m = ed.PP_RE.match(PurePosixPath(label.split('!')[-1]).name)
    return ed._date(m.group(1)) if m else None


def extract_pps(conn, archive: Path, stats: Counter, run_id: int, deadline: float | None = None) -> bool:
    """Returns True when every card is done. Each card commits with its pp_cards_done row, so an
    interrupted run resumes exactly where it stopped and sightings are never counted twice."""
    with zipfile.ZipFile(archive) as zf:
        total = len(ed._members(zf, archive.name))
    done = {r[0] for r in conn.execute('SELECT label FROM pp_cards_done')}
    # oldest card first, so a prior-race line keeps its values as FIRST published
    for label, data in iter_xml(archive, order=lambda n: (pp_card_date(n) or '9999', n)):
        if label in done:
            stats['pp_cards_already_done'] += 1
            continue
        if deadline is not None and time.time() >= deadline:
            conn.commit()
            return False
        card_date = pp_card_date(label)
        try:
            root = ed.parse_xml(data, label)
        except Exception as exc:
            conn.execute('INSERT INTO refusals(member,reason) VALUES(?,?)', (label, str(exc)[:500]))
            stats['pp_refused'] += 1
            continue
        if not card_date:
            conn.execute('INSERT INTO refusals(member,reason) VALUES(?,?)', (label, 'no card date in file name'))
            stats['pp_refused'] += 1
            continue
        for st in root.iter('Starters'):
            reg = ed._t(st, 'Horse/RegistrationNumber')
            if not reg:
                stats['pp_starter_without_registration'] += 1
                continue
            for pp in st.findall('PastPerformance'):
                try:
                    pp_date = ed._date(ed._t(pp, 'RaceDate'))
                except Exception:
                    stats['pp_line_bad_date'] += 1
                    continue
                if pp_date >= card_date:
                    stats['pp_future_refused'] += 1
                    continue
                s = pp.find('Start')
                toh, toh_status = time_status(s, 'TimeOfHorse')
                key = (reg, ed._t(pp, 'Track/TrackID').upper(), pp_date, int(ed._t(pp, 'RaceNumber') or 0))
                cur = conn.execute(
                    'INSERT OR IGNORE INTO pp_line_extras(registration_id,pp_track,pp_date,pp_race_number,first_seen_as_of,'
                    'breed,time_of_horse_raw,time_of_horse_status,timer_type,speed_index_raw,race_rating_raw,'
                    'earnings_usa_raw,available_money_raw,runup_distance_raw,temp_rail_distance_raw,temperature_raw,'
                    'weather,wind_direction,wind_speed_raw,off_turf,stakes_indicator,grade,nonbetting,coupled_finish,'
                    'chute_start,sealed,foreign_rating_raw,source_member) '
                    'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (*key, card_date, ed._t(pp, 'BreedType') or None, toh, toh_status,
                     ed._t(pp, 'TimerType') or None, ed._t(s, 'SpeedIndex') or None, ed._t(s, 'RaceRating') or None,
                     ed._t(s, 'EarningsUSA') or None, ed._t(pp, 'AvailableMoney') or None,
                     ed._t(pp, 'RunUpDistance') or None, ed._t(pp, 'TemporaryRailDistance') or None,
                     ed._t(pp, 'Temperature') or None, ed._t(pp, 'Weather') or None, ed._t(pp, 'WindDirection') or None,
                     ed._t(pp, 'WindSpeed') or None, ed._t(pp, 'OffTurfIndicator') or None,
                     ed._t(pp, 'StakesIndicator') or None, ed._t(pp, 'Grade') or None,
                     ed._t(s, 'NonbettingIndicator') or None, ed._t(s, 'CoupledFinish') or None,
                     ed._t(pp, 'ChuteStart') or None, ed._t(pp, 'TrackSealedIndicator') or None,
                     ed._t(s, 'ForeignRating') or None, label))
                if cur.rowcount:
                    stats['pp_lines_new'] += 1
                else:
                    stats['pp_lines_duplicate_sighting'] += 1
                    conn.execute('UPDATE pp_line_extras SET sightings=sightings+1 WHERE registration_id=? AND pp_track=? '
                                 'AND pp_date=? AND pp_race_number=?', key)
            for sd in st.findall('ScratchDetail'):
                try:
                    sdate = ed._date(ed._t(sd, 'RaceDate'))
                except Exception:
                    continue
                if sdate >= card_date:
                    stats['pp_future_refused'] += 1
                    continue
                cur = conn.execute('INSERT OR IGNORE INTO pp_scratch_details VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                                   (reg, ed._t(sd, 'Track/TrackID').upper(), sdate, ed._t(sd, 'RaceNumber'),
                                    ed._t(sd, 'ScratchReason/Value') or None, ed._t(sd, 'ScratchReason/Description') or None,
                                    ed._t(sd, 'Course/Surface/Value') or None, ed._t(sd, 'Distance/DistanceId') or None,
                                    ed._t(sd, 'RaceType/RaceType') or None, card_date, label))
                stats['pp_scratch_new'] += cur.rowcount
        conn.execute('INSERT INTO pp_cards_done VALUES(?,?,?,?)', (label, card_date, run_id, utcnow()))
        conn.commit()
        stats['pp_cards'] += 1
        if stats['pp_cards'] % 200 == 0:
            print(f"  pp cards {stats['pp_cards']}/{total} members  lines {stats['pp_lines_new']}", flush=True)
    conn.commit()
    return True


def extract(db: Path, deadline: float | None = None) -> dict:
    conn = open_staging(db)
    conn.execute("UPDATE runs SET status='INTERRUPTED', ended_utc=COALESCE(ended_utc, ?) WHERE status='RUNNING'",
                 (utcnow(),))
    run = conn.execute('INSERT INTO runs(started_utc,status) VALUES(?,?)', (utcnow(), 'RUNNING')).lastrowid
    conn.commit()
    stats: Counter = Counter()
    found = verify_archives(conn)
    done = {r[0] for r in conn.execute("SELECT stats_json FROM runs WHERE status='DONE'")}
    if done:
        print('A DONE run exists; extraction is idempotent (INSERT OR IGNORE), continuing to fill gaps only.')
    print('charts...', flush=True)
    extract_charts(conn, found['CHARTS'], stats)
    print('pps...', flush=True)
    complete = extract_pps(conn, found['PPS'], stats, run, deadline)
    conn.execute('UPDATE runs SET ended_utc=?, status=?, stats_json=? WHERE run_id=?',
                 (utcnow(), 'DONE' if complete else 'CHECKPOINTED', json.dumps(stats, sort_keys=True), run))
    conn.commit()
    conn.close()
    return dict(stats)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=str(STAGING_DB))
    sub = ap.add_subparsers(dest='cmd', required=True)
    x = sub.add_parser('extract')
    x.add_argument('--stop-at', type=float, help='unix time: checkpoint and stop before starting a card after this')
    a = ap.parse_args(argv)
    if a.cmd == 'extract':
        print(json.dumps(extract(Path(a.db), a.stop_at), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
