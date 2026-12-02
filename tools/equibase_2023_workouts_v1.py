"""Extract every workout printed on the Equibase 2023 PP cards, with all XML fields and provenance, into a STAGING DB.

Production (data/equibase_2023.sqlite3 pp_workouts) already holds the core workout fields. This adds what the
importer dropped: distance unit / published distance / about-distance flag, surface, dog (rails-up) indicator,
rider type, comment, quality indicator, country, and the source member + card each workout was first published on.

Rules (same as the importer): read-only over the archive, which must match production's SHA-256; cards are processed
oldest first and the first publication wins; a workout dated on/after its card date is refused (leakage). Timing is
stored verbatim (the PP feed prints it in hundredths of a second, e.g. 5080 = 50.80 s for 4F) and never converted.
Each card commits together with its pp_cards_done row, so an interrupted run resumes exactly.

Usage: python tools/equibase_2023_workouts_v1.py extract [--stop-at UNIX_TIME]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import equibase_dataset_v1 as ed  # noqa: E402
import equibase_2023_enrichment_v1 as en  # noqa: E402

STAGING_DB = ROOT / 'data' / 'staging' / 'equibase_2023_workouts_v1.sqlite3'

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_utc TEXT, ended_utc TEXT,
  status TEXT, stats_json TEXT);
CREATE TABLE IF NOT EXISTS source_archives(archive_sha256 TEXT PRIMARY KEY, path TEXT, matches_production INTEGER,
  verified_utc TEXT);
CREATE TABLE IF NOT EXISTS workouts(registration_id TEXT NOT NULL, work_track TEXT NOT NULL, work_date TEXT NOT NULL,
  distance_id TEXT NOT NULL, timing_raw TEXT NOT NULL, timing_status TEXT, country TEXT, distance_unit TEXT,
  distance_published TEXT, about_distance TEXT, course_type TEXT, course_type_desc TEXT, surface TEXT,
  track_condition TEXT, dog_indicator TEXT, rider_type TEXT, comment TEXT, gate TEXT, workout_type TEXT,
  quality_indicator TEXT, ranking TEXT, ranking_group TEXT, first_seen_as_of TEXT NOT NULL, first_seen_member TEXT,
  first_seen_card_sha256 TEXT, sightings INTEGER DEFAULT 1,
  PRIMARY KEY(registration_id, work_track, work_date, distance_id, timing_raw), CHECK(work_date < first_seen_as_of));
CREATE TABLE IF NOT EXISTS pp_cards_done(label TEXT PRIMARY KEY, card_date TEXT, run_id INTEGER, workouts INTEGER,
  done_utc TEXT);
CREATE TABLE IF NOT EXISTS refusals(id INTEGER PRIMARY KEY AUTOINCREMENT, member TEXT, reason TEXT);
"""
COLS = ['registration_id', 'work_track', 'work_date', 'distance_id', 'timing_raw', 'timing_status', 'country',
        'distance_unit', 'distance_published', 'about_distance', 'course_type', 'course_type_desc', 'surface',
        'track_condition', 'dog_indicator', 'rider_type', 'comment', 'gate', 'workout_type', 'quality_indicator',
        'ranking', 'ranking_group', 'first_seen_as_of', 'first_seen_member', 'first_seen_card_sha256']


def n(v):
    return v if v not in ('', None) else None


def extract(db: Path, deadline: float | None) -> dict:
    import protected_write_guard_v1 as _pwg      # Phase 2D: the staging databases in data/staging are protected too
    _pwg.assert_writable(db, action='Equibase workouts staging')
    if db.name in en.PROTECTED:
        raise PermissionError(db)
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.execute("UPDATE runs SET status='INTERRUPTED' WHERE status='RUNNING'")
    run = conn.execute('INSERT INTO runs(started_utc,status) VALUES(?,?)', (en.utcnow(), 'RUNNING')).lastrowid
    conn.commit()
    eq = sqlite3.connect(f'file:{en.EQUIBASE_DB.as_posix()}?mode=ro', uri=True)
    prod = {sha for (sha,) in eq.execute("SELECT archive_sha256 FROM equibase_archives WHERE kind='PPS'")}
    eq.close()
    archive = next((p for p in sorted(ed.INBOX.glob('*.zip')) if ed.file_sha256(p) in prod), None)
    if archive is None:
        raise SystemExit('PP archive matching production not found; refusing.')
    conn.execute('INSERT OR REPLACE INTO source_archives VALUES(?,?,?,?)',
                 (ed.file_sha256(archive), str(archive.relative_to(ROOT)).replace('\\', '/'), 1, en.utcnow()))
    conn.commit()
    done = {r[0] for r in conn.execute('SELECT label FROM pp_cards_done')}
    stats: Counter = Counter()
    complete = True
    for label, data in en.iter_xml(archive, order=lambda m: (en.pp_card_date(m) or '9999', m)):
        if label in done:
            stats['cards_already_done'] += 1
            continue
        if deadline is not None and time.time() >= deadline:
            complete = False
            break
        card_date = en.pp_card_date(label)
        try:
            root = ed.parse_xml(data, label)
            if not card_date:
                raise ValueError('no card date in file name')
        except Exception as exc:
            conn.execute('INSERT INTO refusals(member,reason) VALUES(?,?)', (label, str(exc)[:500]))
            conn.commit()
            stats['cards_refused'] += 1
            continue
        sha = ed.sha256(data)
        k = 0
        for st in root.iter('Starters'):
            reg = ed._t(st, 'Horse/RegistrationNumber')
            for w in st.findall('Workout'):
                if not reg:
                    stats['workout_without_registration'] += 1
                    continue
                try:
                    wd = ed._date(ed._t(w, 'Date'))
                except Exception:
                    stats['workout_bad_date'] += 1
                    continue
                if wd >= card_date:
                    stats['workout_future_refused'] += 1
                    continue
                timing = ed._t(w, 'Timing')
                row = [reg, ed._t(w, 'Track/TrackID').upper(), wd, ed._t(w, 'Distance/DistanceId'), timing,
                       'ZERO_NOT_RECORDED' if timing in en.ZERO_TIMES else 'RECORDED', n(ed._t(w, 'Track/Country')),
                       n(ed._t(w, 'Distance/DistanceUnit/Value')), n(ed._t(w, 'Distance/PublishedValue')),
                       n(ed._t(w, 'Distance/AboutDistanceIndicator')), n(ed._t(w, 'CourseType/CourseType/Value')),
                       n(ed._t(w, 'CourseType/CourseType/Description')), n(ed._t(w, 'CourseType/Surface/Value')),
                       n(ed._t(w, 'TrackCondition/Value')), n(ed._t(w, 'DogIndicator')),
                       n(ed._t(w, 'TypeOfRider/Value')), n(ed._t(w, 'Comment')), n(ed._t(w, 'GateIndicator')),
                       n(ed._t(w, 'TypeOfWorkout/Value')), n(ed._t(w, 'QualityIndicator')), n(ed._t(w, 'Ranking')),
                       n(ed._t(w, 'NumberInRankingGroup')), card_date, label, sha]
                cur = conn.execute(f'INSERT OR IGNORE INTO workouts({",".join(COLS)}) VALUES({",".join("?" * len(COLS))})',
                                   row)
                if cur.rowcount:
                    stats['workouts_new'] += 1
                else:
                    stats['workouts_duplicate_sighting'] += 1
                    conn.execute('UPDATE workouts SET sightings=sightings+1 WHERE registration_id=? AND work_track=? '
                                 'AND work_date=? AND distance_id=? AND timing_raw=?', row[:5])
                k += 1
        conn.execute('INSERT INTO pp_cards_done VALUES(?,?,?,?,?)', (label, card_date, run, k, en.utcnow()))
        conn.commit()
        stats['cards'] += 1
        if stats['cards'] % 500 == 0:
            print(f"  cards {stats['cards']}  workouts {stats['workouts_new']}", flush=True)
    conn.execute('UPDATE runs SET ended_utc=?,status=?,stats_json=? WHERE run_id=?',
                 (en.utcnow(), 'DONE' if complete else 'CHECKPOINTED', json.dumps(stats, sort_keys=True), run))
    conn.commit()
    conn.close()
    return dict(stats)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=str(STAGING_DB))
    sub = ap.add_subparsers(dest='cmd', required=True)
    x = sub.add_parser('extract')
    x.add_argument('--stop-at', type=float)
    a = ap.parse_args(argv)
    print(json.dumps(extract(Path(a.db), a.stop_at), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
