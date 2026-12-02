#!/usr/bin/env python3
"""Importer for Equibase's complimentary 2023 research dataset (result charts + past performances).

Equibase offers a free full calendar year (2023) of past performances and result charts "for
development, research and evaluation purposes" via a registration form on equibase.com
(handicappersdata.cfm). The user requests it in a browser and places the two delivered archives,
unopened, in automation/inbox/equibase_dataset/. Nothing here contacts Equibase.

Formats (from the dataset's own overview, confirmed against the real 2023 files):
  2023 Result Charts.zip  TRKyyyymmddtch.xml, one per card. Schema tchSchema.xsd:
                          CHART@RACE_DATE, CHART/TRACK/CODE, RACE@NUMBER, RACE/ENTRY (starters,
                          OFFICIAL_FIN, DH_DQ_FLAGS 'dh'/'dq'), RACE/SCRATCH (non-runners).
                          Entries carry no registration number or foaling year.
  2023 PPs.zip            SIMDyyyymmddTRK_CTR.zip (each holding one .xml; a few loose/duplicate
                          copies), schema simulcast.xsd: EntryRaceCard/Track, RaceDate,
                          NumberOfRaces, Race/Starters (Horse/RegistrationNumber, YearOfBirth,
                          Sex, PostPosition, ProgramNumber, morning-line Odds, PastPerformance,
                          Workout). This is the card as known BEFORE the races were run.

Archives are read in place (never extracted) with path, size, compression and DTD/entity checks.
Every stored row keeps its archive, member path and member SHA-256.

  Results (labels)   charts -> results-template rows -> racing_multitrack_v1.import_results
                     (its validation, duplicate/conflict rules and horse-identity rules), plus
                     equibase_race_details (pre-race conditions; outcome columns prefixed result_).
  Pre-race features  PP cards -> pp_cards, pp_starters (entry-time facts), pp_lines (each prior
                     race of a horse, stored once per horse+race with the earliest card it was seen
                     on; a line dated on/after its card date is refused) and pp_workouts. A later card
                     printing different values for that race (revised figures, a later DQ) is kept in
                     pp_line_versions with the card dates it was seen on; pp_lines keeps the first values.
                     Feature builders must use only pp_lines/pp_workouts dated BEFORE the target race, and a
                     pp_line_versions row only for target races on/after its first_seen_as_of.
  Identity           a chart entry takes registration number, foaling year and sex from the PP card
                     of the same race when program number and name agree (or the name is unique in
                     that race). Otherwise it stays unresolved: age is never turned into a year here.

Commands:
    python tools/equibase_dataset_v1.py inspect                  archive inventory + schema sample
    python tools/equibase_dataset_v1.py dry-run [--db PATH]      full parse into a TEMPORARY database
    python tools/equibase_dataset_v1.py import --commit --db PATH   (only after the user approves)
--all-breeds keeps Quarter Horse / Arabian / mixed races (default: Thoroughbred only).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'tools', ROOT / 'web'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import racing_multitrack_v1 as mt

INBOX = ROOT / 'automation' / 'inbox' / 'equibase_dataset'
WORK = ROOT / 'automation' / 'equibase_dataset'
TARGET_DB = ROOT / 'data' / 'equibase_2023.sqlite3'
MAX_XML_BYTES = 50 * 1024 * 1024
MAX_ZIP_MEMBERS = 20000
MAX_ZIP_RATIO = 200                  # uncompressed / compressed, per member
SOURCE_NAME = 'EQUIBASE_COMPLIMENTARY_DATASET'
PERMISSION = ('Equibase complimentary 2023 dataset requested by the user via equibase.com/handicappersdata.cfm; '
              'stated purpose: development, research and evaluation')
CHART_RE = re.compile(r'^([a-z0-9]{1,4}?)(\d{8})tch\.xml$', re.I)
PP_RE = re.compile(r'^SIMD(\d{8})([A-Z0-9]{1,4})_([A-Z]{2,3})(\.xml|\.zip|\.xml\.zip)$', re.I)

FEATURE_SQL = '''
CREATE TABLE IF NOT EXISTS equibase_archives (
    archive_sha256 TEXT PRIMARY KEY, file_name TEXT NOT NULL, kind TEXT NOT NULL, members INTEGER NOT NULL,
    recorded_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS equibase_race_details (
    race_key TEXT PRIMARY KEY, breed TEXT, card_id TEXT, race_type TEXT, purse TEXT, age_restrictions TEXT,
    distance_raw TEXT, distance_unit TEXT, about_distance TEXT, distance_furlongs REAL, course_id TEXT,
    course_desc TEXT, surface TEXT, post_time_raw TEXT, race_text TEXT,
    result_track_condition TEXT, result_weather TEXT, result_start_desc TEXT, result_fractions TEXT,
    result_win_time TEXT, result_pace_json TEXT, result_class_rating TEXT, result_footnotes TEXT,
    source_archive TEXT NOT NULL, source_member TEXT NOT NULL, source_sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pp_cards (
    card_key TEXT PRIMARY KEY, track_code TEXT NOT NULL, card_date TEXT NOT NULL, country TEXT,
    number_of_races INTEGER, races_in_file INTEGER NOT NULL, complete_indicator TEXT,
    source_archive TEXT NOT NULL, source_member TEXT NOT NULL, source_sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pp_races (
    race_key TEXT PRIMARY KEY, card_key TEXT NOT NULL REFERENCES pp_cards(card_key), race_date TEXT NOT NULL,
    race_number INTEGER NOT NULL, breed TEXT, course_type TEXT, surface TEXT, distance_id TEXT, distance_unit TEXT,
    distance_published TEXT, race_type TEXT, age_restriction TEXT, sex_restriction TEXT, conditions TEXT,
    purse_usd TEXT, max_claim_price TEXT, grade TEXT, race_name TEXT, number_of_runners TEXT, post_time_raw TEXT);
CREATE TABLE IF NOT EXISTS pp_starters (
    race_key TEXT NOT NULL REFERENCES pp_races(race_key), program_number TEXT NOT NULL, registration_id TEXT,
    horse_name TEXT NOT NULL, foaling_year INTEGER, foaling_area TEXT, sex TEXT, color TEXT, sire TEXT, dam TEXT,
    post_position TEXT, weight TEXT, equipment TEXT, medication TEXT, scratch_indicator TEXT, claim_price TEXT,
    morning_line_odds TEXT, apprentice_allowance TEXT, todays_class_rating TEXT, jockey_id TEXT, jockey TEXT,
    trainer_id TEXT, trainer TEXT, owner TEXT, summaries_json TEXT,
    PRIMARY KEY (race_key, program_number, horse_name));
CREATE TABLE IF NOT EXISTS pp_lines (
    registration_id TEXT NOT NULL, pp_track TEXT NOT NULL, pp_date TEXT NOT NULL, pp_race_number INTEGER NOT NULL,
    first_seen_as_of TEXT NOT NULL, horse_name TEXT, official_indicator TEXT, breed TEXT, race_type TEXT,
    course_type TEXT, surface TEXT, distance_id TEXT, distance_unit TEXT, track_condition TEXT,
    number_of_starters TEXT, purse_usd TEXT, max_claim_price TEXT, weight TEXT, odds_raw TEXT, favorite TEXT,
    post_position TEXT, program_number TEXT, official_finish TEXT, class_rating TEXT, pace_figure_1 TEXT,
    pace_figure_2 TEXT, pace_figure_3 TEXT, speed_figure TEXT, dead_heat TEXT, dq TEXT, claimed TEXT,
    jockey_id TEXT, trainer_id TEXT, equipment TEXT, medication TEXT, short_comment TEXT, detail_json TEXT,
    content_sha256 TEXT NOT NULL, sightings INTEGER NOT NULL DEFAULT 1, conflicts INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (registration_id, pp_track, pp_date, pp_race_number),
    CHECK (pp_date < first_seen_as_of));
CREATE TABLE IF NOT EXISTS pp_line_versions (
    registration_id TEXT NOT NULL, pp_track TEXT NOT NULL, pp_date TEXT NOT NULL, pp_race_number INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL, first_seen_as_of TEXT NOT NULL, last_seen_as_of TEXT NOT NULL,
    sightings INTEGER NOT NULL DEFAULT 1, first_source_member TEXT NOT NULL, line_json TEXT NOT NULL,
    PRIMARY KEY (registration_id, pp_track, pp_date, pp_race_number, content_sha256),
    CHECK (pp_date < first_seen_as_of AND first_seen_as_of <= last_seen_as_of));
CREATE TABLE IF NOT EXISTS pp_workouts (
    registration_id TEXT NOT NULL, work_track TEXT NOT NULL, work_date TEXT NOT NULL, distance_id TEXT NOT NULL,
    timing_raw TEXT NOT NULL, first_seen_as_of TEXT NOT NULL, course_type TEXT, track_condition TEXT,
    gate TEXT, workout_type TEXT, ranking TEXT, ranking_group TEXT,
    PRIMARY KEY (registration_id, work_track, work_date, distance_id, timing_raw),
    CHECK (work_date < first_seen_as_of));
'''


class DatasetRefused(ValueError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- archives (read in place)

def _check_member(info: zipfile.ZipInfo, label: str) -> str:
    parts = PurePosixPath(info.filename.replace('\\', '/')).parts
    if info.filename.startswith(('/', '\\')) or ':' in info.filename or any(x in ('..', '') for x in parts):
        raise DatasetRefused(f'{label}: unsafe path in ZIP: {info.filename!r}')
    if info.flag_bits & 0x1:
        raise DatasetRefused(f'{label}: encrypted member {info.filename!r}')
    if info.file_size > MAX_XML_BYTES or info.file_size > MAX_ZIP_RATIO * max(info.compress_size, 1):
        raise DatasetRefused(f'{label}: {info.filename!r} is too large or too highly compressed')
    return parts[-1]


def _os_metadata(name: str) -> bool:
    """macOS archive litter (__MACOSX/, ._name resource forks): not data, skipped."""
    return name.startswith('__MACOSX/') or PurePosixPath(name).name.startswith('._')


def _members(zf: zipfile.ZipFile, label: str) -> list[zipfile.ZipInfo]:
    infos = [i for i in zf.infolist() if not i.is_dir() and not _os_metadata(i.filename)]
    if len(infos) > MAX_ZIP_MEMBERS:
        raise DatasetRefused(f'{label}: more than {MAX_ZIP_MEMBERS} files')
    for i in infos:
        _check_member(i, label)
    return infos


def _read(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    with zf.open(info) as fh:
        blob = fh.read(MAX_XML_BYTES + 1)
    if len(blob) > MAX_XML_BYTES:
        raise DatasetRefused(f'{info.filename!r} is larger than declared')
    return blob


def parse_xml(data: bytes, label: str) -> ET.Element:
    """Parse XML bytes, refusing DTD/entity declarations (entity-expansion attacks)."""
    if b'<!DOCTYPE' in data[:4096].upper() or b'<!ENTITY' in data[:4096].upper():
        raise DatasetRefused(f'{label}: DOCTYPE/ENTITY declarations are not accepted')
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise DatasetRefused(f'{label}: not well-formed XML ({exc})')


def archive_kind(zf: zipfile.ZipFile) -> str:
    names = [PurePosixPath(i.filename).name for i in zf.infolist() if not i.is_dir() and not _os_metadata(i.filename)]
    if names and all(CHART_RE.match(n) for n in names):
        return 'CHARTS'
    if names and all(PP_RE.match(n) for n in names):
        return 'PPS'
    return 'UNKNOWN'


def archives(inbox: Path = INBOX) -> list[Path]:
    return sorted(p for p in inbox.glob('*.zip') if p.is_file())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- small XML helpers

def _t(el, path: str) -> str:
    if el is None:
        return ''
    v = el.findtext(path)
    return (v or '').strip()


def _date(text: str) -> str:
    """'2023-03-10', '2023-03-10+00:00' or '20230310' -> '2023-03-10' (anything else refused)."""
    m = re.fullmatch(r'(\d{4})-?(\d{2})-?(\d{2})(?:[+-]\d{2}:\d{2}|Z)?', (text or '').strip())
    if not m:
        raise DatasetRefused(f'unrecognised date {text!r}')
    return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date().isoformat()


def _person(el) -> str:
    if el is None:
        return ''
    first = _t(el, 'FIRST_NAME') or _t(el, 'FirstName')
    mid = _t(el, 'MIDDLE_NAME') or _t(el, 'MiddleName')
    last = _t(el, 'LAST_NAME') or _t(el, 'LastName')
    return ' '.join(x for x in (first, mid, last) if x)


def furlongs(raw: str, unit: str) -> float | None:
    """Equibase DISTANCE is in hundredths of the unit for F (600 = 6f); Y is yards. Others: unknown."""
    if not raw.strip().lstrip('-').isdigit():
        return None
    if unit == 'F':
        return round(int(raw) / 100, 4)
    if unit == 'Y':
        return round(int(raw) / 220, 4)
    return None


# ---------------------------------------------------------------- past performances (pre-race)

def parse_pp_card(data: bytes, member: str) -> dict:
    """One SIMD card -> card, races, starters, prior-race lines and workouts (all pre-race)."""
    root = parse_xml(data, member)
    if root.tag != 'EntryRaceCard':
        raise DatasetRefused(f'{member}: root <{root.tag}> is not EntryRaceCard')
    m = PP_RE.match(PurePosixPath(member).name)
    track, card_date = _t(root, 'Track/TrackID').upper(), _date(_t(root, 'RaceDate'))
    if not m or m.group(2).upper() != track or m.group(1) != card_date.replace('-', ''):
        raise DatasetRefused(f'{member}: file name does not match its track/date ({track} {card_date})')
    card = {'track': track, 'track_name': _t(root, 'Track/TrackName'), 'card_date': card_date,
            'country': _t(root, 'Track/Country'), 'number_of_races': _t(root, 'NumberOfRaces'),
            'complete': _t(root, 'CompleteIndicator'), 'races': [], 'starters': [], 'lines': [], 'workouts': [],
            'leaks': 0, 'lines_without_registration': 0}
    for race in root.findall('Race'):
        rn = _t(race, 'RaceNumber')
        card['races'].append({
            'race_number': rn, 'breed': _t(race, 'BreedType/Value'), 'course_type': _t(race, 'Course/CourseType/Value'),
            'surface': _t(race, 'Course/Surface/Value'), 'distance_id': _t(race, 'Distance/DistanceId'),
            'distance_unit': _t(race, 'Distance/DistanceUnit/Value'), 'distance_published': _t(race, 'Distance/PublishedValue'),
            'race_type': _t(race, 'RaceType/RaceType'), 'age_restriction': _t(race, 'AgeRestriction/Value'),
            'sex_restriction': _t(race, 'SexRestriction/Value'), 'conditions': _t(race, 'ConditionsOfRace'),
            'purse_usd': _t(race, 'PurseUSA'), 'max_claim_price': _t(race, 'MaximumClaimPrice'), 'grade': _t(race, 'Grade'),
            'race_name': _t(race, 'RaceName'), 'number_of_runners': _t(race, 'NumberOfRunners'), 'post_time_raw': _t(race, 'PostTime')})
        for st in race.findall('Starters'):
            horse = st.find('Horse')
            reg, name = _t(horse, 'RegistrationNumber'), _t(horse, 'HorseName')
            yob = _t(horse, 'YearOfBirth')
            card['starters'].append({
                'race_number': rn, 'program_number': _t(st, 'ProgramNumber'), 'registration_id': reg, 'horse_name': name,
                'foaling_year': int(yob) if yob.isdigit() else None, 'foaling_area': _t(horse, 'FoalingArea'),
                'sex': _t(horse, 'Sex/Value'), 'color': _t(horse, 'Color/Value'), 'sire': _t(horse, 'Sire/HorseName'),
                'dam': _t(horse, 'Dam/HorseName'), 'post_position': _t(st, 'PostPosition'), 'weight': _t(st, 'WeightCarried'),
                'equipment': _t(st, 'Equipment/Value'), 'medication': _t(st, 'Medication/Value'),
                'scratch_indicator': _t(st, 'ScratchIndicator/Value'), 'claim_price': _t(st, 'ClaimedPriceUSA'),
                'morning_line_odds': _t(st, 'Odds'), 'apprentice_allowance': _t(st, 'ApprenticeWeightAllowance'),
                'todays_class_rating': _t(st, 'TodaysHorseClassRating'), 'jockey_id': _t(st, 'Jockey/ExternalPartyId'),
                'jockey': _person(st.find('Jockey')), 'trainer_id': _t(st, 'Trainer/ExternalPartyId'),
                'trainer': _person(st.find('Trainer')), 'owner': _t(st, 'OwnerName'),
                'summaries_json': json.dumps([{c.tag: (c.findtext('Value') if len(c) else (c.text or '').strip()) for c in s}
                                              for s in st.findall('RaceSummary')], sort_keys=True)})
            for pp in st.findall('PastPerformance'):
                if not reg:
                    card['lines_without_registration'] += 1
                    continue
                pp_date = _date(_t(pp, 'RaceDate'))
                if pp_date >= card_date:          # would leak the future into a pre-race feature
                    card['leaks'] += 1
                    continue
                s = pp.find('Start')
                detail = {'points_of_call': [{c.tag: (c.text or '').strip() for c in poc} for poc in (s.findall('PointOfCall') if s is not None else [])],
                          'fractions': [{c.tag: (c.text or '').strip() for c in fr} for fr in pp.findall('Fractions')],
                          'company': [{c.tag: (c.text or '').strip() for c in cl} for cl in pp.findall('CompanyLine')],
                          'race_name': _t(pp, 'RaceName'), 'long_comment': _t(s, 'LongComment')}
                line = {'registration_id': reg, 'pp_track': _t(pp, 'Track/TrackID').upper(), 'pp_date': pp_date,
                        'pp_race_number': int(_t(pp, 'RaceNumber') or 0), 'horse_name': name,
                        'official_indicator': _t(pp, 'OfficialIndicator'), 'breed': _t(pp, 'BreedType'),
                        'race_type': _t(pp, 'RaceType/RaceType'), 'course_type': _t(pp, 'Course/CourseType/Value'),
                        'surface': _t(pp, 'Course/Surface/Value'), 'distance_id': _t(pp, 'Distance/DistanceId'),
                        'distance_unit': _t(pp, 'Distance/DistanceUnit/Value'), 'track_condition': _t(pp, 'TrackCondition/Value'),
                        'number_of_starters': _t(pp, 'NumberOfStarters'), 'purse_usd': _t(pp, 'PurseUSA'),
                        'max_claim_price': _t(pp, 'MaximumClaimingPrice'), 'weight': _t(s, 'WeightCarried'),
                        'odds_raw': _t(s, 'Odds'), 'favorite': _t(s, 'Favorite'), 'post_position': _t(s, 'PostPosition'),
                        'program_number': _t(s, 'ProgramNumber'), 'official_finish': _t(s, 'OfficialFinish'),
                        'class_rating': _t(s, 'ClassRating'), 'pace_figure_1': _t(s, 'PaceFigure1'),
                        'pace_figure_2': _t(s, 'PaceFigure2'), 'pace_figure_3': _t(s, 'PaceFigure3'),
                        'speed_figure': _t(s, 'SpeedFigure'), 'dead_heat': _t(s, 'DeadHeatFlag'), 'dq': _t(s, 'DQIndicator'),
                        'claimed': _t(s, 'ClaimedFlag'), 'jockey_id': _t(s, 'Jockey/ExternalPartyId'),
                        'trainer_id': _t(s, 'Trainer/ExternalPartyId'), 'equipment': _t(s, 'Equipment/Value'),
                        'medication': _t(s, 'Medication/Value'), 'short_comment': _t(s, 'ShortComment'),
                        'detail_json': json.dumps(detail, sort_keys=True)}
                line['content_sha256'] = sha256(json.dumps({k: v for k, v in line.items() if k != 'horse_name'}, sort_keys=True).encode())
                line['first_seen_as_of'] = card_date
                card['lines'].append(line)
            for w in st.findall('Workout'):
                if not reg:
                    continue
                wd = _date(_t(w, 'Date'))
                if wd >= card_date:
                    card['leaks'] += 1
                    continue
                card['workouts'].append({'registration_id': reg, 'work_track': _t(w, 'Track/TrackID').upper(), 'work_date': wd,
                                         'distance_id': _t(w, 'Distance/DistanceId'), 'timing_raw': _t(w, 'Timing'),
                                         'first_seen_as_of': card_date, 'course_type': _t(w, 'CourseType/CourseType/Value'),
                                         'track_condition': _t(w, 'TrackCondition/Value'), 'gate': _t(w, 'GateIndicator'),
                                         'workout_type': _t(w, 'TypeOfWorkout/Value'), 'ranking': _t(w, 'Ranking'),
                                         'ranking_group': _t(w, 'NumberInRankingGroup')})
    return card


def _pp_task(args) -> list[dict]:
    """Worker: one member of the PP archive (a nested ZIP or a loose XML) -> parsed cards."""
    archive, member = args
    out = []
    with zipfile.ZipFile(archive) as zf:
        info = zf.getinfo(member)
        blob = _read(zf, info)
    items = []
    if member.lower().endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(blob)) as inner:
            for i in _members(inner, member):
                if PurePosixPath(i.filename).suffix.lower() != '.xml':
                    raise DatasetRefused(f'{member}: unexpected member {i.filename!r}')
                items.append((f'{member}!{i.filename}', _read(inner, i)))
    else:
        items.append((member, blob))
    for label, data in items:
        try:
            card = parse_pp_card(data, PurePosixPath(label.split('!')[-1]).name)
            card.update(member=label, sha256=sha256(data), error='')
        except DatasetRefused as exc:
            card = {'member': label, 'sha256': sha256(data), 'error': str(exc)}
        out.append(card)
    return out


def iter_pp_cards(archive: Path, workers: int = 1):
    with zipfile.ZipFile(archive) as zf:
        members = [i.filename for i in _members(zf, archive.name)]
    # Oldest card first: a prior-race line keeps the values as FIRST published (figures are revised later).
    members.sort(key=lambda m: (PP_RE.match(PurePosixPath(m).name).group(1), m))
    tasks = [(str(archive), m) for m in members]
    if workers <= 1:
        for t in tasks:
            yield from _pp_task(t)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cards in pool.map(_pp_task, tasks, chunksize=8):
            yield from cards


# ---------------------------------------------------------------- result charts (labels)

def parse_chart(data: bytes, member: str) -> dict:
    root = parse_xml(data, member)
    if root.tag != 'CHART':
        raise DatasetRefused(f'{member}: root <{root.tag}> is not CHART')
    track, rdate = _t(root, 'TRACK/CODE').upper(), _date(root.get('RACE_DATE', ''))
    m = CHART_RE.match(PurePosixPath(member).name)
    if not m or m.group(1).upper() != track or m.group(2) != rdate.replace('-', ''):
        raise DatasetRefused(f'{member}: file name does not match its track/date ({track} {rdate})')
    races = []
    for race in root.findall('RACE'):
        unit = _t(race, 'DIST_UNIT')
        details = {'breed': _t(race, 'BREED'), 'card_id': _t(race, 'CARD_ID'), 'race_type': _t(race, 'TYPE'),
                   'purse': _t(race, 'PURSE'), 'age_restrictions': _t(race, 'AGE_RESTRICTIONS'),
                   'distance_raw': _t(race, 'DISTANCE'), 'distance_unit': unit, 'about_distance': _t(race, 'ABOUT_DIST_FLAG'),
                   'distance_furlongs': furlongs(_t(race, 'DISTANCE'), unit), 'course_id': _t(race, 'COURSE_ID'),
                   'course_desc': _t(race, 'COURSE_DESC'), 'surface': _t(race, 'SURFACE'), 'post_time_raw': _t(race, 'POST_TIME'),
                   'race_text': _t(race, 'RACE_TEXT'),
                   'result_track_condition': _t(race, 'TRK_COND'), 'result_weather': _t(race, 'WEATHER'),
                   'result_start_desc': _t(race, 'STRT_DESC'),
                   'result_fractions': ' '.join(_t(race, f'FRACTION_{i}') for i in range(1, 6)),
                   'result_win_time': _t(race, 'WIN_TIME'),
                   'result_pace_json': json.dumps({k: _t(race, k) for k in ('PACE_CALL1', 'PACE_CALL2', 'PACE_FINAL', 'PAR_TIME')}),
                   'result_class_rating': _t(race, 'CLASS_RATING'), 'result_footnotes': _t(race, 'FOOTNOTES')}
        entries = []
        for e in race.findall('ENTRY'):
            flags, name = _t(e, 'DH_DQ_FLAGS').lower(), _t(e, 'NAME')
            if flags and name.lower().startswith(flags + '-'):      # charts print 'dh-Name' / 'dq-Name' / 'dhdq-Name'
                name = name[len(flags) + 1:]
            entries.append({
                'horse': name, 'chart_name': _t(e, 'NAME'), 'runner_status': 'STARTER', 'finish_position': _t(e, 'OFFICIAL_FIN'),
                'dh_dq_raw': flags, 'dq_flag': '1' if 'dq' in flags else '0',
                'program_number': _t(e, 'PROGRAM_NUM'), 'post_position': _t(e, 'POST_POS'), 'jockey': _person(e.find('JOCKEY')),
                'jockey_key': _t(e, 'JOCKEY/KEY'), 'trainer': _person(e.find('TRAINER')), 'trainer_key': _t(e, 'TRAINER/KEY'),
                'odds': _t(e, 'DOLLAR_ODDS'), 'chart_sex': _t(e, 'SEX/CODE'), 'chart_age': _t(e, 'AGE'),
                'breed': _t(e, 'BREED'), 'weight': _t(e, 'WEIGHT'), 'meds': _t(e, 'MEDS'), 'equip': _t(e, 'EQUIP'),
                'claim_price': _t(e, 'CLAIM_PRICE'), 'start_position': _t(e, 'START_POSITION'),
                'points_of_call': json.dumps({p.get('WHICH', ''): [_t(p, 'POSITION'), _t(p, 'LENGTHS')] for p in e.findall('POINT_OF_CALL')}),
                'speed_rating': _t(e, 'SPEED_RATING'), 'owner': _t(e, 'OWNER'), 'comment': _t(e, 'COMMENT'),
                'win_payoff': _t(e, 'WIN_PAYOFF'), 'place_payoff': _t(e, 'PLACE_PAYOFF'), 'show_payoff': _t(e, 'SHOW_PAYOFF')})
        # dead_heat means tied at the OFFICIAL place: a 'dh' horse later disqualified is no longer tied.
        places = Counter(x['finish_position'] for x in entries)
        for x in entries:
            x['dead_heat'] = '1' if 'dh' in x['dh_dq_raw'] and places[x['finish_position']] > 1 else '0'
        for s in race.findall('SCRATCH'):
            entries.append({'horse': _t(s, 'NAME'), 'runner_status': 'NON_RUNNER', 'finish_position': '',
                            'breed': _t(s, 'BREED'), 'scratch_reason': _t(s, 'REASON')})
        races.append({'race_number': race.get('NUMBER', '').strip(), 'details': details, 'entries': entries})
    return {'track': track, 'track_name': _t(root, 'TRACK/NAME'), 'race_date': rdate, 'races': races}


# ---------------------------------------------------------------- identity from the PP card

def enrich_identity(entries: list[dict], pp_starters: list[dict]) -> Counter:
    """Copy registration id / foaling year / sex from the same race's PP card, never guessing."""
    out = Counter()
    by_key = defaultdict(list)
    for s in pp_starters:
        by_key[mt.name_key(s['horse_name'])].append(s)
    for e in entries:
        key = mt.name_key(e['horse'])
        cands = by_key.get(key, [])
        hit = [s for s in cands if s['program_number'] and s['program_number'] == e.get('program_number')]
        method = 'PP_PROGRAM_AND_NAME' if len(hit) == 1 else ''
        if not method and len(cands) == 1:
            hit, method = cands, 'PP_NAME_UNIQUE_IN_RACE'
        if method:
            s = hit[0]
            e.update(registration_id=s['registration_id'], foaling_year=s['foaling_year'] or '', sex=s['sex'],
                     identity_source=method)
        else:
            e.update(registration_id='', foaling_year='', sex='', identity_source='NO_PP_MATCH' if pp_starters else 'NO_PP_CARD')
        out[e['identity_source']] += 1
    return out


# ---------------------------------------------------------------- database

def ensure_tables(conn) -> None:
    mt.ensure_schema(conn)
    conn.executescript(FEATURE_SQL)


def _insert(conn, table: str, row: dict, verb: str = 'INSERT OR IGNORE') -> int:
    cols = list(row)
    return conn.execute(f'{verb} INTO {table} ({",".join(cols)}) VALUES ({",".join("?" * len(cols))})',
                        [row[c] for c in cols]).rowcount


def store_pp_card(conn, card: dict, archive: str, stats: Counter) -> None:
    """Insert one parsed PP card. Same card twice: identical -> skipped, different -> conflict."""
    track = mt.add_track(card['track'], card['track_name'])
    card_key = f'{track}:{card["card_date"]}'
    have = conn.execute('SELECT source_sha256 FROM pp_cards WHERE card_key=?', (card_key,)).fetchone()
    if have:
        stats['pp_duplicate_cards' if have[0] == card['sha256'] else 'pp_conflicting_cards'] += 1
        return
    nor = card['number_of_races']
    _insert(conn, 'pp_cards', {'card_key': card_key, 'track_code': track, 'card_date': card['card_date'], 'country': card['country'],
                               'number_of_races': int(nor) if nor.isdigit() else None, 'races_in_file': len(card['races']),
                               'complete_indicator': card['complete'], 'source_archive': archive,
                               'source_member': card['member'], 'source_sha256': card['sha256']}, 'INSERT')
    for r in card['races']:
        rk = mt.race_key(track, card['card_date'], r['race_number'])
        _insert(conn, 'pp_races', {'race_key': rk, 'card_key': card_key, 'race_date': card['card_date'],
                                   **{k: v for k, v in r.items()}, 'race_number': int(r['race_number'])})
    for s in card['starters']:
        rk = mt.race_key(track, card['card_date'], s['race_number'])
        stats['pp_starters'] += _insert(conn, 'pp_starters', {'race_key': rk, **{k: v for k, v in s.items() if k != 'race_number'}})
    for line in card['lines']:
        cols = list(line)
        conn.execute(f'INSERT INTO pp_lines ({",".join(cols)}) VALUES ({",".join("?" * len(cols))}) '
                     'ON CONFLICT(registration_id, pp_track, pp_date, pp_race_number) DO UPDATE SET '
                     'sightings = sightings + 1, first_seen_as_of = MIN(first_seen_as_of, excluded.first_seen_as_of), '
                     'conflicts = conflicts + (content_sha256 <> excluded.content_sha256)', [line[c] for c in cols])
        # A later card printing different values for the same prior race (revised figures, a later DQ, ...) is a
        # newer snapshot: kept verbatim with when/where it was seen; pp_lines keeps the first-published values.
        if conn.execute('SELECT content_sha256 <> ? FROM pp_lines WHERE registration_id=? AND pp_track=? AND pp_date=? AND pp_race_number=?',
                        (line['content_sha256'], line['registration_id'], line['pp_track'], line['pp_date'], line['pp_race_number'])).fetchone()[0]:
            conn.execute('INSERT INTO pp_line_versions VALUES (?,?,?,?,?,?,?,1,?,?) '
                         'ON CONFLICT DO UPDATE SET sightings = sightings + 1, '
                         'first_seen_as_of = MIN(first_seen_as_of, excluded.first_seen_as_of), '
                         'last_seen_as_of = MAX(last_seen_as_of, excluded.last_seen_as_of)',
                         (line['registration_id'], line['pp_track'], line['pp_date'], line['pp_race_number'], line['content_sha256'],
                          card['card_date'], card['card_date'], card['member'],
                          json.dumps({k: v for k, v in line.items() if k != 'first_seen_as_of'}, sort_keys=True)))
    for w in card['workouts']:
        cols = list(w)
        conn.execute(f'INSERT INTO pp_workouts ({",".join(cols)}) VALUES ({",".join("?" * len(cols))}) '
                     'ON CONFLICT(registration_id, work_track, work_date, distance_id, timing_raw) DO UPDATE SET first_seen_as_of = MIN(first_seen_as_of, excluded.first_seen_as_of)',
                     [w[c] for c in cols])
    stats['pp_cards'] += 1
    stats['pp_lines_seen'] += len(card['lines'])
    stats['pp_workouts_seen'] += len(card['workouts'])
    stats['pp_future_dated_refused'] += card['leaks']
    stats['pp_lines_without_registration'] += card['lines_without_registration']


def pp_starters_for(conn, rk: str) -> list[dict]:
    cols = ('program_number', 'registration_id', 'horse_name', 'foaling_year', 'sex')
    return [dict(zip(cols, r)) for r in conn.execute(f'SELECT {",".join(cols)} FROM pp_starters WHERE race_key=?', (rk,))]


RESULT_COLUMNS = ['race_date', 'track', 'race_number', 'horse', 'program_number', 'post_position', 'runner_status',
                  'finish_position', 'is_winner', 'dead_heat', 'jockey', 'trainer', 'odds', 'distance_furlongs', 'surface',
                  'registration_id', 'foaling_year', 'sex', 'source_name', 'source_url', 'permission_note',
                  'source_archive', 'source_file', 'source_sha256', 'identity_source', 'dq_flag', 'breed', 'chart_age',
                  'chart_sex', 'weight', 'meds', 'equip', 'claim_price', 'start_position', 'points_of_call', 'speed_rating',
                  'jockey_key', 'trainer_key', 'owner', 'comment', 'win_payoff', 'place_payoff', 'show_payoff', 'scratch_reason',
                  'dh_dq_raw', 'chart_name']


def import_chart(conn, chart: dict, *, member: str, member_sha: str, archive: str, store: Path, root: Path,
                 all_breeds: bool, stats: Counter, failures: list) -> None:
    """Validate each race on its own, then import the card's valid races in one call (one stored CSV)."""
    track = mt.add_track(chart['track'], chart['track_name'])
    rows, details = [], {}
    for race in chart['races']:
        rk = mt.race_key(track, chart['race_date'], race['race_number'])
        breed = race['details']['breed']
        if breed != 'TB' and not all_breeds:
            stats[f'skipped_breed_{breed or "blank"}'] += 1
            continue
        ids = enrich_identity(race['entries'], pp_starters_for(conn, rk))
        stats.update({f'identity_{k}': v for k, v in ids.items()})
        race_rows = []
        for e in race['entries']:
            starter = e['runner_status'] == 'STARTER'
            race_rows.append({**e, 'race_date': chart['race_date'], 'track': track, 'race_number': race['race_number'],
                              'is_winner': '1' if starter and e['finish_position'] == '1' else '0' if starter else '',
                              'dead_heat': e.get('dead_heat', '') if starter else '',
                              'distance_furlongs': race['details']['distance_furlongs'] or '',
                              'surface': race['details']['course_desc'], 'source_name': SOURCE_NAME, 'source_url': '',
                              'permission_note': PERMISSION, 'source_archive': archive, 'source_file': member,
                              'source_sha256': member_sha})
        try:
            mt.validate_results([{k: str(v) for k, v in r.items()} for r in race_rows])
        except mt.ImportRefused as exc:
            failures.append({'race_key': rk, 'reason': str(exc), 'source_file': member})
            stats['races_failed_validation'] += 1
            continue
        rows += race_rows
        details[rk] = race['details']
    if not rows:
        return
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=RESULT_COLUMNS, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    report = mt.import_results(conn, out.getvalue().encode('utf-8'), member, store=store, root=root)
    stats['races_new'] += len(report['new_races'])
    stats['races_duplicate'] += len(report['duplicates'])
    stats['races_conflict'] += len(report['conflicts'])
    for c in report['conflicts']:
        failures.append({'race_key': c.split(': ')[0], 'reason': c, 'source_file': member})
    for rk in report['new_races']:
        _insert(conn, 'equibase_race_details', {'race_key': rk, **details[rk], 'source_archive': archive,
                                                'source_member': member, 'source_sha256': member_sha}, 'INSERT')


def run(conn, *, inbox: Path = INBOX, store: Path, root: Path, workers: int = 1, all_breeds: bool = False,
        limit: int | None = None, progress=print) -> dict:
    """Load both archives into conn (caller decides commit vs throw-away). PPs first: identity source."""
    ensure_tables(conn)
    stats, failures, refused = Counter(), [], []
    found = {}
    for path in archives(inbox):
        with zipfile.ZipFile(path) as zf:
            kind = archive_kind(zf)
            n = len(_members(zf, path.name))
        if kind == 'UNKNOWN' or kind in found:
            with zipfile.ZipFile(path) as zf:
                odd = [i.filename for i in zf.infolist() if not i.is_dir() and not _os_metadata(i.filename)
                       and not (CHART_RE.match(PurePosixPath(i.filename).name) or PP_RE.match(PurePosixPath(i.filename).name))]
            raise DatasetRefused(f'{path.name}: not recognised as one chart or PP archive (kind {kind}; '
                                 f'unexpected names e.g. {odd[:3]})')
        found[kind] = path
        _insert(conn, 'equibase_archives', {'archive_sha256': file_sha256(path), 'file_name': path.name, 'kind': kind,
                                            'members': n, 'recorded_utc': now()})
    if 'CHARTS' not in found:
        raise DatasetRefused('no result-chart archive (TRKyyyymmddtch.xml members) found in ' + str(inbox))
    if 'PPS' in found:
        progress(f'[PP] reading {found["PPS"].name} ...')
        for i, card in enumerate(iter_pp_cards(found['PPS'], workers)):
            if card['error']:
                refused.append({'member': card['member'], 'reason': card['error']})
                continue
            store_pp_card(conn, card, found['PPS'].name, stats)
            if i % 500 == 0:
                progress(f'[PP] {i} cards')
    else:
        refused.append({'member': '(none)', 'reason': 'no PP archive: every chart entry will be identity-unresolved'})
    progress(f'[CHARTS] reading {found["CHARTS"].name} ...')
    with zipfile.ZipFile(found['CHARTS']) as zf:
        members = sorted(_members(zf, found['CHARTS'].name), key=lambda i: (CHART_RE.match(PurePosixPath(i.filename).name).group(2), i.filename))
        members = members[:limit] if limit else members
        for i, info in enumerate(members):
            data = _read(zf, info)
            try:
                chart = parse_chart(data, info.filename)
            except DatasetRefused as exc:
                refused.append({'member': info.filename, 'reason': str(exc)})
                continue
            stats['chart_files'] += 1
            stats['chart_races'] += len(chart['races'])
            conn.execute('SAVEPOINT chart_file')
            try:
                import_chart(conn, chart, member=info.filename, member_sha=sha256(data), archive=found['CHARTS'].name,
                             store=store, root=root, all_breeds=all_breeds, stats=stats, failures=failures)
                conn.execute('RELEASE chart_file')
            except (DatasetRefused, mt.ImportRefused, ValueError) as exc:
                conn.execute('ROLLBACK TO chart_file')
                conn.execute('RELEASE chart_file')
                refused.append({'member': info.filename, 'reason': str(exc)[:300]})
            if i % 500 == 0:
                progress(f'[CHARTS] {i}/{len(members)} files')
    return {'stats': dict(stats), 'failures': failures, 'refused': refused, 'archives': {k: v.name for k, v in found.items()}}


# ---------------------------------------------------------------- reports

FOCUS_TRACKS = ['OP', 'CD', 'KEE', 'FG', 'RP', 'LS', 'HOU', 'LAD', 'DED', 'EVD', 'TP', 'ELP', 'KD', 'PRM', 'CBY', 'HAW', 'IND']


def coverage(conn) -> dict:
    q = lambda sql, *a: conn.execute(sql, a).fetchall()
    per_track = {t: {'dates': d, 'races': r, 'starters': s, 'non_runners': n, 'first': f, 'last': l}
                 for t, d, r, s, n, f, l in q('''SELECT r.track_code, COUNT(DISTINCT r.race_date), COUNT(DISTINCT r.race_key),
                     SUM(e.runner_status='STARTER'), SUM(e.runner_status='NON_RUNNER'), MIN(r.race_date), MAX(r.race_date)
                     FROM results_races r JOIN results_entries e ON e.race_key=r.race_key GROUP BY r.track_code''')}
    links = dict(q("SELECT status, COUNT(*) FROM horse_entry_links WHERE source_table='results_entries' GROUP BY status"))
    methods = dict(q("SELECT method, COUNT(*) FROM horse_entry_links WHERE source_table='results_entries' GROUP BY method"))
    op_dates = q('''SELECT r.race_date, COUNT(*), c.number_of_races FROM results_races r
                    LEFT JOIN pp_cards c ON c.card_key = r.track_code || ':' || r.race_date
                    WHERE r.track_code='OP' GROUP BY r.race_date ORDER BY r.race_date''')
    return {
        'totals': dict(zip(('races', 'dates', 'tracks'), q('SELECT COUNT(*), COUNT(DISTINCT race_date), COUNT(DISTINCT track_code) FROM results_races')[0])),
        'entries': dict(q('SELECT runner_status, COUNT(*) FROM results_entries GROUP BY runner_status')),
        'horses': q('SELECT COUNT(*), SUM(registration_id IS NOT NULL) FROM horses')[0],
        'identity_links': links, 'identity_methods': methods,
        'per_track': per_track,
        'oaklawn_dates': [{'date': d, 'races': n, 'pp_card_race_count': c} for d, n, c in op_dates],
        'pp': dict(zip(('cards', 'races', 'starters'), q('SELECT (SELECT COUNT(*) FROM pp_cards), (SELECT COUNT(*) FROM pp_races), (SELECT COUNT(*) FROM pp_starters)')[0])),
        'pp_lines': dict(zip(('unique_lines', 'sightings', 'with_conflicts', 'before_2023', 'horses'),
                             q("SELECT COUNT(*), SUM(sightings), SUM(conflicts>0), SUM(pp_date<'2023-01-01'), COUNT(DISTINCT registration_id) FROM pp_lines")[0])),
        'pp_line_versions': dict(zip(('later_versions', 'lines'), q('SELECT COUNT(*), COUNT(DISTINCT registration_id || pp_track || pp_date || pp_race_number) '
                                                                    'FROM pp_line_versions')[0])),
        'pp_workouts': q('SELECT COUNT(*) FROM pp_workouts')[0][0],
        'leak_check_violations': q('SELECT (SELECT COUNT(*) FROM pp_lines WHERE pp_date >= first_seen_as_of) + '
                                   '(SELECT COUNT(*) FROM pp_line_versions WHERE pp_date >= first_seen_as_of) + '
                                   '(SELECT COUNT(*) FROM pp_workouts WHERE work_date >= first_seen_as_of)')[0][0],
    }


def write_report(result: dict, cov: dict, work: Path, title: str) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    data = {'created_utc': now(), **result, 'coverage': cov}
    data['failures_by_reason'] = dict(Counter(re.sub(r'^[A-Z0-9]+:\d{4}-\d{2}-\d{2}:\d+: ', '', f['reason'])[:90]
                                              for f in result['failures']).most_common(30))
    (work / 'dry_run_report.json').write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    with (work / 'dry_run_failures.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['race_key', 'reason', 'source_file'])
        w.writeheader()
        w.writerows(result['failures'])
    s, t = result['stats'], cov['totals']
    lines = [f'# {title} ({data["created_utc"]})', '',
             f'- Races importable: **{t["races"]}** on {t["dates"]} dates at {t["tracks"]} tracks',
             f'- Entries: {cov["entries"]}', f'- Horses created: {cov["horses"][0]} ({cov["horses"][1]} with registration id)',
             f'- Identity links: {cov["identity_links"]}', f'- Identity methods: {cov["identity_methods"]}',
             f'- Races failing validation: {s.get("races_failed_validation", 0)}; skipped non-TB: '
             + str({k: v for k, v in s.items() if k.startswith("skipped_breed")}),
             f'- PP: {cov["pp"]}; lines {cov["pp_lines"]}; later versions {cov["pp_line_versions"]}; workouts {cov["pp_workouts"]}; future-dated refused '
             f'{s.get("pp_future_dated_refused", 0)}; leak-check violations {cov["leak_check_violations"]}',
             f'- Refused files: {len(result["refused"])}', '', '## Focus tracks', '', '| track | dates | races | starters | non-runners | first | last |', '|---|---|---|---|---|---|---|']
    for code in FOCUS_TRACKS:
        p = cov['per_track'].get(code)
        if p:
            lines.append(f'| {code} | {p["dates"]} | {p["races"]} | {p["starters"]} | {p["non_runners"]} | {p["first"]} | {p["last"]} |')
    lines += ['', '## Validation failures (top reasons)', ''] + [f'- {n} x {r}' for r, n in data['failures_by_reason'].items()]
    (work / 'dry_run_report.md').write_text('\n'.join(lines), encoding='utf-8')
    return work / 'dry_run_report.md'


def inspect(inbox: Path = INBOX, work: Path = WORK, sample: int = 5) -> dict:
    """Archive inventory from the ZIP directories only, plus element paths of a few real files."""
    out = {'created_utc': now(), 'archives': [], 'schema_samples': {}}
    for path in archives(inbox):
        with zipfile.ZipFile(path) as zf:
            infos = _members(zf, path.name)
            kind = archive_kind(zf)
            names = [PurePosixPath(i.filename).name for i in infos]
            rx = CHART_RE if kind == 'CHARTS' else PP_RE
            keys = Counter()
            for n in names:
                m = rx.match(n)
                if m:
                    keys[(m.group(1).upper(), m.group(2)) if kind == 'CHARTS' else (m.group(2).upper(), m.group(1))] += 1
            out['archives'].append({'file': path.name, 'kind': kind, 'members': len(infos),
                                    'uncompressed_bytes': sum(i.file_size for i in infos),
                                    'cards': len(keys), 'tracks': len({k[0] for k in keys}), 'dates': len({k[1] for k in keys}),
                                    'repeated_cards': sum(1 for v in keys.values() if v > 1),
                                    'oaklawn_cards': sorted(k[1] for k in keys if k[0] == 'OP')})
            paths = Counter()
            for info in infos[:sample]:
                blob = _read(zf, info)
                if info.filename.lower().endswith('.zip'):
                    with zipfile.ZipFile(io.BytesIO(blob)) as inner:
                        blob = _read(inner, _members(inner, info.filename)[0])
                def walk(el, p):
                    p = f'{p}/{el.tag}'
                    paths[p] += 1
                    for a in el.attrib:
                        if not a.startswith('{'):
                            paths[f'{p}@{a}'] += 1
                    for c in el:
                        walk(c, p)
                walk(parse_xml(blob, info.filename), '')
            out['schema_samples'][kind] = sorted(paths)
    work.mkdir(parents=True, exist_ok=True)
    (work / 'archive_inventory.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['inspect', 'dry-run', 'import'])
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--db', help=f'target database for import (default {TARGET_DB.relative_to(ROOT)}); dry-run copies it if it exists')
    ap.add_argument('--tmp', help='folder for the dry-run database (default: a new temporary folder, kept for review)')
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument('--all-breeds', action='store_true')
    ap.add_argument('--limit', type=int, help='only the first N chart files (testing)')
    a = ap.parse_args(argv)
    target = Path(a.db) if a.db else TARGET_DB
    try:
        if a.command == 'inspect':
            r = inspect(INBOX, WORK)
            print(json.dumps({x['file']: {k: v for k, v in x.items() if k != 'oaklawn_cards'} for x in r['archives']}, indent=2))
            print('[WROTE]', WORK / 'archive_inventory.json')
            return 0
        if a.command == 'import' and not a.commit:
            ap.error('import writes to the target database: add --commit (only after the dry run was approved), or use dry-run')
        if a.command == 'dry-run':
            tmp = Path(a.tmp) if a.tmp else Path(tempfile.mkdtemp(prefix='equibase_dry_run_'))
            tmp.mkdir(parents=True, exist_ok=True)
            db = tmp / 'dry_run.sqlite3'
            if db.exists():
                db.unlink()
            if target.is_file():
                with closing(sqlite3.connect(target.resolve().as_uri() + '?mode=ro', uri=True)) as s, closing(sqlite3.connect(db)) as d:
                    s.backup(d)
            with closing(sqlite3.connect(db)) as conn:
                conn.execute('PRAGMA journal_mode=WAL')
                result = run(conn, inbox=INBOX, store=tmp / 'sources', root=tmp, workers=a.workers, all_breeds=a.all_breeds, limit=a.limit)
                conn.commit()
                cov = coverage(conn)
                ok = conn.execute('PRAGMA integrity_check').fetchone()[0]
            report = write_report(result, cov, WORK, f'Equibase 2023 DRY RUN (temporary database {db}; integrity {ok})')
            print(report.read_text(encoding='utf-8'))
            print('[DRY RUN] nothing was written to', target)
            return 0
        import protected_write_guard_v1 as _pwg   # Phase 2D: never re-import into (or create) a protected database
        message = _pwg.refusal('Equibase dataset import (--commit)', target)
        if message:
            print('refused:', message)
            return 2
        from verification_data import writer
        if not target.exists():
            sqlite3.connect(target).close()
        with writer('equibase_dataset_import', db=target, backups=ROOT / 'backups' / 'equibase_dataset') as conn:
            result = run(conn, inbox=INBOX, store=target.parent / f'{target.stem}_sources', root=ROOT, workers=a.workers, all_breeds=a.all_breeds,
                         limit=a.limit)
            cov = coverage(conn)
        print(write_report(result, cov, WORK, f'Equibase 2023 IMPORT into {target}').read_text(encoding='utf-8'))
    except DatasetRefused as exc:
        print('[STOPPED]', exc)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
