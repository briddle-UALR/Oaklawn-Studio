"""Local pre-race card import and published-field morning-line reports."""
from copy import deepcopy
from functools import lru_cache
from datetime import date, datetime, time, timedelta, timezone
import csv
from io import StringIO
import json
import re
from zoneinfo import ZoneInfo

import form_research as research
import race_day_analysis as analysis
from track_registry import track_name
from racing_form_features_v1 import _implied_odds, PROGRAM
import unified_import_v1 as imports

METHOD = 'published-morning-line-v1'
ADAPTERS = {'DRF_PP_PDF_TEXT': 'DRF PDF', 'EQUIBASE_PP_XML': 'Equibase XML'}
SOURCE_NOTICES = {'DRF PDF': 'Copyright Daily Racing Form LLC and Equibase Company LLC. All rights reserved.',
                  'Equibase XML': 'Equibase Company LLC. All rights reserved.'}
REDUCED_AUDIT_SHA = 'e1fb1e072298c2430c68a5e867247a07784fddf7442bd2f0ad5551b6c5a1948b'


def reduced_input_review(day, digest, base=research.BASE):
    """Display the pinned feature-only audit of the original sample bytes."""
    path = base / 'datasets/v215b_reduced_shared_form_dev_2023/manifest.json'
    try:
        audit = json.loads(research._checked_bytes(path, REDUCED_AUDIT_SHA))
        card = audit['pdf_feature_only'].get(day)
        if not card or card['sha256'] != digest:
            return None
        return [{'number': n, 'programs': r['programs'], 'outside': r['outside'],
                 'unsupported': any(arms['odds_free'] or arms['with_morning_line']
                                    for arms in r['unsupported_profiles'].values())}
                for n, r in card['races'].items()]
    except (OSError, ValueError, KeyError):
        return None


def _parse_source(data, name):
    return deepcopy(_parse_original(data, name))


@lru_cache(maxsize=3)
def _parse_original(data, name):
    if not data or len(data) > imports.MAX_UPLOAD_BYTES:
        raise research.Refused('Choose a supported pre-race racing form under 15 MB.')
    if name.lower().endswith('.pdf') and data.startswith(b'%PDF-'):
        import pymupdf
        import drf_paddock_pdf_v1 as drf
        from drf_pp_adapter_v1 import DrfError

        try:
            with pymupdf.open(stream=data, filetype='pdf') as pdf:
                if pdf.page_count and drf.matches(pdf[0]):
                    return imports._from_drf(drf.parse(pdf), 'pdf', [])
        except (pymupdf.FileDataError, DrfError) as exc:
            raise research.Refused('The positioned DRF PDF could not be read reliably.') from exc
        raise research.Refused('Use an original, positioned DRF pre-race text PDF.')
    if (name.lower().endswith('.xml') and not research.XML_DECLARATION.search(data)
            and bytes(1) not in data):
        root = research.eq.parse_xml(data, name)
        if root.tag == 'EntryRaceCard':
            if any(node.tag.casefold() in research.form.OUTCOME_TAGS
                   for parent in (root, *root.findall('Race'), *root.findall('Race/Starters')) for node in parent):
                raise research.Refused('Choose an original pre-race card without target-race outcomes.')
            return imports.detect_and_parse(data, name)
    raise research.Refused('Choose an original positioned DRF PDF or Equibase pre-race XML card.')


def upload(store, data, name):
    if not name.lower().endswith(('.pdf', '.xml')) or not data or len(data) > imports.MAX_UPLOAD_BYTES:
        raise research.Refused('Choose a supported pre-race racing form under 15 MB.')

    def parse(data, name, _progress):
        try:
            parsed = _parse_source(data, name)
        except research.Refused as exc:
            raise imports.ImportRefused(str(exc)) from exc
        if parsed['status'] != 'PREVIEWED' or parsed['adapter'] not in ADAPTERS:
            raise imports.ImportRefused('The source did not yield a supported pre-race card.')
        return parsed

    digest = research.eq.sha256(data)

    def existing():
        with store.reading() as conn:
            if conn is None:
                return None
            original = conn.execute('SELECT job_id FROM import_jobs WHERE file_sha256 = ? AND status = ? '
                                    'AND adapter IN (?, ?) ORDER BY job_id LIMIT 1',
                                    (digest, 'SAVED', *ADAPTERS)).fetchone()
        return store.job(original['job_id']) | {'race_day_duplicate': True} if original else None

    original = existing()
    if original:
        return original
    job = store.preview(data, name, parser=parse)
    if job['status'] == 'DUPLICATE':
        original = existing()
        if original:
            return original
        raise research.Refused('The prior upload is outside the race-day form contract.')
    if job['status'] != 'PREVIEWED':
        return job
    try:
        saved = store.save(job['job_id'])
    except (imports.ImportRefused, imports.ImportFailed):
        original = existing()
        if original:
            return original
        raise
    return store.job(saved['job_id']) | {'race_day_duplicate': saved['status'] == 'DUPLICATE'}


def source_bytes(store, job):
    source = store.source_file(job['job_id'])
    if not source or job['status'] not in ('PREVIEWED', 'SAVED', 'DUPLICATE') or job.get('job_kind') == 'CORRECTION':
        raise research.Refused('The original pre-race import is unavailable.')
    path, _ = source
    if path.stat().st_size > imports.MAX_UPLOAD_BYTES:
        raise research.Refused('The original file exceeds the import size limit.')
    return research._checked_bytes(path, job['file_sha256'])


def read_source(store, job_id):
    job = store.job(job_id)
    blob = source_bytes(store, job)
    return _parse_source(blob, job['original_name']), job, blob


def read_card(store, job_id):
    parsed, job, _ = read_source(store, job_id)
    return parsed, job


def _cutoff(parsed, *, scheduled_first_post=None):
    day = date.fromisoformat(parsed['race_date'])
    if parsed['track'] != 'OP':
        # An unverified track timezone cannot establish the day-of-card cutoff.
        return datetime.combine(day, time.min, timezone(timedelta(hours=14)))
    zone = ZoneInfo('America/Chicago')
    fallback = datetime.combine(day, scheduled_first_post or time.min, zone)
    posts = [fallback] if scheduled_first_post is not None else []
    for race in parsed['races']:
        printed = (race.get('post_time_raw') or '').strip()
        match = re.fullmatch(r'(1[0-2]|[1-9]):([0-5][0-9])\s*([AP]M)\s+CT', printed, re.I)
        if not match:
            if scheduled_first_post is None:
                return fallback
            continue
        hours = int(match[1]) % 12 + (12 if match[3].upper() == 'PM' else 0)
        posts.append(datetime.combine(day, time(hours, int(match[2])), zone))
    return min(posts, default=fallback)


def _market_race(race):
    number = race['race_number']
    rows = [{'program': (entry.get('program_number') or '').strip().upper(),
             'horse': (entry.get('horse_name') or '').strip(), 'odds': entry.get('morning_line') or '',
             'listed_status': entry.get('scratch_indicator') or ''}
            for entry in race['entries']]
    programs = [row['program'] for row in rows]
    roster_error = None
    if (len(rows) < 2 or not all(PROGRAM.fullmatch(key) for key in programs)
            or len(set(programs)) != len(programs)
            or any(not row['horse'] or row['horse'] == '(name not printed)' for row in rows)):
        roster_error = 'The published roster could not be established with unique programs and horse names.'
    reason = roster_error
    for row in rows:
        row['implied'] = _implied_odds(row['odds'])
    if not reason:
        missing = [row['program'] for row in rows if row['implied'] is None]
        if missing:
            reason = 'A usable morning line is missing for program ' + ', '.join(missing) + '.'
    if not reason:
        rows.sort(key=lambda row: (-row['implied'], research.program_key(row['program'])))
        total = sum(row['implied'] for row in rows)
        for rank, row in enumerate(rows, 1):
            row.update(rank=rank, probability=row['implied'] / total)
    return {'number': number, 'post': race.get('post_time_raw'), 'rows': rows, 'blocked': reason,
            'roster_error': roster_error}


def race_roster(parsed):
    if parsed['adapter'] == 'EQUIBASE_PP_XML' and parsed['completeness'] != 'COMPLETE':
        raise research.Refused('The XML does not establish a complete pre-race card.')
    races = [_market_race(race) for race in parsed['races']]
    numbers = [race['number'] for race in races]
    if not races or any(not isinstance(n, int) or n < 1 for n in numbers) or len(set(numbers)) != len(numbers):
        raise research.Refused('The card does not identify a unique race list.')
    return sorted(races, key=lambda race: race['number'])


def report(parsed, job, now=None):
    stamp = now or datetime.now(timezone.utc)
    cutoff = _cutoff(parsed)
    if stamp >= cutoff:
        raise research.Refused('This card is past its verified pre-race cutoff. A date-only card can be saved before race day.')
    raced = race_roster(parsed)
    inputs = [{'number': race['number'], 'rows': [
        {k: row[k] for k in ('program', 'horse', 'odds', 'listed_status')} for row in race['rows']]}
        for race in raced]
    return {'kind': 'morning_line_baseline', 'method': METHOD, 'evaluation_mode': 'prospective',
            'document_format': ADAPTERS[parsed['adapter']], 'track': parsed['track'], 'race_date': parsed['race_date'],
            'source_sha256': job['file_sha256'], 'input_sha256': research.digest_json(inputs),
            'created_utc': stamp.isoformat(), 'pre_race_cutoff': cutoff.isoformat(),
            'races': raced, 'source_name': job['original_name']}


class BaselineRecords(research.Records):
    def __init__(self, base=research.BASE):
        self.path = base / 'research_records' / 'v215_morning_line.sqlite3'

    def save(self, record):
        if not any(not race['blocked'] for race in record['races']):
            raise research.Refused('The card has no complete morning-line race to save.')
        return super().save(record)

    @staticmethod
    def _validated_record(record_id, payload):
        import json

        record = json.loads(payload)
        if (research.digest_json(record) != record_id or record.get('method') != METHOD
                or record.get('kind') != 'morning_line_baseline' or record.get('evaluation_mode') != 'prospective'
                or datetime.fromisoformat(record['created_utc']) >= datetime.fromisoformat(record['pre_race_cutoff'])):
            raise research.Refused('The saved baseline failed its integrity or pre-race check.')
        return record


def csv_report(record):
    def cell(value):
        # Preserve printed text while preventing formula interpretation in spreadsheet apps.
        return "'" + value if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')) else value

    buffer = StringIO()
    writer = csv.writer(buffer)
    if record['kind'] != 'morning_line_baseline':
        writer.writerow(['mode', 'model', 'track', 'date', 'race', 'program',
                         'model_probability', 'model_rank', 'top_1',
                         'top_2', 'top_3', 'contributing_features_raw_logit', 'missing_features', 'blocked_reason',
                         'race_status', 'race_analysis', 'model_version',
                         'card_sha256', 'race_input_sha256', 'model_sha256', 'feature_contract',
                         'authorization_sha256', 'provider_grant_sha256', 'generated_utc', 'source_notice', 'track_name'])
        for race in record['races']:
            for row in race['rows']:
                rank = row.get('rank')
                strongest = sorted(row.get('effects', ()), key=lambda item: -abs(item['logit_effect']))[:3]
                effects = '; '.join(f"{item['feature']} {item['logit_effect']:+.5f}" for item in strongest
                                    if item['logit_effect'])
                writer.writerow(map(cell, (
                    record['kind'], record['method'], record['track'], record['race_date'], race['number'],
                    row['program'],
                    row.get('probability'), rank, rank == 1 if rank else None, rank <= 2 if rank else None,
                    rank <= 3 if rank else None, effects, '; '.join(row.get('missing', ())), race['blocked'],
                    analysis.status(race), analysis.export_explanation(race) if rank == 1 else '',
                    record.get('model_version'),
                    record['source_sha256'], race.get('input_sha256'), record['model_sha256'], record['contract'],
                    record['authorization_sha256'], record.get('provider_grant_sha256'), record['created_utc'],
                    SOURCE_NOTICES.get(record['document_format']), track_name(record['track']))))
        return buffer.getvalue()
    writer.writerow(['method', 'track', 'date', 'race', 'program', 'horse', 'listed_status', 'morning_line',
                     'raw_implied_probability', 'baseline_probability', 'baseline_rank', 'blocked_reason',
                     'source_sha256', 'input_sha256', 'generated_utc', 'track_name'])
    for race in record['races']:
        for row in race['rows']:
            writer.writerow(map(cell, (METHOD, record['track'], record['race_date'], race['number'], row['program'],
                                        row['horse'], row['listed_status'], row['odds'], row['implied'],
                                        row.get('probability'), row.get('rank'), race['blocked'],
                                        record['source_sha256'], record['input_sha256'], record['created_utc'],
                                        track_name(record['track']))))
    return buffer.getvalue()
