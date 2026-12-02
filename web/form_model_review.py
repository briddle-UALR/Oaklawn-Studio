"""Read-only Studio compatibility and historical result intake. No model scoring."""
from collections import Counter, defaultdict
import json
import math
from pathlib import PurePosixPath
import sqlite3

import form_research as legacy
import racing_document_v1 as docs
import shared_racing_form_v1 as shared
from unified_import_v1 import _current_predicate

UNIVERSAL = 'v213f_shared_form_freeze'
UNIVERSAL_SHA = '36bdb806c96b25fda73c76d3f18c664402db0409b733ae8bc602b2eb7ecdc24e'
PDF_BLOCK = ('PDF scoring requires documented academic authorization, independent DRF outcome validation, '
             'a reviewed complete published roster, and approved handling of unsupported inputs.')
ADAPTERS = ('EQUIBASE_PP_XML', 'DRF_PP_PDF_TEXT')
MODELS = {'catboost_42': ('CatBoost 42', 'Equibase · Morning line'),
          'catboost_37': ('CatBoost 37', 'Equibase · Odds-free'),
          'catboost_24': ('CatBoost 24', 'Universal research candidate · Morning line'),
          'catboost_19': ('CatBoost 19', 'Universal research comparator · Odds-free')}
LABELS = {'last_printed_finish_score': 'Latest printed finish score',
          'printed_finish_trend_last3': 'Three-line finish trend',
          'workout_days_last30': 'Workout days in the last 30 days',
          'days_since_last_workout': 'Days since latest workout',
          'near_distance_mean_printed_finish_last5': 'Mean finish at similar distances'}
CORE = ('distance_furlongs', 'log_purse', 'horse_age', 'actual_weight', 'printed_field_size')


def model_review_supported(job, label):
    return (job.get('adapter') in ADAPTERS and job.get('status') in ('PREVIEWED', 'SAVED')
            and job.get('job_kind') != 'CORRECTION' and label == 'PRE_RACE_FORM')


def _json(path, digest):
    return json.loads(legacy._checked_bytes(path, digest))


def model_catalog(study):
    """Verify the local receipts behind the displayed feature lists and metrics."""
    sources, catalog, errors = {}, [], []
    configurations = (
        ('Equibase', lambda: study.manifest, 'v212cb_research', ('catboost_42', 'catboost_37')),
        ('Universal', lambda: _json(study.base / 'models' / UNIVERSAL / 'FROZEN.json', UNIVERSAL_SHA),
         'v213e_shared_form_research', ('catboost_24', 'catboost_19')),
    )
    for name, load, run, arms in configurations:
        try:
            meta = load()
            report = _json(study.base / 'experiments' / run / 'report.json', meta['research_report_sha256'])
            if name == 'Universal':
                if meta['feature_contract'] != shared.CONTRACT or meta['pdf_inference_enabled']:
                    raise legacy.Refused('Universal research contract differs from the approved freeze.')
                code = 'tools/shared_racing_form_v1.py'
                legacy._checked_bytes(legacy.ROOT / code, meta['code_and_contract_sha256'][code])
                directory = study.base / 'models' / UNIVERSAL
                audit = _json(directory / 'pdf_feature_audit.json', meta['files']['pdf_feature_audit.json'])
                for filename, digest in meta['files'].items():
                    if filename.endswith(('.cbm', '.json')) and filename != 'pdf_feature_audit.json':
                        path = directory / filename
                        legacy._check_large(path, digest, legacy._stamp(path))
                sources['audit'] = audit
            models = [{'code': arm, 'name': MODELS[arm][0], 'role': MODELS[arm][1],
                       'metrics': report['overall'][arm], 'columns': meta['features'][arm]} for arm in arms]
            catalog.extend(models)
            sources[name] = meta
        except (OSError, ValueError, KeyError):
            errors.append(f'{name} model evidence is unavailable or failed its integrity check.')
    return catalog, sources, errors


def _original(store, job):
    source = store.source_file(job['job_id'])
    if not source:
        raise legacy.Refused('The original import file is unavailable.')
    path, media = source
    media_types = (('application/pdf', 'pdf') if job['adapter'] == 'DRF_PP_PDF_TEXT'
                   else ('application/xml', 'text/xml', 'xml'))
    if (path.is_symlink() or path.stat().st_size > legacy.UPLOAD_LIMIT
            or media not in media_types):
        raise legacy.Refused('Use the original PDF or Equibase SIMD XML file for this review.')
    return legacy._checked_bytes(path, job['file_sha256'])


def _valid_line(row):
    value = row['morning_line_implied']
    return value is not None and 0 < value < 1


def _coverage(runners):
    counts = Counter(key for row in runners for key, value in row['features'].items() if value is None)
    return [{'label': LABELS.get(key, key.replace('_', ' ').capitalize()), 'count': num}
            for key, num in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _pdf_rows(card, audit, available):
    doc_audit = audit.get('documents', {}).get(card['race_date'], {})
    audited = doc_audit.get('sha256') == card['source_sha256']
    rows = []
    for number, runners in sorted(card['races'].items()):
        valid = all(row['features'][key] is not None and math.isfinite(row['features'][key])
                    for row in runners for key in CORE)
        complete_market = all(_valid_line(row['features']) for row in runners)
        key = f'{card["race_date"]}:{number}'
        profiles = audit.get('fold_missingness', {}).get('3', {}).get('catboost_19', {}) if audited else {}
        unsupported = profiles.get('per_race_unseen_signature_runners', {}).get(key, 0)
        patterns = {tuple(pattern) for pattern in profiles.get('sample_unseen_signatures', [])}
        evidence = [{'program': row['program_number'],
                     'fields': [LABELS.get(col, col.replace('_', ' ')) for col in shared.ODDS_FREE
                                if row['features'][col] is None]}
                    for row in runners
                    if tuple(col for col in shared.ODDS_FREE if row['features'][col] is None) in patterns] if unsupported else []
        candidate = (None if not (valid and available) or unsupported else
                     ('catboost_24' if complete_market else 'catboost_19'))
        reason = ('Required card or runner inputs are incomplete.' if not valid else
                  'This race has an unsupported joint missing-feature pattern.' if unsupported else
                  'Frozen universal model evidence is unavailable.' if not available else
                  'Morning line is usable for every published program.' if complete_market else
                  'Morning line is incomplete. The odds-free contract uses the entire published roster.')
        rows.append({'number': number, 'published': len(runners), 'candidate': candidate, 'reason': reason,
                     'missing': _coverage(runners), 'unsupported': evidence, 'eligible': False,
                     'audit_known': audited})
    rows.extend({'number': n, 'reason': reason, 'eligible': False} for n, reason in card['refused'].items())
    return sorted(rows, key=lambda row: row['number'])


def _legacy_card(blob, job, study):
    if bytes(1) in blob or legacy.XML_DECLARATION.search(blob):
        raise legacy.Refused('The XML encoding or declarations are outside the Equibase research contract.')
    card = legacy.form.extract_xml(blob, job['original_name'], 'with_morning_line')
    day, track = card['race_date'], card['track']
    rows = []
    artifact_state = {}
    archived_cards = {}
    for number, race in sorted(card['races'].items()):
        runners = race['runners']
        printed = {row['program_number']: row for row in runners}
        row = {'number': number, 'published': len(runners), 'eligible': False, 'missing': _coverage(runners)}
        try:
            fold = legacy._fold(day)
            _, member, digest, programs, identities = study.provenance(f'{track}:{day}:{number}')
            if digest != job['file_sha256']:
                raise legacy.Refused('The XML bytes do not match the verified pre-race archive receipt.')
            config_name = PurePosixPath(member.rsplit('!', 1)[-1]).name
            if config_name.casefold() != job['original_name'].casefold():
                if config_name not in archived_cards:
                    archived_cards[config_name] = legacy.form.extract_xml(blob, config_name, 'with_morning_line')
                if number not in archived_cards[config_name]['races']:
                    raise legacy.Refused('The archived XML does not contain a compatible race.')
            for arm in ('catboost_37', 'catboost_42'):
                if arm not in artifact_state:
                    stem = f'fold_{fold}_{arm}'
                    files = study.manifest['files']
                    try:
                        for ext in ('json', 'cbm'):
                            name = f'{stem}.{ext}'
                            legacy._checked_bytes(study.freeze / name, files[name])
                    except (OSError, ValueError, KeyError):
                        artifact_state[arm] = False
                    else:
                        artifact_state[arm] = True
            market = artifact_state['catboost_42']
            odds_free = 'catboost_37' if artifact_state['catboost_37'] else None
            row['printed_model'] = 'catboost_42' if market and all(_valid_line(p['features']) for p in runners) else odds_free
            try:
                legacy.require_starters(printed, programs, identities)
            except legacy.Refused as exc:
                row['starter_reason'] = str(exc)
            else:
                row['actual'] = len(programs)
                row['starter_model'] = ('catboost_42' if market and all(_valid_line(printed[p]['features'])
                                                                       for p in programs) else odds_free)
            row['eligible'] = bool(row.get('printed_model') or row.get('starter_model'))
            row['reason'] = ('Verified archive receipt and compatible Equibase inputs.' if row['eligible'] else
                             'No compatible Equibase artifact is available for this field.')
            if row.get('printed_model') == 'catboost_37' and market:
                row['reason'] += ' Published-field morning line is incomplete.'
        except (OSError, KeyError, sqlite3.Error, ValueError) as exc:
            row['reason'] = str(exc) if isinstance(exc, legacy.Refused) else 'Equibase provenance is unavailable.'
        rows.append(row)
    rows.extend({'number': n, 'reason': reason.replace('_', ' ').capitalize(), 'eligible': False}
                for n, reason in card['refused'].items())
    return card, sorted(rows, key=lambda row: row['number'])


def _result_status(card_entries, chart):
    if not chart:
        return {'status': 'Awaiting separate results'}
    jobs = {row['job_id'] for row in chart}
    result = {'jobs': sorted(jobs)}
    if len(jobs) != 1 or any(row['completeness'] != 'COMPLETE' for row in chart):
        return result | {'status': 'Incomplete or competing result documents'}
    starters = [row for row in chart if not docs._scratched(row)]
    programs = {docs._program_name(row)[0] for row in starters if docs._program_name(row)}
    match = docs.match_entries(card_entries, chart)
    unmatched = sum(not docs._scratched(row) for row in match['chart_only'])
    finishes = [docs._finish(row['finish_position']) for row in starters]
    if (len(starters) < 2 or len(programs) != len(starters) or None in finishes or finishes.count(1) != 1 or unmatched
            or any(str(p['card']['program_number']).upper() != str(p['result']['program_number']).upper()
                   for p in match['pairs'] if not docs._scratched(p['result']))):
        return result | {'status': 'Starter identity or finish requires review', 'unmatched': unmatched}
    return result | {'status': 'Matched for outcome review', 'starters': len(starters),
                     'unaccounted': len(match['card_only']),
                     'provisional': sum(p['how'] != 'registration ID' for p in match['pairs']
                                        if not docs._scratched(p['result']))}


def historical_results(store, job, card):
    """Prepare matching evidence only. No finishes become validation labels here."""
    with store.reading() as db:
        charts = defaultdict(list)
        if db is not None:
            for row in db.execute(f'''SELECT r.race_number, c.job_id, c.completeness, e.entry_id,
                       e.program_number, e.horse_name, e.registration_id, e.scratch_indicator, o.finish_position
                    FROM races r JOIN cards c ON c.card_id = r.card_id JOIN import_jobs j ON j.job_id = c.job_id
                    JOIN entries e ON e.race_id = r.race_id LEFT JOIN results o ON o.entry_id = e.entry_id
                    WHERE r.track = ? AND r.race_date = ? AND c.document_class = 'RESULT_CHART'
                      AND c.job_id != ? AND j.status = 'SAVED' AND {_current_predicate(db)}''',
                                  (card['track'], card['race_date'], job['job_id'])):
                charts[row['race_number']].append(dict(row))
    by_race = {race['race_number']: race['entries'] for race in (job.get('parsed') or {}).get('races', [])}
    results = {}
    for number, runners in card['races'].items():
        entries = by_race.get(number, [])
        if {entry['program_number'] for entry in entries} != {row['program_number'] for row in runners}:
            results[number] = {'status': 'Reviewed programs differ from the original PDF'}
        else:
            results[number] = _result_status([dict(entry, entry_id=i) for i, entry in enumerate(entries, 1)],
                                             charts[number])
    return results


def inspect(store, job, study=None):
    study = study or legacy.Research()
    models, sources, warnings = model_catalog(study)
    blob = _original(store, job)
    pdf = job['adapter'] == 'DRF_PP_PDF_TEXT'
    if pdf:
        card = shared.extract_pdf(blob, 'with_morning_line')
        rows = _pdf_rows(card, sources.get('audit', {}), 'Universal' in sources)
        results = historical_results(store, job, card)
    else:
        card, rows = _legacy_card(blob, job, study)
        results = {}
    return {'models': models, 'labels': {k: value[0] for k, value in MODELS.items()}, 'warnings': warnings,
            'track': card['track'], 'date': card['race_date'], 'rows': rows, 'pdf': pdf, 'results': results,
            'block': PDF_BLOCK if pdf else None}
