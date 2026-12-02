"""OaklawnTabNet local Flask dashboard (no Streamlit imports).

Launch from the project root: python web/app.py
Binds to loopback only. Uses the existing scraper/database/model modules in place.
"""
from __future__ import annotations

import csv
import json
from urllib.parse import parse_qs, urlsplit
from contextlib import closing
import os
import secrets
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from flask import (Flask, abort, flash, make_response, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename
from track_registry import track_codes, track_label, track_suggestions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models'))
sys.path.insert(0, str(ROOT / 'tools'))

from data_access import (ALL_SOURCES, ALL_SOURCES_LABEL, DEFAULT_SOURCE,
                         SOURCES, available_outputs, export_csv, historical_counts,
                         query_all_sources, query_results)

def _secret():
    secret_file = ROOT / 'data' / '.flask_dashboard_secret'
    if secret_file.exists():
        return secret_file.read_text(encoding='utf-8').strip()
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    new_secret = secrets.token_urlsafe(48)
    try:
        with secret_file.open('x', encoding='utf-8') as f:
            f.write(new_secret)
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        return new_secret
    except FileExistsError:
        return secret_file.read_text(encoding='utf-8').strip()


app = Flask(__name__, template_folder=str(HERE / 'templates'), static_folder=str(HERE / 'static'))
app.secret_key = _secret()
app.config.update(MAX_CONTENT_LENGTH=18 * 1024 * 1024,
                  SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax')
app.add_template_filter(track_label, 'track_label')
app.add_template_global(track_suggestions)


BATCH_UPLOAD_LIMIT = 250 * 1024 * 1024


@app.before_request
def protect_forms():
    # Batch chart uploads may exceed the app-wide limit; set before the form is parsed below.
    if request.endpoint == 'verification_batch':
        request.max_content_length = BATCH_UPLOAD_LIMIT
    if '_csrf' not in session:
        session['_csrf'] = secrets.token_urlsafe(32)
    if request.method in {'POST','PUT','PATCH','DELETE'}:
        submitted = request.form.get('_csrf', '')
        if not secrets.compare_digest(str(session['_csrf']), submitted):
            abort(400, description='Security token missing or expired. Refresh the page and retry.')


@app.context_processor
def common_vars():
    return {'csrf_token': session.get('_csrf', ''), 'app_title': 'Oaklawn Studio', 'today': date.today()}


@app.template_filter('printed_speed')
def printed_speed(line):
    value = line['speed_figure']
    if value != 0:
        return value
    try:
        detail = json.loads(line.get('detail_json') or '{}')
    except (TypeError, ValueError):
        return value
    return '−0' if isinstance(detail, dict) and detail.get('beyer_printed') in ('-0', '−0') else value


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_):
    if request.endpoint == 'racing_form_predictions':
        flash('The upload is too large. Choose an original Equibase SIMD XML card under 17 MB.', 'error')
        return redirect(url_for('racing_form_predictions'))
    if request.path.startswith('/verification'):
        flash(f'Upload exceeds the {BATCH_UPLOAD_LIMIT // 2**20} MB batch limit. Split it into smaller ZIPs.', 'error')
        return redirect(url_for('verification', tab=_referrer_tab() or None))
    flash('Upload exceeds the 18 MB limit.', 'error')
    return redirect(url_for('collector'))


@app.get('/')
def dashboard():
    import form_research as research
    import prospective_form as experiment
    import race_day as daily
    import unified_import_v1 as imports
    from inference_status import upcoming_models
    from prediction_history import evaluate_prospective

    store = imports.ImportStore()
    race_day, recent, reports, evaluations = None, [], [], []
    counts = {'forms': None, 'reports': None, 'evaluated': None}
    try:
        with store.reading() as db:
            counts['forms'] = 0
            if db is not None:
                counts['forms'] = db.execute("""SELECT COUNT(*) FROM cards
                    JOIN import_jobs USING(job_id) WHERE cards.document_class = 'PRE_RACE_CARD'
                    AND import_jobs.status = 'SAVED' AND import_jobs.adapter IS NOT NULL""").fetchone()[0]
                race_day = db.execute("""SELECT c.job_id, c.track, c.race_date, COUNT(DISTINCT r.race_id) AS races,
                           COUNT(e.entry_id) AS horses
                    FROM cards c JOIN import_jobs j ON j.job_id = c.job_id JOIN races r USING(card_id)
                    LEFT JOIN entries e USING(race_id)
                    WHERE c.race_date >= ? AND c.document_class = 'PRE_RACE_CARD'
                      AND j.status = 'SAVED' AND j.adapter IN ('DRF_PP_PDF_TEXT', 'EQUIBASE_PP_XML')
                    GROUP BY c.card_id ORDER BY c.race_date, c.track, c.job_id DESC LIMIT 1""", (date.today().isoformat(),)).fetchone()
        recent = [job for job in store.jobs(15) if job["status"] == "SAVED"][:3]
    except (OSError, sqlite3.Error, imports.ImportRefused):
        app.logger.exception('Overview import data unavailable')

    readiness = upcoming_models()
    validation, _ = _research(lambda _m: experiment.saved_validation())
    prospective = []
    try:
        prospective = [x for x in experiment.Records().history() if x['record']]
        retrospective = [x for x in research.Records().history() if x['record']]
        baselines = [x for x in daily.BaselineRecords().history() if x['record']]
        counts['reports'] = len(prospective) + len(retrospective) + len(baselines)
        reports = sorted([item | {'kind': kind} for kind, items in (
            ('prospective', prospective), ('retrospective', retrospective), ('baseline', baselines)) for item in items],
            key=lambda item: item['created'], reverse=True)[:2]
        completed = {}
        for saved in prospective:
            report = saved['record']
            for number, outcome in evaluate_prospective(store, report)['races'].items():
                if outcome['status'] != 'Completed':
                    continue
                key = (report['track'], report['race_date'], number)
                completed[key] = dict(outcome, id=saved['id'], track=report['track'], date=report['race_date'],
                                      number=number)
        counts['evaluated'] = len(completed)
        evaluations = sorted(completed.values(), key=lambda item: item['result_job'], reverse=True)[:2]
    except (OSError, sqlite3.Error, ValueError):
        app.logger.exception('Overview prediction records unavailable')

    if race_day:
        race_day = dict(race_day)
        try:
            job = store.job(race_day['job_id'])
            race_day['eligibility'] = experiment.availability(
                (job['parsed'] or {}) | {'adapter': job['adapter']}, job, blob=lambda: daily.source_bytes(store, job))
        except (OSError, ValueError, sqlite3.Error, imports.ImportRefused):
            race_day['eligibility'] = {'reason': 'Open the saved card to check prediction readiness.'}
    return render_template('dashboard.html', nav='dashboard', history=historical_counts(),
                           counts=counts, card=race_day, recent=recent,
                           trained=sum(item['ready'] for item in readiness),
                           models=experiment.MODELS, validation=dict(validation or ()).get(experiment.MODELS["with_morning_line"]),
                           recommended_model=experiment.MODELS["with_morning_line"],
                           reports=reports, evaluations=evaluations)


RESULTS_PAGE_BOUND = 10**9      # pages; 30 x 10^9 rows is far beyond any source, and well inside SQLite's integer range
RESULT_FILTERS = ('horse', 'track', 'exact_date', 'race_date', 'to_date', 'race_number', 'document_class', 'has_results')


def _race_filters():
    return {key: request.args.get(key, '').strip()[:(10 if key in ('exact_date', 'race_date', 'to_date') else 90)]
            for key in RESULT_FILTERS}


@app.get('/results')
def results():
    kind = request.args.get('source', DEFAULT_SOURCE)
    if kind not in SOURCES and kind != ALL_SOURCES:
        kind = DEFAULT_SOURCE
    filters = _race_filters()
    try:
        # Batch B: no fixed page cap (it was 9,999, which hid the last pages). The bound only keeps the SQLite
        # OFFSET a safe integer; a page past the end is answered with the last page once the total is known.
        page = max(1, min(RESULTS_PAGE_BOUND, int(request.args.get('page',1))))
    except (TypeError, ValueError, OverflowError):
        page = 1
    per_page = 30
    # No rows until the user searches: pressing Search (search=1) or any filter counts as a search.
    searched = 'search' in request.args or any(v.strip() for v in filters.values())
    races = None

    def fetch(page):
        if kind == ALL_SOURCES:
            return query_all_sources(filters, limit=per_page, offset=(page-1)*per_page)
        return (*query_results(kind, filters, limit=per_page, offset=(page-1)*per_page), None)

    if not searched:
        rows, count = [], 0
    else:
        rows, count, races = fetch(page)
        last = max(1, (count + per_page - 1) // per_page)
        if page > last:                          # out of range: show the real last page (same query, same order)
            page = last
            rows, count, races = fetch(page)
    labels = {ALL_SOURCES: ALL_SOURCES_LABEL} | {key: item[2] for key, item in SOURCES.items()}
    return render_template('results.html', nav='results', rows=rows, total=count, searched=searched,
                           source=kind, labels=labels, filters=filters, page=page,
                           query={'source': kind} | {key: value for key, value in filters.items() if value},
                           last_page=max(1,(count+per_page-1)//per_page), races=races)


@app.get('/results/export')
def results_export():
    kind = request.args.get('source', 'imported')
    if kind not in SOURCES and kind != ALL_SOURCES:
        abort(400)
    filters = _race_filters()
    # Audit batch C (M4): the 250-row limit is stated beside the Export button (results.html). A flash() here was
    # never seen with the download; it appeared on whatever page opened next. Data and limit unchanged.
    content, _truncated = export_csv(kind, filters)
    response = make_response(content.encode('utf-8-sig'))
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = f'attachment; filename=oaklawn_{kind}_results.csv'
    return response


@app.get('/collector')
def collector():
    return _collector_page()


def _collector_page(upload_error=None, upload_race_date='', status=200, *, needs_date=False):
    import unified_import_v1 as ui
    try:
        store = ui.ImportStore()
        jobs = store.jobs(15)
        for j in jobs:                               # V2.11: content-based document type (never from the format alone)
            try:
                j['doc'] = _document_classification(store.job(j['job_id']), store)
            except ui.ImportRefused:
                j['doc'] = None
        forms = {'jobs': jobs, 'error': None, 'tasks': [t for t in store.tasks(5) if t['status'] != 'DONE']}
    except (ui.ImportRefused, OSError, sqlite3.Error) as exc:
        forms = {'jobs': [], 'error': str(exc), 'tasks': []}
    return render_template('collector.html', nav='collector', forms=forms,
                           max_mb=ui.MAX_UPLOAD_BYTES // 2**20, upload_error=upload_error,
                           needs_date=needs_date, upload_race_date=upload_race_date), status


# Racing-form import (Phase 2A): upload -> detect -> preview -> review -> save, into the DEVELOPMENT import
# database only (tools/unified_import_v1.py). Production import writes are not enabled.
@app.post('/collector/racing-form/preview')
def racing_form_preview():
    import unified_import_v1 as ui
    upload = request.files.get('file')
    if not upload or not upload.filename:
        flash('Choose a racing form or result file.', 'error')
        return redirect(url_for('collector'))
    data = upload.read(ui.MAX_UPLOAD_BYTES + 1)
    race_date = request.form.get('race_date', '').strip()[:10]       # S4: the reviewer-entered date of a saved results page
    try:
        store = ui.ImportStore()
        if request.form.get('intent') != 'predictions' and ui.needs_background(data, upload.filename):          # OCR: read in the background, show progress
            queued = store.queue(data, upload.filename)
            if 'job' in queued:                                  # identical bytes already imported
                return redirect(url_for('racing_form_job', job_id=queued['job']['job_id']))
            ui.WORKER.submit(store.dir, queued['task']['task_id'])
            if queued['existing']:
                flash('This file is already being read; showing that progress instead of starting again.', 'warning')
            return redirect(url_for('racing_form_task', task_id=queued['task']['task_id']))
        if request.form.get('intent') == 'predictions':
            from race_day import upload as upload_card
            from form_research import Refused

            try:
                job = upload_card(store, data, secure_filename(upload.filename))
            except Refused as exc:
                return _collector_page(upload_error=str(exc), status=422)
        else:
            job = store.preview(data, upload.filename, race_date=race_date)
            parsed = job.get('parsed') or {}
            if request.form.get('direct') == '1' and job['status'] == 'PREVIEWED' and (
                parsed.get('parser_layout') == 'DRF_PADDOCK' or
                (job['adapter'] == 'EQUIBASE_PP_XML' and parsed.get('completeness') == 'COMPLETE')
            ):
                job = store.save(job['job_id'])
                flash('Racing form imported. Review the extracted card or open Predictions.', 'success')
    except ui.DestinationUnavailable as exc:
        # S4: a results CSV or saved results page with no existing schema-v5 development store. Nothing was created or
        # written; the page is shown again (422) with the entered race date kept.
        return _collector_page(upload_error=f'Upload not accepted: {exc}', upload_race_date=race_date, status=422, needs_date=bool(race_date))
    except (ui.ImportRefused, ui.ImportFailed, OSError, sqlite3.Error) as exc:
        flash(f'Upload not accepted: {exc}', 'error')
        return redirect(url_for('collector'))
    if job['status'] == 'REJECTED' and ui.HTML_DATE_REQUIRED in (job.get('message') or ''):
        return _collector_page(upload_error='The saved HTML needs a race date. Enter it and choose the file again.',
                               status=422, needs_date=True)
    if request.form.get('intent') == 'predictions' and job['status'] == 'SAVED':
        return redirect(url_for('race_day_predictions', job=job['job_id'], duplicate=1 if job.get('race_day_duplicate') else None), code=303)
    return redirect(url_for('racing_form_job', job_id=job['job_id']))


@app.get('/collector/racing-form/task/<int:task_id>')
def racing_form_task(task_id):
    """Progress of a background extraction. A task no worker holds (the Studio restarted) is shown as
    interrupted and waits for the user's Retry; it is never resumed automatically."""
    import unified_import_v1 as ui
    store = ui.ImportStore()
    try:
        task = store.task(task_id)
    except ui.ImportRefused:
        abort(404)
    if task['status'] in ('QUEUED', 'RUNNING') and not ui.WORKER.is_active(store.dir, task_id):
        store.mark_interrupted(task_id)
        task = store.task(task_id)
    if task['status'] == 'DONE' and task['job_id']:
        return redirect(url_for('racing_form_job', job_id=task['job_id']))
    started = task['started_utc'] or task['created_utc']
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds() if started else 0
    return render_template('racing_form_task.html', nav='collector', task=task, elapsed=int(elapsed),
                           active=task['status'] in ('QUEUED', 'RUNNING'))


@app.post('/collector/racing-form/task/<int:task_id>/retry')
def racing_form_task_retry(task_id):
    import unified_import_v1 as ui
    store = ui.ImportStore()
    try:
        store.requeue(task_id)
    except ui.ImportRefused as exc:
        flash(f'Not retried: {exc}.', 'error')
    else:
        ui.WORKER.submit(store.dir, task_id)
    return redirect(url_for('racing_form_task', task_id=task_id))


@app.get('/collector/racing-form/<int:job_id>')
def racing_form_job(job_id):
    return _racing_form_page(job_id)


@app.get('/collector/racing-form/<int:job_id>/model-review')
def racing_form_model_review(job_id):
    import form_model_review as review
    import form_research as research
    import unified_import_v1 as ui

    store = ui.ImportStore()
    try:
        job = store.job(job_id)
    except ui.ImportRefused:
        abort(404)
    result, error = None, None
    try:
        if not review.model_review_supported(job, _document_classification(job, store)['label']):
            raise research.Refused('Model review requires an original Equibase XML or positioned DRF pre-race PDF.')
        result = review.inspect(store, job)
    except research.Refused as exc:
        error = str(exc)
    except (OSError, sqlite3.Error, ValueError, KeyError, ImportError, RuntimeError):
        app.logger.exception('Racing-form compatibility review is unavailable')
        error = 'The original card or local compatibility evidence could not be validated.'
    response = make_response(render_template('form_model_review.html', nav='collector', job=job,
                                             review=result, error=error), 422 if error else 200)
    response.headers['Cache-Control'] = 'no-store'
    return response


def _racing_form_page(job_id, submitted=None, save_error=None, status=200):
    """The review page. After a refused save, `submitted` (this request's form values only, never stored) refills
    every input so one invalid field does not discard the user's other corrections."""
    import unified_import_v1 as ui
    try:
        store = ui.ImportStore()
        job = store.job(job_id)
    except ui.ImportRefused:
        abort(404)
    original = store.source_file(job_id)
    original_kind = None
    if original:                                    # Batch B: label from the stored bytes (a ZIP is kept as uploaded)
        try:
            with open(original[0], 'rb') as fh:
                original_kind = ui.sniff(fh.read(65536))
        except OSError:                             # vanished since the check: offer nothing
            original = None
    flag_map = {}                                   # form key -> flags, so each note shows beside its input
    for f in (job['parsed'] or {}).get('flags') or []:
        if f.get('key') and f['status'] != 'INFO':
            flag_map.setdefault(f['key'], []).append(f)
    saved_import = job['status'] == 'SAVED' and job.get('job_kind', 'IMPORT') == 'IMPORT'
    import racing_document_v1 as rd
    from form_model_review import model_review_supported
    doc = _document_classification(job, store)
    return render_template('racing_form_job.html', nav='collector', job=job, race_fields=ui.RACE_FIELDS, doc=doc, doc_labels=rd.LABELS,
                           ocr_job=job['adapter'] in ui.OCR_ADAPTERS, other_sources=_other_source_records(job),
                           legacy_job=job['adapter'] in ui.LEGACY_ADAPTERS,
                           legacy_destination=store.legacy_destination() if job['adapter'] in ui.LEGACY_ADAPTERS else None,
                           original_media=original[1] if original else None, flag_map=flag_map,
                           original_kind=original_kind, original_servable=bool(original) and original[1] in ORIGINAL_MEDIA,
                           model_review_available=model_review_supported(job, doc['label']),
                           duplicate_original=store.duplicate_original(job_id) if job['status'] == 'DUPLICATE' else None,
                           submitted=submitted, save_error=save_error,
                           corrections=store.corrections_for(job_id) if saved_import else [],
                           correction_state=store.corrections_available() if saved_import else (False, '')), status


def _document_classification(job, store):
    import racing_document_v1 as rd
    try:
        return rd.effective(job, rd.DocumentLabels(store.dir))
    except (OSError, sqlite3.Error):
        app.logger.exception('Could not read the document classification store')
        auto = rd.classify(job)
        return dict(auto, auto_label=auto['label'], display=rd.LABELS[auto['label']],
                    error='Classification corrections are unavailable.', allowed=[])


@app.post('/collector/racing-form/<int:job_id>/classify')
def racing_form_classify(job_id):
    """V2.11: a reviewer's correction of the document type. Validated against what was extracted; the automatic label
    is kept and the correction is recorded (append-only) with the reviewer's name. Nothing in the import is changed."""
    import racing_document_v1 as rd
    import unified_import_v1 as ui
    try:
        store = ui.ImportStore()
        job = store.job(job_id)
    except ui.ImportRefused:
        abort(404)
    try:
        label = request.form.get('document_type', '')
        rd.DocumentLabels(store.dir).record(job, label, request.form.get('classification_reviewer', ''), request.form.get('reason', ''))
        flash(f'Document type recorded as {rd.LABELS[label]}.', 'success')
    except rd.ClassificationRefused as exc:
        flash(str(exc), 'warning')
    except (OSError, sqlite3.Error):
        app.logger.exception('Could not save the document classification')
        flash('The document classification store is unavailable.', 'error')
    return redirect(url_for('racing_form_job', job_id=job_id) + '#document-type')


@app.get('/results/imported')
def imported_races():
    """V2.11: every race in the development imports, matched card-to-results, with its status and prediction readiness."""
    import racing_document_v1 as rd
    import unified_import_v1 as ui
    error, board = None, []
    try:
        board = rd.race_board(ui.ImportStore().path)
    except (ui.ImportRefused, OSError, sqlite3.Error) as exc:
        error = str(exc)
    kind = request.args.get('kind') if request.args.get('kind') in ('pre-race', 'completed') else ''
    status = request.args.get('status') if request.args.get('status') in rd.STATUSES else ''
    shown = [r for r in board if (not kind or r['kind'] == kind) and (not status or r['status'] == status)]
    import v2_research
    return render_template('imported_races.html', nav='imported', board=shown, total=len(board), kind=kind, status=status,
                           statuses=rd.STATUSES, counts={s: sum(r['status'] == s and (not kind or r['kind'] == kind)
                                                               for r in board) for s in rd.STATUSES},
                           readiness=v2_research.readiness(), error=error)


def _other_source_records(job) -> list[dict]:
    """For each race in a preview, the runners that OTHER sources (Equibase, history, earlier imports) already
    hold for the same track, date and race, with finishes that disagree. Read-only; nothing is merged."""
    parsed = job.get('parsed') or {}
    if job['status'] != 'PREVIEWED' or not parsed.get('races'):
        return []
    try:
        rows, _total, _races = query_all_sources({'track': parsed['track'], 'race_date': parsed['race_date'],
                                                  'to_date': parsed['race_date']}, limit=250)
    except sqlite3.Error:
        return []
    out = []
    for race in parsed['races']:
        found = [r for r in rows if r['race_number'] == race['race_number']]
        if not found:
            continue
        mine = {''.join(ch for ch in (e['horse_name'] or '').lower() if ch.isalnum() or ch in '()'):
                (e.get('result') or {}).get('finish_position') for e in race['entries']}
        differ = []
        for r in found:
            key = ''.join(ch for ch in (r['horse'] or '').lower() if ch.isalnum() or ch in '()')
            if key not in mine or mine[key] is None:
                continue
            for s in r['by_source']:                     # every source's own value, not only the row's representative
                if s['finish_position'] is not None and s['finish_position'] != mine[key]:
                    differ.append(f"{r['horse']}: this file #{mine[key]}, {s['verification']} #{s['finish_position']}")
        out.append({'race_number': race['race_number'], 'runners': len(found),
                    'sources': sorted({v for r in found for _n, v in r['sources']}), 'conflicts': differ})
    return out


# The only originals served back for review (unchanged since Phase 2B); CSV, XML and ZIP originals stay in the store.
ORIGINAL_MEDIA = {'png': 'image/png', 'jpeg': 'image/jpeg', 'pdf': 'application/pdf'}


@app.get('/collector/racing-form/<int:job_id>/original')
def racing_form_original(job_id):
    """The uploaded original, served back to this local Studio for side-by-side review (image or PDF only)."""
    import unified_import_v1 as ui
    try:
        found = ui.ImportStore().source_file(job_id)
    except ui.ImportRefused:
        abort(404)
    if not found or found[1] not in ORIGINAL_MEDIA:
        abort(404)
    response = send_file(found[0], mimetype=ORIGINAL_MEDIA[found[1]], max_age=0)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Content-Security-Policy'] = "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'"
    return response


@app.post('/collector/racing-form/<int:job_id>/save')
def racing_form_save(job_id):
    import unified_import_v1 as ui
    corrections = {k: v[:120] for k, v in request.form.items() if k.startswith(('race-', 'entry-', 'line-', 'work-'))}
    reviewer = request.form.get('reviewer', '')[:80]
    try:
        outcome = ui.ImportStore().save(job_id, corrections, reviewer=reviewer)
    except ui.ImportRefused as exc:
        # Render (not redirect) with this request's values, so the other corrections stay in the form. Nothing is
        # written, and the refused values are kept neither in the store nor in the session.
        return _racing_form_page(job_id, submitted=dict(corrections, reviewer=reviewer), status=422,
                                 save_error=f'Not saved: {exc}. Nothing was written. Your other corrections are still '
                                            'in the form below: correct that field and save again.')
    except ui.ImportFailed as exc:
        return _racing_form_page(job_id, submitted=dict(corrections, reviewer=reviewer), status=500,
                                 save_error=f'Save failed and was rolled back: {exc}. Your corrections are still in '
                                            'the form below.')
    flash(outcome['message'], 'success' if outcome['status'] == 'SAVED' else 'warning')
    return redirect(url_for('racing_form_job', job_id=job_id))


# Phase 2D S2: correct a SAVED import as a new, attributed version (the original is never changed). Three steps:
# edit (current values) -> review the differences -> confirm. Nothing is written before the confirmation, never when
# the development store is missing or not at schema v4, and never into any other database.
@app.get('/collector/racing-form/<int:job_id>/correct')
def racing_form_correct(job_id):
    return _correction_page(job_id)


def _correction_page(job_id, *, submitted=None, diffs=None, attempted=None, error=None, status=200):
    import unified_import_v1 as ui
    store = ui.ImportStore()
    try:
        job = store.job(job_id)
    except ui.ImportRefused:
        abort(404)
    if job['status'] != 'SAVED' or job.get('job_kind', 'IMPORT') != 'IMPORT':
        abort(404)
    available, why = store.corrections_available()
    version = store.current_version(job_id) if available else None
    # The token names the version the user started from. It is kept through review, edit and refusals, so a confirm
    # can never apply typed values on top of a newer version unseen; only a conflict shows the current version (new token).
    return render_template('racing_form_correct.html', nav='collector', job=job, available=available, why=why,
                           version=version, submitted=submitted, diffs=diffs, attempted=attempted, error=error,
                           token=(submitted or {}).get('base_token') or (version or {}).get('token'),
                           corrections=store.corrections_for(job_id), race_fields=ui.CORRECTABLE_RACE_FIELDS,
                           entry_fields=ui.CORRECTABLE_ENTRY_FIELDS), status


@app.post('/collector/racing-form/<int:job_id>/correct')
def racing_form_correct_save(job_id):
    import unified_import_v1 as ui
    form = {k: v[:120] for k, v in request.form.items() if k.startswith(('race-', 'entry-'))}
    reviewer, reason = request.form.get('reviewer', '')[:80], request.form.get('reason', '')[:400]
    token, action = request.form.get('base_token', '')[:64], request.form.get('action', 'review')
    submitted = dict(form, reviewer=reviewer, reason=reason, base_token=token)
    if action == 'edit':                                   # back from the review step: the values stay in the form
        return _correction_page(job_id, submitted=submitted)
    store = ui.ImportStore()
    try:
        if action == 'confirm':
            outcome = store.correct(job_id, form, reviewer=reviewer, reason=reason, base_token=token)
        else:
            ui.ImportStore._person(reviewer, 'the reviewer name', 60)
            ui.ImportStore._person(reason, 'the reason for the correction', 300)
            ok, why = store.corrections_available()
            if not ok:
                raise ui.ImportRefused(why)
            preview = store.correction_preview(job_id, form)
            if preview['version']['token'] != token:
                with store.reading() as conn:
                    raise store._conflict(conn, job_id)
            if not preview['diffs']:
                raise ui.ImportRefused('nothing was changed: every submitted value equals the current version')
            return _correction_page(job_id, submitted=submitted, diffs=preview['diffs'])
    except ui.ImportConflict as exc:
        # Someone saved a correction first: the form shows the CURRENT version (new token) and the user's unsaved
        # values are listed beside it, so nothing is lost and nothing is applied over the newer version unseen.
        try:
            attempted = store.correction_preview(job_id, form)['diffs']
        except ui.ImportRefused:
            attempted = None
        return _correction_page(job_id, submitted={'reviewer': reviewer, 'reason': reason}, attempted=attempted, status=409,
                                error=f'Not saved: {exc}. Your values are listed below as "your changes, not saved"; '
                                      'the form now shows the current version.')
    except ui.ImportRefused as exc:
        return _correction_page(job_id, submitted=submitted, status=422,
                                error=f'Not saved: {exc}. Nothing was written; your values are still in the form.')
    except ui.ImportFailed as exc:
        return _correction_page(job_id, submitted=submitted, status=500,
                                error=f'Not saved: {exc}. Your values are still in the form.')
    flash(outcome['message'], 'success')
    return redirect(url_for('racing_form_job', job_id=job_id))


@app.route('/collector/racing-form/<int:job_id>/reextract', methods=['GET', 'POST'])
def racing_form_reextract(job_id):
    import unified_import_v1 as ui

    store = ui.ImportStore()
    try:
        job = store.job(job_id)
    except ui.ImportRefused:
        abort(404)
    status, error, proposal = 200, None, None
    try:
        if request.method == 'POST':
            outcome = store.correct(job_id, {}, reviewer=request.form.get('reviewer', '')[:80],
                                    reason=request.form.get('reason', '')[:400],
                                    base_token=request.form.get('base_token', '')[:64],
                                    drf_token=request.form.get('drf_token', '')[:64])
            flash(outcome['message'], 'success')
            return redirect(url_for('racing_form_job', job_id=job_id), code=303)
        proposal = store.drf_reextraction(job_id)
    except ui.ImportConflict as exc:
        status, error = 409, str(exc)
    except ui.ImportRefused as exc:
        status, error = 422, str(exc)
    except ui.ImportFailed as exc:
        status, error = 500, str(exc)
    return render_template('racing_form_reextract.html', nav='collector', job=job, proposal=proposal, error=error), status


@app.get('/collector/racing-form/entry/<int:entry_id>')
def racing_form_entry(entry_id):
    import unified_import_v1 as ui
    store = ui.ImportStore()
    detail = store.entry_detail(entry_id)
    if detail is None:
        abort(404)
    return render_template('import_entry.html', nav='horses', e=detail, slot=store.selection_state(entry_id))


# Phase 2D F1: a reviewer chooses which imported FILE's record is shown for one race slot, document class and program
# number (a versioned slot selection). Steps: review both records, before/after and the history -> confirm. Nothing is
# written before the confirm; the confirm takes a verified pre-change backup first (F2) and changes no existing row.
@app.get('/collector/racing-form/entry/<int:entry_id>/select')
def racing_form_select(entry_id):
    return _selection_page(entry_id)


def _selection_page(entry_id, *, submitted=None, review=False, error=None, status=200):
    import unified_import_v1 as ui
    store = ui.ImportStore()
    detail = store.entry_detail(entry_id)
    if detail is None:
        abort(404)
    state = store.selection_state(entry_id)
    available, why = store.corrections_available()
    blocked = None if available else why
    if blocked is None and state is not None:
        if state['shown'] is None:
            blocked = 'no file record is shown for this race slot, so there is nothing to replace'
        else:
            try:
                ui.ImportStore._check_selection(state, store.selection_state(state['shown']['head']), state['shown']['head'], None)
            except (ui.ImportRefused, ui.ImportConflict) as exc:
                blocked = str(exc)
    records = {c['head']: store.entry_detail(c['head']) for c in (state or {}).get('candidates', []) if c['head']}
    submitted = submitted or {}
    # The token and shown record name the state the reviewer started from; they are kept through review and refusals,
    # so a confirm never applies on top of a newer choice unseen. Only a conflict shows the current state (new token).
    return render_template('racing_form_select.html', nav='horses', e=detail, state=state, blocked=blocked, records=records,
                           submitted=submitted, review=review, error=error,
                           token=submitted.get('base_token') or (state or {}).get('token'),
                           shown_entry_id=submitted.get('shown_entry_id') or ((state or {}).get('shown') or {}).get('head')), status


@app.post('/collector/racing-form/entry/<int:entry_id>/select')
def racing_form_select_save(entry_id):
    import unified_import_v1 as ui
    reviewer, reason = request.form.get('reviewer', '')[:80], request.form.get('reason', '')[:400]
    token, action = request.form.get('base_token', '')[:64], request.form.get('action', 'review')
    shown = request.form.get('shown_entry_id', '')
    shown = int(shown) if shown.isdigit() and len(shown) < 12 else 0
    submitted = {'reviewer': reviewer, 'reason': reason, 'base_token': token, 'shown_entry_id': shown}
    if action == 'edit':                                   # back from the review step: the values stay in the form
        return _selection_page(entry_id, submitted=submitted)
    store = ui.ImportStore()
    try:
        if action == 'confirm':
            outcome = store.select(shown, entry_id, reviewer=reviewer, reason=reason, base_token=token)
        else:
            ui.ImportStore._person(reviewer, 'the reviewer name', 60)
            ui.ImportStore._person(reason, 'the reason for the choice', 300)
            store.selection_preview(shown, entry_id, base_token=token)
            return _selection_page(entry_id, submitted=submitted, review=True)
    except ui.ImportConflict as exc:
        # Someone chose first: the page shows the CURRENT choice (new token); the name and reason stay in the form.
        return _selection_page(entry_id, submitted={'reviewer': reviewer, 'reason': reason}, status=409,
                               error=f'Not saved: {exc}. The page now shows the current choice; your name and reason '
                                     'are still in the form.')
    except ui.ImportRefused as exc:
        return _selection_page(entry_id, submitted=submitted, status=422,
                               error=f'Not saved: {exc}. Nothing was written; your values are still in the form.')
    except ui.ImportFailed as exc:
        return _selection_page(entry_id, submitted=submitted, status=500,
                               error=f'Not saved: {exc}. Your values are still in the form.')
    flash(outcome['message'], 'success')
    state = store.selection_state(entry_id)
    return redirect(url_for('racing_form_entry', entry_id=(state or {}).get('this', {}).get('head') or entry_id))


def _research(loader):
    """V2 research results (web/v2_research.py): (value, None), or (None, explanation) when artifacts are missing or changed."""
    import v2_research
    try:
        return loader(v2_research), None
    except Exception as exc:          # missing, changed or inconsistent artifacts: explain, never guess
        return None, str(exc) if isinstance(exc, v2_research.ResearchUnavailable) else f'{type(exc).__name__}: {exc}'


@app.get('/data-quality')
def data_quality():
    import unified_import_v1 as imports
    from inference_status import model_readiness

    quality, error = _research(lambda m: m.dataset_quality())
    source = historical_counts()
    counts = None
    try:
        with imports.ImportStore().reading() as db:
            counts = dict(forms=0, results=0, pending=0, missing=0, refused=0)
            if db is not None:
                counts = dict(db.execute('''SELECT
                    (SELECT COUNT(*) FROM cards JOIN import_jobs USING(job_id)
                       WHERE cards.document_class = 'PRE_RACE_CARD' AND import_jobs.adapter IS NOT NULL) AS forms,
                    (SELECT COUNT(*) FROM results) AS results,
                    (SELECT COUNT(*) FROM import_jobs WHERE status = 'PREVIEWED') AS pending,
                    (SELECT COUNT(*) FROM import_jobs WHERE status IN ('REJECTED', 'FAILED', 'UNSUPPORTED')) AS refused,
                    (SELECT COUNT(*) FROM field_flags f JOIN import_jobs j USING (job_id)
                       WHERE j.status = 'SAVED' AND f.status = 'UNKNOWN') AS missing''').fetchone())
    except (imports.ImportRefused, OSError, sqlite3.Error):
        app.logger.exception('Import quality counts unavailable')
    readiness, _ = model_readiness()
    return render_template('data_quality.html', nav='quality', research_quality=quality, research_error=error,
                           source=source, counts=counts, readiness=readiness)


@app.get('/models')
def models():
    from inference_status import model_readiness

    readiness, archival_models = model_readiness()
    import prospective_form as experiment

    validation, validation_error = _research(lambda _m: experiment.saved_validation())
    lab, lab_error = _research(lambda m: m.lab_summary())
    return render_template('models.html', nav='models', readiness=readiness, archival_models=archival_models,
                           lab=lab, lab_error=lab_error, validation=validation, validation_error=validation_error)


@app.get('/predictions')
def predictions():
    exports = available_outputs()
    selected = request.args.get('file','')
    file = next((x for x in exports if x['relative'] == selected),None)
    headers, preview = [], []
    if file:
        path = ROOT / file['relative']
        try:
            with path.open(newline='',encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                headers = (reader.fieldnames or [])[:16]
                preview = [dict(row) for _, row in zip(range(30), reader)]
        except (UnicodeError,OSError,csv.Error) as exc:
            flash(f'Unable to preview CSV: {exc}', 'error')
    import v2_research
    research, error = _research(lambda m: m.view())
    ctx = {'research_error': error, 'models_info': v2_research.MODELS}
    if research is not None:
        # Every choice is matched against the saved lists; outcomes are added only on an explicit reveal.
        tracks = v2_research.tracks(research)
        requested_track = request.args.get('track', '')
        track = next(iter(track_codes(requested_track, (t['code'] for t in tracks))), None)
        if track not in {t['code'] for t in tracks}:
            if requested_track:
                flash(f'No saved research races for that track in September–October 2023; '
                      f'showing {tracks[0]["code"]}.', 'warning')
            track = tracks[0]['code']
        races = v2_research.races(research, track)
        race_id = request.args.get('race')
        if race_id not in {r['race_id'] for r in races}:
            race_id = races[0]['race_id']
        model = request.args.get('model') if request.args.get('model') in v2_research.MODELS else 'primary'
        compare = request.args.get('compare') if request.args.get('compare') in v2_research.MODELS else 'no_odds'
        compare = None if compare == model else compare
        reveal = request.args.get('reveal') == '1'
        rows = v2_research.prediction(research, race_id, model, compare) if reveal or request.args.get('predict') == '1' else None
        if reveal and rows is not None:
            rows = v2_research.reveal(research, rows)
        ctx.update(tracks=tracks, track=track, races=races, race_id=race_id, race=v2_research.race_info(research, race_id),
                   model=model, compare=compare, rows=rows, revealed=reveal, view_meta=research['manifest'])
    return render_template('predictions.html', nav='predictions', exports=exports,
                           selected=selected, headers=headers, preview=preview, **ctx)


@app.route('/predictions/racing-forms', methods=['GET', 'POST'])
def racing_form_predictions():
    import form_research as research
    import unified_import_v1 as imports

    context = {'nav': 'form_predictions', 'model_labels': research.MODELS, 'field_labels': research.FIELDS,
               'model': 'catboost_42', 'compare': 'catboost_37', 'field': 'printed', 'number': 1,
               'job_id': request.args.get('job', type=int), 'record': None, 'record_id': None, 'outcome': None}
    if request.method == 'GET' and context['job_id']:
        recommended = request.args.get('model')
        field = request.args.get('field')
        if recommended in research.MODELS and field in research.FIELDS:
            context.update(model=recommended, compare='', field=field)
    records = research.Records()
    status = 200
    try:
        if request.method == 'GET' and context['job_id'] and 'record' not in request.args:
            job = imports.ImportStore().job(context['job_id'])
            _research_import_context(context, job)
            if not context['race_options']:
                raise research.Refused('This import has no compatible Equibase race selection. Review its model compatibility.')
            number = request.args.get('number', type=int) if 'number' in request.args else context['race_options'][0]
            if number not in context['race_options']:
                context['number'] = None
                raise research.Refused('The requested race is absent from this import. Choose a race from the card.')
            context['number'] = number
        if request.method == 'POST':
            number = request.form.get('number', type=int)
            job_id = request.form.get('job', type=int)
            model, compare = request.form.get('model', ''), request.form.get('compare', '')
            field = request.form.get('field', '')
            context.update(number=number, model=model, compare=compare, field=field, job_id=job_id)
            if not number or not 1 <= number <= 99:
                raise research.Refused('Enter a race number from 1 to 99.')
            upload = request.files.get('card')
            if upload and upload.filename:
                if job_id:
                    raise research.Refused('Choose one XML source, either the upload or the imported original.')
                blob, name = upload.stream.read(research.UPLOAD_LIMIT + 1), upload.filename
            elif job_id:
                store = imports.ImportStore()
                job = store.job(job_id)
                _research_import_context(context, job)
                source = store.source_file(job_id)
                if (job['adapter'] != 'EQUIBASE_PP_XML' or job['status'] not in ('PREVIEWED', 'SAVED')
                        or job.get('job_kind') == 'CORRECTION' or not source or source[0].is_symlink()):
                    raise research.Refused('This import has no eligible original Equibase SIMD XML card.')
                with source[0].open('rb') as stream:
                    blob = stream.read(research.UPLOAD_LIMIT + 1)
                if research.eq.sha256(blob) != job['file_sha256']:
                    raise research.Refused('The imported XML original failed its integrity check.')
                name = job['original_name']
            else:
                raise research.Refused('Choose an original Equibase SIMD XML card.')
            action = request.form.get('action')
            if action not in ('preview', 'save'):
                raise research.Refused('Choose a forecast preview or an explicit research save.')
            if compare == model:
                raise research.Refused('Choose a different comparison model or select No comparison.')
            result = research.Research().predict(blob, name, number, field, [model, compare] if compare else [model])
            if action == 'save':
                result.update(evaluation_mode='retrospective', document_format='Equibase XML')
                return redirect(url_for('racing_form_predictions', record=records.save(result)), code=303)
            context['record'] = result
        elif 'record' in request.args:
            record_id = request.args['record']
            result = records.get(record_id)
            context.update(record=result, record_id=record_id)
            if request.args.get('reveal') == '1':
                _, _, _, programs, _ = research.Research().provenance(result['race'])
                context.update(outcome=research.imported_result(imports.ImportStore(), result, programs), revealed=True)
    except ValueError as exc:
        # Report contract failures without exposing filesystem paths or internal tracebacks.
        context['error'] = str(exc) if isinstance(exc, research.Refused) else 'The input could not be validated as an eligible original XML card.'
        status = 422
    except (OSError, sqlite3.Error, ImportError, KeyError, RuntimeError):
        app.logger.exception('V2.12E research data or scoring unavailable')
        context['error'] = 'The local frozen models, provenance files or research records are unavailable.'
        status = 503
    try:
        context['recent'] = records.recent()
    except (OSError, sqlite3.Error):
        app.logger.exception('V2.12E research record index unavailable')
    response = make_response(render_template('form_predictions.html', **context), status)
    response.headers['Cache-Control'] = 'no-store'
    return response


def _research_import_context(context, job):
    context['import_name'] = job['original_name']
    context['race_options'] = []
    if (job['adapter'] == 'EQUIBASE_PP_XML' and job['status'] in ('PREVIEWED', 'SAVED')
            and job.get('job_kind') != 'CORRECTION'):
        context['race_options'] = sorted({r['race_number'] for r in (job.get('parsed') or {}).get('races', ())
                                          if isinstance(r.get('race_number'), int) and 1 <= r['race_number'] <= 99})


@app.get('/predictions/history')
def research_prediction_history():
    import form_research as research
    import prediction_history as history
    import prospective_form as experiment
    import race_day as daily
    import unified_import_v1 as imports

    baselines = []
    error, rows, summary = None, [], []
    criteria = history.filters(request.args)
    options = {'tracks': [], 'races': []}
    try:
        records = research.Records()
        saved = records.history()
        options = history.choices(saved)
        if criteria['from_date'] and criteria['to_date'] and criteria['from_date'] > criteria['to_date']:
            raise ValueError('The end date must be on or after the start date.')
        store = imports.ImportStore()
        reports = experiment.Records().history()
        prospective, groups = history.prospective_history(reports, store, criteria)
        rows, summary = history.history(records, store, criteria, saved_records=saved)
        rows = sorted(prospective + rows, key=lambda row: row['created'], reverse=True)
        summary = groups + summary
        cards = [item['record'] for item in reports if item['record']]
        options['tracks'] = sorted(set(options['tracks']) | {row['track'] for row in cards})
        options['races'] = sorted(set(options['races']) | {f"{card['track']}:{card['race_date']}:{race['number']}"
                                                         for card in cards for race in card['races']},
                                  key=lambda race: (race.split(':')[1], race), reverse=True)
        baselines = [entry for entry in reversed(daily.BaselineRecords().history()) if entry['record']]
    except (ValueError, OSError, sqlite3.Error) as exc:
        error = str(exc) if isinstance(exc, ValueError) else 'Local research history is unavailable.'
    response = make_response(render_template('prediction_history.html', nav='prediction_history', criteria=criteria,
                                             rows=rows, summary=summary, error=error, modes=history.MODE,
                                             fields=history.FIELDS, metrics=history.METRICS,
                                             models=research.MODELS | experiment.MODELS, baselines=baselines,
                                             options=options, statuses=history.STATUSES))
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.route('/predictions/race-day', methods=['GET', 'POST'])
def race_day_predictions():
    import form_research as research
    import prospective_form as experiment
    import race_day as daily
    import race_day_analysis as analysis
    import unified_import_v1 as imports

    records = daily.BaselineRecords()
    academic = experiment.Records()
    status = 200
    parsed = record = error = job = blob = None
    job_id = request.args.get('job', type=int)
    record_id = request.args.get('record')
    academic_id = request.args.get('academic')
    selected = request.args.get('race', type=int)
    evaluation = None

    def csv_response(record):
        if record.get('academic_export_allowed') is False:
            raise research.Refused('This historical report was recorded with export disabled.')
        reply = make_response(daily.csv_report(record))
        reply.headers['Content-Type'] = 'text/csv; charset=utf-8'
        kind = 'morning-line' if record['kind'] == 'morning_line_baseline' else 'academic-' + record['arm']
        reply.headers['Content-Disposition'] = f'attachment; filename="{kind}-{record["race_date"]}.csv"'
        reply.headers['Cache-Control'] = 'no-store'
        return reply

    try:
        if request.method == 'POST':
            action = request.form.get('action')
            if action == 'upload':
                file = request.files.get('file')
                name = secure_filename(file.filename or '') if file else ''
                if not name:
                    raise research.Refused('Choose a pre-race racing form.')
                job = daily.upload(imports.ImportStore(), file.read(imports.MAX_UPLOAD_BYTES + 1), name)
                if job['status'] not in ('PREVIEWED', 'SAVED', 'DUPLICATE'):
                    raise research.Refused(job['message'] or 'The upload could not be prepared for a race-day review.')
                return redirect(url_for('race_day_predictions', job=job['job_id'],
                                        duplicate=1 if job.get('race_day_duplicate') else None), code=303)
            if action == 'save':
                job_id = request.form.get('job', type=int)
                parsed, job = daily.read_card(imports.ImportStore(), job_id)
                key = records.save(daily.report(parsed, job))
                return redirect(url_for('race_day_predictions', record=key), code=303)
            if action == 'generate':
                job_id = request.form.get('job', type=int)
                selected = request.form.get('race', type=int)
                parsed, job, blob = daily.read_source(imports.ImportStore(), job_id)
                record = experiment.generate(parsed, job, blob, request.form.get('model'), selected)
                key = academic.save(record)
                return redirect(url_for('race_day_predictions', academic=key, job=job_id, race=selected), code=303)
            raise research.Refused('Choose an upload, prediction or save action.')
        elif academic_id:
            from prediction_history import evaluate_prospective

            record = academic.get(academic_id)
            if request.args.get('download') != '1':
                evaluation = evaluate_prospective(imports.ImportStore(), record)
                if job_id:
                    try:
                        parsed, job, blob = daily.read_source(imports.ImportStore(), job_id)
                    except (OSError, ValueError, imports.ImportRefused):
                        job_id = None
        elif record_id:
            record = records.get(record_id)
        elif job_id:
            parsed, job, blob = daily.read_source(imports.ImportStore(), job_id)
            if request.args.get('baseline') == '1':
                record = daily.report(parsed, job)
        if record and request.args.get('download') == '1':
            return csv_response(record)
    except (research.Refused, imports.ImportRefused, imports.ImportFailed) as exc:
        status, error = 422, str(exc)
    except (OSError, sqlite3.Error, ValueError, KeyError, ImportError, RuntimeError):
        app.logger.exception('Race-day report unavailable')
        status, error = 422, 'The original form, experimental model or saved report could not be verified.'
    date_key = record['race_date'] if record else parsed['race_date'] if parsed else None
    source_hash = record['source_sha256'] if record else job['file_sha256'] if job else None
    input_review = daily.reduced_input_review(date_key, source_hash) if date_key and source_hash else None
    response = make_response(render_template('race_day.html', nav='race_day', job_id=job_id, parsed=parsed,
                                             report=record, record_id=record_id, selected=selected,
                                             error=error, input_review=input_review,
                                             eligibility=experiment.availability(parsed, job, blob=blob),
                                             models=experiment.MODELS, source_notices=daily.SOURCE_NOTICES,
                                             can_export=bool(record and record.get('academic_export_allowed', True)),
                                             document_formats=daily.ADAPTERS, feature_labels=analysis.FEATURES,
                                             race_status=analysis.status,
                                             duplicate=request.args.get('duplicate') == '1',
                                             academic_id=academic_id,
                                             evaluation=evaluation), status)
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/predictions/download')
def predictions_download():
    selected = request.args.get('file','')
    exported = next((x for x in available_outputs(100) if x['relative']==selected),None)
    if not exported:
        abort(404)
    return send_file(ROOT / exported['relative'], as_attachment=True, download_name=Path(selected).name,
                     mimetype='text/csv')


@app.get('/ai-demo')
def ai_demo():
    """Academic AI Prediction Demo (MVP-04): read-only inference with the INACTIVE CC0 Hong Kong model on fixed,
    hash-verified artifacts (web/academic_demo.py). GET only; the race ID is matched against the validation races."""
    import academic_demo as demo
    try:
        st = demo.state()
    except Exception as exc:          # missing, changed or incompatible artifacts: explain, never guess
        message = str(exc) if isinstance(exc, demo.DemoUnavailable) else f'{type(exc).__name__}: {exc}'
        return render_template('ai_demo.html', nav='ai_demo', demo_view='hk', error=message), 503
    all_races = demo.races(st)
    race_id = request.args.get('race') or all_races[0]['race_id']
    if race_id not in {r['race_id'] for r in all_races}:
        flash('That race is not one of the demo races; showing the first one.', 'warning')
        race_id = all_races[0]['race_id']
    reveal = request.args.get('reveal') == '1'
    prediction = demo.predict(st, race_id) if reveal or request.args.get('predict') == '1' else None
    if reveal:
        prediction = demo.reveal(race_id, prediction)       # outcomes read only after the prediction exists
    return render_template('ai_demo.html', nav='ai_demo', demo_view='hk', error=None, races=all_races, race_id=race_id,
                           card=demo.race_card(st, race_id).to_dict('records'), prediction=prediction, revealed=reveal,
                           perf=demo.performance(st), insights=demo.model_insights(st), example=demo.held_out_example(),
                           labels=demo.FEATURE_LABELS)


@app.get('/ai-demo/research')
def ai_demo_research():
    """Held-out Equibase predictions, saved by the frozen multi-source experiment (web/research_demo.py). GET only; track and
    race are matched against the saved lists; outcomes are shown only when asked for."""
    import research_demo as research
    try:
        st = research.state()
    except Exception as exc:          # missing, changed or inconsistent artifacts: explain, never guess
        message = str(exc) if isinstance(exc, research.DemoUnavailable) else f'{type(exc).__name__}: {exc}'
        return render_template('ai_demo_research.html', nav='ai_demo', demo_view='research', error=message), 503
    tracks = research.tracks(st)
    track = next(iter(track_codes(request.args.get('track', ''), (t['code'] for t in tracks))), None)
    if track not in {t['code'] for t in tracks}:
        track = tracks[0]['code']
    races = research.races(st, track)
    race_id = request.args.get('race')
    if race_id not in {r['race_id'] for r in races}:
        race_id = races[0]['race_id']
    card = research.race_card(st, race_id)
    reveal = request.args.get('reveal') == '1'
    prediction = research.prediction(st, race_id) if reveal or request.args.get('predict') == '1' else None
    if reveal:
        prediction = research.reveal(st, race_id, prediction)
    return render_template('ai_demo_research.html', nav='ai_demo', demo_view='research', error=None, tracks=tracks, track=track,
                           track_name=next(t['name'] for t in tracks if t['code'] == track), races=races, race_id=race_id, card=card,
                           surface=research.surface_label(card[0]), prediction=prediction, revealed=reveal,
                           perf=research.performance(st), factors=research.leading_factors(st))


@app.get('/ai-demo/future')
def ai_demo_future():
    """The full-history model's status only: it is never run on a historical race and has no reported score."""
    import research_demo as research
    try:
        return render_template('ai_demo_future.html', nav='ai_demo', demo_view='future', error=None, meta=research.future_status())
    except Exception as exc:
        message = str(exc) if isinstance(exc, research.DemoUnavailable) else f'{type(exc).__name__}: {exc}'
        return render_template('ai_demo_future.html', nav='ai_demo', demo_view='future', error=message), 503


@app.get('/health')
def health():
    return {'ok': True, 'app': 'Oaklawn Studio', 'web': 'flask'}


# Verify charts tabs (redesign Step 6): GET-only display choice; every section's data is loaded exactly as before.
VERIFICATION_TABS = {'upload': 'Upload charts', 'review': 'Review queue', 'coverage': 'Coverage', 'history': 'History'}


def _verification_redirect(show=None, **args):
    """Audit batch C: after a Verify charts POST, return to the tab the form was sent from (its hidden `back_tab`), or
    to `show` when that tab cannot display the outcome. No tab, or an unknown one, gives exactly the URL used before."""
    if request.form.get('back_tab', '') in VERIFICATION_TABS:
        args['tab'] = show or request.form['back_tab']
    return redirect(url_for('verification', **args))


def _referrer_tab():
    """The tab of the Verify charts page that sent a request whose body was refused unread (too large). Display only:
    a value is used only when it is one of the four tab keys."""
    ref = urlsplit(request.referrer or '')
    if ref.netloc not in ('', request.host) or ref.path != url_for('verification'):
        return ''
    tab = parse_qs(ref.query).get('tab', [''])[0]
    return tab if tab in VERIFICATION_TABS else ''


@app.get('/verification')
def verification():
    from verification_data import load_summary, rv
    status = request.args.get('status', '')
    data = load_summary()
    races = [r for r in data.get('races', []) if not status or r['status'] == status]
    collection = None
    if data.get('available'):
        import oaklawn_chart_collection_v1 as cc
        from verification_data import DB
        with closing(sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            manifest, checklist = cc.live(conn)
        collection = {'needed': len(checklist), 'with_url': sum(bool(c['chart_url']) for c in checklist),
                      'independent': sum(c['acquisition_status'] == 'NEEDS_INDEPENDENT_SOURCE' for c in checklist),
                      'on_file': sum(c['acquisition_status'] == 'ON_FILE_NOT_UPLOADED' for c in checklist),
                      'preview': checklist[:8]}
    from verification_data import load_page_extras
    try:
        batch_id = int(request.args.get('batch', 0)) or None
    except ValueError:
        batch_id = None
    extras = load_page_extras(batch_id) if data.get('available') else {}
    tab = request.args.get('tab', '')               # display only: which existing sections to show
    if tab not in VERIFICATION_TABS:
        tab = ''                                    # no tab, or an unknown one: the whole page, as before
    return render_template('verification.html', nav='verification', v=data, races=races, status=status,
                           statuses=rv.STATUSES, source_types=rv.SOURCE_TYPES, collection=collection, x=extras,
                           tab=tab, tabs=VERIFICATION_TABS)


def _protected_refusal(action, *targets):
    """Phase 2D protected-write guard: the refusal message when any target is protected, else None."""
    import protected_write_guard_v1 as pwg
    return pwg.first_refusal(action, *targets)


@app.post('/verification/batch')
def verification_batch():
    from verification_data import rv, writer
    import verification_data
    import racing_verification_batch_v1 as vb
    blocked = _protected_refusal('Chart batch upload', verification_data.DB, rv.STORE)
    if blocked:
        flash(blocked, 'warning')
        return _verification_redirect()
    files = [f for f in request.files.getlist('files') if f and f.filename]
    if not files:
        flash('Choose or drop one or more chart files (PDF, CSV, JSON or ZIP).', 'error')
        return _verification_redirect()
    if request.form.get('attest') != 'yes':
        flash('Confirm that you obtained these charts yourself from the named official source.', 'error')
        return _verification_redirect()
    uploads = [(secure_filename(f.filename) or 'chart', f.read()) for f in files]
    try:
        with writer('chart_batch') as conn:
            report = vb.process_batch(conn, uploads, source_type=request.form.get('source_type', ''),
                                      description=request.form.get('description', '')[:300],
                                      uploaded_by=request.form.get('reviewer', '')[:80])
    except (vb.BatchRefused, rv.ChartRefused, OSError, sqlite3.Error) as exc:
        flash(f'Batch not processed: {exc}', 'error')
        return _verification_redirect()
    detail = ', '.join(f'{n} {k.replace("_", " ").lower()}' for k, n in sorted(report['summary'].items()))
    flash(f'Batch {report["batch_id"]}: {len(report["files"])} file(s) — {detail}. Nothing was approved.',
          'warning' if any(k in report['summary'] for k in ('CONFLICT', 'REJECTED')) else 'success')
    return _verification_redirect(show='review', batch=report['batch_id'])   # batch results are in Review queue


@app.get('/verification/batch/<int:batch_id>.csv')
def verification_batch_csv(batch_id):
    import racing_verification_batch_v1 as vb
    from verification_data import reader, rv
    with reader() as conn:
        rows = vb.batch_rows(conn, batch_id) if rv.has_table(conn, 'verification_batch_files') else []
    if not rows:
        abort(404)
    response = make_response(vb.csv_text(vb.BATCH_FIELDS, rows).encode('utf-8-sig'))
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = f'attachment; filename=verification_batch_{batch_id}.csv'
    return response


@app.get('/verification/report.csv')
def verification_report_csv():
    import racing_verification_batch_v1 as vb
    from verification_data import reader
    with reader() as conn:
        rows = vb.verification_report(conn)
    response = make_response(vb.csv_text(vb.REPORT_FIELDS, rows).encode('utf-8-sig'))
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = 'attachment; filename=verification_report.csv'
    return response


@app.post('/verification/bulk-approve')
def verification_bulk_approve():
    from verification_data import rv, writer
    import verification_data
    import racing_verification_batch_v1 as vb
    blocked = _protected_refusal('Bulk approval', verification_data.DB)
    if blocked:
        flash(blocked, 'warning')
        return _verification_redirect()
    keys = [k[:40] for k in request.form.getlist('race_keys')][:500]
    reviewer = request.form.get('reviewer', '')[:80]
    try:
        with writer('verification_bulk_approve') as conn:
            result = vb.bulk_approve(conn, keys, reviewer, confirmed=request.form.get('confirm') == 'yes',
                                     note=request.form.get('note', '')[:300])
    except (rv.ChartRefused, OSError, sqlite3.Error) as exc:
        flash(f'Bulk approval not recorded: {exc}', 'error')
        return _verification_redirect()
    msg = f'{len(result["approved"])} race(s) approved by {reviewer}.'
    if result['skipped']:
        msg += ' Skipped: ' + '; '.join(f'{s["race_key"]} ({s["reason"]})' for s in result['skipped'][:5])
    flash(msg, 'warning' if result['skipped'] else 'success')
    return _verification_redirect()


@app.get('/verification/template.csv')
def verification_template():
    from verification_data import TEMPLATE
    response = make_response(TEMPLATE.read_bytes())
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = 'attachment; filename=official_chart_template.csv'
    return response


@app.get('/verification/<kind>.csv')
def verification_collection_csv(kind):
    """Chart collection checklist / manifest, built live from the database and local charts (read-only)."""
    if kind not in ('checklist', 'manifest'):
        abort(404)
    import oaklawn_chart_collection_v1 as cc
    from verification_data import DB
    with closing(sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        manifest, checklist = cc.live(conn)
    fields, rows = (cc.CHECKLIST_FIELDS, checklist) if kind == 'checklist' else (cc.MANIFEST_FIELDS, manifest)
    response = make_response(cc.csv_text(fields, rows).encode('utf-8-sig'))
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = f'attachment; filename=official_chart_{kind}.csv'
    return response


@app.post('/verification/upload')
def verification_upload():
    from verification_data import rv, writer
    import verification_data
    blocked = _protected_refusal('Chart upload', verification_data.DB, rv.STORE)
    if blocked:
        flash(blocked, 'warning')
        return _verification_redirect()
    upload = request.files.get('file')
    if not upload or not upload.filename:
        flash('Choose an official chart file to upload.', 'error')
        return _verification_redirect()
    if request.form.get('attest') != 'yes':
        flash('Confirm that you obtained this chart yourself from the named official source.', 'error')
        return _verification_redirect()
    data = upload.read()
    try:
        with writer('chart_upload') as conn:
            report = rv.submit_chart(conn, data, secure_filename(upload.filename) or 'chart',
                                     source_type=request.form.get('source_type', ''),
                                     description=request.form.get('description', '')[:300],
                                     uploaded_by=request.form.get('reviewer', '')[:80])
    except (rv.ChartRefused, OSError, sqlite3.Error) as exc:
        flash(f'Chart not accepted: {exc}', 'error')
        return _verification_redirect()
    counts = {}
    for race in report['races']:
        counts[race['outcome']] = counts.get(race['outcome'], 0) + 1
    detail = ', '.join(f'{n} {k.replace("_", " ").lower()}' for k, n in sorted(counts.items()))
    prefix = 'Already uploaded; compared again' if report['duplicate_upload'] else f'{report["format"]} stored'
    flash(f'{prefix}: {len(report["races"])} race(s): {detail}.', 'warning' if 'CONFLICT' in counts else 'success')
    return _verification_redirect()


@app.post('/verification/review')
def verification_review():
    from verification_data import rv, writer
    import verification_data
    action, key = request.form.get('action', ''), request.form.get('race_key', '')[:40]
    blocked = _protected_refusal(f'Verification {action or "review"}', verification_data.DB)
    if blocked:
        flash(blocked, 'warning')
        return _verification_redirect(status=request.form.get('back_status', ''))
    reviewer, note = request.form.get('reviewer', '')[:80], request.form.get('note', '')[:300]
    try:
        with writer(f'verification_{action}') as conn:
            if action == 'approve':
                rv.approve(conn, key, reviewer, note, confirmed=request.form.get('confirm') == 'yes')
            elif action == 'reject':
                rv.reject(conn, key, reviewer, note)
            elif action == 'reopen':
                rv.reopen(conn, key, reviewer, note)
            else:
                raise rv.ChartRefused('unknown action')
    except (rv.ChartRefused, OSError, sqlite3.Error) as exc:
        flash(f'{key}: {exc}', 'error')
    else:
        flash(f'{key}: {action} recorded by {reviewer}.', 'success')
    return _verification_redirect(status=request.form.get('back_status', ''))


# OAKLAWN_HORSE_HISTORY_V1_BEGIN
def _page_arg(name):
    try:
        return max(1, min(99999, int(request.args.get(name, 1))))
    except (TypeError, ValueError):
        return 1


@app.get('/results/horses')
def horse_search():
    """Database page tab: horse search. Nothing is listed until Search is pressed."""
    import horse_history as hh
    query = request.args.get('q', '')
    submitted = 'q' in request.args
    found = hh.STORE.search(query, _page_arg('page')) if submitted else None
    imported = []
    if submitted:
        import unified_import_v1 as ui
        try:
            imported = ui.ImportStore().search_entries(query)
        except (ui.ImportRefused, OSError, sqlite3.Error):
            imported = []
    return render_template('horse_search.html', nav='horses', tab='horses', q=query,
                           submitted=submitted, found=found, available=hh.STORE.available(), imported=imported)


def _render_profile(profile, endpoint, **route_args):
    import horse_history as hh
    filters = hh.parse_filters(request.args)
    rp, wp = _page_arg('rp'), _page_arg('wp')
    races = hh.filter_page(profile['races'], filters, rp)
    workouts = hh.filter_page(profile['workouts']['rows'], filters, wp)

    def page_url(**changes):
        args = {**route_args, **{k: v for k, v in filters.items() if v and not (k, v) in (('kind', 'all'), ('order', 'desc'))},
                'rp': races['page'], 'wp': workouts['page'], **changes}
        return url_for(endpoint, **{k: v for k, v in args.items() if v not in ('', None)})

    tracks = sorted({r['track'] for r in profile['races'] + profile['workouts']['rows'] if r.get('track')})
    return render_template('horse_profile.html', nav='horses', tab='horses', p=profile, f=filters,
                           races=races, workouts=workouts, page_url=page_url, tracks=tracks,
                           surfaces=hh.SURFACES, clear_url=url_for(endpoint, **route_args),
                           distances=hh.distance_options(profile['races'], profile['workouts']['rows']))


@app.get('/results/horses/id/<registration_id>')
def horse_profile(registration_id):
    import horse_history as hh
    profile = hh.STORE.profile(registration_id[:20])
    if profile is None:
        flash(f'No horse with registration ID {registration_id[:20]} in the Equibase 2023 database.', 'warning')
        return redirect(url_for('horse_search'))
    return _render_profile(profile, 'horse_profile', registration_id=profile['registration_id'])


@app.get('/results/horses/unresolved')
def horse_unresolved():
    import horse_history as hh
    race_key, entry_key = request.args.get('race_key', '')[:40], request.args.get('entry_key', '')[:120]
    if not race_key or not entry_key:              # nothing to look up: answer at once
        abort(404)
    profile = hh.STORE.unresolved_entry(race_key, entry_key)
    if profile is None:
        abort(404)
    return _render_profile(profile, 'horse_unresolved', race_key=race_key, entry_key=entry_key)
# OAKLAWN_HORSE_HISTORY_V1_END

if __name__ == '__main__':
    port = int(os.environ.get('OAKLAWN_STUDIO_PORT', '8501'))
    print(f'Oaklawn Studio: http://127.0.0.1:{port}', flush=True)
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False, threaded=True)
