"""Phase 2D S5A: the offline OCR validation harness (tools/ocr_validation_v1.py).

Every page here is SYNTHETIC (tests/phase2b_fixtures.py invents the names and values; only the layout follows a DRF
page), and every reference value is typed from what that synthetic page PRINTS, never from OCR output. Nothing here
measures real OCR accuracy. All files live in temporary folders; protected databases are checked unchanged."""
import csv
import hashlib
import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import ocr_validation_v1 as ov
import phase2b_fixtures as fx
import unified_import_v1 as ui
from test_unified_import_v1 import file_state

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'
SHA = 'a' * 64
RACE = dict(track='BEL', race_date='2011-05-06', race_number='8')


def row(record, field, value='', *, status='VALUE', position='', line_date='', program='', sha=SHA, kind='SYNTHETIC',
        reference='CHECKED', derived='PRINTED', race=RACE):
    return dict(source_kind=kind, document_sha256=sha, page_id='SYN-p1', page_number='1', **race, entry_position=str(position),
                program_number=program, line_date=line_date, record=record, field=field, value=str(value),
                value_status=status, printed_or_derived=derived, reference_status=reference,
                checked_by='Tester' if reference == 'CHECKED' else '', check_method='typed from the synthetic layout',
                notes='synthetic')


def parsed(entries, *, race_number=8, flags=(), track='BEL', race_date='2011-05-06', extra_races=()):
    """A synthetic extraction in the importer's normalized shape (what drf_pp_adapter_v1 returns)."""
    def entry(e):
        base = {'program_number': None, 'post_position': None, 'horse_name': None, 'jockey_name': None, 'trainer_name': None,
                'weight_lbs': None, 'morning_line': None, 'sire': None, 'dam': None, 'pp_lines': [], 'workouts': [], 'result': None}
        return base | e
    races = [{'race_number': race_number, 'distance_text': '6 Furlongs', 'race_type': 'Allowance Optional Claiming',
              'purse_usd': 54000, 'entries': [entry(e) for e in entries]}] + list(extra_races)
    return {'status': 'PREVIEWED', 'provider': 'DRF', 'track': track, 'race_date': race_date, 'races': races,
            'flags': list(flags)}


class HarnessCase(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {ui.DEV_DIR_ENV: str(self.tmp / 'no store')}))
        self.before_files, self.persistent = file_state(), PERSISTENT_DEV.exists()

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)                  # protected databases untouched
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent)
        self.assertFalse((self.tmp / 'no store').exists())                  # no import store was created

    def refs(self, rows, name='refs.csv'):
        path = self.tmp / name
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=ov.COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return ov.load_references(path)

    def run_fake(self, rows, extraction, *, page=b'synthetic page bytes'):
        """Evaluate with an injected extraction (the page bytes only fix the document SHA-256)."""
        rows = [dict(r, document_sha256=hashlib.sha256(page).hexdigest()) for r in rows]
        return ov.evaluate(self.refs(rows), [('page.png', page)], extractor=lambda data, name: extraction)


# --- the reference template and its validation ---------------------------------------------------------------------
class ReferenceTests(HarnessCase):
    def test_the_template_loads_and_measures_nothing(self):
        copy = self.tmp / 'template.csv'
        copy.write_bytes((ROOT / 'docs' / 'OCR_REFERENCE_TEMPLATE.csv').read_bytes())
        refs = ov.load_references(copy)
        self.assertTrue(refs and all(r['source_kind'] == 'SYNTHETIC' and r['reference_status'] == 'UNCHECKED' for r in refs))
        self.assertEqual({r['record'] for r in refs}, set(ov.FIELDS))
        report = ov.evaluate(refs, [])
        self.assertEqual(report['totals']['checked_rows'], 0)                # unchecked rows are never measured
        self.assertEqual(report['totals']['unchecked_excluded'], len(refs))
        with self.assertRaisesRegex(ov.HarnessError, 'outside the project'):
            ov.load_references(ROOT / 'docs' / 'OCR_REFERENCE_TEMPLATE.csv')

    def test_invalid_or_ambiguous_references_are_refused(self):
        ok = row('entry', 'jockey_name', 'RIDER A', position=1)
        cases = [
            (dict(ok, value_status='MAYBE'), 'value_status'),
            (dict(ok, reference_status='DONE'), 'reference_status'),
            (dict(ok, source_kind='OCR'), 'source_kind'),
            (dict(ok, document_sha256='abc'), 'SHA-256'),
            (dict(ok, record='result'), 'record must be'),
            (dict(ok, field='finish_position'), 'not a printed field'),     # no result of the race itself
            (dict(ok, entry_position=''), 'horse names are never used'),
            (dict(ok, race_date='06/05/11'), 'identify the race'),
            (dict(ok, value=''), 'needs a value'),
            (dict(ok, value_status='BLANK'), 'must have an empty value'),
            (dict(ok, checked_by=''), 'checked_by'),
            (row('running_line', 'speed_figure', 90, position=1, line_date='07May11'), 'future-data leakage'),
            (row('workout', 'timing_raw', ':48', position=1, line_date=''), 'line_date'),
        ]
        for bad, message in cases:
            with self.assertRaisesRegex(ov.HarnessError, message, msg=message):
                self.refs([bad])
        with self.assertRaisesRegex(ov.HarnessError, 'duplicate'):
            self.refs([ok, dict(ok)])
        with self.assertRaisesRegex(ov.HarnessError, 'no rows'):
            self.refs([])
        (self.tmp / 'cols.csv').write_text('source_kind,value\nSYNTHETIC,1\n', encoding='utf-8')
        with self.assertRaisesRegex(ov.HarnessError, 'lacks column'):
            ov.load_references(self.tmp / 'cols.csv')
        (self.tmp / 'bin.csv').write_bytes(b'\xff\xfe\x00bad')
        with self.assertRaisesRegex(ov.HarnessError, 'UTF-8'):
            ov.load_references(self.tmp / 'bin.csv')


# --- comparison outcomes, normalization, matching -------------------------------------------------------------------
class ComparisonTests(HarnessCase):
    ENTRY = {'horse_name': 'Synthetic Starlight', 'jockey_name': 'RIDER A', 'weight_lbs': 121, 'trainer_name': 'Trainer Alpha',
             'pp_lines': [{'past_date': '2010-11-25', 'past_track': 'Aqu', 'speed_figure': 92, 'official_finish': 1,
                           'odds_raw': '3.75', 'past_race_number': 5, 'distance_text': '6f'}],
             'workouts': [{'work_date': '2011-04-30', 'work_track': 'Bel', 'timing_raw': ':48', 'ranking': '5/20',
                           'distance_text': '4f'}]}

    def outcome(self, report, field):
        return report['by_field'][field]

    def test_exact_normalized_incorrect_and_missing_are_counted_separately(self):
        rows = [row('entry', 'horse_name', 'Synthetic Starlight', position=1),               # exact
                row('entry', 'jockey_name', 'Rider A', position=1),                          # case only: normalized
                row('race', 'purse_usd', '$54,000'),                                         # number format: normalized
                row('race', 'race_type', 'ALLOWANCE OPTIONAL CLAIMING'),                     # case only: normalized
                row('entry', 'weight_lbs', 124, position=1),                                 # wrong number
                row('entry', 'trainer_name', 'Trainer A1pha', position=1),                   # l vs 1: never normalized away
                row('entry', 'sire', 'Imaginary Sire', position=1),                          # not extracted: missing
                row('entry', 'dam', status='BLANK', position=1),                             # blank and left blank
                row('entry', 'morning_line', status='UNREADABLE', position=1),               # excluded
                row('entry', 'post_position', 3, position=1, reference='UNCHECKED')]         # excluded
        report = self.run_fake(rows, parsed([self.ENTRY]))
        t = report['totals']
        self.assertEqual((t['checked_rows'], t['value_rows'], t['blank_rows']), (9, 7, 1))
        self.assertEqual(t['exact_match'], {'n': 1, 'of': 7, 'rate': round(1 / 7, 4)})
        self.assertEqual(t['normalized_match']['n'], 4)
        self.assertEqual(t['matched_only_after_normalization'], 3)            # the effect of normalization, shown
        self.assertEqual((t['incorrect']['n'], t['incorrect_unflagged']), (2, 2))
        self.assertEqual((t['missing']['n'], t['missing_unflagged']), (1, 1))
        self.assertEqual(t['coverage'], {'n': 6, 'of': 7, 'rate': round(6 / 7, 4)})
        self.assertEqual((t['blank_correct']['n'], t['unreadable_in_reference_excluded'], t['unchecked_excluded']), (1, 1, 1))
        self.assertEqual(report['by_field_kind']['number']['incorrect']['n'], 1)
        self.assertEqual(report['by_field_kind']['text']['incorrect']['n'], 1)
        self.assertIn('letter/digit confusion (one character)', report['error_categories'])
        self.assertIn('wrong number', report['error_categories'])

    def test_normalization_never_masks_a_misread_character(self):
        for printed, read in (('RIDER O', 'RIDER 0'), ('Bel', 'BeI'), ('5/20', '5/2O'), ('92', '82'), (':48', ':4B')):
            self.assertNotEqual(ov.norm_text(printed), ov.norm_text(read), (printed, read))
        self.assertEqual(ov.norm_number('$54,000'), ov.norm_number('54000'))
        self.assertIsNone(ov.norm_number('5O'))
        self.assertEqual((ov.norm_date('25Nov10'), ov.norm_date('11/25/2010'), ov.norm_date('2010-11-25')), ('2010-11-25',) * 3)
        self.assertIsNone(ov.norm_date('31Feb10'))

    def test_flags_separate_abstention_from_silent_errors(self):
        flags = [{'race_i': 0, 'record': 'horse Synthetic Starlight', 'field': 'jockey_name', 'status': 'NEEDS_REVIEW'},
                 {'race_i': 0, 'record': 'horse Synthetic Starlight', 'field': 'sire', 'status': 'UNKNOWN'},
                 {'race_i': 0, 'record': 'horse Synthetic Starlight / line 2010-11-25', 'field': 'speed_figure', 'status': 'INFO'}]
        rows = [row('entry', 'jockey_name', 'RIDER B', position=1), row('entry', 'sire', 'Imaginary Sire', position=1),
                row('running_line', 'speed_figure', 93, position=1, line_date='25Nov10')]
        t = self.run_fake(rows, parsed([self.ENTRY], flags=flags))['totals']
        self.assertEqual((t['incorrect']['n'], t['incorrect_unflagged']), (2, 1))   # flagged jockey; unflagged figure (INFO is no flag)
        self.assertEqual((t['missing']['n'], t['missing_flagged_abstention'], t['missing_unflagged']), (1, 1, 0))

    def test_extra_values_where_the_page_is_blank(self):
        t = self.run_fake([row('entry', 'jockey_name', status='BLANK', position=1)], parsed([self.ENTRY]))['totals']
        self.assertEqual((t['blank_correct']['n'], t['extra_values_where_blank']), (0, 1))

    def test_wrong_race_entry_or_line_associations_are_match_failures(self):
        rows = [row('entry', 'horse_name', 'Synthetic Starlight', position=1),
                row('entry', 'horse_name', 'Another Example', position=2),
                row('running_line', 'speed_figure', 86, position=2, line_date='08Apr11'),
                row('entry', 'horse_name', 'Third Horse', position=3),
                row('entry', 'horse_name', 'Other Race Horse', position=1, race=dict(RACE, race_number='9'))]
        moved = dict(self.ENTRY, pp_lines=self.ENTRY['pp_lines'] + [{'past_date': '2011-04-08', 'speed_figure': 86}])
        report = self.run_fake(rows, parsed([moved, {'horse_name': 'Another Example'}]))   # line under the wrong horse
        t = report['totals']
        self.assertEqual(t['match_failures_by_kind'], {'NO_RACE_MATCH': 1, 'NO_ENTRY_MATCH': 1, 'NO_LINE_MATCH': 1})
        self.assertEqual(t['exact_match']['n'], 2)
        swapped = self.run_fake(rows[:2], parsed([{'horse_name': 'Another Example'}, self.ENTRY]))['totals']
        self.assertEqual((swapped['incorrect']['n'], swapped['exact_match']['n']), (2, 0))   # misalignment shows as errors

    def test_repeated_horse_names_are_never_merged(self):
        rows = [row('entry', 'horse_name', 'Same Name', position=1), row('entry', 'jockey_name', 'RIDER A', position=1),
                row('entry', 'horse_name', 'Same Name', position=2), row('entry', 'jockey_name', 'RIDER B', position=2)]
        both = self.run_fake(rows, parsed([{'horse_name': 'Same Name', 'jockey_name': 'RIDER A'},
                                           {'horse_name': 'Same Name', 'jockey_name': 'RIDER B'}]))['totals']
        self.assertEqual(both['exact_match'], {'n': 4, 'of': 4, 'rate': 1.0})
        dropped = self.run_fake(rows, parsed([{'horse_name': 'Same Name', 'jockey_name': 'RIDER A'}]))['totals']
        self.assertEqual(dropped['match_failures_by_kind'], {'NO_ENTRY_MATCH': 2})   # the second horse is missing, not merged
        self.assertEqual(dropped['exact_match']['n'], 2)

    def test_program_numbers_match_when_both_sides_have_them(self):
        rows = [row('entry', 'jockey_name', 'RIDER A', position=1, program='1A'),
                row('entry', 'jockey_name', 'RIDER B', position=2, program='2')]
        reordered = parsed([{'program_number': '2', 'jockey_name': 'RIDER B'}, {'program_number': '1A', 'jockey_name': 'RIDER A'}])
        self.assertEqual(self.run_fake(rows, reordered)['totals']['exact_match']['n'], 2)

    def test_later_information_on_the_pre_race_card_is_counted(self):
        leaky = dict(self.ENTRY, pp_lines=self.ENTRY['pp_lines'] + [{'past_date': '2011-05-07'}], result={'finish_position': 1})
        report = self.run_fake([row('entry', 'horse_name', 'Synthetic Starlight', position=1)], parsed([leaky]))
        self.assertEqual(report['leakage_values'], 2)

    def test_reports_are_redacted_deterministic_and_show_denominators(self):
        rows = [row('entry', 'trainer_name', 'Trainer A1pha', position=1), row('entry', 'jockey_name', 'RIDER A', position=1)]
        first = self.run_fake(rows, parsed([self.ENTRY]))
        again = self.run_fake(list(reversed(rows)), parsed([self.ENTRY]))
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(again, sort_keys=True))
        text = json.dumps(first) + ov.render_markdown(first)
        for printed in ('Trainer', 'Alpha', 'A1pha', 'RIDER', 'Synthetic'):
            self.assertNotIn(printed, text)                                  # values never appear, only their shapes
        example = first['redacted_examples']['letter/digit confusion (one character)'][0]
        self.assertEqual((example['reference_shape'], example['extracted_shape']), ('Aaaaaaa A9aaa', 'Aaaaaaa Aaaaa'))
        self.assertIn('1 of 2', ov.render_markdown(first))

    def test_benchmark_status_needs_three_checked_real_pages(self):
        report = self.run_fake([row('entry', 'jockey_name', 'RIDER A', position=1)], parsed([self.ENTRY]))
        self.assertIn('REAL OCR BENCHMARK PENDING', report['benchmark_status'])
        self.assertIn('NOT MEASURED', report['benchmark_status'])
        self.assertIn('SYNTHETIC', ov.render_markdown(report))
        # Gate logic only: these "REAL_PAGE" rows are synthetic stand-ins and measure nothing.
        pages = [(f'p{i}.png', f'page {i}'.encode()) for i in range(3)]
        refs = [row('entry', 'jockey_name', 'RIDER A', position=1, kind='REAL_PAGE', sha=hashlib.sha256(d).hexdigest())
                for _n, d in pages]
        for count, expected in ((2, 'PENDING'), (3, 'REAL OCR BENCHMARK: 3')):
            out = ov.evaluate(self.refs(refs[:count], f'r{count}.csv'), pages[:count], extractor=lambda d, n: parsed([self.ENTRY]))
            self.assertIn(expected, out['benchmark_status'])

    def test_failed_unsupported_and_unmatched_documents_are_reported(self):
        def boom(data, name):
            raise ui.ImportRefused('the image could not be read (UnidentifiedImageError)')
        rows = [row('entry', 'jockey_name', 'RIDER A', position=1)]
        page = b'damaged'
        sha = hashlib.sha256(page).hexdigest()
        out = ov.evaluate(self.refs([dict(rows[0], document_sha256=sha)]), [('x.png', page)], extractor=boom)
        self.assertEqual((out['documents'][0]['status'], out['totals']['document_failed']), ('EXTRACTION_FAILED', 1))
        self.assertIn('could not be read', out['documents'][0]['reason'])
        other = ov.evaluate(self.refs([dict(rows[0], document_sha256=sha)], 'o.csv'), [('x.html', page)],
                            extractor=lambda d, n: {'status': 'UNSUPPORTED', 'provider': 'SAVED_HTML'})
        self.assertEqual(other['documents'][0]['status'], 'EXTRACTION_FAILED')
        missing = ov.evaluate(self.refs(rows, 'm.csv'), [('unrelated.png', b'unrelated')], extractor=lambda d, n: parsed([]))
        self.assertEqual({d['status'] for d in missing['documents']}, {'NOT_SUPPLIED', 'NO_REFERENCES'})
        with self.assertRaisesRegex(ov.HarnessError, 'twice'):
            ov.evaluate(self.refs(rows, 't.csv'), [('a.png', b'x'), ('b.png', b'x')])


# --- the current extraction pipeline, unchanged, on synthetic pages ---------------------------------------------------
class PipelineTests(HarnessCase):
    """Reference values typed from the synthetic page's PRINTED text (tests/phase2b_fixtures.DRF_HORSES)."""
    @staticmethod
    def printed_rows(sha):
        r = lambda *a, **k: row(*a, sha=sha, **k)
        return [r('race', 'race_type', 'ALLOWANCE OPTIONAL CLAIMING'), r('race', 'purse_usd', '$54,000'),
                r('entry', 'horse_name', 'Synthetic Starlight', position=1), r('entry', 'jockey_name', 'RIDER A', position=1),
                r('entry', 'trainer_name', 'Trainer Alpha', position=1), r('entry', 'weight_lbs', 121, position=1),
                r('entry', 'sire', 'Imaginary Sire', position=1), r('entry', 'program_number', status='BLANK', position=1),
                r('running_line', 'speed_figure', 92, position=1, line_date='25Nov10'),
                r('running_line', 'official_finish', 1, position=1, line_date='25Nov10'),
                r('running_line', 'odds_raw', '3.75', position=1, line_date='25Nov10'),
                r('running_line', 'speed_figure', 88, position=1, line_date='28Oct10'),
                r('workout', 'timing_raw', ':48', position=1, line_date='Apr30', derived='DERIVED') | {'line_date': '2011-04-30'},
                r('workout', 'ranking', '5/20', position=1, line_date='2011-04-30'),
                r('entry', 'horse_name', 'Another Example', position=2), r('entry', 'weight_lbs', 123, position=2),
                r('running_line', 'speed_figure', 86, position=2, line_date='08Apr11')]

    def test_the_text_layer_pipeline_is_measured_end_to_end(self):
        pdf = fx.drf_pdf()
        sha = hashlib.sha256(pdf).hexdigest()
        report = ov.evaluate(self.refs(self.printed_rows(sha)), [('synthetic_drf.pdf', pdf)])
        t = report['totals']
        self.assertEqual(report['documents'][0]['status'], 'EVALUATED')
        self.assertEqual((t['value_rows'], t['match_failures'], t['incorrect']['n'], t['missing']['n']), (16, 0, 0, 0))
        self.assertEqual(t['matched_only_after_normalization'], 2)            # race type case, purse format
        self.assertEqual(t['blank_correct']['n'], 1)                           # no program number invented
        self.assertEqual(report['leakage_values'], 0)                          # the printed future line is not on the card
        self.assertEqual(t['derived_rows'], 1)
        self.assertIn('PENDING', report['benchmark_status'])

    def test_damaged_and_unsupported_pages_fail_clearly(self):
        cases = [(b'\x89PNG\r\n\x1a\n' + b'\x00' * 40, 'broken.png'), (b'<html><body>Race 1</body></html>', 'page.html'),
                 (fx.drf_pdf()[:300], 'truncated.pdf')]
        for data, name in cases:
            sha = hashlib.sha256(data).hexdigest()
            report = ov.evaluate(self.refs([row('entry', 'jockey_name', 'RIDER A', position=1, sha=sha)], f'{name}.csv'),
                                 [(name, data)])
            self.assertEqual(report['documents'][0]['status'], 'EXTRACTION_FAILED', name)
            self.assertTrue(report['documents'][0]['reason'], name)
            self.assertEqual(report['totals']['document_failed'], 1)

    @unittest.skipUnless(ui.ocr_available(), 'OCR dependency (rapidocr-onnxruntime) is not installed')
    def test_the_current_ocr_engine_runs_through_the_harness(self):
        """About a minute: the existing RapidOCR path on a rendered synthetic page. No accuracy is asserted or claimed."""
        png = fx.render_png(fx.drf_pdf())
        sha = hashlib.sha256(png).hexdigest()
        report = ov.evaluate(self.refs(self.printed_rows(sha)), [('synthetic_drf.png', png)])
        t = report['totals']
        self.assertEqual(report['documents'][0]['status'], 'EVALUATED')
        self.assertEqual(t['checked_rows'], 17)
        self.assertEqual(t['exact_match']['of'], t['value_rows'])
        self.assertEqual(report['leakage_values'], 0)
        self.assertIn('NOT MEASURED', report['benchmark_status'])


# --- offline, output location, no stores ---------------------------------------------------------------------------
class SafetyTests(HarnessCase):
    def project_files(self):
        skip = {'data', '.git', '__pycache__', '.venv'}
        return {p for p in ROOT.rglob('*') if p.is_file() and not skip & set(p.relative_to(ROOT).parts)}

    def test_the_command_line_is_offline_and_writes_only_its_new_report_folder(self):
        pdf = fx.drf_pdf()
        page = self.tmp / 'pages' / 'synthetic_drf.pdf'
        page.parent.mkdir()
        page.write_bytes(pdf)
        refs = self.tmp / 'refs.csv'
        with open(refs, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=ov.COLUMNS)
            w.writeheader()
            w.writerows(PipelineTests.printed_rows(hashlib.sha256(pdf).hexdigest()))
        before, out = self.project_files(), self.tmp / 'report'

        def no_network(*a, **k):
            raise AssertionError('network access attempted')
        with patch.object(socket.socket, 'connect', no_network), patch.object(urllib.request, 'urlopen', no_network), \
                patch('builtins.print'):
            self.assertEqual(ov.main(['--references', str(refs), '--page', str(page), '--out', str(out)]), 0)
            self.assertEqual(ov.main(['--references', str(refs), '--page', str(page), '--out', str(out)]), 2)   # never overwrites
            self.assertEqual(ov.main(['--references', str(refs), '--page', str(page), '--out', str(ROOT / 's5a_report')]), 2)
            self.assertEqual(ov.main(['--references', str(refs), '--page', str(ROOT / 'tools' / 'ocr_validation_v1.py')]), 2)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['report.json', 'report.md'])
        self.assertEqual(self.project_files(), before)                       # nothing written inside the project
        self.assertFalse((ROOT / 's5a_report').exists())
        self.assertNotIn('Synthetic Starlight', (out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(sha_of(page), hashlib.sha256(pdf).hexdigest())     # the page itself is never changed

    def test_the_harness_has_no_database_network_or_training_code(self):
        source = (ROOT / 'tools' / 'ocr_validation_v1.py').read_text(encoding='utf-8')
        for forbidden in ('import sqlite3', 'import requests', 'import urllib', 'import socket', 'import subprocess',
                          'ImportStore', '.connect(', 'training_gate', 'fit(', 'webbrowser'):
            self.assertNotIn(forbidden, source)


def sha_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == '__main__':
    unittest.main()
