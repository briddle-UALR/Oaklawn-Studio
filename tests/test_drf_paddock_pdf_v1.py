"""Positioned synthetic spans for the DRF text-PDF layout."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import drf_paddock_pdf_v1 as drf
import unified_import_v1 as imports


def span(x, y, text, font='PaddockExt650925', *, advance=2.63):
    chars = [{'c': char, 'origin': (x + i * advance, y),
              'bbox': (x + i * advance, y - 7, x + (i + 1) * advance, y + 2)}
             for i, char in enumerate(text)]
    return {'origin': (x, y), 'bbox': (x, y - 7, x + len(text) * advance, y + 2), 'chars': chars, 'font': font}


class Page:
    rect = SimpleNamespace(width=612)

    def __init__(self, number, program, name, prior=()):
        self.number = number
        self.spans = [span(22, 25, 'Daily Racing Form'), span(390, 25, 'Oaklawn Park (12/8/2025)'),
                      *prior, span(35, 134, name, drf.HORSE_FONT), span(23, 141, program, drf.PROGRAM_FONT),
                      span(23, 152, '7-2'), span(386, 133, 'Life 5 2 0 1 $8,000 64'),
                      span(28, 170, 'TimeformUS Pace: Early 89 Late 62'),
                      span(19, 182, '5ä25=6'), span(43, 182, 'OPfst'),
                      span(68, 182, '6ôf', 'PaddockExt600925'), span(190, 165, 'Tr: Person Name J(>) 2025:(37 4 .11)'),
                      span(19, 165, 'PERSON K (1 0 0 0 .00) 2025: (17 3 .18)', 'PaddockExt700925-Bold'),
                      span(234.86, 182, '64', 'PaddockExt850925-Bold', advance=3.44),
                      span(245.4, 182, '3/8'), span(305.6, 182, '2©'), span(318.9, 182, 'Rider K', 'PaddockExt620925'),
                      span(19, 208, 'WORKS:'), span(47, 208, '21 ä 25OP 4f fst :48© B 3/12')]

    def get_text(self, kind=None):
        if kind == 'rawdict':
            return {'blocks': [{'lines': [{'spans': self.spans}]}]}
        return f'Daily Racing Form\nOaklawn Park (12/8/2025)\nOP, race 1, page:{self.number}\n'


class PaddockTests(unittest.TestCase):
    def test_continuation_preserves_printed_values_and_provider(self):
        prior = [span(19, 90, '10å25=4'), span(43, 90, 'OP fst'), span(68, 90, '1Â', 'PaddockExt600925'),
                 span(208.2, 90, '-0', 'Times-Roman', advance=3.73), span(219, 90, '2/12'),
                 span(269.01, 90, '8¦ 12¦'), span(292.85, 90, 'Rider K', 'PaddockExt620925'),
                 span(19, 99, 'WORKS:'), span(47, 99, '11ä25 TP ú 4f fst :50§ Bg 3/4 2ä25Sartr.t4f fm :49.12 B 3/8')]
        parsed = imports._from_drf(drf.parse([Page(1, '1', 'Runner Alpha'), Page(2, '2', 'Runner Beta', prior)]), 'pdf', [])
        self.assertEqual((parsed['track'], parsed['race_date'], parsed['document_class']), ('OP', '2025-12-08', 'PRE_RACE_CARD'))
        race, = parsed['races']
        self.assertEqual(race['extra']['pages'], '1, 2')
        a, b = race['entries']
        self.assertEqual((a['program_number'], a['morning_line'], b['program_number']), ('1', '7-2', '2'))
        self.assertIsNone(a['registration_id'])
        self.assertIsNone(a['result'])
        self.assertEqual(a['extra']['timeformus_early_pace'], 89)
        self.assertEqual(a['extra']['lifetime_printed'], 'Life 5 2 0 1 $8,000 64')
        self.assertEqual([(p['past_date'], p['official_finish']) for p in a['pp_lines']], [('2025-11-05', 2), ('2025-10-10', 12)])
        self.assertEqual((a['pp_lines'][0]['speed_figure'], a['pp_lines'][0]['track_condition']), (64, 'fst'))
        self.assertEqual([p['distance_text'] for p in a['pp_lines']], ['6½f', '1 1/16 mi'])
        self.assertEqual(a['pp_lines'][1]['speed_figure'], 0)
        self.assertIn('"beyer_printed": "-0"', a['pp_lines'][1]['detail_json'])
        self.assertIn('DRF Beyer Speed Figure', a['pp_lines'][0]['detail_json'])
        self.assertEqual([(w['work_track'], w['timing_raw']) for w in a['workouts']],
                         [('OP', ':48 4/5'), ('TP', ':50 2/5'), ('Sar', ':49.12')])
        self.assertEqual(a['trainer_name'], 'Person Name J')
        self.assertEqual(a['extra']['trainer_current_printed'], '(—) 2025:(37 4 .11)')
        self.assertEqual(a['jockey_name'], 'PERSON K')

    def test_printed_dashes_and_card_day_workout(self):
        prior = [span(19, 90, '10å25=4'), span(43, 90, 'OP fst'), span(68, 90, '6f', 'PaddockExt600925'),
                 span(212, 90, '-', 'PaddockExt850925-Bold', advance=3.66),
                 span(219, 90, '2/6'), span(281.6, 90, '-'), span(292.85, 90, 'Rider K', 'PaddockExt620925'),
                 span(19, 99, 'WORKS:'), span(47, 99, '8ã25OP 4f fst :48 B 3/12')]
        result = drf.parse([Page(1, '1', 'Runner Alpha'), Page(2, '2', 'Runner Beta', prior)])
        observed = {(f['field'], f['status'], f['raw_value']) for f in result['flags']}
        self.assertIn(('official_finish', 'UNKNOWN', '-'), observed)
        self.assertIn(('speed_figure', 'UNKNOWN', '-'), observed)
        self.assertIn(('workouts', 'INFO', '2025-12-08'), observed)

    def test_duplicate_program_and_noncontiguous_page_are_refused(self):
        with self.assertRaisesRegex(drf.DrfError, 'ambiguous program'):
            drf.parse([Page(1, '1', 'Runner Alpha'), Page(2, '1', 'Runner Beta')])
        with self.assertRaisesRegex(drf.DrfError, 'footer'):
            drf.parse([Page(2, '1', 'Runner Alpha')])

    def test_page_without_new_horse_continues_previous_entry(self):
        tail = Page(2, '2', 'Runner Beta')
        tail.spans = tail.spans[:2] + [span(19, 90, 'WORKS:'), span(47, 90, '20ä25OP 4f fst :48§ B 7/12')]
        parsed = drf.parse([Page(1, '1', 'Runner Alpha'), tail, Page(3, '2', 'Runner Beta')])
        race, = parsed['races']
        self.assertEqual([len(e['workouts']) for e in race['entries']], [2, 1])
        self.assertEqual(race['extra']['pages'], '1, 2, 3')

    def test_bottom_trainer_row_uses_positioned_footer(self):
        page = Page(1, '1', 'Runner Alpha')
        page.spans += [span(19, 761, 'TRAINER: Dirt (12 .25 $1.20)'), span(19, 769, 'OP, race 1, page:1')]
        result = drf.parse([page])
        self.assertEqual(result['races'][0]['entries'][0]['extra']['trainer_splits_printed'],
                         'TRAINER: Dirt (12 .25 $1.20)')

    def test_printed_race_header_recovers_fractional_distance_and_complete_conditions(self):
        header = drf._printed_header(
            'Oaklawn Park (12/8/2025)\nOaklawn Park 1 Â MILES (1:41¦) ç Clm 20000 Purse $30,000 for Fillies\n'
            'and Mares. Claiming Price $20,000.\nPost time: 1:28 CT\nWagers: Exacta', 'Oaklawn Park')
        self.assertEqual((header['distance_furlongs'], header['distance_text'], header['distance_printed']),
                         (8.5, '1 1/16 Miles', '1 Â MILES'))
        self.assertEqual((header['race_type'], header['purse_usd'], header['post_time_raw']), ('Claiming', 30000, '1:28 CT'))
        self.assertIsNone(header['surface'])
        self.assertEqual(header['conditions'], 'for Fillies and Mares. Claiming Price $20,000.')

    def test_surface_requires_current_race_header_label(self):
        header = drf._printed_header(
            'Oaklawn Park 5 ô Furlongs (1:03) Turf Alw 10000N1X Purse $15,000\nConditions refer to Dirt.\n'
            'Post time: 3:05 CT', 'Oaklawn Park')
        self.assertEqual((header['surface'], header['distance_furlongs']), ('Turf', 5.5))

    def test_reviewed_reextraction_preserves_saved_edits_and_refuses_replay(self):
        fresh = imports._from_drf(drf.parse([Page(1, '1', 'Runner Alpha'), Page(2, '2', 'Runner Beta')]), 'pdf', [])
        old = imports._from_drf(drf.parse([Page(1, '1', 'Runner Alpha'), Page(2, '2', 'Runner Beta')]), 'pdf', [])
        for entry in old['races'][0]['entries']:
            entry['trainer_name'] = 'Person Name J(>)'
            entry['pp_lines'][0]['official_finish'] = entry['pp_lines'][0]['speed_figure'] = None
            entry['workouts'] = []
        fresh['races'][0].update(post_time_raw='1:28 CT', race_type='Claiming')
        pdf = b'%PDF-1.4\nmock'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {imports.DEV_DIR_ENV: tmp}):
            store = imports.ImportStore()
            with patch.object(imports, 'detect_and_parse', return_value=old):
                job = store.preview(pdf, 'card.pdf')
            job_id = job['job_id']
            store.save(job_id, {'entry-0-0-trainer_name': 'Manual value', 'line-0-0-0-speed_figure': '45',
                                'race-0-race_type': 'Allowance'}, 'Reviewer')
            before = store.current_version(job_id)
            with patch.object(imports, 'detect_and_parse', return_value=fresh):
                self.assertEqual(store.preview(pdf, 'renamed.pdf')['status'], 'DUPLICATE')
                proposal = store.drf_reextraction(job_id)
                self.assertEqual(before['token'], store.current_version(job_id)['token'])
                with self.assertRaises(imports.ImportConflict):
                    store.correct(job_id, {}, reviewer='Reviewer', reason='Checked PDF', base_token=before['token'],
                                  drf_token='invalid')
                store.correct(job_id, {}, reviewer='Reviewer', reason='Checked PDF', base_token=before['token'],
                              drf_token=proposal['token'])
                self.assertEqual(store.drf_reextraction(job_id)['diffs'], [])
                with self.assertRaises(imports.ImportConflict):
                    store.correct(job_id, {}, reviewer='Reviewer', reason='Checked PDF', base_token=before['token'],
                                  drf_token=proposal['token'])
            current = store.current_version(job_id)['races'][0]
            self.assertEqual((current['race']['post_time_raw'], current['race']['race_type']), ('1:28 CT', 'Allowance'))
            a, b = current['entries']
            self.assertEqual((a['trainer_name'], b['trainer_name']), ('Manual value', 'Person Name J'))
            a, b = store.entry_detail(a['entry_id']), store.entry_detail(b['entry_id'])
            self.assertEqual([e['pp_lines'][0]['official_finish'] for e in (a, b)], [2, 2])
            self.assertEqual([e['pp_lines'][0]['speed_figure'] for e in (a, b)], [45, 64])
            self.assertEqual([len(e['workouts']) for e in (a, b)], [1, 1])
            self.assertEqual(store.entry_detail(before['races'][0]['entries'][1]['entry_id'])['trainer_name'], 'Person Name J(>)')


if __name__ == '__main__':
    unittest.main()
