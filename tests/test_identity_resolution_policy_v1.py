"""Synthetic tests for tools/identity_resolution_policy_v1.py (TASK OAKLAWN-IDENTITY-SYNTHETIC-TODO-V1).

Every horse, race, ID and hash here is invented. The module is pure: these tests also prove it opens no database,
writes no file and is not called by any application, import, collection or training code."""
import ast
import builtins
import hashlib
import io
import os
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools')]
import identity_resolution_policy_v1 as ip

SRC = {name: hashlib.sha256(name.encode()).hexdigest() for name in ('chart', 'page', 'chart_v2', 'other')}
K1, K2, K3 = 'OP:2026-02-14:5', 'OP:2026-03-01:2', 'OP:2026-03-01:7'


def row(ref, name, *, key=K1, prog=None, reg=None, auth='EQUIBASE', src='chart', year=None, sex=None, seen='2026-01-01T00:00:00'):
    return ip.SourceRow(source='SYNTHETIC', source_sha256=SRC[src], race_key=key, row_ref=ref, printed_name=name,
                        program_number=prog, registration_id=reg, id_authority=auth if reg else None,
                        foaling_year=year, sex=sex, available_utc=seen)


class PermanentIdentityTests(unittest.TestCase):
    def test_only_an_accepted_registration_id_identifies_a_horse(self):
        d = ip.permanent_identity(row('r1', 'Synthetic Star', reg='SYN100', year=2021, sex='G'))
        self.assertEqual((d.status, d.key), (ip.IDENTIFIED, 'REG:EQUIBASE:SYN100'))
        self.assertEqual(d.evidence['printed_name'], 'Synthetic Star')            # original name preserved
        for bad, why in ((row('r1', 'Synthetic Star', year=2021, sex='G'), 'no registration ID'),
                         (row('r1', 'Synthetic Star', reg='SYN100', auth='SOME_SITE'), 'not accepted'),
                         (ip.SourceRow('S', '', K1, 'r1', 'Synthetic Star', registration_id='SYN100', id_authority='EQUIBASE'), 'SHA-256'),
                         (ip.SourceRow('S', SRC['chart'], 'OP-2026-02-14-5', 'r1', 'X', registration_id='SYN100', id_authority='EQUIBASE'), 'race key')):
            d = ip.permanent_identity(bad)
            self.assertEqual((d.status, d.key), (ip.NEEDS_REVIEW, None))
            self.assertTrue(any(why in r for r in d.reasons), d.reasons)

    def test_two_different_horses_with_identical_names(self):
        a = row('r1', 'Synthetic Star', reg='SYN100', year=2021, sex='G')
        b = row('r2', 'Synthetic Star', key=K2, reg='SYN200', year=2021, sex='G')
        self.assertEqual(ip.compare_identities(a, b).status, ip.DIFFERENT)       # identical descriptions, never merged

    def test_same_name_year_and_sex_across_races_without_ids_is_never_the_same_horse(self):
        a = row('r1', 'Synthetic Star', year=2021, sex='G')
        b = row('r2', 'Synthetic Star', key=K2, year=2021, sex='G')
        d = ip.compare_identities(a, b)
        self.assertEqual((d.status, d.key), (ip.NEEDS_REVIEW, None))
        self.assertEqual(d.evidence['descriptive_agreement'], {'name': True, 'foaling_year': True, 'sex': True})

    def test_a_colt_later_recorded_as_a_gelding_stays_one_horse(self):
        a = row('r1', 'Synthetic Colt', reg='SYN300', year=2022, sex='C')
        b = row('r2', 'Synthetic Colt', key=K2, reg='SYN300', year=2022, sex='G')
        d = ip.compare_identities(a, b)
        self.assertEqual((d.status, d.key), (ip.SAME, 'REG:EQUIBASE:SYN300'))
        self.assertEqual(d.evidence['sex_recorded'], ('C', 'G'))
        self.assertEqual(ip.compare_identities(row('r1', 'Synthetic Colt', year=2022, sex='C'),
                                               row('r2', 'Synthetic Colt', key=K2, year=2022, sex='G')).status, ip.NEEDS_REVIEW)

    def test_missing_or_conflicting_registration_evidence(self):
        a = row('r1', 'Synthetic Star', reg='SYN100', year=2021)
        self.assertEqual(ip.compare_identities(a, row('r2', 'Synthetic Star', key=K2, year=2021)).status, ip.NEEDS_REVIEW)
        d = ip.compare_identities(a, row('r2', 'Synthetic Star', key=K2, reg='SYN100', year=2019))
        self.assertEqual(d.status, ip.CONFLICT)                                    # one ID, two foaling years

    def test_spelling_changes_and_aliases_never_link_and_typography_is_not_a_difference(self):
        typographic = ip.compare_identities(row('r1', "Synthetic O'Star (IRE)", reg='SYN400'),
                                            row('r2', 'SYNTHETIC  OSTAR', key=K2, reg='SYN400'))
        self.assertEqual(typographic.status, ip.SAME)
        renamed = ip.compare_identities(row('r1', 'Synthetic Dolly', reg='SYN500'), row('r2', 'Synthetic Dollie', key=K2, reg='SYN500'))
        self.assertEqual((renamed.status, renamed.key), (ip.NEEDS_REVIEW, 'REG:EQUIBASE:SYN500'))
        alias = ip.compare_identities(row('r1', 'Synthetic Dolly'), row('r2', 'Synthetic Dolly', key=K2))
        self.assertEqual(alias.status, ip.NEEDS_REVIEW)                            # equal names, still no identity


class RaceLocalPairingTests(unittest.TestCase):
    def test_program_numbers_pair_within_one_race_and_never_become_identities(self):
        left = [row('a1', 'Synthetic One', prog='1'), row('a2', 'Synthetic Two', prog='2')]
        right = [row('c1', 'Synthetic One', prog='1', src='page'), row('c2', 'Synthetic Two', prog='2', src='page')]
        out = ip.pair_race_rows(left, right)
        self.assertEqual((out['state'], out['basis'], out['pairs']), (ip.RESOLVED, 'PROGRAM_NUMBER', [('a1', 'c1'), ('a2', 'c2')]))
        self.assertEqual((out['scope'], out['permanent_identity']), ('RACE_LOCAL', False))
        for r in left:
            self.assertEqual(ip.permanent_identity(r).status, ip.NEEDS_REVIEW)   # pairing gave no identity
        other_race = [row('c1', 'Synthetic One', key=K2, prog='1', src='page'), row('c2', 'Synthetic Two', key=K2, prog='2', src='page')]
        self.assertEqual(ip.pair_race_rows(left, other_race)['state'], ip.NEEDS_REVIEW)   # same programs, other race

    def test_duplicate_or_missing_program_numbers_need_review_and_names_never_pair(self):
        left = [row('a1', 'Synthetic One', prog='1'), row('a2', 'Synthetic Two', prog='2')]
        dup = [row('c1', 'Synthetic One', prog='1', src='page'), row('c2', 'Synthetic Two', prog='1', src='page')]
        missing = [row('c1', 'Synthetic One', src='page'), row('c2', 'Synthetic Two', src='page')]
        for right in (dup, missing):
            out = ip.pair_race_rows(left, right)
            self.assertEqual((out['state'], out['pairs']), (ip.NEEDS_REVIEW, []))
        swapped = [row('c1', 'Synthetic Two', prog='1', src='page'), row('c2', 'Synthetic One', prog='2', src='page')]
        out = ip.pair_race_rows(left, swapped)
        self.assertEqual((out['state'], out['name_differences']), (ip.NEEDS_REVIEW, [('a1', 'c1'), ('a2', 'c2')]))

    def test_coupled_entries(self):
        left = [row('a1', 'Synthetic Entry A', prog='1'), row('a2', 'Synthetic Entry B', prog='1A'), row('a3', 'Synthetic Three', prog='3')]
        exact = [row('c1', 'Synthetic Entry A', prog='1', src='page'), row('c2', 'Synthetic Entry B', prog='1A', src='page'),
                 row('c3', 'Synthetic Three', prog='3', src='page')]
        self.assertEqual(ip.pair_race_rows(left, exact)['state'], ip.RESOLVED)
        betting_interest = [row('c1', 'Synthetic Entry A', prog='1', src='page'), row('c2', 'Synthetic Entry B', prog='1', src='page'),
                            row('c3', 'Synthetic Three', prog='3', src='page')]
        self.assertEqual(ip.pair_race_rows(left, betting_interest)['state'], ip.NEEDS_REVIEW)   # '1' twice: never guessed

    def test_conflicting_registration_ids_in_one_race_need_review(self):
        left = [row('a1', 'Synthetic One', prog='1', reg='SYN1'), row('a2', 'Synthetic Two', prog='2', reg='SYN2')]
        right = [row('c1', 'Synthetic One', prog='1', reg='SYN9', src='page'), row('c2', 'Synthetic Two', prog='2', reg='SYN2', src='page')]
        self.assertEqual(ip.pair_race_rows(left, right)['state'], ip.NEEDS_REVIEW)
        unaccepted = [row('c1', 'Synthetic One', prog='1', reg='SYN9', auth='SOME_SITE', src='page'),
                      row('c2', 'Synthetic Two', prog='2', reg='SYN2', auth='SOME_SITE', src='page')]
        out = ip.pair_race_rows(left, unaccepted)                                  # unaccepted IDs are not pairing keys
        self.assertEqual((out['state'], out['basis']), (ip.RESOLVED, 'PROGRAM_NUMBER'))


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.left = [row('a1', 'Synthetic One'), row('a2', 'Synthetic Two')]
        self.right = [row('c1', 'Synthetic One', src='page'), row('c2', 'Synthetic Two', src='page')]
        self.rec = ip.Reconciliation(K1, (('a1', 'c1'), ('a2', 'c2')), 'Reviewer One', 'chart lists post order',
                                     'chart rows 1-2', SRC['chart'], SRC['page'])

    def test_a_reconciliation_pairs_rows_of_one_race_without_merging_horses(self):
        self.assertEqual(ip.pair_race_rows(self.left, self.right)['state'], ip.NEEDS_REVIEW)
        out = ip.pair_race_rows(self.left, self.right, reconciliation=self.rec)
        self.assertEqual((out['state'], out['basis'], out['permanent_identity']), (ip.RESOLVED, 'REVIEWER_RECONCILED', False))
        later = row('x1', 'Synthetic One', key=K2)                                # same horse? not established
        self.assertEqual(ip.compare_identities(self.left[0], later).status, ip.NEEDS_REVIEW)
        self.assertEqual(ip.compare_identities(self.left[0], self.right[0]).status, ip.NEEDS_REVIEW)

    def test_a_source_correction_makes_the_reconciliation_stale(self):
        corrected = [row('c1', 'Synthetic One', src='chart_v2'), row('c2', 'Synthetic Two', src='chart_v2')]
        out = ip.pair_race_rows(self.left, corrected, reconciliation=self.rec)
        self.assertEqual((out['state'], out['pairs']), (ip.STALE, []))
        bad = ip.Reconciliation(K1, (('a1', 'c1'), ('a2', 'c1')), 'R', 'r', 'e', SRC['chart'], SRC['page'])
        self.assertEqual(ip.pair_race_rows(self.left, self.right, reconciliation=bad)['state'], ip.NEEDS_REVIEW)
        anonymous = ip.Reconciliation(K1, self.rec.pairs, ' ', 'r', 'e', SRC['chart'], SRC['page'])
        self.assertEqual(ip.pair_race_rows(self.left, self.right, reconciliation=anonymous)['state'], ip.NEEDS_REVIEW)


class PointInTimeTests(unittest.TestCase):
    def test_history_uses_only_earlier_dates_known_before_the_cutoff(self):
        target = row('t', 'Synthetic Star', key='OP:2026-03-01:5', reg='SYN100', seen='2026-02-28T12:00:00')
        earlier = row('e', 'Synthetic Star', key='OP:2026-02-01:3', reg='SYN100', seen='2026-02-01T23:00:00')
        same_day = row('s', 'Synthetic Star', key='OP:2026-03-01:2', reg='SYN100', seen='2026-03-01T15:00:00')
        future = row('f', 'Synthetic Star', key='OP:2026-03-20:1', reg='SYN100', seen='2026-03-20T23:00:00')
        late_known = row('l', 'Synthetic Star', key='OP:2026-02-10:4', reg='SYN100', seen='2026-03-05T00:00:00')
        namesake = row('n', 'Synthetic Star', key='OP:2026-01-15:6', year=2021)            # no ID: never history
        other = row('o', 'Synthetic Star', key='OP:2026-01-10:6', reg='SYN999', seen='2026-01-10T23:00:00')
        h = ip.prior_history(target, [future, same_day, late_known, namesake, other, earlier], known_as_of='2026-03-01T00:00:00')
        self.assertEqual((h['history_known'], [r.row_ref for r in h['rows']]), (True, ['e']))
        unknown = ip.prior_history(row('t', 'Synthetic Star', key='OP:2026-03-01:5'), [earlier], known_as_of='2026-03-01')
        self.assertEqual((unknown['history_known'], unknown['rows']), (False, []))


class LegacyPolicyTests(unittest.TestCase):
    def test_legacy_name_year_sex_links_are_candidates_only(self):
        for method in ('OVERNIGHT_NEW_NAME_COUNTRY_YEAR_SEX', 'NAME_COUNTRY_YEAR_SEX', 'NAME_ONLY_NEEDS_REVIEW', 'INSUFFICIENT_IDENTIFIERS'):
            self.assertEqual(ip.classify_legacy_link(method).status, ip.NEEDS_REVIEW, method)
        self.assertEqual(ip.classify_legacy_link('REGISTRATION_ID', registration_id='SYN1').status, ip.NEEDS_REVIEW)
        ok = ip.classify_legacy_link('NEW_REGISTRATION_ID', registration_id='SYN1', id_authority='Equibase', source_sha256=SRC['chart'])
        self.assertEqual((ok.status, ok.key), (ip.IDENTIFIED, 'REG:EQUIBASE:SYN1'))


class IsolationTests(unittest.TestCase):
    def test_no_database_or_file_writes_during_any_call(self):
        def refuse(*a, **k):
            raise AssertionError('the identity policy touched a database or a file')
        a = row('r1', 'Synthetic Star', prog='1', reg='SYN100')
        b = row('r2', 'Synthetic Star', prog='1', reg='SYN100', src='page')
        with patch.object(sqlite3, 'connect', refuse), patch.object(builtins, 'open', refuse), patch.object(io, 'open', refuse), \
                patch.object(os, 'replace', refuse), patch.object(os, 'remove', refuse), patch.object(os, 'makedirs', refuse), \
                patch.object(Path, 'write_text', refuse), patch.object(Path, 'write_bytes', refuse), patch.object(Path, 'mkdir', refuse):
            ip.permanent_identity(a)
            ip.compare_identities(a, b)
            ip.pair_race_rows([a], [b])
            ip.prior_history(a, [b], known_as_of='2030-01-01')
            ip.classify_legacy_link('NAME_COUNTRY_YEAR_SEX')

    def test_the_module_is_pure_and_not_integrated_anywhere(self):
        source = (ROOT / 'tools' / 'identity_resolution_policy_v1.py').read_text(encoding='utf-8')
        calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', '')
                 for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)}
        self.assertFalse(calls & {'connect', 'open', 'write_text', 'write_bytes', 'mkdir', 'unlink', 'replace', 'rename',
                                  'execute', 'resolve_horse', 'link_entry', 'name_key'}, calls)
        for rel in ('web/app.py', 'web/data_access.py', 'web/horse_history.py', 'models/training_gate.py', 'models/history_features.py',
                    'tools/racing_multitrack_v1.py',
                    'tools/unified_import_v1.py', 'tools/verification_store_v1.py'):
            self.assertNotIn('identity_resolution_policy_v1', (ROOT / rel).read_text(encoding='utf-8-sig'), rel)


if __name__ == '__main__':
    unittest.main()
