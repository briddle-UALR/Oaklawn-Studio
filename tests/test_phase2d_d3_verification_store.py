"""Phase 2D D3: the independent append-only verification ledger (tools/verification_store_v1.py).

SYNTHETIC ONLY: every store lives in a disposable temporary folder outside the project, every race, horse and chart is
invented, and a VERIFIED status here says nothing about any real race. After every test the real protected databases
are checked unchanged and no store exists at any real location."""
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import protected_write_guard_v1 as pwg
import verification_store_v1 as vs
from test_unified_import_v1 import file_state

REAL_SMALL = [ROOT / 'data' / 'oaklawn_public.sqlite3', ROOT / 'data' / 'horse_results.sqlite', ROOT / 'data' / 'race_history.sqlite3',
              ROOT / 'automation' / 'collection_state.sqlite3']
REAL_LOCATIONS = [Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'verification', ROOT / 'verification']
K = 'OP:2026-02-14:5'
ORIGIN_SHA = hashlib.sha256(b'synthetic archived page').hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def rows(*spec, names=None):
    """spec: (row_ref, program, finish) or (row_ref, program, finish, registration_id)."""
    out = []
    for i, s in enumerate(spec):
        ref, prog, fin = s[:3]
        out.append({'row_ref': ref, 'program_number': prog, 'registration_id': s[3] if len(s) > 3 else None,
                    'horse_printed': (names or {}).get(ref, f'Synthetic Runner {ref}'),
                    'runner_status': 'STARTER' if fin is not None else 'NON_RUNNER', 'finish_position': fin})
    return out


ARCHIVE = rows(('a1', '1', 1), ('a2', '2', 2), ('a3', '3', 3))


def chart_rows_like(subject, prefix='c', **changes):
    out = []
    for r in subject:
        c = dict(r, row_ref=prefix + r['row_ref'][1:])
        c.update(changes.get(r['row_ref'], {}))
        out.append(c)
    return out


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='d3store_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.store = vs.VerificationStore(self.tmp / 'ledger')
        self.store.create(created_by='Synthetic Tester', authorization='synthetic test only (no real location approved)')
        self.before_real = {p: sha(p) for p in REAL_SMALL}
        self.before_files = file_state()
        self.live_state = {K: self.live_entry(ARCHIVE)}

    def tearDown(self):
        self.assertEqual({p: sha(p) for p in REAL_SMALL}, self.before_real, 'a real protected database changed')
        self.assertEqual(file_state(), self.before_files)
        for p in REAL_LOCATIONS:
            self.assertFalse((p / vs.DB_NAME).exists(), f'a store was created at a real location {p}')

    @staticmethod
    def live_entry(subject_rows, selection=None, origin_sha=ORIGIN_SHA):
        return {'rows': subject_rows, 'origin': 'IMPORT_STORE',
                'origin_ref': {'store': 'synthetic', 'race_id': 41, 'lineage_root': 17, 'selection_id': selection},
                'origin_source_sha256': origin_sha}

    def live(self, race_key):
        return self.live_state.get(race_key)

    def capture(self, subject_rows=ARCHIVE, key=K, selection=None, origin_sha=ORIGIN_SHA):
        entry = self.live_entry(subject_rows, selection, origin_sha)
        self.live_state[key] = entry
        return self.store.capture_subject(key, origin=entry['origin'], origin_ref=entry['origin_ref'],
                                          origin_source_sha256=entry['origin_source_sha256'], rows=subject_rows)

    def chart(self, chart_rows, name, *, source_type='EQUIBASE_CHART', coverage='FULL', key=K):
        return self.store.add_chart(f'{name}:{json.dumps(chart_rows, sort_keys=True)}'.encode(), f'{name}.pdf',
                                    race_rows={key: chart_rows}, source_type=source_type, coverage=coverage,
                                    description='synthetic chart', uploaded_by='Uploader', attestation='synthetic')

    def status(self, key=K, **kw):
        return self.store.status(key, live=self.live, **kw)

    def head(self, key=K):
        return self.store.status(key, live=self.live)['head_decision_id']

    def approve(self, basis, *, key=K, reviewer='Reviewer One', subject=None, head='current'):
        subject = subject if subject is not None else self.store.status(key, live=self.live)['subject_id']
        return self.store.decide(key, 'APPROVE', reviewer=reviewer, confirmed=True, basis=basis, base_subject_id=subject,
                                 base_head_id=self.head(key) if head == 'current' else head)


# --- creation, location, availability ---------------------------------------------------------------------------
class CreationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='d3create_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_there_is_no_default_location_and_protected_or_synced_places_are_refused(self):
        for bad in (None, ''):
            with self.assertRaises(vs.VerificationRefused):
                vs.VerificationStore(bad)
        for place, message in ((ROOT / 'verification_test_never', 'inside the project'),
                               (ROOT / 'data' / 'verification_never', 'inside the project'),
                               (self.tmp / 'OneDrive' / 'ledger', 'OneDrive')):
            with self.assertRaisesRegex(vs.VerificationRefused, message):
                vs.VerificationStore(place).create(created_by='T', authorization='synthetic')
            self.assertFalse(place.exists())
        prot = self.tmp / 'protected'
        with patch.object(pwg, 'EXTRA_PROTECTED', [prot]):
            with self.assertRaises(pwg.ProtectedWriteDenied):
                vs.VerificationStore(prot / 'ledger').create(created_by='T', authorization='synthetic')
        self.assertFalse(prot.exists())

    def test_creation_is_explicit_complete_and_never_repeated(self):
        store = vs.VerificationStore(self.tmp / 'ledger')
        with self.assertRaises(vs.StoreUnavailable):                         # reading never creates
            store.status(K)
        self.assertFalse((self.tmp / 'ledger').exists())
        self.assertEqual(store.available()[0], False)
        store.create(created_by='Synthetic Tester', authorization='synthetic')
        self.assertTrue(store.verify()['ok'], store.verify())
        with closing(sqlite3.connect(store.path)) as c:
            meta = dict(c.execute('SELECT key, value FROM meta'))
            triggers = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertEqual((meta['purpose'], meta['schema_version']), (vs.PURPOSE, '1'))
        for t in vs.APPEND_ONLY:
            self.assertTrue({f'{t}_no_update', f'{t}_no_delete'} <= triggers, t)
        self.assertFalse({t for t in tables if 'horse' in t or 'identit' in t})   # the ledger holds no identities
        with self.assertRaisesRegex(vs.VerificationRefused, 'already exists'):
            store.create(created_by='T', authorization='synthetic')

    def test_an_interrupted_creation_leaves_no_store(self):
        store = vs.VerificationStore(self.tmp / 'ledger')
        real = vs._statements
        with patch.object(vs, '_statements', side_effect=lambda s: [*real(s)[:5], 'CREATE BROKEN SQL']):   # fails mid-schema
            with self.assertRaises(sqlite3.OperationalError):
                store.create(created_by='T', authorization='synthetic')
        self.assertFalse(store.path.exists())
        self.assertEqual([p.name for p in (self.tmp / 'ledger').iterdir()], [])   # no temporary leftovers
        store.create(created_by='T', authorization='synthetic')               # a clean creation still works
        self.assertTrue(store.verify()['ok'])

    def test_corrupt_or_foreign_stores_fail_closed(self):
        bad = vs.VerificationStore(self.tmp / 'corrupt')
        (self.tmp / 'corrupt').mkdir()
        bad.path.write_bytes(b'not a database at all' * 100)
        self.assertEqual(bad.available()[0], False)
        with self.assertRaises(vs.StoreUnavailable):
            bad.status(K)
        with self.assertRaises(vs.StoreUnavailable):
            bad.capture_subject(K, origin='MULTITRACK_ARCHIVE', origin_ref={'x': 1}, origin_source_sha256=ORIGIN_SHA, rows=ARCHIVE)
        foreign = vs.VerificationStore(self.tmp / 'foreign')
        (self.tmp / 'foreign').mkdir()
        with closing(sqlite3.connect(foreign.path)) as c:
            c.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)')
            c.execute("INSERT INTO meta VALUES ('purpose', 'DEVELOPMENT import database'), ('schema_version', '5')")
            c.commit()
        with self.assertRaises(vs.StoreUnavailable):
            foreign.status(K)


# --- evidence lifecycle and statuses ------------------------------------------------------------------------------
class LifecycleTests(LedgerCase):
    def test_new_partial_matched_verified_rejected_and_reopened(self):
        self.assertEqual(self.status()['status'], 'NOT_IN_ARCHIVE')
        sid = self.capture()
        self.assertEqual(self.status()['status'], 'NOT_REVIEWED')
        top = self.chart(chart_rows_like(ARCHIVE[:2]), 'saved_page_top2', source_type='TRACK_OFFICIAL', coverage='PARTIAL')
        self.store.compare(K, top)
        s = self.status()
        self.assertEqual((s['status'], s['completeness'], s['entries']), ('PARTIAL_EVIDENCE', 'PARTIAL',
                         {'a1': 'CONFIRMED', 'a2': 'CONFIRMED', 'a3': 'UNCHECKED'}))   # entry-level completeness
        full = self.chart(chart_rows_like(ARCHIVE), 'official_full')
        m = self.store.compare(K, full)
        self.assertEqual((m['outcome'], m['basis']), ('MATCH', 'PROGRAM_NUMBER'))
        s = self.status()
        self.assertEqual((s['status'], s['completeness'], s['verified']), ('MATCHED_PENDING_APPROVAL', 'FULL', False))
        did = self.approve([m['comparison_id']])
        self.assertEqual((self.status()['status'], self.status()['verified']), ('VERIFIED', True))
        self.assertEqual(self.store.status(K)['status'], 'APPROVED_STALE')   # without a live check: fail closed
        rej = self.store.decide(K, 'REJECT', reviewer='Reviewer Two', reason='the official chart lists a DQ',
                                base_head_id=did, base_subject_id=sid)
        self.assertEqual(self.status()['status'], 'REJECTED')
        self.store.decide(K, 'REOPEN', reviewer='Reviewer One', reason='DQ note was for another race', base_head_id=rej,
                          base_subject_id=sid)
        self.assertEqual(self.status()['status'], 'MATCHED_PENDING_APPROVAL')
        history = self.store.history(K)
        self.assertEqual([d['decision'] for d in history['decisions']], ['APPROVE', 'REJECT', 'REOPEN'])   # nothing deleted
        self.assertEqual(self.store.verify()['ok'], True)

    def test_rules_for_reviewers_reasons_and_confirmation(self):
        sid = self.capture()
        m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))['comparison_id']
        with self.assertRaisesRegex(vs.VerificationRefused, 'confirmed'):
            self.store.decide(K, 'APPROVE', reviewer='R', basis=[m], base_subject_id=sid, base_head_id=None)
        with self.assertRaisesRegex(vs.VerificationRefused, 'reason'):
            self.store.decide(K, 'REJECT', reviewer='R', reason=' ', base_subject_id=sid, base_head_id=None)
        with self.assertRaisesRegex(vs.VerificationRefused, 'reviewer'):
            self.approve([m], reviewer=' ')
        with self.assertRaisesRegex(vs.VerificationRefused, 'basis'):
            self.approve([])                                                  # no basis
        self.assertEqual(self.store.history(K)['decisions'], [])

    def test_append_only_and_backups(self):
        self.capture()
        backups = len(list(self.store.backups.glob('*.sqlite3')))
        self.assertGreaterEqual(backups, 1)                                    # one verified copy before each write
        with closing(sqlite3.connect(self.store.path)) as c:
            for sql in ('UPDATE subjects SET race_key = race_key', 'DELETE FROM subjects', 'DELETE FROM meta',
                        "UPDATE meta SET value = 'x'"):
                with self.assertRaisesRegex(sqlite3.IntegrityError, 'append-only'):
                    c.execute(sql)


# --- conflicting and unofficial evidence --------------------------------------------------------------------------
class EvidenceTests(LedgerCase):
    def test_two_contradictory_official_charts(self):
        self.capture()
        a = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'chart_a'))
        b = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE, a1={'finish_position': 2}, a2={'finish_position': 1}), 'chart_b'))
        self.assertEqual((a['outcome'], b['outcome']), ('MATCH', 'CONFLICT'))
        self.assertEqual(self.status()['status'], 'CONFLICT')
        with self.assertRaisesRegex(vs.VerificationRefused, 'disagrees'):
            self.approve([a['comparison_id']])

    def test_an_unofficial_saved_page_never_verifies_and_can_contradict(self):
        self.capture()
        page = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'saved_html', source_type='UNOFFICIAL'))
        self.assertEqual(page['outcome'], 'MATCH')
        self.assertEqual(self.status()['status'], 'PARTIAL_EVIDENCE')        # not official: never pending approval
        with self.assertRaisesRegex(vs.VerificationRefused, 'FULL official chart'):
            self.approve([page['comparison_id']])
        official = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))
        self.store.compare(K, self.chart(chart_rows_like(ARCHIVE, a3={'finish_position': 4}), 'saved_html_2', source_type='UNOFFICIAL'))
        self.assertEqual(self.status()['status'], 'CONFLICT')                 # unofficial evidence still blocks
        with self.assertRaises(vs.VerificationRefused):
            self.approve([official['comparison_id']])

    def test_a_chart_built_from_the_archived_document_cannot_verify_it(self):
        own = chart_rows_like(ARCHIVE)
        data = b'the archived document itself'
        self.capture(origin_sha=hashlib.sha256(data).hexdigest())
        sha_ = self.store.add_chart(data, 'same.pdf', race_rows={K: own}, source_type='TRACK_OFFICIAL', coverage='FULL',
                                    description='d', uploaded_by='U', attestation='a')
        m = self.store.compare(K, sha_)
        with self.assertRaisesRegex(vs.VerificationRefused, 'same document'):
            self.approve([m['comparison_id']])

    def test_missing_hashes_tampering_and_absent_evidence(self):
        with self.assertRaisesRegex(vs.VerificationRefused, 'SHA-256'):
            self.store.capture_subject(K, origin='MULTITRACK_ARCHIVE', origin_ref={'x': 1}, origin_source_sha256='', rows=ARCHIVE)
        with self.assertRaisesRegex(vs.VerificationRefused, 'empty'):
            self.store.add_chart(b'', 'x.pdf', race_rows={K: ARCHIVE}, source_type='EQUIBASE_CHART', coverage='FULL',
                                 description='d', uploaded_by='U', attestation='a')
        with self.assertRaisesRegex(vs.VerificationRefused, 'row reference'):
            self.capture([dict(ARCHIVE[0], row_ref='')])
        self.capture()
        src = self.chart(chart_rows_like(ARCHIVE), 'official')
        m = self.store.compare(K, src)
        self.approve([m['comparison_id']])
        self.assertEqual(self.status()['status'], 'VERIFIED')
        stored = next(self.store.sources.glob(f'{src}*'))
        original = stored.read_bytes()
        stored.write_bytes(b'tampered')
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')           # tampering: fail closed
        self.assertFalse(self.store.verify()['ok'])
        with self.assertRaisesRegex(vs.VerificationRefused, 'tampering'):
            self.store.compare(K, src)
        stored.unlink()
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')           # missing: fail closed
        stored.write_bytes(original)
        self.assertEqual(self.status()['status'], 'VERIFIED')


# --- staleness: corrections, F1 selections, provenance; re-review -------------------------------------------------
class StalenessTests(LedgerCase):
    def setUp(self):
        super().setUp()
        self.sid = self.capture()
        self.m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))['comparison_id']
        self.did = self.approve([self.m])

    def test_a_correction_makes_the_approval_stale_until_re_review(self):
        corrected = rows(('a1', '1', 1), ('a2', '2', 3), ('a3', '3', 2))
        self.live_state[K] = self.live_entry(corrected)                       # the S2 correction is live, not yet captured
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')
        new_sid = self.capture(corrected)
        self.assertNotEqual(new_sid, self.sid)
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')
        with self.assertRaisesRegex(vs.VerificationRefused, 'basis'):
            self.approve([self.m])                                            # the old comparison judged the old snapshot
        with self.assertRaises(vs.VerificationConflict):
            self.store.decide(K, 'APPROVE', reviewer='R', confirmed=True, basis=[self.m], base_subject_id=self.sid,
                              base_head_id=self.did)
        again = self.store.compare(K, self.chart(chart_rows_like(corrected), 'official_corrected'))
        self.assertEqual(again['outcome'], 'MATCH')
        self.approve([again['comparison_id']], reviewer='Reviewer Two')
        self.assertEqual(self.status()['status'], 'VERIFIED')
        self.assertEqual(len(self.store.history(K)['subjects']), 2)            # both snapshots kept

    def test_an_f1_selection_or_provenance_change_with_identical_values_is_still_stale(self):
        self.live_state[K] = self.live_entry(ARCHIVE, selection=3)            # another file chosen, same printed values
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')
        self.live_state[K] = self.live_entry(ARCHIVE, origin_sha=hashlib.sha256(b'another original').hexdigest())
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')
        self.live_state[K] = self.live_entry(ARCHIVE)
        self.assertEqual(self.status()['status'], 'VERIFIED')

    def test_switching_back_a_to_b_to_a_needs_re_review(self):
        self.capture(ARCHIVE, selection=3)
        back = self.capture(ARCHIVE)                                          # the same state as the first, as a NEW subject
        self.assertNotEqual(back, self.sid)
        self.assertEqual(self.status()['status'], 'APPROVED_STALE')


# --- reviewer concurrency ----------------------------------------------------------------------------------------
class ConcurrencyTests(LedgerCase):
    def test_two_reviewers_at_once_one_wins(self):
        sid = self.capture()
        m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))['comparison_id']
        barrier, out = threading.Barrier(2), []

        def attempt(kind, reviewer):
            barrier.wait()
            try:
                out.append(self.store.decide(K, kind, reviewer=reviewer, reason='race was re-run' if kind == 'REJECT' else '',
                                             confirmed=kind == 'APPROVE', basis=[m] if kind == 'APPROVE' else [],
                                             base_subject_id=sid, base_head_id=None))
            except vs.VerificationConflict as exc:
                out.append(exc)
        threads = [threading.Thread(target=attempt, args=a) for a in (('APPROVE', 'Reviewer A'), ('REJECT', 'Reviewer B'))]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        self.assertEqual(sum(isinstance(o, int) for o in out), 1, out)
        self.assertEqual(sum(isinstance(o, vs.VerificationConflict) for o in out), 1, out)
        self.assertEqual(len(self.store.history(K)['decisions']), 1)
        self.assertTrue(self.store.verify()['ok'])

    def test_a_stale_head_token_is_a_conflict(self):
        sid = self.capture()
        m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))['comparison_id']
        first = self.approve([m])
        with self.assertRaisesRegex(vs.VerificationConflict, 'stale'):
            self.store.decide(K, 'REJECT', reviewer='Late', reason='x', base_head_id=None, base_subject_id=sid)
        self.store.decide(K, 'REJECT', reviewer='Late', reason='checked again', base_head_id=first, base_subject_id=sid)


# --- identity association (addendum section 3) --------------------------------------------------------------------
class IdentityTests(LedgerCase):
    def test_same_printed_name_with_different_program_numbers(self):
        twins = rows(('a1', '1', 1), ('a2', '4', 2), names={'a1': 'Same Name', 'a2': 'Same Name'})
        self.capture(twins)
        r = self.store.compare(K, self.chart(chart_rows_like(twins), 'official'))
        self.assertEqual((r['outcome'], r['basis']), ('MATCH', 'PROGRAM_NUMBER'))

    def test_missing_duplicate_or_conflicting_identifiers_need_review(self):
        self.capture()
        cases = [chart_rows_like(ARCHIVE, a1={'program_number': None}, a2={'program_number': None}, a3={'program_number': None}),
                 chart_rows_like(ARCHIVE, a2={'program_number': '1'}),                                  # program "1" twice
                 chart_rows_like(ARCHIVE, a3={'program_number': '9'})]                                  # one side only
        for i, chart_rows in enumerate(cases):
            r = self.store.compare(K, self.chart(chart_rows, f'case{i}'))
            self.assertEqual(r['outcome'], 'UNRESOLVED_ASSOCIATION', i)
        self.assertEqual(self.status()['status'], 'NEEDS_REVIEW')

    def test_names_alone_never_pair_even_when_they_agree(self):
        self.capture()
        names_only = chart_rows_like(ARCHIVE, a1={'program_number': None}, a2={'program_number': None}, a3={'program_number': None})
        r = self.store.compare(K, self.chart(names_only, 'names_only'))
        self.assertEqual((r['outcome'], r['basis']), ('UNRESOLVED_ASSOCIATION', None))
        swapped = chart_rows_like(ARCHIVE, a1={'horse_printed': 'Synthetic Runner 2'}, a2={'horse_printed': 'Synthetic Runner 1'})
        r = self.store.compare(K, self.chart(swapped, 'names_swapped'))
        self.assertEqual((r['outcome'], r['basis']), ('NAME_MISMATCH', 'PROGRAM_NUMBER'))   # never re-paired by name
        self.assertEqual(self.status()['status'], 'NEEDS_REVIEW')

    def test_registration_ids_pair_first_and_contradictions_need_review(self):
        reg = rows(('a1', '1', 1, 'R100'), ('a2', '2', 2, 'R200'))
        self.capture(reg)
        ok = self.store.compare(K, self.chart(chart_rows_like(reg), 'official'))
        self.assertEqual((ok['outcome'], ok['basis']), ('MATCH', 'REGISTRATION_ID'))
        bad = chart_rows_like(reg, a1={'program_number': '2'}, a2={'program_number': '1'})
        r = self.store.compare(K, self.chart(bad, 'incompatible'))
        self.assertEqual(r['outcome'], 'UNRESOLVED_ASSOCIATION')

    def test_reconciliation_is_explicit_bound_and_cannot_support_approval_yet(self):
        sid = self.capture()
        no_prog = chart_rows_like(ARCHIVE, a1={'program_number': None}, a2={'program_number': None}, a3={'program_number': None})
        src = self.chart(no_prog, 'no_programs')
        self.assertEqual(self.store.compare(K, src)['outcome'], 'UNRESOLVED_ASSOCIATION')
        pairs = [('a1', 'c1'), ('a2', 'c2'), ('a3', 'c3')]
        for bad_pairs, message in (([('a1', 'c9')], 'not in both'), ([('a1', 'c1'), ('a2', 'c1')], 'only once')):
            with self.assertRaisesRegex(vs.VerificationRefused, message):
                self.store.reconcile(K, src, bad_pairs, reviewer='R', reason='r', evidence='e', base_subject_id=sid)
        with self.assertRaisesRegex(vs.VerificationRefused, 'evidence'):
            self.store.reconcile(K, src, pairs, reviewer='R', reason='r', evidence=' ', base_subject_id=sid)
        rid = self.store.reconcile(K, src, pairs, reviewer='Reviewer One', reason='chart lists runners in post order',
                                   evidence='chart page 1 rows 1-3; archive rows a1-a3', base_subject_id=sid)
        r = self.store.compare(K, src)
        self.assertEqual((r['outcome'], r['basis']), ('MATCH', 'REVIEWER_RECONCILED'))
        with self.assertRaisesRegex(vs.VerificationRefused, 'policy pending'):
            self.approve([r['comparison_id']])                               # the safe default until you decide
        with self.assertRaisesRegex(vs.VerificationConflict, 'stale'):       # a second first reconciliation: stale
            self.store.reconcile(K, src, pairs, reviewer='R2', reason='r', evidence='e', base_subject_id=sid)
        self.store.reconcile(K, src, pairs, reviewer='R2', reason='re-checked', evidence='e', base_subject_id=sid,
                             base_reconciliation_id=rid)
        corrected = rows(('a1', '1', 1), ('a2', '2', 3), ('a3', '3', 2))
        self.capture(corrected)                                               # the subject changed: reconciliation stale
        self.assertEqual(self.store.compare(K, src)['outcome'], 'UNRESOLVED_ASSOCIATION')
        self.assertEqual(len(self.store.history(K)['reconciliations']), 2)   # history kept

    def test_the_ledger_never_reads_or_writes_horse_identities(self):
        source = (ROOT / 'tools' / 'verification_store_v1.py').read_text(encoding='utf-8')
        for forbidden in ('horse_entry_links', 'INSERT INTO horses', 'resolve_horse', 'oaklawn_public', 'data/'):
            self.assertNotIn(forbidden, source, forbidden)
        # its private _name_key only flags NAME_MISMATCH after pairing; the project's identity name_key() is never used
        self.assertNotRegex(source, r'(?<![\w])name_key\(')
        self.assertNotRegex(source, r'import\s+(results_store|horse_history|data_access|horse_results)')


# --- as-of history ----------------------------------------------------------------------------------------------
class AsOfTests(LedgerCase):
    def test_historical_status_is_deterministic(self):
        self.assertEqual(self.store.status(K, as_of='2026-02-14')['status'], 'NOT_IN_ARCHIVE')   # race day: nothing known
        self.capture()
        m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))
        before = self.store.history(K)['comparisons'][0]['compared_utc']
        self.approve([m['comparison_id']])
        approved_at = self.store.history(K)['decisions'][0]['created_utc']
        after = '2999-01-01'
        self.assertEqual(self.store.status(K, as_of=approved_at)['status'], 'MATCHED_PENDING_APPROVAL')   # strictly before
        self.assertEqual(self.store.status(K, as_of=after)['status'], 'VERIFIED')
        self.assertEqual(self.store.status(K, as_of=before)['status'], 'NOT_REVIEWED')
        first = [self.store.status(K, as_of=t) for t in (before, approved_at, after)]
        self.capture(rows(('a1', '1', 2), ('a2', '2', 1), ('a3', '3', 3)))   # later change: history is unaffected
        self.assertEqual([self.store.status(K, as_of=t) for t in (before, approved_at)], first[:2])


# --- failures, training, isolation --------------------------------------------------------------------------------
class SafetyTests(LedgerCase):
    def test_failed_backup_or_transaction_writes_nothing(self):
        self.capture()
        with closing(sqlite3.connect(self.store.path)) as c:
            before = c.execute('SELECT COUNT(*) FROM chart_sources').fetchone()[0]
        with patch.object(vs.VerificationStore, '_backup', side_effect=vs.VerificationFailed('backup failed')):
            with self.assertRaises(vs.VerificationFailed):
                self.chart(chart_rows_like(ARCHIVE), 'never')
        real_stamp, calls = vs.VerificationStore._stamp, []

        def failing(conn):
            calls.append(1)
            if len(calls) == 2:
                raise OSError('disk failure mid-transaction')
            return real_stamp(conn)
        with patch.object(vs.VerificationStore, '_stamp', staticmethod(failing)):
            with self.assertRaisesRegex(vs.VerificationFailed, 'rolled back'):
                self.chart(chart_rows_like(ARCHIVE), 'interrupted')
        with closing(sqlite3.connect(self.store.path)) as c:
            self.assertEqual(c.execute('SELECT COUNT(*) FROM chart_sources').fetchone()[0], before)
            self.assertEqual(c.execute('SELECT COUNT(*) FROM chart_rows').fetchone()[0], 0)
        self.assertTrue(self.store.verify()['ok'])

    def test_no_automatic_training_eligibility_and_no_live_integration(self):
        self.capture()
        m = self.store.compare(K, self.chart(chart_rows_like(ARCHIVE), 'official'))
        self.approve([m['comparison_id']])
        self.assertEqual(self.store.verified_race_keys([K], live=self.live), {K})
        with closing(sqlite3.connect(self.store.path)) as c:
            columns = {r[1] for t in vs.APPEND_ONLY for r in c.execute(f'PRAGMA table_info({t})')}
        self.assertFalse({c for c in columns if 'train' in c or 'eligib' in c})
        for rel in ('models/training_gate.py', 'web/app.py', 'web/verification_data.py', 'web/data_access.py',
                    'tools/unified_import_v1.py'):
            self.assertNotIn('verification_store_v1', (ROOT / rel).read_text(encoding='utf-8-sig'), rel)
        import training_gate
        self.assertEqual(Path(training_gate.VERIFICATION_DB).name, 'oaklawn_public.sqlite3')   # the gate is unchanged

    def test_the_protected_guard_still_refuses_and_the_import_schema_is_unchanged(self):
        import unified_import_v1 as ui
        self.assertEqual(ui.SCHEMA_VERSION, 5)
        for target in (ROOT / 'data' / 'oaklawn_public.sqlite3', ROOT / 'automation' / 'collection_state.sqlite3'):
            self.assertTrue(pwg.is_protected(target))


if __name__ == '__main__':
    unittest.main()
