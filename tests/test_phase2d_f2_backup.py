"""Phase 2D F2: collision-proof, verified, never-overwriting backups of the import store (ImportStore.backup()).

Synthetic records in temporary stores only. Each test checks backup CONTENTS (restored state, table fingerprints and
SHA-256), not just names or counts. Production databases and the persistent development store are checked unchanged."""
import errno
import hashlib
import os
import shutil
import sqlite3
import sys
import threading
import unittest
from contextlib import closing, contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models'), str(ROOT / 'tests')]
import import_integrity_v1 as integ
import unified_import_v1 as ui
from test_unified_import_v1 import DevStoreCase, card_csv, file_state

PERSISTENT_DEV = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'OaklawnTabNet' / 'dev' / 'unified_import'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content(path):
    """Table row counts of a database file, read-only."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as c:
        return ui.ImportStore._content(c)


@contextmanager
def frozen_second():
    """Every datetime.now() inside unified_import_v1 returns one fixed instant (an hour after now, so nothing saved under
    it can precede the imports it refers to)."""
    fixed = (ui.datetime.now(ui.timezone.utc) + timedelta(hours=1)).replace(microsecond=0)

    class Frozen(ui.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed
    with patch.object(ui, 'datetime', Frozen):
        yield fixed


class F2Case(DevStoreCase):
    def setUp(self):
        super().setUp()
        self.before_files = file_state()
        self.persistent_existed = PERSISTENT_DEV.exists()
        self.out = self.dir.parent / 'backups'

    def tearDown(self):
        self.assertEqual(file_state(), self.before_files)
        self.assertEqual(PERSISTENT_DEV.exists(), self.persistent_existed)

    def published(self, folder=None):
        return sorted((folder or self.out).glob('*.sqlite3'))

    def parts(self, folder=None):
        return sorted((folder or self.out).glob('*.part'))

    def restored_jockey(self, backup):
        """Restore a backup into a fresh scratch store folder and read the current jockey of the first entry."""
        scratch = self.dir.parent / f'restore_{backup.stem}'
        scratch.mkdir()
        shutil.copyfile(backup, scratch / ui.DB_NAME)                   # a full restore: the database snapshot plus the
        shutil.copytree(self.store.dir / 'sources', scratch / 'sources')  # content-addressed, immutable originals
        restored = ui.ImportStore(scratch)
        self.assertEqual(restored.schema_version(), ui.SCHEMA_VERSION)
        job = restored.jobs(1)[-1]['job_id'] if restored.jobs() else None
        first = min(e['entry_id'] for e in [x for r in restored.current_version(self.job['job_id'])['races'] for x in r['entries']])
        with closing(sqlite3.connect(restored.path.resolve().as_uri() + '?mode=ro', uri=True)) as c:
            return c.execute('SELECT jockey_name FROM entries WHERE entry_id = ?', (first,)).fetchone()[0], job

    def correct(self, value):
        return self.store.correct(self.job['job_id'], {'entry-0-0-jockey_name': value}, reviewer='Reviewer One',
                                  reason='jockey misread', base_token=self.store.current_version(self.job['job_id'])['token'])


class UniqueBackupTests(F2Case):
    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'card.csv')

    def test_two_backups_in_the_same_second_are_distinct_and_restorable(self):
        with frozen_second():
            first = self.store.backup(self.out)
            state_1 = content(self.store.path)
            self.saved(card_csv(['2026-10-09,OP,1,Synthetic Kilo,1,J,T,2-1,6,Dirt,10,70']), 'more.csv')
            second = self.store.backup(self.out)
        self.assertNotEqual(first, second)
        self.assertEqual(first.name.rsplit('_', 1)[0], second.name.rsplit('_', 1)[0])     # same time stamp ...
        self.assertTrue(first.name.endswith('_000.sqlite3') and second.name.endswith('_001.sqlite3'))   # ... new sequence
        self.assertEqual(content(first), state_1)                                       # each its own snapshot
        self.assertEqual(content(second), content(self.store.path))
        self.assertNotEqual(content(first), content(second))
        self.assertEqual(self.parts(), [])

    def test_rapid_sequential_backups_each_keep_their_own_state(self):
        expected, made = [], []
        for i in range(8):
            self.saved(card_csv([f'2026-10-{10 + i},OP,1,Synthetic Rapid {i},1,J,T,2-1,6,Dirt,10,70']), f'r{i}.csv')
            expected.append(content(self.store.path))
            made.append(self.store.backup(self.out))
        self.assertEqual(len(set(made)), 8)
        self.assertEqual([content(b) for b in made], expected)
        self.assertEqual(len({sha(b) for b in made}), 8)

    def test_concurrent_backup_requests_never_share_a_file(self):
        barrier, made, errors = threading.Barrier(6), [], []

        def run():
            barrier.wait()
            try:
                made.append(self.store.backup(self.out))
            except Exception as exc:                                    # pragma: no cover - reported below
                errors.append(exc)
        with frozen_second():
            threads = [threading.Thread(target=run) for _ in range(6)]
            [t.start() for t in threads]
            [t.join(120) for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(len(set(made)), 6)
        self.assertEqual(sorted(made), self.published())
        expected = content(self.store.path)
        for b in made:                                                   # every one complete and identical in content
            self.assertEqual(content(b), expected)
            with closing(sqlite3.connect(b.resolve().as_uri() + '?mode=ro', uri=True)) as c:
                self.assertEqual(c.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
        self.assertEqual(self.parts(), [])

    def test_an_existing_name_or_reservation_is_skipped_and_never_touched(self):
        self.out.mkdir()
        with frozen_second() as fixed:
            stamp = fixed.strftime('%Y%m%dT%H%M%S.%fZ')
            taken = self.out / f'{self.store.path.stem}_{stamp}_000.sqlite3'
            reserved = self.out / f'{self.store.path.stem}_{stamp}_001.sqlite3.part'
            taken.write_bytes(b'someone else\'s file')
            reserved.write_bytes(b'another writer is busy here')
            before = (sha(taken), sha(reserved))
            made = self.store.backup(self.out)
        self.assertTrue(made.name.endswith('_002.sqlite3'))
        self.assertEqual((sha(taken), sha(reserved)), before)            # neither replaced nor removed
        self.assertEqual(content(made), content(self.store.path))

    def test_restore_gives_back_the_exact_pre_change_state(self):
        self.correct('First Fix')
        self.correct('Second Fix')
        backups = self.published(self.store.dir / 'backups')
        self.assertEqual(len(backups), 2)
        self.assertEqual([self.restored_jockey(b)[0] for b in backups], ['Jockey A', 'First Fix'])
        scratch = self.dir.parent / f'restore_{backups[1].stem}'
        self.assertTrue(ui.ImportStore(scratch).verify()['ok'])


class FailureTests(F2Case):
    def setUp(self):
        super().setUp()
        self.job, _ = self.saved(card_csv(), 'card.csv')
        self.earlier = self.store.backup(self.out)
        self.earlier_sha = sha(self.earlier)

    def test_a_write_failure_publishes_nothing_and_keeps_earlier_backups(self):
        def disk_full(store, part):
            part.write_bytes(b'half a database')
            raise OSError(errno.ENOSPC, 'No space left on device')
        with patch.object(ui.ImportStore, '_write_verified_backup', disk_full):
            with self.assertRaisesRegex(ui.ImportFailed, 'nothing was published'):
                self.store.backup(self.out)
        self.assertEqual(self.published(), [self.earlier])
        self.assertEqual(sha(self.earlier), self.earlier_sha)
        self.assertEqual(self.parts(), [])                               # its own unpublished part was removed

    def test_a_copy_that_fails_verification_is_never_published(self):
        real = ui.ImportStore._content
        calls = []

        def drift(conn):
            calls.append(1)
            result = real(conn)
            return result if len(calls) == 1 else dict(result, entries=result.get('entries', 0) + 1)
        with patch.object(ui.ImportStore, '_content', staticmethod(drift)):
            with self.assertRaisesRegex(ui.ImportFailed, 'different table contents'):
                self.store.backup(self.out)
        self.assertEqual(self.published(), [self.earlier])
        self.assertEqual(self.parts(), [])

    def test_an_interrupted_backup_leaves_only_an_unpublished_part(self):
        with patch.object(ui, '_publish_without_overwrite', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.store.backup(self.out)
        self.assertEqual(self.published(), [self.earlier])               # nothing falsely published
        self.assertEqual(len(self.parts()), 1)                           # the leftover is kept for inspection
        later = self.store.backup(self.out)                              # the next backup still works
        self.assertEqual(len(self.parts()), 1)
        self.assertEqual(content(later), content(self.store.path))
        self.assertEqual(sha(self.earlier), self.earlier_sha)

    def test_a_correction_whose_backup_fails_changes_nothing(self):
        token = self.store.current_version(self.job['job_id'])['token']
        store_bytes = sha(self.store.path)
        with patch.object(ui.ImportStore, '_write_verified_backup', side_effect=OSError(errno.EIO, 'I/O error')):
            with self.assertRaisesRegex(ui.ImportFailed, 'pre-change backup could not be created'):
                self.correct('Never Saved')
        self.assertEqual(sha(self.store.path), store_bytes)              # the database was never opened for writing
        self.assertEqual(self.store.current_version(self.job['job_id'])['token'], token)
        self.assertEqual(self.store.corrections_for(self.job['job_id']), [])
        self.assertEqual(self.parts(self.store.dir / 'backups'), [])
        self.correct('Saved Now')                                        # afterwards a correction works normally
        self.assertEqual(len(self.store.corrections_for(self.job['job_id'])), 1)
        self.assertEqual(sha(self.earlier), self.earlier_sha)

    def test_a_replacement_whose_backup_fails_changes_nothing(self):
        # Since F1 the file choice is select() (replace() is retired); the F2 gate applies to it exactly as before.
        other, _ = self.saved(card_csv([r.replace('Jockey A', 'Jockey Z') for r in card_csv().decode().splitlines()[1:]]), 'b.csv')
        old = self.store.current_version(self.job['job_id'])['races'][0]['entries'][0]['entry_id']
        new = self.store.current_version(other['job_id'])['races'][0]['entries'][0]['entry_id']
        token = self.store.selection_state(new)['token']
        store_bytes, current = sha(self.store.path), self.store.current_entry_ids()
        with patch.object(ui.ImportStore, '_write_verified_backup', side_effect=OSError(errno.EIO, 'I/O error')):
            with self.assertRaisesRegex(ui.ImportFailed, 'pre-change backup could not be created'):
                self.store.select(old, new, reviewer='R', reason='file B is legible', base_token=token)
        self.assertEqual(sha(self.store.path), store_bytes)              # the database was never opened for writing
        self.assertEqual(self.store.current_entry_ids(), current)
        self.assertEqual(self.store.selection_state(new)['token'], token)
        self.assertEqual(self.parts(self.store.dir / 'backups'), [])
        self.store.select(old, new, reviewer='R', reason='file B is legible', base_token=token)   # then it works
        self.assertIn(new, self.store.current_entry_ids())


class AuditAndStoreTests(F2Case):
    def test_the_s3_audit_finds_new_backups_missing_evidence_and_part_leftovers(self):
        self.job, _ = self.saved(card_csv(), 'card.csv')
        with frozen_second():                                           # same second: the old F2 case
            self.correct('One')
            self.correct('Two')
        backups = self.published(self.store.dir / 'backups')
        self.assertEqual(len(backups), 2)
        report = integ.audit(self.store.dir)
        self.assertTrue(report['healthy'], report['findings'])
        self.assertTrue(any('2 backup file(s)' in f['message'] for f in report['findings']))
        backups[0].unlink()                                              # disposable store only: missing evidence
        report = integ.audit(self.store.dir)
        self.assertTrue(any(f['rule'] == 'R11' and f['severity'] == 'MEDIUM' and 'evidence is missing' in f['message']
                            for f in report['findings']))
        (self.store.dir / 'backups' / 'x.sqlite3.part').write_bytes(b'interrupted')
        report = integ.audit(self.store.dir)
        self.assertTrue(any(f['rule'] == 'R11' and f['severity'] == 'LOW' and '.part' in f['message'] for f in report['findings']))
        self.assertTrue((self.store.dir / 'backups' / 'x.sqlite3.part').exists())   # reported, never deleted

    def test_a_missing_store_is_refused_and_never_created(self):
        self.assertFalse(self.store.exists())
        with self.assertRaisesRegex(ui.ImportRefused, 'no import database to back up'):
            self.store.backup(self.out)
        self.assertFalse(self.store.dir.exists())
        self.assertFalse(self.out.exists())

    def test_backups_inside_the_project_are_still_refused(self):
        self.saved(card_csv(), 'card.csv')
        with self.assertRaisesRegex(ui.ImportRefused, 'inside the project'):
            self.store.backup(ROOT / 'automation')


if __name__ == '__main__':
    unittest.main()
