"""tools/hk_cc0_import_v1.py (rebuild the CC0 source database from the public Kaggle files), the dataset builder's
--hk-db path, and the AI demo's explicit artifact configuration. Synthetic CSVs for the rules (with the recorded hashes
patched to theirs); the genuine local Kaggle files, when present, for an end-to-end reproduction check."""
import csv
import hashlib
import io
import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'web'), str(ROOT / 'models')]
import academic_dataset_v1 as ad
import academic_demo as demo
import academic_training_experiment_v1 as ex
import hk_cc0_import_v1 as imp

DOWNLOADS = ROOT / 'data' / 'external_free' / 'downloads'


def csv_bytes(columns, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(columns)
    w.writerows(rows)
    return buf.getvalue().encode('utf-8')


def synthetic(races_n=8, runners=4):
    rc, uc = imp.FILES['races.csv']['columns'], imp.FILES['runs.csv']['columns']
    races, runs = [], []
    for i in range(races_n):
        r = dict.fromkeys(rc, '')
        r.update(race_id=str(i), date=f'2000-01-{1 + i // 2:02d}', venue='ST', race_no=str(1 + i % 2), config='A', surface='0',
                 distance='1200', going='GOOD', prize='100000.0', race_class='4')
        races.append([r[c] for c in rc])
        for k in range(runners):
            u = dict.fromkeys(uc, '')
            u.update(race_id=str(i), horse_no=str(k + 1), horse_id=str((i + k) % 6), result=str(k + 1), won='1.0' if k == 0 else '0.0',
                     lengths_behind='0.0', horse_age='4', horse_country='AUS', horse_type='Gelding', horse_rating='60',
                     horse_gear='--', declared_weight='1100.0', actual_weight='126', draw=str(k + 1), win_odds='5.0',
                     trainer_id=str(k % 3), jockey_id=str(k % 2))
            runs.append([u[c] for c in uc])
    return {'races.csv': csv_bytes(rc, races), 'runs.csv': csv_bytes(uc, runs)}


class ImporterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='hk_import_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.data = synthetic()

    def recorded(self, data):
        """Pretend the synthetic files are the recorded release (only their hashes)."""
        files = {n: dict(spec, sha256=hashlib.sha256(data[n]).hexdigest()) for n, spec in imp.FILES.items()}
        return patch.object(imp, 'FILES', files)

    def test_an_unrecorded_version_is_refused(self):
        with self.assertRaisesRegex(imp.ImportRefused, 'not the recorded CC0 release'):
            imp.build(self.tmp / 'x.sqlite3', self.data)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_schema_rows_duplicates_and_orphans_are_refused(self):
        rc, uc = imp.FILES['races.csv']['columns'], imp.FILES['runs.csv']['columns']
        good = self.data
        bad_header = dict(good, **{'races.csv': good['races.csv'].replace(b'race_class', b'class', 1)})
        ragged = dict(good, **{'runs.csv': good['runs.csv'] + b'1,2,3\n'})
        dup_race = dict(good, **{'races.csv': good['races.csv'] + good['races.csv'].split(b'\n')[1] + b'\n'})
        dup_runner = dict(good, **{'runs.csv': good['runs.csv'] + good['runs.csv'].split(b'\n')[1] + b'\n'})
        orphan_row = good['runs.csv'].split(b'\n')[1].replace(b'0,1,', b'999,1,', 1)
        orphan = dict(good, **{'runs.csv': good['runs.csv'] + orphan_row + b'\n'})
        for data, message in ((bad_header, 'header does not match'), (ragged, 'fields, expected'), (dup_race, 'duplicate race_id'),
                              (dup_runner, 'duplicate runner'), (orphan, 'unknown race_id')):
            with self.recorded(data), self.assertRaisesRegex(imp.ImportRefused, message):
                imp.build(self.tmp / 'x.sqlite3', data)
            self.assertEqual(list(self.tmp.iterdir()), [], message)       # nothing written, no leftovers

    def test_a_valid_import_matches_the_original_storage_and_never_overwrites(self):
        out = self.tmp / 'db' / 'hk.sqlite3'
        with self.recorded(self.data):
            result = imp.build(out, self.data)
            with self.assertRaisesRegex(imp.ImportRefused, 'never overwritten'):
                imp.build(out, self.data)
        self.assertEqual(result['counts'], {'hk_races': 8, 'hk_runs': 32})
        with closing(sqlite3.connect(out)) as c:
            self.assertEqual({r[2] for r in c.execute('PRAGMA table_info(hk_runs)')}, {'TEXT'})
            self.assertEqual([r[1] for r in c.execute('PRAGMA table_info(hk_races)')], imp.FILES['races.csv']['columns'])
            self.assertIsNone(c.execute('SELECT sec_time1 FROM hk_races LIMIT 1').fetchone()[0])     # '' stored as NULL
            self.assertEqual(c.execute('SELECT won FROM hk_runs WHERE horse_no = "1" LIMIT 1').fetchone()[0], '1.0')
            prov = c.execute('SELECT filename, license, source_url FROM provenance ORDER BY 1').fetchall()
            self.assertEqual([p[0] for p in prov], ['races.csv', 'runs.csv'])
            self.assertTrue(all('CC0' in p[1] and 'kaggle.com' in p[2] for p in prov))
            self.assertEqual(c.execute('SELECT COUNT(*) FROM data_notes').fetchone()[0], len(imp.NOTES))
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ['hk.sqlite3'])

    def test_zip_input_and_unsafe_destinations(self):
        z = self.tmp / 'kaggle.zip'
        with zipfile.ZipFile(z, 'w') as zf:
            for n, b in self.data.items():
                zf.writestr(f'hkracing/{n}', b)
        self.assertEqual(imp.read_inputs(zip_path=z), self.data)
        for place, message in ((ROOT / 'data' / 'x.sqlite3', 'inside the project'), (self.tmp / 'OneDrive' / 'x.sqlite3', 'OneDrive'),
                               (self.tmp / 'x.csv', '.sqlite3 file')):
            with self.recorded(self.data), self.assertRaisesRegex(imp.ImportRefused, message):
                imp.build(place, self.data)
            self.assertFalse(place.exists())

    def test_the_dataset_builder_and_training_authorization_accept_a_rebuilt_database(self):
        db = self.tmp / 'hk.sqlite3'
        big = synthetic(races_n=12, runners=5)
        with self.recorded(big):
            imp.build(db, big)
        entrants, prov = ad.load_source('hk_cc0', db)
        self.assertEqual(prov['database'], str(db.resolve()))               # recorded where it was really read from
        folder = ad.write(ad.build(entrants, prov), self.tmp / 'datasets')
        self.assertEqual(ex.academic_authorization_problems(folder), [])
        db.write_bytes(db.read_bytes() + b'\0')                             # the source changes afterwards
        self.assertIn('the source database changed since the dataset was built', ex.academic_authorization_problems(folder))
        self.assertEqual(ad.load_source('hk_cc0')[1]['database'] if ad.HK_DB.is_file() else 'data/external_free/hong_kong_racing_cc0.sqlite3',
                         'data/external_free/hong_kong_racing_cc0.sqlite3')   # the default is recorded as before


class RealReproductionTests(unittest.TestCase):
    """The genuine local Kaggle files rebuild a database whose dataset is byte-identical to the frozen one."""
    @classmethod
    def setUpClass(cls):
        frozen = ad.DEFAULT_OUT / 'hk_cc0_academic_dataset_v1_e35645bf54e8' / 'manifest.json'
        if not ((DOWNLOADS / 'races.csv').is_file() and (DOWNLOADS / 'runs.csv').is_file() and frozen.is_file()):
            raise unittest.SkipTest('the Kaggle CSVs or the frozen dataset are not on this machine')
        cls.frozen = json.loads(frozen.read_text(encoding='utf-8'))

    def test_public_files_reproduce_the_frozen_dataset(self):
        tmp = Path(tempfile.mkdtemp(prefix='hk_repro_t_'))
        self.addCleanup(shutil.rmtree, tmp, True)
        before = ad.file_sha256(ad.HK_DB)
        imp.build(tmp / 'hk.sqlite3', imp.read_inputs(races=DOWNLOADS / 'races.csv', runs=DOWNLOADS / 'runs.csv'))
        built = ad.build(*ad.load_source('hk_cc0', tmp / 'hk.sqlite3'))
        for name, key in (('features.csv', 'features'), ('labels.csv', 'labels'), ('excluded.csv', 'excluded')):
            self.assertEqual(hashlib.sha256(ad._csv_bytes(built[key])).hexdigest(), self.frozen['files'][name], name)
        self.assertEqual(ad.file_sha256(ad.HK_DB), before)                  # the project copy is untouched


class DemoArtifactConfigTests(unittest.TestCase):
    def test_default_both_or_neither(self):
        self.assertEqual(demo.artifact_dirs({}), (demo.DEFAULT_DATASET_DIR, demo.DEFAULT_EXPERIMENT_DIR, 'default', None))
        ds, exp, source, err = demo.artifact_dirs({demo.ENV_DATASET: r'D:\a\ds', demo.ENV_EXPERIMENT: r'D:\a\exp'})
        self.assertEqual((ds, exp, source, err), (Path(r'D:\a\ds'), Path(r'D:\a\exp'), 'configured', None))
        *_, err = demo.artifact_dirs({demo.ENV_DATASET: r'D:\a\ds'})
        self.assertIn('set both', err)

    def test_a_half_configuration_explains_instead_of_loading(self):
        import app as studio
        demo._cache.clear()
        self.addCleanup(demo._cache.clear)
        with patch.object(demo, 'CONFIG_ERROR', 'set both OAKLAWN_DEMO_DATASET_DIR and OAKLAWN_DEMO_EXPERIMENT_DIR, or neither'):
            r = studio.app.test_client().get('/ai-demo')
        self.assertEqual(r.status_code, 503)
        self.assertIn('set both', r.get_data(as_text=True))

    def test_the_configuration_never_comes_from_a_request(self):
        import ast
        tree = ast.parse((ROOT / 'web' / 'academic_demo.py').read_text(encoding='utf-8'))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
                  {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertNotIn('request', names)
        self.assertFalse({m for m in modules if m and m.startswith('flask')})


if __name__ == '__main__':
    unittest.main()
