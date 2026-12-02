"""Syntax and import validation for every active Python module.

Catches what feature tests can miss: a syntax error in a module no test imports, and a
lazy `from module import name` (inside a function) that points at retired code.
Imports run in a fresh interpreter with Studio's sys.path (project root, web/, models/, tools/).
"""
import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_DIRS = ('web', 'models', 'tools', 'scrapers')
ACTIVE = sorted(p for d in ACTIVE_DIRS for p in (ROOT / d).glob('*.py'))
TESTS = sorted((ROOT / 'tests').glob('*.py'))


def module_name(path: Path) -> str:
    return f'scrapers.{path.stem}' if path.parent.name == 'scrapers' else path.stem


PROJECT = {module_name(p) for p in ACTIVE} | {'scrapers'}


def project_imports(path: Path):
    """(module, [names]) for every import of a project module anywhere in the file, including function bodies."""
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'), str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in PROJECT:
                    yield alias.name, []
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in PROJECT:
            yield node.module, [a.name for a in node.names if a.name != '*']


PROBE = r'''
import importlib, json, sys
root, checks = sys.argv[1], json.loads(sys.stdin.read())
sys.path[:0] = [root, root + '/web', root + '/models', root + '/tools']
problems = []
for module, names, where in checks:
    try:
        mod = importlib.import_module(module)
    except Exception as exc:
        problems.append(f'{where}: import {module} failed: {type(exc).__name__}: {exc}')
        continue
    for name in names:
        if not hasattr(mod, name):
            try:
                importlib.import_module(f'{module}.{name}')
            except Exception:
                problems.append(f'{where}: {module} has no {name!r}')
print(json.dumps(problems))
'''


class ModuleIntegrityTests(unittest.TestCase):
    def test_every_module_compiles(self):
        self.assertGreater(len(ACTIVE), 50)
        for path in ACTIVE + TESTS:
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')

    def test_every_module_and_project_import_resolves(self):
        checks = [[module_name(p), [], p.relative_to(ROOT).as_posix()] for p in ACTIVE]
        for path in ACTIVE:
            for module, names in project_imports(path):
                checks.append([module, names, path.relative_to(ROOT).as_posix()])
        proc = subprocess.run([sys.executable, '-B', '-c', PROBE, str(ROOT)], input=json.dumps(checks),
                              capture_output=True, text=True, cwd=str(ROOT), timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        problems = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(problems, [], '\n'.join(problems))

    def test_retired_modules_stay_retired(self):
        for rel in ('scrapers/source_hunter.py', 'scrapers/approved_fetch.py', 'web/templates/source_hunter.html',
                    'frontend', 'ai_collab', 'tools/retrain_policy.py'):
            self.assertFalse((ROOT / rel).exists(), rel)


if __name__ == '__main__':
    unittest.main()
