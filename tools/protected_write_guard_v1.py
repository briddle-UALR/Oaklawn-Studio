"""Fail-closed protection of the project's protected data (Phase 2D, TASK OAKLAWN-PHASE2D-PROTECTED-WRITE-GUARD-V1).

Every code path that can write a database or file must call assert_writable(target, action=...) BEFORE it opens a
database read-write, creates a backup of it, initializes or migrates it, starts a writer process, or writes a file.
Protected targets are DENIED. There is deliberately no override, flag, environment variable or setting: a future
real-write authorization needs its own separately approved task and code change.

Protected:
- everything inside the project's data/ folder (racing databases, staging databases and preserved source records)
- automation/collection_state.sqlite3 (historical collection state)
- every file listed in automation/v1_phase2a/protected_sha256_after.txt (the 5,909 protected originals)
- SQLite side files of any of these (-journal, -wal, -shm)

Targets are compared after resolution (relative paths, '..', case, slashes, symbolic links, SQLite 'file:' URIs,
percent-encoding) and by file identity for existing files (hard links). Anything that cannot be resolved safely is
denied. Read-only access is unaffected: this module is only consulted for writes.

This is defense in depth inside this project, not operating-system protection against other programs.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED_LIST = PROJECT_ROOT / 'automation' / 'v1_phase2a' / 'protected_sha256_after.txt'
ARCHIVED_DATA = Path(os.environ.get('OneDrive') or Path.home() / 'OneDrive') / 'Desktop' / 'OaklawnTabNet' / 'data'
PROTECTED_DIRS = (PROJECT_ROOT / 'data', ARCHIVED_DATA,
                  Path.home() / 'OneDrive' / 'Desktop' / 'OaklawnTabNet' / 'data')
PROTECTED_FILES = (PROJECT_ROOT / 'automation' / 'collection_state.sqlite3',)
SQLITE_SIDE_FILES = ('-journal', '-wal', '-shm')
# Test stand-ins may be ADDED here (files or folders). Nothing can be removed from the real protection this way.
EXTRA_PROTECTED: list = []


class ProtectedWriteDenied(PermissionError):
    """A write to protected data was refused before anything was opened, created or changed."""


class _Unresolvable(ValueError):
    pass


def _norm(path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _strip_side_file(text: str) -> str:
    for suffix in SQLITE_SIDE_FILES:
        if text.endswith(os.path.normcase(suffix)):
            return text[:-len(suffix)]
    return text


def resolve_target(target) -> Path | None:
    """The absolute path a write would reach, or None for an in-memory SQLite database. Raises _Unresolvable."""
    if isinstance(target, os.PathLike):
        target = os.fspath(target)
    if not isinstance(target, str):
        raise _Unresolvable(f'not a path ({type(target).__name__})')
    text = target.strip()
    if not text or '\x00' in text:
        raise _Unresolvable('empty path or NUL character')
    if text == ':memory:':
        return None
    if text.lower().startswith('file:'):
        body, _, query = text[5:].partition('?')
        if re.search(r'(^|&)mode=memory($|&)', query, re.I) or body in (':memory:', ''):
            return None
        body = unquote(body)
        if body.startswith('//'):                       # file://host/path: only an empty or localhost host is a local file
            host, _, rest = body[2:].partition('/')
            if host not in ('', 'localhost'):
                raise _Unresolvable(f'remote file URI host {host!r}')
            body = '/' + rest
        if re.match(r'^/[A-Za-z]:', body):              # file:///C:/x -> C:/x
            body = body[1:]
        text = body
    if text.startswith(('\\\\?\\', '\\\\.\\', '//?/', '//./')):
        raise _Unresolvable('device or extended-length path')
    if re.match(r'^(\\\\|//)[^\\/]', text):
        raise _Unresolvable('network (UNC) path')
    try:
        return Path(os.path.expanduser(text)).resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _Unresolvable(f'{type(exc).__name__}: {exc}') from exc


@lru_cache(maxsize=1)
def _listed() -> frozenset | None:
    """The normalized absolute paths of the protected-originals list; None when the list cannot be read."""
    try:
        lines = PROTECTED_LIST.read_text(encoding='utf-8', errors='strict').splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    out = set()
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out.add(_norm(PROJECT_ROOT / parts[1].lstrip('*')))
    return frozenset(out)


def _within(path_norm: str, folder) -> bool:
    folder_norm = _norm(Path(folder).resolve(strict=False))
    return path_norm == folder_norm or path_norm.startswith(folder_norm.rstrip(os.sep) + os.sep)


def protection_reason(target) -> str | None:
    """Why `target` is protected, or None when a write there is allowed. Raises _Unresolvable when it cannot tell."""
    resolved = resolve_target(target)
    if resolved is None:
        return None
    path_norm = _strip_side_file(_norm(resolved))
    for folder in (*PROTECTED_DIRS, *[Path(p) for p in EXTRA_PROTECTED]):
        if _within(path_norm, folder):
            return f'inside the protected folder {_display(folder)}'
    for f in PROTECTED_FILES:
        if path_norm == _norm(f.resolve(strict=False)):
            return 'a protected file'
    listed = _listed()
    if listed is None:
        if _within(path_norm, PROJECT_ROOT):
            raise _Unresolvable('the protected-originals list cannot be read, so no project file can be cleared')
    elif path_norm in listed:
        return 'one of the 5,909 protected original files'
    plain = Path(path_norm)
    if plain.is_file():                                  # the same file under another name (a hard link)
        try:
            st = plain.stat()
        except OSError:
            raise _Unresolvable('file identity could not be read')
        if st.st_nlink > 1:
            if not st.st_ino:
                raise _Unresolvable('a linked file whose identity cannot be compared')
            if (st.st_dev, st.st_ino) in _protected_identities() | _identities(_extra_files()):
                return 'the same file as a protected file (hard link)'
    return None


def _extra_files() -> list[Path]:
    out = []
    for p in (Path(x) for x in EXTRA_PROTECTED):
        out += [q for q in p.rglob('*') if q.is_file()] if p.is_dir() else [p] if p.is_file() else []
    return out


def _identities(paths) -> set:
    ids = set()
    for p in paths:
        try:
            st = p.stat()
        except OSError:
            continue
        ids.add((st.st_dev, st.st_ino))
    return ids


@lru_cache(maxsize=1)
def _protected_identities() -> frozenset:
    """(device, file id) of every existing protected file, computed once per process; only consulted for a target
    that has more than one hard link."""
    paths = [*PROTECTED_FILES]
    for folder in PROTECTED_DIRS:
        if folder.is_dir():
            paths += [p for p in folder.rglob('*') if p.is_file()]
    listed = _listed() or ()
    paths += [Path(p) for p in listed]
    return frozenset(_identities(paths))


def _display(path) -> str:
    try:
        return Path(path).resolve(strict=False).relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def refusal(action: str, target) -> str | None:
    """A user-facing refusal message when writing `target` is not allowed, else None."""
    try:
        why = protection_reason(target)
    except _Unresolvable as exc:
        return (f'{action} is blocked: its destination cannot be resolved safely ({exc}). Nothing was opened, created '
                'or changed.')
    if why is None:
        return None
    return (f'{action} is blocked: it would write {_display(resolve_target(target))} ({why}). Writes to protected '
            'data need a separate, explicitly authorized task. Nothing was opened, created or changed.')


def is_protected(target) -> bool:
    """True when a write to `target` would be refused (protected, or not safely resolvable)."""
    return refusal('write', target) is not None


def assert_writable(target, *, action: str) -> None:
    """Raise ProtectedWriteDenied unless writing `target` is allowed. Call it BEFORE opening anything for writing."""
    message = refusal(action, target)
    if message:
        raise ProtectedWriteDenied(message)


def first_refusal(action: str, *targets) -> str | None:
    """The refusal for the first protected target among several (for routes that write more than one place)."""
    for t in targets:
        message = refusal(action, t)
        if message:
            return message
    return None
