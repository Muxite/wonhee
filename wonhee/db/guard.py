"""Which database file a command may open (design: docs/DESIGN.md, Store).

Task worktrees share the main checkout's data/ through a symlink, and opening a database applies the code's pending
migrations. So a branch could change the live schema before it was merged, and a renumbered or dropped migration then
left its version number taken for good. Here a migration that is not on main goes to a copy of the database instead,
and tests may not open a checkout's data/ at all. Only wonhee.db is copied: media stays in the shared home."""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from wonhee.config import REPO_ROOT
from wonhee.db.migrate import MIGRATIONS, files

log = logging.getLogger(__name__)
MAIN_REFS = ("main", "origin/main")


def db_for(db: Path, repo: Path = REPO_ROOT, migrations: Path = MIGRATIONS) -> Path:
    """`db` itself, or this checkout's copy of it when a migration not yet on main would be applied to it."""
    if _in_test() and db.parent.resolve() in _data_dirs(repo):
        raise RuntimeError(f"a test tried to open {db}: tests use their own database (the `settings` fixture)")
    if not (repo / ".git").exists() or not db.exists():
        return db  # an installed package has no branches; a new database has nothing to protect
    if (repo / ".git").is_file() and db.resolve().is_relative_to(repo.resolve()):
        return db  # a worktree's own database, not a shared one
    done = _applied(db)
    extra = [f for v, f in files(migrations) if done and v not in done and not _on_main(f, repo)]
    if not extra:
        return db
    key = hashlib.sha256(str(db.resolve()).encode())
    for f in extra:  # an edited migration gets a new copy: the old one has its version marked as applied
        key.update(f.name.encode() + b"\0" + f.read_bytes())
    copy = Path(_git(repo, "rev-parse", "--absolute-git-dir").decode().strip()) / "wonhee" / f"{key.hexdigest()[:12]}.db"
    if not copy.exists():
        _snapshot(db, copy)
    log.warning("%s is not on main, so this command uses a copy of the database, %s; %s is unchanged",
                ", ".join(f.name for f in extra), copy, db)
    return copy


def _in_test() -> bool:
    return "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ  # the variable reaches subprocesses


def _data_dirs(repo: Path) -> set[Path]:
    """data/ of this checkout and, for a linked worktree, of the main checkout."""
    dirs, dot = {(repo / "data").resolve()}, repo / ".git"
    if dot.is_file():  # "gitdir: <main>/.git/worktrees/<name>"
        gitdir = (repo / dot.read_text().removeprefix("gitdir:").strip()).resolve()
        dirs.add((gitdir.parents[2] / "data").resolve())
    return dirs


def _applied(db: Path) -> set[int]:
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as c:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='schema_migration'").fetchone():
            return set()
        return {r[0] for r in c.execute("SELECT version FROM schema_migration")}


def _on_main(f: Path, repo: Path) -> bool:
    """True when main has this file with the same content."""
    path = f.resolve().relative_to(repo.resolve()).as_posix()
    for ref in MAIN_REFS:
        try:
            if _git(repo, "cat-file", "blob", f"{ref}:{path}") == f.read_bytes():
                return True
        except subprocess.CalledProcessError:
            continue  # no such ref, or main has no such file
    return False


def _git(repo: Path, *args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # a git hook points these elsewhere
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env, timeout=30).stdout


def _snapshot(db: Path, copy: Path) -> None:
    copy.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=copy.parent, suffix=".tmp")
    os.close(fd)
    try:
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=30)) as src, \
                closing(sqlite3.connect(tmp)) as dst:
            src.backup(dst)
        try:
            os.link(tmp, copy)
        except FileExistsError:
            pass  # another command of this branch made it first
    finally:
        os.unlink(tmp)
