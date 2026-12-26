"""A branch's unmerged migration never reaches a database it shares with main (wonhee/db/guard.py)."""
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from wonhee.config import REPO_ROOT, Settings
from wonhee.db import guard
from wonhee.db.connect import open_db

SHOW = ("from wonhee.config import get_settings; from wonhee.db.connect import open_db; c = open_db(get_settings()); "
        "print(c.execute('PRAGMA database_list').fetchone()[2], "
        "c.execute('SELECT max(version) FROM schema_migration').fetchone()[0])")


def git(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(cwd), *args], check=True,
                   capture_output=True, env=env)


def run(checkout, **extra):
    """Open the default database the way a command in `checkout` does; returns (file, newest migration, stderr)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "WONHEE_")) and k != "PYTEST_CURRENT_TEST"}
    r = subprocess.run([sys.executable, "-c", SHOW], cwd=checkout, capture_output=True, text=True,
                       env={**env, "PYTHONPATH": str(checkout), **extra})
    if r.returncode:
        return None, None, r.stderr
    file, version = r.stdout.split()
    return Path(file), int(version), r.stderr


def digest(db):
    return hashlib.sha256(db.read_bytes()).hexdigest()


def add_migration(checkout, code="BRANCH_ONLY"):
    n = max(v for v, _ in guard.files(checkout / "wonhee/db/migrations")) + 1
    f = checkout / f"wonhee/db/migrations/{n:04d}_branch.sql"
    f.write_text(f"INSERT INTO flag_code(code, meaning) VALUES ('{code}', 'x');\n")
    return n, f


@pytest.fixture
def repo(tmp_path):
    """A main checkout with a live database, and a task worktree that shares its data/ through a symlink."""
    main, wt = tmp_path / "main", tmp_path / "wt"
    shutil.copytree(REPO_ROOT / "wonhee", main / "wonhee", ignore=shutil.ignore_patterns("__pycache__"))
    (main / ".gitignore").write_text("data\n__pycache__/\n")
    git(tmp_path, "init", "-q", "-b", "main", str(main))
    git(main, "add", "-A")
    git(main, "commit", "-qm", "start")
    git(main, "worktree", "add", "-q", "-b", "task", str(wt))
    db, _, err = run(main)
    assert db == main / "data/wonhee.db", err
    (wt / "data").symlink_to(main / "data")
    return main, wt, db


def test_branch_migration_leaves_the_live_file_unchanged(repo):
    main, wt, live = repo
    n, f = add_migration(wt)
    before = digest(live)
    file, version, err = run(wt)
    assert version == n and file != live and file.is_relative_to(main / ".git") and "is unchanged" in err, err
    assert digest(live) == before
    assert run(wt)[0] == file  # the next command of the branch sees the same copy
    f.write_text(f.read_text().replace("'x'", "'y'"))
    assert run(wt)[0] not in (file, live)  # an edited migration starts from a new copy
    assert run(main)[:2] == (live, n - 1)


def test_merged_migration_reaches_the_live_database(repo):
    main, wt, live = repo
    n, _ = add_migration(wt)
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "migration")
    assert run(wt)[0] != live  # committed on the branch is not merged
    git(main, "merge", "-q", "--ff-only", "task")
    assert run(main)[:2] == (live, n)


def test_uncommitted_migration_in_the_main_checkout_is_held_back(repo):
    main, _, live = repo
    n, _ = add_migration(main)
    file, version, _ = run(main)
    assert (version, file == live) == (n, False)


def test_same_migrations_share_the_live_database(repo):
    _, wt, live = repo
    assert run(wt)[0] == live


def test_worktree_with_its_own_data_migrates_it(repo):
    _, wt, _ = repo
    (wt / "data").unlink()
    run(wt)
    n, _ = add_migration(wt)
    assert run(wt)[:2] == (wt / "data/wonhee.db", n)


def test_copy_has_the_rows_not_yet_checkpointed(repo):
    _, wt, live = repo
    c = sqlite3.connect(live)
    c.execute("INSERT INTO flag_code VALUES ('IN_WAL', 'x')")
    c.commit()  # still open, so the row is only in the -wal file
    add_migration(wt)
    file = run(wt)[0]
    assert sqlite3.connect(file).execute("SELECT count(*) FROM flag_code WHERE code='IN_WAL'").fetchone()[0] == 1
    c.close()


def test_a_test_may_not_open_a_checkouts_data(repo, monkeypatch):
    _, wt, live = repo
    file, _, err = run(wt, PYTEST_CURRENT_TEST="x")
    assert file is None and "a test tried to open" in err
    monkeypatch.delenv("WONHEE_HOME", raising=False)
    with pytest.raises(RuntimeError, match="a test tried to open"):
        open_db(Settings())
