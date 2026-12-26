"""A branch's unmerged migration never reaches a database it shares with main (wonhee/db/migrate.py, held_back)."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from wonhee.config import REPO_ROOT, Settings
from wonhee.db import migrate as mg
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
    n = max(v for v, _ in mg.files(checkout / "wonhee/db/migrations")) + 1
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


def test_branch_migration_leaves_the_live_file_unchanged(repo, tmp_path):
    _, wt, live = repo
    n, _ = add_migration(wt)
    before = digest(live)
    file, _, err = run(wt)
    assert file is None and f"{n:04d}_branch.sql is not on main" in err
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "migration")
    assert run(wt)[0] is None  # committed on the branch is not merged
    assert digest(live) == before
    for _ in range(2):  # the way out the message gives: a scratch home, also once it exists
        assert run(wt, WONHEE_HOME=str(tmp_path / "scratch"))[:2] == (tmp_path / "scratch/wonhee.db", n)


def test_the_live_home_is_guarded_however_it_is_reached(repo):
    main, wt, live = repo
    add_migration(wt)
    (wt / "data").unlink()
    assert run(wt, WONHEE_HOME=str(main / "data"))[0] is None
    live.rename(live.with_suffix(".bak"))
    assert run(wt, WONHEE_HOME=str(main / "data"))[0] is None and not live.exists()  # not even to create it


def test_a_link_to_the_live_file_is_guarded(repo, tmp_path):
    _, wt, live = repo
    add_migration(wt)
    (tmp_path / "home").mkdir()
    (tmp_path / "home/wonhee.db").symlink_to(live)
    assert run(wt, WONHEE_HOME=str(tmp_path / "home"))[0] is None


def test_a_first_run_without_git_makes_every_table(repo, tmp_path):
    main, _, live = repo
    live.unlink()
    n = max(v for v, _ in mg.files())
    assert run(main, PATH=str(tmp_path))[:2] == (live, n)


def test_merged_migration_reaches_the_live_database(repo):
    main, wt, live = repo
    n, _ = add_migration(wt)
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "migration")
    git(main, "merge", "-q", "--ff-only", "task")
    assert run(wt)[:2] == run(main)[:2] == (live, n)


def test_a_number_main_already_used_is_refused(repo):
    main, wt, live = repo
    add_migration(wt, "MINE")
    n, _ = add_migration(main, "THEIRS")
    git(main, "add", "-A")
    git(main, "commit", "-qm", "theirs")
    assert run(main)[:2] == (live, n)
    assert run(wt)[0] is None  # its own migration of that number would never run


def test_the_main_checkout_skips_an_uncommitted_migration(repo):
    main, _, live = repo
    n, f = add_migration(main)
    file, version, err = run(main)
    assert (file, version) == (live, n - 1) and f"{f.name} is not on main yet: not applied" in err
    merged = f.with_name(f"{n:04d}_aaa.sql")  # main then gets the same number: that one still applies
    merged.write_text("INSERT INTO flag_code(code, meaning) VALUES ('MERGED', 'x');\n")
    git(main, "add", str(merged))
    git(main, "commit", "-qm", "merged")
    assert run(main)[:2] == (live, n)


def test_same_migrations_share_the_live_database(repo):
    _, wt, live = repo
    file, _, err = run(wt)
    assert file == live and not err


def test_worktree_with_its_own_data_migrates_it(repo):
    _, wt, _ = repo
    (wt / "data").unlink()
    run(wt)
    n, _ = add_migration(wt)
    assert run(wt)[:2] == (wt / "data/wonhee.db", n)


def test_without_git_the_live_database_still_opens(repo, tmp_path):
    main, _, live = repo
    assert run(main, PATH=str(tmp_path))[0] == live


def test_a_test_may_not_open_a_checkouts_data(repo, monkeypatch):
    _, wt, _ = repo
    file, _, err = run(wt, PYTEST_CURRENT_TEST="x")
    assert file is None and "a test tried to open" in err
    monkeypatch.delenv("WONHEE_HOME", raising=False)
    with pytest.raises(RuntimeError, match="a test tried to open"):
        open_db(Settings())
