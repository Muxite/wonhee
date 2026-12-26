"""Apply wonhee/db/migrations/NNNN_name.sql in order, each once, each in its own transaction.

Task worktrees share the main checkout's data/ through a symlink, and opening a database migrates it, so a branch could
change the live schema before its merge and leave a version number taken for good. `held_back` prevents that."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

from wonhee.clock import now_iso

log = logging.getLogger(__name__)
MIGRATIONS = Path(__file__).parent / "migrations"
_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
FK_OFF = "-- wonhee:foreign-keys-off"
# Fails the migration (inside its transaction) if a table rebuild left dangling references.
_FK_GUARD = ("CREATE TEMP TABLE _fk_guard (violations INTEGER CHECK (violations = 0));\n"
             "INSERT INTO _fk_guard SELECT count(*) FROM pragma_foreign_key_check;\n"
             "DROP TABLE _fk_guard;")


class UnmergedMigration(RuntimeError):
    pass


def files(directory: Path = MIGRATIONS) -> list[tuple[int, Path]]:
    """(version, file) of every migration, in order."""
    return [(int(m.group(1)), f) for f in sorted(directory.iterdir()) if (m := _NAME.match(f.name))]


def held_back(db: Path, directory: Path = MIGRATIONS) -> set[str]:
    """File names not to apply to `db` because main does not have them. Only a checkout's own data/ is guarded; any other
    home (a scratch WONHEE_HOME, an installed package) migrates freely. Code from another checkout is refused, so a
    branch fails before it does any work; the checkout's own code skips the file, so live services keep running."""
    data = db.resolve().parent
    checkout = data.parent
    if data.name != "data" or not (checkout / ".git").exists():
        return set()  # note: a container that mounts data/ sees no .git, so build it from main only
    if "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ:  # the variable reaches subprocesses
        raise RuntimeError(f"a test tried to open {db}: tests use their own database (the `settings` fixture)")
    if (checkout / ".git").is_file():
        return set()  # a worktree's own data/, shared with nobody
    merged = _on_main(checkout)
    extra = [f.name for _, f in files(directory) if (f.name, _blob_id(f)) not in merged]
    own = directory.resolve() == (checkout / "wonhee/db/migrations").resolve()
    if own and not merged and not db.exists():
        return set()  # a first run in a clone with no main branch, or no git: nothing to protect yet
    if extra and not own:
        raise UnmergedMigration(
            f"{', '.join(extra)} is not on main, so this branch may not open {db}. Merge it first, or work on a "
            f"scratch home: WONHEE_HOME=<folder>, with models/ and media/ linked from {data}")
    return set(extra)


def _on_main(checkout: Path) -> set[tuple[str, str]]:
    """(file name, blob id) of the migrations on main; empty when git cannot say, so nothing new is applied."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # a git hook points these elsewhere
    found: set[tuple[str, str]] = set()
    for ref in ("main", "origin/main"):
        try:
            out = subprocess.run(["git", "-C", str(checkout), "ls-tree", f"{ref}:wonhee/db/migrations"], check=True,
                                 capture_output=True, text=True, env=env, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        found |= {(name, meta.split()[2]) for meta, name in (line.split("\t") for line in out.splitlines())}
    return found


def _blob_id(f: Path) -> str:
    data = f.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def migrate(conn: sqlite3.Connection, directory: Path = MIGRATIONS, hold: set[str] = frozenset()) -> list[int]:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migration (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL) STRICT")
    done = {r[0] for r in conn.execute("SELECT version FROM schema_migration")}
    applied: list[int] = []
    for v, f in files(directory):
        if v in done:
            continue
        if f.name in hold:
            log.warning("%s is not on main yet: not applied", f.name)
            continue
        sql = f.read_text()
        fk_off = sql.startswith(FK_OFF)  # table rebuilds: FKs off for the copy, checked before COMMIT
        guard = f"\n{_FK_GUARD}" if fk_off else ""
        try:
            if fk_off:
                conn.execute("PRAGMA foreign_keys = OFF")
            conn.executescript(f"BEGIN;\n{sql}{guard}\nINSERT INTO schema_migration VALUES ({v}, '{now_iso()}');\nCOMMIT;")
        except sqlite3.Error as e:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise RuntimeError(f"migration {f.name} failed: {e}") from e
        finally:
            if fk_off:
                conn.execute("PRAGMA foreign_keys = ON")
        applied.append(v)
    return applied
