#!/usr/bin/env python3
"""drive-safe: the only way agents touch Muk's Google Drive (promoted from data/projects/2026-12-03-dayinlife). Deterministic guardrails around rclone.

Rules (enforced here, not in prompts):
  * Everything is rooted at the Drive folder "content" (id below) via --drive-root-folder-id; a path can't escape it
    (no "..", no absolute paths, no "remote:" prefixes).
  * Only these rclone verbs run: copy, copyto, lsf, lsjson, size, mkdir. delete/purge/rmdir(s)/move/sync/dedupe and
    every --delete-* / --backup-dir / --suffix flag are refused (callers can't pass raw flags at all).
  * Writes (push, mkdir) only land under a path containing an "outputs" folder (e.g. dayinlife/outputs/v2),
    or, with push --new-project, into a folder that does not exist on Drive yet. Muk 2026-12-13: a project folder
    keeps the files that go in next to what comes out, so a new project is created whole (inputs + outputs together);
    because the folder is new, nothing of his can be touched. Existing footage folders stay read-only.
  * push --day adds the dayx pipeline's outputs to a "day X of making Y" folder (making-<y>/day-<NN>, exactly):
    only files named dayx_*, only names not already there. Muk's recordings in it can't be touched (they are never
    named dayx_*), and a re-delivery uses new versioned names.
  * No overwrites: push refuses if any target file name already exists, and runs with --immutable as a second lock.
    A new version goes in a new folder (v2, v3, ...).
  * Every push is dry-run first; size caps per file and per run.
  * Every call (allowed or refused) is appended to data/logs/drive.log as one JSON line.

Usage:
  drive_safe.py ls   [PATH] [--json]              list (read)
  drive_safe.py size PATH
  drive_safe.py pull PATH LOCAL_DIR [--depth 1 | --all]
                                                  copy Drive -> local (read; skips outputs/ at any depth).
                                                  --all follows nested content folders all the way down and keeps
                                                  their relative paths (Muk 2026-12-13: content folders can hold
                                                  more content folders)
  drive_safe.py push LOCAL_DIR PATH               copy local -> Drive (PATH must be under .../outputs/...)
  drive_safe.py push --new-project LOCAL_DIR PATH  create PATH whole (refused if PATH already exists on Drive)
  drive_safe.py push --day LOCAL_DIR PATH         add dayx_* outputs into a day folder making-<y>/day-<NN> next to
                                                  Muk's recordings (new names only: never overwrites)
  drive_safe.py mkdir PATH                        (PATH must be under .../outputs/...)
"""
from __future__ import annotations

import datetime as dt, json, os, pathlib, re, subprocess, sys

CONTENT_ID = "1MFlfAaFdgzUgTpNsx0LXaozyed8kddpb"  # Drive folder "content"
REMOTE = "gdrive:"
LOG = pathlib.Path(os.environ.get("WONHEE_HOME", pathlib.Path(__file__).resolve().parent.parent / "data")) / "logs" / "drive.log"
MAX_FILE = 1_000 * 1024**2   # 1000 MiB per file
MAX_RUN = 3 * 1024**3        # 3 GiB per push
ALLOWED_VERBS = {"copy", "copyto", "lsf", "lsjson", "size", "mkdir"}
BASE_FLAGS = ["--drive-root-folder-id", CONTENT_ID]


class Refused(Exception):
    pass


def log(entry: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **entry}
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def clean(path: str) -> str:
    """A Drive path relative to content/. Refuse anything that could leave it."""
    p = path.strip().strip("/")
    if ":" in p or p.startswith("~") or os.path.isabs(path.strip()) and path.strip() != "/":
        raise Refused(f"path must be relative to content/: {path!r}")
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if any(x == ".." for x in parts):
        raise Refused(f"'..' not allowed: {path!r}")
    if parts and parts[0] == "content":
        # Paths are already rooted at content/; a leading content/ lands in content/content/ where nobody looks.
        raise Refused(f"drop the leading 'content/' (paths are already relative to it): {path!r}")
    return "/".join(parts)


def writable(path: str) -> str:
    p = clean(path)
    if "outputs" not in p.split("/"):
        raise Refused(f"writes only go under an outputs/ folder; {p!r} is read-only (footage)")
    return p


def rclone(verb: str, *args: str, capture: bool = True) -> subprocess.CompletedProcess:
    if verb not in ALLOWED_VERBS:
        raise Refused(f"rclone {verb} is not allowed")
    for a in args:
        if a.startswith("--delete") or a in ("--backup-dir", "--suffix", "--drive-use-trash=false"):
            raise Refused(f"flag {a} is not allowed")
    cmd = ["rclone", verb, *args, *BASE_FLAGS]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    return r


def remote(p: str) -> str:
    return REMOTE + p


def ls(path: str = "", as_json: bool = False) -> str:
    p = clean(path)
    r = rclone("lsjson" if as_json else "lsf", remote(p))
    log({"op": "ls", "path": p, "rc": r.returncode})
    if r.returncode:
        raise Refused(r.stderr.strip()[-500:])
    return r.stdout


def existing_names(p: str) -> set[str]:
    r = rclone("lsf", remote(p), "-R")
    return set(r.stdout.split()) if r.returncode == 0 else set()  # missing folder = nothing exists yet


def is_new(p: str) -> bool:
    """True when nothing exists at content/<p> yet (rclone lsf fails on a missing folder)."""
    return rclone("lsf", remote(p), "--max-depth", "1").returncode != 0


DAY_FOLDER = re.compile(r"^making-[a-z0-9][a-z0-9-]*/day-\d{1,3}$")


def push(local: str, path: str, new_project: bool = False, day: bool = False) -> None:
    src = pathlib.Path(local).expanduser().resolve()
    if not src.is_dir():
        raise Refused(f"{src} is not a directory")
    if new_project:
        p = clean(path)
        if len(p.split("/")) < 2:
            raise Refused(f"a new project goes inside a topic folder (e.g. ref/<name>), not at the top: {p!r}")
        if not is_new(p):
            raise Refused(f"{p!r} already exists on Drive; --new-project only creates a folder that is not there")
    elif day:
        p = clean(path)
        if not DAY_FOLDER.match(p):
            raise Refused(f"--day writes only into making-<y>/day-<NN>: {p!r}")
    else:
        p = writable(path)
    files = [f for f in src.rglob("*") if f.is_file()]
    if day and any(f.parent != src or not f.name.startswith("dayx_") for f in files):
        raise Refused("--day pushes only dayx_* files, flat")
    sizes = {str(f.relative_to(src)): f.stat().st_size for f in files}
    big = [k for k, v in sizes.items() if v > MAX_FILE]
    if big:
        raise Refused(f"over per-file cap {MAX_FILE >> 20} MiB: {big}")
    if sum(sizes.values()) > MAX_RUN:
        raise Refused(f"run is {sum(sizes.values()) >> 20} MiB, over cap {MAX_RUN >> 20} MiB")
    clash = sorted(set(sizes) & existing_names(p))
    if clash:
        raise Refused(f"would overwrite existing files in {p}: {clash}; use a new version folder")
    dry = rclone("copy", str(src), remote(p), "--immutable", "--dry-run", "-v")
    planned = dry.stderr.count("Skipped copy as --dry-run is set")
    log({"op": "push-dryrun", "src": str(src), "dst": p, "files": len(sizes), "bytes": sum(sizes.values()),
         "planned": planned, "rc": dry.returncode})
    if dry.returncode:
        raise Refused("dry run failed: " + dry.stderr.strip()[-500:])
    r = rclone("copy", str(src), remote(p), "--immutable")
    log({"op": "push", "src": str(src), "dst": p, "files": sorted(sizes), "bytes": sum(sizes.values()), "rc": r.returncode})
    if r.returncode:
        raise Refused(r.stderr.strip()[-500:])
    print(f"pushed {len(sizes)} files ({sum(sizes.values()) >> 20} MiB) to content/{p}")


def pull(path: str, local: str, depth: int | None = 1) -> None:
    """depth None = every nested folder. outputs/ (our renders) is skipped at the top and at any depth."""
    p = clean(path)
    dst = pathlib.Path(local).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    limit = [] if depth is None else ["--max-depth", str(depth)]
    r = rclone("copy", remote(p), str(dst), *limit, "--exclude", "outputs/**", "--exclude", "**/outputs/**", "-v")
    log({"op": "pull", "src": p, "dst": str(dst), "rc": r.returncode,
         "copied": r.stderr.count(": Copied (new)")})
    if r.returncode:
        raise Refused(r.stderr.strip()[-500:])
    print(f"pulled content/{p} -> {dst}: {r.stderr.count(': Copied (new)')} new files")


def mkdir(path: str) -> None:
    p = writable(path)
    r = rclone("mkdir", remote(p))
    log({"op": "mkdir", "path": p, "rc": r.returncode})
    if r.returncode:
        raise Refused(r.stderr.strip()[-500:])


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return 0
    op, rest = argv[0], argv[1:]
    try:
        if op == "ls":
            print(ls(next((a for a in rest if not a.startswith("--")), ""), "--json" in rest), end="")
        elif op == "size":
            p = clean(rest[0]); r = rclone("size", remote(p)); log({"op": "size", "path": p, "rc": r.returncode})
            print(r.stdout, end="")
        elif op == "pull":
            depth = None if "--all" in rest else int(rest[rest.index("--depth") + 1]) if "--depth" in rest else 1
            pull(rest[0], rest[1], depth)
        elif op == "push":
            args = [a for a in rest if a not in ("--new-project", "--day")]
            push(args[0], args[1], new_project="--new-project" in rest, day="--day" in rest)
        elif op == "mkdir":
            mkdir(rest[0])
        else:
            raise Refused(f"unknown or forbidden operation {op!r} (allowed: ls, size, pull, push, mkdir)")
    except Refused as e:
        log({"op": op, "args": rest, "refused": str(e)})
        print(f"drive-safe REFUSED: {e}", file=sys.stderr)
        return 3
    except (IndexError, ValueError):
        print(__doc__, file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
