"""One row into the automax autoresearch trial ledger per loop result (automax D-039; design: Trial ledger hooks).

Wonhee runs three improvement loops registered in automax `services/autoresearch/loops.toml`: golden compares
(`wonhee-golden`), postgame snapshots (`wonhee-postgame`) and predictor backtests (`gauge-predictor`). Each finished
comparison calls `log`, which runs the automax CLI `scripts/trial log` as a subprocess, so wonhee never imports
automax code and works on a box without it. `AUTOMAX_TRIAL` (older name `WONHEE_TRIAL_BIN`) points at the CLI;
`WONHEE_TRIALS=0` turns the hook off (the test suite does). Best effort: when the ledger can't be reached the command
still succeeds and one warning goes to stderr (never stdout: the MCP stdio server speaks there).

The ledger computes delta from value and baseline, so the adapter also remembers each loop key's last value
(`data/trials/last.json`, `WONHEE_TRIALS_STATE`): the next trial's baseline and parent."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import wraps
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BIN = Path.home() / "projects/automax/scripts/trial"
TIMEOUT_S = 20


def enabled() -> bool:
    return os.environ.get("WONHEE_TRIALS", "1") != "0"


def bin_path() -> Path:
    return Path(os.environ.get("AUTOMAX_TRIAL") or os.environ.get("WONHEE_TRIAL_BIN") or DEFAULT_BIN).expanduser()


def _state_path() -> Path:
    return Path(os.environ.get("WONHEE_TRIALS_STATE") or REPO / "data" / "trials" / "last.json").expanduser()


def ref() -> str | None:
    """The wonhee commit a row was made with: short HEAD, `-dirty` when tracked files are modified (untracked junk
    in a shared checkout does not count). None outside a git checkout (`log` then sends `unknown`, so automax never
    fills in the HEAD of whatever directory the command ran from)."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=5, stdin=subprocess.DEVNULL)
        if head.returncode != 0 or not head.stdout.strip():
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=REPO, capture_output=True, text=True,
                               timeout=5, stdin=subprocess.DEVNULL).stdout.strip()
        return head.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.TimeoutExpired):
        return None


def _warn(why: str) -> None:
    print(f"wonhee: trial not logged ({why})", file=sys.stderr)


def hook(fn):
    """For the per-loop hook functions: any error inside becomes one warning, so a bad snapshot file or a corrupt
    state file can never fail a command whose own work is already written."""
    @wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - the hook is best effort by contract
            _warn(f"{fn.__name__}: {type(e).__name__}: {e}")
    return run


def log(loop: str, change: str, decision: str, **kw) -> bool:
    """Append one trial row via `trial log`. Keyword args become flags (`wall_s` -> `--wall-s`); None values are left
    out, never sent as 0. `ref` defaults to this checkout's commit. Returns True when the row was written."""
    if not enabled():
        return False
    exe = bin_path()
    if not exe.is_file():
        _warn(f"no automax trial CLI at {exe}; set AUTOMAX_TRIAL")
        return False
    if kw.get("ref") is None:
        kw["ref"] = ref() or "unknown"
    args = [str(exe), "log", "--loop", loop, "--change", change, "--decision", decision]
    for k, v in kw.items():
        if v is not None:
            args += [f"--{k.replace('_', '-')}", str(v)]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        _warn(f"{exe} timed out after {TIMEOUT_S} s")
        return False
    except OSError as e:
        _warn(f"{exe}: {e}")
        return False
    if r.returncode != 0:
        _warn(f"{exe} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")
        return False
    return True


def _load() -> dict:
    try:
        st = json.loads(_state_path().read_text())
    except (OSError, ValueError):
        return {}
    return st if isinstance(st, dict) else {}


def last(loop: str, key: str, not_ref: str | None = None) -> dict | None:
    """The newest remembered result for (loop, key), skipping entries made at `not_ref` (a backtest's parent is
    the last run at another commit, not a rerun of the same one)."""
    entries = _load().get(f"{loop}:{key}")
    for e in reversed(entries if isinstance(entries, list) else []):
        if isinstance(e, dict) and "value" in e and (not_ref is None or e.get("ref") != not_ref):
            return e
    return None


def remember(loop: str, key: str, value, ref: str | None, label: str, **extra) -> None:
    """Keep this result as the next trial's baseline (last 20 per key). Off with the hook; failures only warn."""
    if not enabled():
        return
    p = _state_path()
    st = _load()
    old = st.get(f"{loop}:{key}")
    st[f"{loop}:{key}"] = ((old if isinstance(old, list) else [])
                           + [{"value": value, "ref": ref, "label": label, **extra}])[-20:]
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(p)
    except OSError as e:
        _warn(f"baseline state {p}: {e}")
