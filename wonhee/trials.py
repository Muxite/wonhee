"""One line into the automax autoresearch ledger (automax `scripts/trial log`, loops in
services/autoresearch/loops.toml): every golden compare (loop `wonhee-golden`) and every postgame snapshot (loop
`wonhee-postgame`) is a trial. Best effort: no automax checkout, or a failing logger, never breaks the wonhee command.
WONHEE_TRIALS=0 switches it off (tests do); WONHEE_TRIAL_BIN points at another logger."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

BIN = Path(os.environ.get("WONHEE_TRIAL_BIN", str(Path.home() / "projects/automax/scripts/trial")))


def log(loop: str, change: str, decision: str, **kw) -> bool:
    if os.environ.get("WONHEE_TRIALS", "1") == "0" or not BIN.is_file():
        return False
    args = [str(BIN), "log", "--loop", loop, "--change", change, "--decision", decision]
    for k, v in kw.items():
        if v is not None:
            args += [f"--{k.replace('_', '-')}", str(v)]
    try:
        return subprocess.run(args, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
