"""The two lanes, each a long-lived loop, so the CPU (prep) and the intern (extract) work at the same time.

Every claimed row's wall time is written back to `work.seconds`: that column is the agent-hours counter. When a
lane's queue is empty it does filler (re-extract low-confidence anatomies from older schema versions) before it
sleeps. The extract lane stands aside during the intern's nightly exam and kaizen window so their numbers stay clean,
and whenever the intern governor says the model's RAM is wanted elsewhere (`intern_filler_ok`), so the model can
unload instead of being kept warm by filler (2026-12-17)."""
from __future__ import annotations

import json
import os
import re
import socket
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from wonhee.corpus import extract as ex
from wonhee.corpus import prep as pp
from wonhee.corpus import store
from wonhee.corpus.schema import SCHEMA_V

QUIET = os.environ.get("WONHEE_CORPUS_QUIET", "03:20-06:45")   # America/Toronto; intern exam 03:30, kaizen 05:15
TZ = ZoneInfo("America/Toronto")
# The intern governor (automax services/intern/gov.py) publishes whether filler work may use the model. Corpus
# extract is filler: it must let the 35 GB model unload when the RAM is wanted, instead of keeping it warm 24/7.
GOV_STATE = Path(os.environ.get("WONHEE_INTERN_GOV", Path.home() / ".local/share/automax/intern/gov/gov.json"))
GOV_STALE_S = 300


def intern_filler_ok(path: Path = GOV_STATE, now: float | None = None) -> tuple[bool, str]:
    """(may run, why). No governor or a stale file (> 5 min) means the old behaviour: run."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return True, "no governor"
    if (now or time.time()) - float(d.get("ts", 0)) > GOV_STALE_S:
        return True, "governor state is stale"
    return bool(d.get("filler_ok", True)), str(d.get("reason", ""))


def quiet_now(spec: str = QUIET, now: datetime | None = None) -> bool:
    if not spec:
        return False
    a, b = spec.split("-")
    t = (now or datetime.now(TZ)).strftime("%H:%M")
    return a <= t < b if a < b else (t >= a or t < b)


def filler(c, kind: str) -> int:
    """Useful work when the queue is dry: prepped posts with no anatomy, then old-schema / low-confidence redo."""
    if kind == "extract":
        n = 0
        for r in c.execute("SELECT p.code FROM prep p LEFT JOIN anatomy a ON a.code=p.code "
                           "LEFT JOIN work w ON w.kind='extract' AND w.code=p.code "
                           "WHERE a.code IS NULL AND (w.state IS NULL OR w.state='done') LIMIT 50").fetchall():
            n += store.enqueue(c, "extract", r[0], priority=6, redo=True)
        if n:
            return n
        # A low-confidence anatomy is redone only if a different model made it: the same model on the same schema
        # gives the same low answer, and redoing it forever kept the intern loaded 24/7 (2026-12-17).
        for r in c.execute("SELECT code FROM anatomy WHERE schema_v < ? OR (json LIKE '%\"confidence\":\"low\"%' "
                           "AND model != ?) ORDER BY created LIMIT 10", (SCHEMA_V, ex.MODEL)).fetchall():
            n += store.enqueue(c, "extract", r[0], priority=9, redo=True)
        return n
    if kind == "prep":
        n = 0
        for r in c.execute("SELECT p.code FROM post p LEFT JOIN prep x ON x.code=p.code LEFT JOIN work w "
                           "ON w.kind='prep' AND w.code=p.code WHERE x.code IS NULL AND w.code IS NULL LIMIT 50"):
            n += store.enqueue(c, "prep", r[0])
        return n
    return 0


def step(home: Path, c, kind: str, worker: str, log=print) -> bool:
    """Run one queued item. Returns False when there was nothing to claim."""
    row = store.claim(c, kind, worker)
    if row is None:
        return False
    t0 = time.time()
    try:
        if kind == "prep":
            note = pp.prep(home, c, row["code"])
            store.enqueue(c, "extract", row["code"])
        else:
            note = ex.extract(home, c, row["code"])
        store.finish(c, row["id"], time.time() - t0, True, note)
        log(f"corpus {kind} {row['code']}: {note} ({time.time() - t0:.0f} s)")
    except Exception as e:  # noqa: BLE001 - the row records it; the lane keeps going
        store.finish(c, row["id"], time.time() - t0, False, f"{type(e).__name__}: {e}")
        log(f"corpus {kind} {row['code']}: FAILED {type(e).__name__}: {str(e)[:200]}")
    return True


def run(home: Path, kind: str, *, forever: bool = False, limit: int | None = None, idle_s: int = 300,
        log=print) -> int:
    c = store.connect(home)
    store.requeue_stale(c)
    worker = f"{socket.gethostname()}:{os.getpid()}"
    done, waiting = 0, ""
    while limit is None or done < limit:
        if kind == "extract" and quiet_now():
            if not forever:
                log("corpus extract: quiet window (intern exam/kaizen), stopping")
                break
            time.sleep(300)
            continue
        if kind == "extract":
            ok, why = intern_filler_ok()
            if not ok:
                if not forever:
                    log(f"corpus extract: intern governor says wait ({why}), stopping")
                    break
                # one line per kind of reason, not per changing number. Its own name: reusing `kind` here turned the
                # lane into the reason text, so after the first wait the lane never claimed work again (12-18).
                reason = re.sub(r"-?\d+(\.\d+)?", "#", why)
                if reason != waiting:
                    log(f"corpus extract: waiting for the intern governor: {why}")
                    waiting = reason
                time.sleep(120)
                continue
            if waiting:
                log("corpus extract: governor allows filler again, resuming")
                waiting = ""
        if step(home, c, kind, worker, log):
            done += 1
            continue
        if filler(c, kind):
            continue
        if not forever:
            break
        time.sleep(idle_s)
    return done
