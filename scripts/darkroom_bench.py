"""Darkroom: time one raw (open, preview at several sizes, prime) and record the peak memory of the whole process tree,
darktable included. Run one raw at a time, inside `~/projects/automax/scripts/capped 4 --`.

    ~/projects/automax/scripts/capped 4 -- uv run python scripts/darkroom_bench.py /tmp/copy/DSC04693.ARW

Reads the photo, never writes beside it: edits and outputs go to a temp folder. Prints JSON.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path


def _rss_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _children(pid: int) -> list[int]:
    out = []
    try:
        for t in Path(f"/proc/{pid}/task").iterdir():
            out += [int(x) for x in (t / "children").read_text().split()]
    except OSError:
        pass
    return out


def tree_rss_mb() -> tuple[float, float]:
    """(whole tree, descendants only) resident memory in MB. darktable runs as a child of ours."""
    todo, total, kids = _children(os.getpid()), 0, 0
    while todo:
        pid = todo.pop()
        kids += _rss_kb(pid)
        todo += _children(pid)
    total = _rss_kb(os.getpid()) + kids
    return total / 1e3, kids / 1e3


def cgroup_peak_mb() -> float | None:
    """The kernel's own high-water mark for this run's cgroup (children included), when there is one."""
    try:
        cg = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        return round(int(Path(f"/sys/fs/cgroup{cg}/memory.peak").read_text()) / 1e6)
    except (OSError, ValueError):
        return None


class Peak:
    def __init__(self, every: float = 0.05):
        self.max, self.kids, self.at, self._stop, self._every = 0.0, 0.0, "", threading.Event(), every
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v, k = tree_rss_mb()
            self.max, self.kids = max(self.max, v), max(self.kids, k)
            time.sleep(self._every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def main(src: Path) -> dict:
    work = Path(tempfile.mkdtemp(prefix="darkroom-bench-"))
    os.environ.setdefault("WONHEE_DARKROOM_CACHE", str(work / "cache"))
    from wonhee.darkroom import book, engine, export, raw
    from wonhee.darkroom.recipe import Recipe, put
    shoot = work / "shoot"
    shoot.mkdir()
    photo = shoot / src.name
    shutil.copy(src, photo)
    out: dict = {"photo": src.name, "bytes": src.stat().st_size}
    try:
        with Peak() as pk:
            t = time.perf_counter()
            s = engine.Session(raw.open_photo(photo))
            out["open_s"] = round(time.perf_counter() - t, 2)
            out["mp"] = round(s.photo.size[0] * s.photo.size[1] / 1e6, 1)
            out["peak_after_open_mb"] = round(pk.max)
            r = put(Recipe(), {"exposure": 0.3, "contrast": 12, "highlights": -30, "clarity": 10})
            s.render(r, 944)  # the page's first picture
            t = time.perf_counter()
            for side in (*s.SIDES, 700, 300, 944):  # what the page asks the server to warm after opening, one size at a time
                s.warm(r, (side,))
            out["warm_s"] = round(time.perf_counter() - t, 2)
            out["peak_after_warm_mb"] = round(pk.max)
            for long in (300, 512, 768, 900, 1400):
                for slider, step in (("exposure", 0.05), ("contrast", 4)):  # exposure feeds the guides, contrast does not
                    ts = []
                    for i in range(8):
                        q = put(r, {slider: r.get(slider) + step * i})
                        t = time.perf_counter()
                        s.render(q, long)
                        ts.append((time.perf_counter() - t) * 1000)
                    out[f"render_{long}_{slider}_ms"] = {"first": round(ts[0]), "median_rest": round(sorted(ts[1:])[3])}
            f = book.start(photo, recipe=r)
            t = time.perf_counter()
            export.prime(s, f)
            out["prime_s"] = round(time.perf_counter() - t, 1)
        out |= {"peak_tree_mb": round(pk.max), "peak_darktable_mb": round(pk.kids), "peak_cgroup_mb": cgroup_peak_mb()}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]).expanduser()), indent=1))
