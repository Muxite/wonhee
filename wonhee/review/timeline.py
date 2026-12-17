"""Pyramid layers 2 and 3 for a cut (docs/production/assurance.md): what can be proved about an edit before and after
it is rendered, with numbers instead of a watch-through.

Layer 2, `check_spec`: the timeline (EDL v1, wonhee/edit/edl.py) before any pixel exists. Every time resolves, every
asset exists, every clip stays inside its source and the cut, captions are on screen long enough to read and inside
the cut, the canvas is a reel, the source ranges the brief marked `must_keep` are all in the cut ("keep every
shot of the finished build" as a check, not a hope), and every effect carries a story purpose without crowding the
hook (review/fxbudget.py).

Layer 3, `check_export`: the rendered file. It decodes without errors, its length matches the timeline, and the
review gates (format, black / frozen / silent stretches, loudness, loop seam, safe zones; gates.py) pass.

Neither judges taste. What they can't settle goes out as `ASSURE-ASK:` (a question for a reviewer, with timecodes)
or `ASSURE-DECIDE:` (a decision for the owner: uncertain material, a change of message, public release).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from wonhee.procenv import clean_env
from wonhee.review.gates import Gate

MIN_CAPTION_S = 0.6        # shorter than this and a caption is a flash, not a read
WORDS_PER_S = 4.0          # reading speed above which a caption can't be finished
EPS = 0.05


def _dur(path: str) -> float | None:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, env=clean_env())
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def _covered(ranges: list[tuple[float, float]], a: float, b: float) -> float:
    """Seconds of [a, b] not covered by the union of ranges."""
    gap, cur = 0.0, a
    for x, y in sorted(ranges):
        if y <= cur:
            continue
        if x > cur:
            gap += min(x, b) - cur
        cur = max(cur, y)
        if cur >= b:
            break
    return gap + max(0.0, b - cur)


def check_spec(spec: dict, base: Path) -> tuple[list[Gate], list[str], list[str]]:
    """Returns (gates, asks, decides)."""
    from wonhee.edit import edl

    base = Path(base)
    P = lambda s: str((base / s).resolve()) if not Path(s).is_absolute() else s  # noqa: E731
    gates: list[Gate] = []
    asks = list(spec.get("review", {}).get("ask", []))
    decides = list(spec.get("review", {}).get("decide", []))

    srcs = [("video", v["src"]) for v in spec.get("video", [])] + [("audio", a["src"]) for a in spec.get("audio", [])] \
        + [("images", i["src"]) for i in spec.get("images", [])] + ([("clock", spec["clock"])] if spec.get("clock") else [])
    missing = [f"{k}: {s}" for k, s in srcs if not Path(P(s)).exists()]
    gates.append(Gate("assets", "fail" if missing else "pass", "missing " + "; ".join(missing) if missing
                      else f"{len(srcs)} referenced, all present"))
    if missing:
        return gates, asks, decides

    try:
        with tempfile.TemporaryDirectory() as tmp:
            res = edl.render(spec, Path(tmp) / "plan.mp4", plan=True, base=base)
    except (ValueError, KeyError, IndexError) as e:
        gates.append(Gate("resolve", "fail", f"{type(e).__name__}: {e}"))
        return gates, asks, decides
    dur = res["duration"]
    gates.append(Gate("resolve", "pass", f"every time resolves; cut is {dur:.2f} s", {"duration": dur}))

    W, H = res["canvas"]
    fps = res["fps"]
    bad = [] if (W, H) == (1080, 1920) else [f"canvas {W}x{H} (a reel is 1080x1920)"]
    if fps > 60:
        bad.append(f"fps {fps} > 60")
    gates.append(Gate("canvas", "fail" if fps > 60 else "warn" if bad else "pass", "; ".join(bad) or f"{W}x{H} @ {fps}"))

    out_of = []
    for k, v in enumerate(res["video"]):
        sd = _dur(v["src"])
        if v["in"] < -EPS or v["out"] <= v["in"]:
            out_of.append(f"video[{k}] in {v['in']} out {v['out']}")
        if sd is not None and v["out"] > sd + EPS and not spec["video"][k].get("loop"):
            out_of.append(f"video[{k}] reads to {v['out']:.2f} s of a {sd:.2f} s source")
        if v["at"] < -EPS or v["until"] > dur + EPS or v["until"] <= v["at"]:
            out_of.append(f"video[{k}] placed {v['at']:.2f}-{v['until']:.2f} s in a {dur:.2f} s cut")
    gates.append(Gate("bounds", "fail" if out_of else "pass", "; ".join(out_of) or "every clip inside its source and "
                      "the cut"))

    full = [(v["at"], v["until"]) for v, s in zip(res["video"], spec["video"])
            if list(s.get("box", [0, 0, W, H])) == [0, 0, W, H]]
    holes = _covered(full, 0, dur)
    gates.append(Gate("coverage", "pass" if not full or holes <= 0.2 else "warn",
                      f"{holes:.2f} s with no full-frame picture (background shows)" if holes > 0.2 else "full"))

    cap = []
    for t in res.get("text", []):
        a, b = t.get("at", 0), t.get("until", dur)
        words = len(str(t.get("text", "")).split())
        if b > dur + EPS or a < -EPS:
            cap.append(f"{t['text'][:24]!r} runs {a:.2f}-{b:.2f} s outside the cut")
        elif b - a < MIN_CAPTION_S:
            cap.append(f"{t['text'][:24]!r} on screen {b - a:.2f} s")
        elif words / max(b - a, 1e-3) > WORDS_PER_S:
            cap.append(f"{t['text'][:24]!r}: {words} words in {b - a:.2f} s")
    hard = any("outside" in c for c in cap)
    gates.append(Gate("captions", "fail" if hard else "warn" if cap else "pass",
                      "; ".join(cap) or f"{len(res.get('text', []))} caption(s) readable and inside the cut"))

    from wonhee.review import fxbudget
    g = fxbudget.check(spec, res)
    if g is not None:
        gates.append(g)

    lost = []
    for m in spec.get("must_keep", []):
        src = P(m["src"])
        used = [(v["in"], v["out"]) for v in res["video"] if v["src"] == src]
        gap = _covered(used, float(m["in"]), float(m["out"]))
        if gap > EPS:
            lost.append(f"{Path(m['src']).name} {m['in']}-{m['out']} s ({m.get('why', 'marked keep')}): {gap:.2f} s cut")
    if spec.get("must_keep"):
        gates.append(Gate("must keep", "fail" if lost else "pass", "; ".join(lost) or
                          f"{len(spec['must_keep'])} marked range(s) all in the cut"))

    for s in spec.get("uncertain", []):
        decides.append(f"uses uncertain material {s.get('src', s) if isinstance(s, dict) else s}"
                       f"{': ' + s['why'] if isinstance(s, dict) and s.get('why') else ''}")
    if spec.get("public"):
        decides.append("marked for public release: the owner publishes")
    return gates, asks, decides


def check_export(video: Path, resolved: Path | None = None) -> list[Gate]:
    from wonhee.review import gates as G

    video = Path(video)
    err = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], capture_output=True, text=True,
                         env=clean_env()).stderr.strip()
    out = [Gate("decode", "fail" if err else "pass", err.splitlines()[0][:160] if err else "decodes clean")]
    if err:
        return out
    res = resolved or video.with_name(video.stem + ".resolved.json")
    if Path(res).exists():
        want = json.loads(Path(res).read_text()).get("duration")
        got = G.probe(video)["duration"]
        if want:
            off = abs(got - want)
            out.append(Gate("duration", "fail" if off > 0.15 else "pass", f"{got:.2f} s vs timeline {want:.2f} s",
                            {"got": got, "want": want}))
    return out + G.run_all(video)


def find_spec(path: Path) -> Path | None:
    path = Path(path)
    if path.is_file():
        return path
    specs = [p for p in path.glob("*.json") if not p.name.endswith((".resolved.json", ".check.json", ".slot.json",
                                                                     ".watch.json"))
             and _is_spec(p)]
    return max(specs, key=lambda p: p.stat().st_mtime) if specs else None


def _is_spec(p: Path) -> bool:
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and "duration" in d and ("video" in d or "images" in d)


def find_render(path: Path) -> Path | None:
    path = Path(path)
    if path.is_file():
        return path
    vids = [p for p in path.glob("*.mp4") if not p.stem.endswith(("_sbs", "compare", "_ref"))]
    return max(vids, key=lambda p: p.stat().st_mtime) if vids else None
