"""Atlas: what is in a source file, measured once and cached by content hash, so every later step asks numbers
instead of guessing (spec 2026-11-29 › 3.1).

Why: timing, framing and loop mistakes came from agents eyeballing footage they could not hear or scrub. One cheap pass
($0, CPU) answers the questions a timeline keeps asking: where are the cuts, where is it still, where is it busy, where
is the face, does the end look like the start, and (with sound) where are the beats and the drop.

Scene cuts are a frame change well above its local median, not a fixed threshold, so a handheld take doesn't read as a
cut every second and a dark clip still shows its hard cuts (after ffmpeg-skill's scene detection; MIT, see
docs/THIRD_PARTY.md). Speech words (whisper, GPU) and a vision-model log (paid) are not in v0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VERSION = 2   # 2: drop is the first strong drop, not the loudest
FPS = 10.0
CUT_MIN, CUT_K, CUT_WIN = 0.10, 4.0, 1.0      # a cut: change >= 0.10 and >= 4x the median within +-1 s
SPAN = 1.5                                     # length of the stillest / busiest stretches reported


def cuts(diff: np.ndarray, fps: float = FPS) -> list[float]:
    """Times where the frame-to-frame change spikes above its neighbourhood. diff[i] = change from frame i to i+1."""
    w = max(1, int(CUT_WIN * fps))
    out = []
    for i, d in enumerate(diff):
        nb = np.concatenate([diff[max(0, i - w):i], diff[i + 1:i + 1 + w]])
        med = float(np.median(nb)) if len(nb) else 0.0
        if d >= CUT_MIN and d >= CUT_K * max(med, 0.005) and (not out or (i + 1) / fps - out[-1] > 0.3):
            out.append(round((i + 1) / fps, 2))
    return out


def spans(per_sec: np.ndarray, fps: float, length: float = SPAN) -> tuple[list[float], list[float]]:
    """Stillest and busiest windows of `length` s, from per-frame motion."""
    n = max(1, int(length * fps))
    if len(per_sec) <= n:
        whole = [0.0, round(len(per_sec) / fps, 2)]
        return whole, whole
    c = np.convolve(per_sec, np.ones(n) / n, mode="valid")
    lo, hi = int(np.argmin(c)), int(np.argmax(c))
    return [round(lo / fps, 2), round((lo + n) / fps, 2)], [round(hi / fps, 2), round((hi + n) / fps, 2)]


def measure(src: Path, models_dir: Path | None = None) -> dict:
    """The atlas of one file. Video parts need a video stream, beats need an audio stream; missing parts are None."""
    from wonhee.analyze.loops import thumbs
    from wonhee.review.gates import probe

    src = Path(src)
    p = probe(src)
    a: dict = {"version": VERSION, "file": str(src), "duration": round(p["duration"], 3),
               "video": None, "audio": None, "not_measured": ["words (whisper, GPU)", "what happens (vision log, paid)"]}
    if p["w"]:
        th = thumbs(src, FPS)
        diff = np.abs(np.diff(th, axis=0)).mean(axis=(1, 2)) if len(th) > 1 else np.zeros(0)
        motion = [round(float(diff[i:i + int(FPS)].mean()), 4) for i in range(0, len(diff), int(FPS))]
        still, busy = spans(diff, FPS)
        v = {"size": [p["w"], p["h"]], "fps": p["fps"], "cuts": cuts(diff), "motion_per_s": motion,
             "stillest": still, "busiest": busy,
             "end_vs_start": round(float(np.abs(th[-1] - th[0]).mean()), 4) if len(th) else None, "faces": None}
        if models_dir is not None:
            from wonhee.analyze import faces as fz
            found, (W, H) = fz.track(src, models_dir, fps=2.0)
            if found:
                b = np.array([f.box for f in found], float)
                v["faces"] = {"seen": round(len(found) / max(1, int(p["duration"] * 2)), 2),
                              "union": [round(b[:, 0].min() / W, 3), round(b[:, 1].min() / H, 3),
                                        round(b[:, 2].max() / W, 3), round(b[:, 3].max() / H, 3)],
                              "boxes": [[f.t, *[round(c / s, 3) for c, s in zip(f.box, (W, H, W, H))]] for f in found]}
            else:
                v["faces"] = {"seen": 0.0}
        a["video"] = v
    if p["audio"]:
        from wonhee.analyze.beats import analyze_beats
        bm = analyze_beats(src)
        a["audio"] = {"bpm": round(bm.bpm, 1) if bm.bpm else None, "beats": [round(b, 3) for b in bm.beats],
                      "gaps": [[round(x, 3), round(y, 3)] for x, y in bm.inner_gaps],
                      "drop": round(bm.main_drop, 3) if bm.drops else None,
                      "drops": [round(t, 3) for t in bm.strong_drops], "body": [round(x, 3) for x in bm.body]}
    return a


def cached(src: Path, cache_dir: Path, models_dir: Path | None = None, force: bool = False) -> tuple[dict, bool]:
    """measure() keyed by the file's sha256 (and whether faces were asked for). Returns (atlas, was_cached)."""
    from wonhee.media import sha256_file

    key = f"{sha256_file(Path(src))[:24]}-v{VERSION}{'-f' if models_dir else ''}.json"
    hit = Path(cache_dir) / key
    if hit.exists() and not force:
        a = json.loads(hit.read_text())
        a["file"] = str(src)
        return a, True
    a = measure(src, models_dir)
    hit.parent.mkdir(parents=True, exist_ok=True)
    hit.write_text(json.dumps(a))
    return a, False


def summary(a: dict) -> list[str]:
    out = [f"{Path(a['file']).name}: {a['duration']:.2f} s"]
    v = a.get("video")
    if v:
        out.append(f"  video {v['size'][0]}x{v['size'][1]} @ {v['fps']}: {len(v['cuts'])} cut(s)"
                   + (" at " + ", ".join(f"{t:g}" for t in v["cuts"][:12]) if v["cuts"] else ""))
        out.append(f"  stillest {v['stillest'][0]:g}-{v['stillest'][1]:g} s, busiest {v['busiest'][0]:g}-"
                   f"{v['busiest'][1]:g} s; end vs start {v['end_vs_start']} "
                   f"({'similar' if (v['end_vs_start'] or 1) < 0.03 else 'differs'} on 64 px grey; "
                   "`wonhee check` judges the seam)")
        f = v.get("faces")
        if f is not None:
            out.append("  no face" if not f["seen"] else
                       f"  face in {f['seen']:.0%} of samples, within x {f['union'][0]}-{f['union'][2]}, "
                       f"y {f['union'][1]}-{f['union'][3]}")
    au = a.get("audio")
    if au:
        out.append(f"  audio: {au['bpm'] or 'no steady'} bpm, {len(au['beats'])} beats, drop "
                   f"{au['drop'] if au['drop'] is not None else 'none'}, gaps "
                   + (", ".join(f"{x:g}-{y:g}" for x, y in au["gaps"]) or "none"))
    elif a.get("audio") is None:
        out.append("  no audio track")
    return out
