"""Automatic checks on a render before anyone watches it: format, black / frozen / silent stretches, loudness, the loop
seam, and text inside Instagram's safe zones. All measured, $0. Spec 2026-11-29 › 3.6.

Why: in Nov 2026, 71 agent messages admitted sending a reel nobody had looked at; the cheap defects (a black last frame,
a silent tail, a caption under the like button, a jump at the loop point) can be caught by numbers.

Thresholds for black / freeze / silence and the seam measure follow ffmpeg-skill (github.com/kajisho5/ffmpeg-skill,
scripts/_common/probe.py CONTENT_* and scripts/loop.py _measure_seam; MIT, Copyright (c) 2026 kajisho5; see
docs/THIRD_PARTY.md). The Reels safe insets are theirs too (scripts/_platforms.py) until we measure our own.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from wonhee.procenv import clean_env

REELS = {"w": 1080, "h": 1920, "fps_max": 60, "max_duration": 90.0, "codecs": ("h264", "hevc"),
         "lufs": (-16.0, -7.0), "tp": -0.5}
SAFE = {"top": 0.13, "bottom": 0.22, "left": 0.06, "right": 0.17}   # share of the frame IG's UI can cover
BLACK_PIX_TH, MIN_SPAN = 0.10, 0.1
FREEZE_NOISE, FREEZE_MIN = "-60dB", 0.5
SILENCE_DB, SILENCE_MIN = -50, 0.5
SEAM_W, SEAM_H = 64, 36


@dataclass
class Gate:
    name: str
    status: str            # "pass" | "warn" | "fail"
    detail: str
    value: dict = field(default_factory=dict)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=clean_env())


def probe(path: Path) -> dict:
    r = _run(["ffprobe", "-v", "error", "-show_entries",
              "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate", "-of", "json", str(path)])
    d = json.loads(r.stdout or "{}")
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    num, _, den = (v.get("r_frame_rate") or "0/1").partition("/")
    return {"duration": float(d.get("format", {}).get("duration") or 0), "w": v.get("width"), "h": v.get("height"),
            "fps": round(float(num) / float(den or 1), 3) if float(den or 1) else None, "vcodec": v.get("codec_name"),
            "audio": a is not None}


def gate_format(p: dict) -> Gate:
    bad, draft = [], (p["w"], p["h"]) == (REELS["w"] // 2, REELS["h"] // 2)
    if (p["w"], p["h"]) != (REELS["w"], REELS["h"]) and not draft:
        bad.append(f"{p['w']}x{p['h']} (want 1080x1920)")
    if p["fps"] and p["fps"] > REELS["fps_max"]:
        bad.append(f"{p['fps']} fps")
    if p["duration"] > REELS["max_duration"]:
        bad.append(f"{p['duration']:.1f} s long")
    if p["vcodec"] not in REELS["codecs"]:
        bad.append(f"codec {p['vcodec']}")
    ok = f"{p['w']}x{p['h']}, {p['fps']} fps, {p['duration']:.2f} s, {p['vcodec']}"
    if draft and not bad:   # the 540 px draft is the review size; only the final has to be 1080
        return Gate("format", "warn", ok + " (draft size: render --final before posting)", p)
    return Gate("format", "fail" if bad else "pass", "; ".join(bad) or ok, p)


def gate_content(path: Path, p: dict) -> list[Gate]:
    """One decode pass: blackdetect + freezedetect on video, silencedetect on audio."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:v:0", "-vf",
           f"blackdetect=d={MIN_SPAN}:pix_th={BLACK_PIX_TH},freezedetect=n={FREEZE_NOISE}:d={FREEZE_MIN},"
           "metadata=mode=print:file=-"]
    if p["audio"]:
        cmd += ["-map", "0:a:0", "-af", f"silencedetect=noise={SILENCE_DB}dB:d={SILENCE_MIN}"]
    cmd += ["-f", "null", "-"]
    r = _run(cmd)
    log = r.stderr + r.stdout
    blacks = [(float(a), float(b)) for a, b in re.findall(r"black_start:([0-9.]+) black_end:([0-9.]+)", log)]
    fs = [float(x) for x in re.findall(r"freeze_start:\s*([0-9.]+)", log)]
    fe = [float(x) for x in re.findall(r"freeze_end:\s*([0-9.]+)", log)]
    freezes = list(zip(fs, fe + [p["duration"]] * (len(fs) - len(fe))))
    ss = [float(x) for x in re.findall(r"silence_start:\s*(-?[0-9.]+)", log)]
    se = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", log)]
    silences = list(zip(ss, se + [p["duration"]] * (len(ss) - len(se))))
    dur = p["duration"]
    out = []
    # blackdetect needs MIN_SPAN of black; a fade-out that ends on a single black frame still flashes at the loop,
    # so the last frame is measured on its own (seen 2026-11-30: a meme clip's fade-out, 0.05 s, passed blackdetect)
    last = _gray(path, dur - 0.2, 0.3)
    last_dark = bool(len(last)) and float(last[-1].mean()) < BLACK_PIX_TH * 255
    tail_black = last_dark or any(b >= dur - 0.15 for _, b in blacks)
    out.append(Gate("black", "fail" if tail_black or any(a <= 0.05 for a, _ in blacks) else
                    "warn" if blacks else "pass",
                    ("black at the end: the loop point will flash black (hold the last frame instead)" if tail_black
                     else "black at the start" if any(a <= 0.05 for a, _ in blacks) else
                     ", ".join(f"{a:.2f}-{b:.2f}s" for a, b in blacks) or "none"), {"spans": blacks}))
    out.append(Gate("frozen", "warn" if freezes else "pass",
                    ", ".join(f"{a:.2f}-{b:.2f}s" for a, b in freezes) + " (fine if it was asked for)" if freezes
                    else "none", {"spans": freezes}))
    if p["audio"]:
        tail = any(b >= dur - 0.1 and b - a >= 0.5 for a, b in silences)
        out.append(Gate("silence", "warn" if silences else "pass",
                        ("silent tail: " if tail else "") + ", ".join(f"{max(a, 0):.2f}-{b:.2f}s" for a, b in silences)
                        if silences else "none", {"spans": silences}))
    else:
        out.append(Gate("silence", "warn", "no audio track (fine if the sound is added in Instagram)"))
    return out


def gate_loudness(path: Path, p: dict) -> Gate:
    if not p["audio"]:
        return Gate("loudness", "pass", "no audio track")
    err = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null",
                "-"]).stderr
    i = re.findall(r"I:\s+(-?[0-9.]+) LUFS", err)
    tp = re.findall(r"Peak:\s+(-?[0-9.]+) dBFS", err)
    if not i:
        return Gate("loudness", "warn", "could not measure")
    i, tp = float(i[-1]), float(tp[-1]) if tp else None
    lo, hi = REELS["lufs"]
    st = "fail" if tp is not None and tp > REELS["tp"] else "warn" if not lo <= i <= hi else "pass"
    return Gate("loudness", st, f"{i:.1f} LUFS, true peak {tp} dBFS (aim {lo:g}..{hi:g} LUFS, peak <= {REELS['tp']})",
                {"lufs": i, "true_peak": tp})


def _gray(path: Path, start: float, secs: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(path), "-t",
                          f"{secs:.3f}", "-vf", f"scale={SEAM_W}:{SEAM_H},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, env=clean_env()).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, SEAM_H, SEAM_W).astype(np.float32)


def gate_seam(path: Path, p: dict) -> Gate:
    """Reels loop: the last frame against the first, compared with the typical frame-to-frame step nearby."""
    tail, head = _gray(path, p["duration"] - 0.5, 0.6), _gray(path, 0, 0.5)
    if not len(tail) or not len(head):
        return Gate("loop seam", "warn", "could not decode the ends")
    seam = float(np.abs(tail[-1] - head[0]).mean())
    frames = np.concatenate([tail, head])
    steps = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(1, len(frames)) if i != len(tail)]
    typical = float(np.median(steps)) if steps else 0.0
    ratio = seam / max(typical, 1.0)
    st = "pass" if seam < 8 or ratio < 2.5 else "warn"
    return Gate("loop seam", st, f"jump {seam:.1f} vs typical step {typical:.1f} (x{ratio:.1f})"
                + ("" if st == "pass" else ": the restart will show; use `wonhee loop` or hold/cut on a match"),
                {"step": round(seam, 2), "typical": round(typical, 2)})


def gate_safe(boxes: list[dict], w: int = 1080, h: int = 1920) -> Gate:
    """Text boxes ([x, y, w, h] in output px, with a label) against the parts of the frame IG's UI covers."""
    if not boxes:
        return Gate("safe zones", "pass", "no text boxes to check")
    lim = (SAFE["left"] * w, SAFE["top"] * h, w - SAFE["right"] * w, h - SAFE["bottom"] * h)
    bad = []
    for b in boxes:
        x, y, bw, bh = b["box"]
        if x < lim[0] - 1 or y < lim[1] - 1 or x + bw > lim[2] + 1 or y + bh > lim[3] + 1:
            bad.append(f"{b['label'][:30]!r} at y {y / h:.2f}-{(y + bh) / h:.2f}")
    return Gate("safe zones", "warn" if bad else "pass",
                ("under Instagram's UI: " + "; ".join(bad)) if bad else f"{len(boxes)} text box(es) clear", {"bad": bad})


def text_boxes(video: Path) -> list[dict]:
    """Burned text from the timeline log (<stem>.resolved.json) and a planned native caption (<stem>.slot.json)."""
    out = []
    res = video.with_name(video.stem + ".resolved.json")
    if res.exists():
        for t in json.loads(res.read_text()).get("text", []):
            if t.get("box"):
                out.append({"label": t["text"], "box": t["box"]})
    slot = video.with_name(video.stem + ".slot.json")
    if slot.exists():
        s = json.loads(slot.read_text())
        x0, y0, x1, y1 = s["box"]
        fw = s["frame"][0]
        k = 1080 / fw
        out.append({"label": "native caption: " + s["text"], "box": [x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k]})
    return out


def run_all(video: Path) -> list[Gate]:
    video = Path(video)
    p = probe(video)
    gates = [gate_format(p), *gate_content(video, p), gate_loudness(video, p), gate_seam(video, p),
             gate_safe(text_boxes(video))]
    return gates


def to_json(gates: list[Gate]) -> list[dict]:
    return [asdict(g) for g in gates]
