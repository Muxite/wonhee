"""Loop finder: in-points where a fixed-length window of a take ends looking like it starts, so the restart is invisible.

Why: Reels loop, and a jump at the seam reads as "the video restarted" instead of "watch again". The cheapest recurring
format in the 2026-11-29 reference batch is text over one loopable take (spec F7), and stacked reels (screen + face)
loop their face too. Measured on pixels, $0: grey 64 px thumbnails, mean absolute difference between the frame at t
and the frame at t + length, plus how still the picture is around both ends (a seam inside a fast move still shows).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wonhee.procenv import clean_env


@dataclass
class Loop:
    start: float
    end: float
    seam: float          # 0 = identical end and start frames, 1 = opposite; under ~0.03 is hard to see
    motion: float        # mean frame-to-frame change around the two ends
    score: float
    others: list[tuple[float, float]] = field(default_factory=list)   # next best (start, score), spread apart

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "seam": round(self.seam, 4),
                "motion": round(self.motion, 4), "score": round(self.score, 4),
                "others": [[round(s, 3), round(c, 4)] for s, c in self.others]}


def thumbs(src: Path, fps: float = 10.0, size: int = 64, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Grey size x size thumbnails at fps, as (n, size, size) floats in 0..1. crop = (x, y, w, h) in source pixels."""
    vf = (f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else "") + f"fps={fps},scale={size}:{size},format=gray"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", vf, "-f", "rawvideo", "-"],
                         capture_output=True, check=True, env=clean_env()).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size).astype(np.float32) / 255


def find_loop(frames: np.ndarray, fps: float, length: float, *, earliest: float = 0.0, latest: float | None = None,
              still_weight: float = 0.5, keep: int = 3) -> Loop:
    """Best window of `length` seconds in thumbnails sampled at fps. score = seam + still_weight x motion."""
    n = len(frames)
    L = int(round(length * fps))
    if L >= n:
        raise ValueError(f"take is {n / fps:.1f} s, shorter than the {length} s loop")
    step = np.r_[0, np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))]   # change into each frame
    w = max(1, int(round(0.3 * fps)))
    lo = int(earliest * fps)
    hi = n - L - 1 if latest is None else min(n - L - 1, int(latest * fps))
    rows = []
    for i in range(lo, hi + 1):
        seam = float(np.abs(frames[i] - frames[i + L]).mean())
        motion = float((step[max(0, i - w):i + w + 1].mean() + step[max(0, i + L - w):i + L + w + 1].mean()) / 2)
        rows.append((seam + still_weight * motion, i, seam, motion))
    rows.sort()
    best = rows[0]
    others, gap = [], int(1.0 * fps)
    for r in rows[1:]:
        if len(others) >= keep:
            break
        if all(abs(r[1] - j) > gap for j in [best[1]] + [int(s * fps) for s, _ in others]):
            others.append((r[1] / fps, r[0]))
    return Loop(start=best[1] / fps, end=best[1] / fps + length, seam=best[2], motion=best[3], score=best[0],
                others=others)


def loop_in_take(src: Path, length: float, *, fps: float = 10.0, crop=None, earliest: float = 0.0,
                 latest: float | None = None) -> Loop:
    return find_loop(thumbs(Path(src), fps, crop=crop), fps, length, earliest=earliest, latest=latest)
