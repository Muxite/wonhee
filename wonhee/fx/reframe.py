"""Where a 9:16 window should sit on a landscape clip, frame by frame: the planner behind `vertical_reframe`.

Pure functions on numbers (boxes in, crop centres out), so the rules are testable without a video:

    detect_cuts   hard cuts from the frame-to-frame difference of small grey frames
    focus_path    per frame, the x to centre on: both subjects when they fit the crop, else the first one given
    plan_crop     focus -> crop centres: a dead band (a still subject keeps the crop still), a speed limit, a
                  one-pole smooth. Lost subject = hold; a hard cut resets the crop on the exact cut frame, and
                  nothing is smoothed across it

Why a dead band and not only smoothing: tracking noise of a few px, smoothed, is still a drift of the picture. The
crop follows only once the subject leaves the middle of the window, and then just far enough to bring it back.
Method after the idea in Google's AutoFlip (Apache-2.0): fixed-camera vs tracking path, no code taken.
"""
from __future__ import annotations

import numpy as np

Box = tuple[float, float, float, float]

CUT_MIN = 18.0         # mean abs grey difference (0..255) a cut must exceed at 64 px
CUT_RATIO = 4.0        # ... and be this many times the neighbouring frames' typical difference
FIT = 0.80             # keep both subjects while their span is under this share of the crop width
FIT_RELEASE = 0.70     # having dropped to the first subject alone, take both again only under this (no flicker)


def detect_cuts(small: list[np.ndarray], *, min_diff: float = CUT_MIN, ratio: float = CUT_RATIO) -> list[int]:
    """Frame indices that start a new shot, from grey frames (any equal size, ~64 px wide is enough)."""
    n = len(small)
    if n < 2:
        return []
    d = np.zeros(n, np.float32)
    for i in range(1, n):
        d[i] = float(np.abs(small[i].astype(np.float32) - small[i - 1].astype(np.float32)).mean())
    cuts = []
    for i in range(1, n):
        if d[i] < min_diff:
            continue
        near = np.concatenate([d[max(1, i - 5):i], d[i + 1:i + 6]])
        base = float(np.median(near)) if len(near) else 0.0
        if d[i] >= ratio * base + 4.0:
            cuts.append(i)
    return cuts


def segments(n: int, cuts: list[int]) -> list[tuple[int, int]]:
    """[start, end) frame ranges, one per shot."""
    edges = [0] + sorted({c for c in cuts if 0 < c < n}) + [n]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def focus_path(subjects: list[list[Box | None]], crop_w: float) -> list[float | None]:
    """Per frame the x to centre the crop on. `subjects[k][i]` is subject k's box on frame i (None = not seen).
    Both subjects when their span fits `FIT` x crop_w (with hysteresis), else the first one; the second alone when
    the first is not seen; None when nobody is."""
    n = len(subjects[0]) if subjects else 0
    out: list[float | None] = []
    both = True
    for i in range(n):
        seen = [s[i] for s in subjects if s[i] is not None]
        first = subjects[0][i]
        if not seen:
            out.append(None)
            continue
        if len(seen) == 1:
            b = seen[0]
            out.append((b[0] + b[2]) / 2)
            continue
        span = max(b[2] for b in seen) - min(b[0] for b in seen)
        both = span <= (FIT_RELEASE if not both else FIT) * crop_w
        if both:
            out.append((max(b[2] for b in seen) + min(b[0] for b in seen)) / 2)
        else:
            b = first if first is not None else seen[0]
            out.append((b[0] + b[2]) / 2)
    return out


def _fill(f: list[float | None], default: float) -> list[float]:
    """Lost = hold the last known; leading gap = the first known (no pan towards a subject that was always there)."""
    first = next((v for v in f if v is not None), default)
    out, last = [], first
    for v in f:
        last = v if v is not None else last
        out.append(last)
    return out


def _deadband(f: list[float], dz: float) -> list[float]:
    c, out = f[0], []
    for v in f:
        c = min(max(c, v - dz), v + dz)
        out.append(c)
    return out


def _rate_limit(c: list[float], step: float) -> list[float]:
    out = [c[0]]
    for v in c[1:]:
        out.append(out[-1] + min(max(v - out[-1], -step), step))
    return out


def _smooth(c: list[float], tau: float) -> list[float]:
    """One-pole low-pass, forward only: it rounds the corners of a move but never starts one before it is due, so a
    lost subject really holds the crop still until it is back."""
    k = 1.0 - np.exp(-1.0 / max(tau, 1e-6))
    out = [c[0]]
    for v in c[1:]:
        out.append(out[-1] + (v - out[-1]) * k)
    return out


def plan_crop(focus: list[float | None], width: int, crop_w: float, cuts: list[int] = (), *, fps: float = 30.0,
              deadband: float = 0.12, max_step: float = 0.015, smooth_s: float = 0.1) -> list[float]:
    """Crop centre x per frame. `deadband`: share of crop width the subject may wander without moving the crop;
    `max_step`: most the crop may move in one frame (share of frame width); `smooth_s`: smoothing time constant in seconds.
    Every shot (between cuts) is planned alone, so the crop resets on the exact cut frame."""
    n = len(focus)
    half = crop_w / 2
    out: list[float] = []
    for a, b in segments(n, list(cuts)):
        f = _fill(focus[a:b], width / 2)
        c = _deadband(f, deadband * crop_w)
        c = _rate_limit(c, max_step * width)
        c = _smooth(c, smooth_s * fps)
        out += [min(max(v, half), width - half) for v in c]
    return out


def crop_window(width: int, height: int, ratio: float = 9 / 16) -> int:
    """Width in source px of the full-height window with this aspect (even, never wider than the frame)."""
    return min(width, int(round(height * ratio / 2)) * 2)
