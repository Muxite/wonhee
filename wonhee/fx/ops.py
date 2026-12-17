"""Matte and layer maths: pure numpy/OpenCV functions on float32 0..1 arrays, so every technique shares one tested set.

Why: textbehind, vfx and track each smoothed, choked and blended masks their own way. These are the shared versions.
Sizes are fractions of the frame's long side (a 0.01 choke means the same thing at 540 px and 2160 px). Alpha is
straight (not premultiplied) unless a function says otherwise. No models, no files.

Reuse decisions (docs/production/techniques.md › Methods): OpenCV morphology/blur instead of kornia (same ops, kornia
would pull torch into the CPU path); the guided filter is wonhee.edit.mask.guided (cv2.ximgproc needs opencv-contrib,
which conflicts with opencv-python); light wrap is wonhee.edit.composite.ground.light_wrap.
"""
from __future__ import annotations

import cv2
import numpy as np


def _px(frac: float, a: np.ndarray) -> int:
    return max(0, round(abs(frac) * max(a.shape[:2])))


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def f32(a: np.ndarray) -> np.ndarray:
    """uint8 or float -> float32 0..1."""
    a = np.asarray(a)
    return (a.astype(np.float32) / 255.0) if a.dtype == np.uint8 else np.clip(a.astype(np.float32), 0, 1)


def choke(a: np.ndarray, frac: float) -> np.ndarray:
    """Pull the edge in by `frac` x long side (negative spreads). Models' soft edges reach past hair into the wall."""
    r = _px(frac, a)
    if r == 0:
        return f32(a)
    op = cv2.erode if frac > 0 else cv2.dilate
    return op(f32(a), _disk(r))


def spread(a: np.ndarray, frac: float) -> np.ndarray:
    return choke(a, -frac)


def feather(a: np.ndarray, frac: float) -> np.ndarray:
    """Gaussian soften the edge by sigma = `frac` x long side."""
    s = abs(frac) * max(a.shape[:2])
    return f32(a) if s < 0.3 else np.clip(cv2.GaussianBlur(f32(a), (0, 0), s), 0, 1)


def harden(a: np.ndarray, lo: float = 0.25, hi: float = 0.75) -> np.ndarray:
    """Smoothstep between lo and hi: the model's halo should not eat a title's letters."""
    t = np.clip((f32(a) - lo) / max(hi - lo, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def invert(a: np.ndarray) -> np.ndarray:
    return 1.0 - f32(a)


def holdout(a: np.ndarray, *occluders: np.ndarray) -> np.ndarray:
    """`a` with every occluder cut out of it (a title's alpha under a hand and a mug)."""
    out = f32(a)
    for o in occluders:
        if o is not None:
            out = out * (1.0 - f32(o))
    return out


def union(*mattes: np.ndarray) -> np.ndarray:
    ms = [f32(m) for m in mattes if m is not None]
    return np.maximum.reduce(ms) if ms else None


def track_matte(a: np.ndarray, matte: np.ndarray, *, luma: bool = False, inverted: bool = False) -> np.ndarray:
    """A layer's alpha shown only through another layer (alpha matte), or through its brightness (luma matte)."""
    m = f32(matte)
    if luma and m.ndim == 3:
        m = m[..., 0] * 0.114 + m[..., 1] * 0.587 + m[..., 2] * 0.299
    if inverted:
        m = 1.0 - m
    return f32(a) * m


def premultiply(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    return f32(rgb) * f32(a)[..., None]


def unpremultiply(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    a = f32(a)[..., None]
    return np.where(a > 1e-4, f32(rgb) / np.maximum(a, 1e-4), 0.0).astype(np.float32)


def over(fg: np.ndarray, a: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Straight-alpha `fg` over `bg` (both float BGR 0..1)."""
    a3 = f32(a)[..., None]
    return f32(fg) * a3 + f32(bg) * (1.0 - a3)


def stack(bg: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Layer order: each (rgb, alpha) over the result so far, bottom first. A subject laid last sits in front."""
    out = f32(bg)
    for rgb, a in layers:
        out = over(rgb, a, out)
    return out


def outline(a: np.ndarray, width: float = 0.006, soft: float = 0.0015) -> np.ndarray:
    """The alpha of a stroke around the matte's outside edge (the cut-out sticker outline)."""
    a = harden(a, 0.4, 0.6)
    ring = np.clip(spread(a, width) - a, 0, 1)
    return feather(ring, soft) * (1.0 - a)   # soften outward only: the stroke never lands on the subject


def ema(prev: np.ndarray | None, cur: np.ndarray, keep: float = 0.5, snap: float = 0.35) -> np.ndarray:
    """De-chatter one step: blend toward the previous matte, except where the matte really moved (|cur - prev| >
    snap), which follows `cur` at once so a moving arm does not ghost."""
    cur = f32(cur)
    if prev is None or prev.shape != cur.shape:
        return cur
    w = np.where(np.abs(cur - prev) > snap, 0.0, keep).astype(np.float32)
    return prev * w + cur * (1 - w)


def dechatter(frames: list[np.ndarray], mode: str = "ema", keep: float = 0.5, window: int = 3,
              snap: float = 0.35) -> list[np.ndarray]:
    """Temporal smoothing of a matte sequence: `ema` (causal, motion-gated) or `median` (centred window)."""
    if mode == "ema":
        out, prev = [], None
        for f in frames:
            prev = ema(prev, f, keep, snap)
            out.append(prev)
        return out
    if mode == "median":
        h = max(1, window) // 2
        arr = [f32(f) for f in frames]
        return [np.median(np.stack(arr[max(0, i - h):i + h + 1]), axis=0).astype(np.float32) for i in range(len(arr))]
    raise ValueError(f"dechatter mode must be ema or median, not {mode!r}")


def light_wrap(comp: np.ndarray, plate: np.ndarray, a: np.ndarray, strength: float = 0.4) -> np.ndarray:
    """Background light bleeding into the subject's edge (wonhee.edit.composite.ground.light_wrap, sized to frame)."""
    from wonhee.edit.composite.ground import light_wrap as lw
    return lw(f32(comp), f32(plate), f32(a), strength, float(max(a.shape[:2])) * 0.5)


def corner_pin(layer: np.ndarray, quad: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Warp a BGR or BGRA layer onto four corners (TL, TR, BR, BL, in output px). Returns (bgr, alpha) at `size`
    (w, h). Colour is warped premultiplied so the edge does not drag black in."""
    w, h = size
    lay = f32(layer)
    rgb, a = (lay[..., :3], lay[..., 3]) if lay.shape[2] == 4 else (lay, np.ones(lay.shape[:2], np.float32))
    lh, lw_ = a.shape
    src = np.float32([[0, 0], [lw_, 0], [lw_, lh], [0, lh]])
    H = cv2.getPerspectiveTransform(src, np.float32(quad))
    kw = dict(flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pa = cv2.warpPerspective(a, H, (w, h), **kw)
    prgb = cv2.warpPerspective(premultiply(rgb, a), H, (w, h), **kw)
    return unpremultiply(prgb, pa), np.clip(pa, 0, 1)


def halo(comp: np.ndarray, a: np.ndarray, graphic_a: np.ndarray, frac: float = 0.004) -> float:
    """How much of a graphic leaks into a thin band just inside the subject's edge (0 = clean). Check helper: a
    title behind a person must not show a rim of letter pixels around the head."""
    a = f32(a)
    inner = (choke(a, frac) > 0.5) & ~(choke(a, 2 * frac) > 0.5)
    if not inner.any():
        return 0.0
    return float(f32(graphic_a)[inner].mean())
