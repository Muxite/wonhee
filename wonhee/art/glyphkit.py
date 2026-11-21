"""glyphkit: draw a picture as a grid of text glyphs (the ASCII / terminal-halftone look).

Why it exists: the dot system (dotkit) draws any field as dots, but a glyph grid reads differently. Dim cells are small
`+` and `*`, mid cells are `x`/`X`/`8`, and the few brightest cells are solid blocks, so the picture is made of
characters instead of discs. A one-sided directional smear (`trail`) fakes the swimming/motion streak behind a subject.

Everything is numpy + PIL + cv2 and deterministic in (frame, params, seed). Glyph choice depends on the cell's position
and the seed only, so the same cell keeps the same character from frame to frame (no shimmer in video). Engine only:
no DB, no nodes. The `dots-glyph` effect (effects/dots_glyph.py) and glyphvideo.py are thin callers.
"""
from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import dotkit as dk

_FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf")

# Glyph ramp, dim to bright. Each band holds two characters; the cell hash picks one, so a band is a texture, not a tone.
BANDS = (("+", "+"), ("*", "+"), ("x", "*"), ("X", "x"), ("8", "X"))
BLOCK = "#"   # drawn as a solid square, not from the font


def _font(px: int):
    for p in _FONTS:
        if os.path.exists(p):
            return ImageFont.truetype(p, px)
    return ImageFont.load_default(px)


@lru_cache(maxsize=8)
def tiles(cell: int, block_frac: float = 0.62) -> tuple[dict[str, int], np.ndarray]:
    """Alpha tiles (n, cell, cell) in 0..1 for every glyph, plus the char -> index map. Index 0 is the empty tile."""
    chars = sorted({c for b in BANDS for c in b}) + [BLOCK]
    f = _font(max(6, int(round(cell * 1.18))))
    out = [np.zeros((cell, cell), np.float32)]
    index = {" ": 0}
    for c in chars:
        im = Image.new("L", (cell, cell), 0)
        d = ImageDraw.Draw(im)
        if c == BLOCK:
            m = (1 - block_frac) / 2 * cell
            d.rectangle([m, m, cell - m - 1, cell - m - 1], fill=255)
        else:
            d.text((cell / 2, cell / 2), c, font=f, fill=255, anchor="mm")
        index[c] = len(out)
        out.append(np.asarray(im, np.float32) / 255)
    return index, np.stack(out)


def _hash01(rows: int, cols: int, seed: int) -> np.ndarray:
    """Stable per-cell pseudo-random 0..1 (position and seed only, never time)."""
    i, j = np.mgrid[0:rows, 0:cols].astype(np.uint64)
    h = (i * np.uint64(73856093)) ^ (j * np.uint64(19349663)) ^ np.uint64((seed * 83492791 + 12345) & 0xFFFFFFFF)
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    return ((h ^ (h >> np.uint64(16))) % np.uint64(1000)).astype(np.float32) / 1000


def trail_kernel(length: int, angle_deg: float) -> np.ndarray:
    """One-sided line kernel with exponential falloff. The smear lands BEHIND the subject: angle 0 puts the trail to
    its right (a subject heading left), 90 puts it below. cv2.filter2D correlates, so the weights sit on the
    opposite side of the anchor to pull the trail the right way."""
    n = max(3, int(length) | 1)
    k = np.zeros((n, n), np.float32)
    c = n // 2
    a = np.radians(angle_deg)
    steps = max(2, c * 2)
    for t in np.linspace(0, 1, steps):
        x = int(round(c - np.cos(a) * t * c))
        y = int(round(c - np.sin(a) * t * c))
        k[y, x] = max(k[y, x], np.exp(-3.2 * t))
    return k / max(k.sum(), 1e-6)


def _glyph_ramp(palette, n: int = 256) -> np.ndarray:
    """Dark saturated hue -> the hue -> a warm tan (hue shifted toward yellow) -> near-white. Built from the palette's
    own hue, so changing the palette still recolours the whole thing."""
    from .palette import oklch_to_rgb, rgb_to_oklch
    h = rgb_to_oklch(palette.structure)[2]
    stops = np.stack([oklch_to_rgb(0.34, 0.13, h), oklch_to_rgb(0.50, 0.19, h), oklch_to_rgb(0.62, 0.15, h + 8),
                      oklch_to_rgb(0.80, 0.08, h + 38), oklch_to_rgb(0.93, 0.03, h + 38)])
    at = np.array([0.0, 0.38, 0.62, 0.84, 1.0])
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, at, stops[:, c]) for c in range(3)], -1).astype(np.float32)


def cell_field(rgb: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Brightness per cell, 0..1. Half max-channel, half luma, so a saturated dark red still registers."""
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    v = 0.5 * rgb.max(-1) + 0.5 * luma
    return cv2.resize(v.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)


def render(rgb: np.ndarray, size: tuple[int, int], palette, *, seed: int = 0, cell: int = 0, floor: float = 0.05,
           gamma: float = 1.25, block: float = 0.93, trail_len: float = 0.2, trail_angle: float = 0.0,
           trail_amount: float = 0.6, tint: float = 0.0, glow: float = 0.3, gain: float = 1.0,
           isolate: bool = False, local: float = 0.0) -> np.ndarray:
    """One frame. ``rgb`` float32 HxWx3 0..1 already at ``size`` (W, H). Returns float32 HxWx3 0..1."""
    W, H = size
    cell = int(cell) if cell else max(5, round(W / 90))
    cols, rows = W // cell, H // cell
    ox, oy = (W - cols * cell) // 2, (H - rows * cell) // 2

    if isolate:
        # Any ground, not just black: the signal is the colour distance from the picture's border colour, so a dark
        # subject on a white counter and a bright one on black both come out as "bright = subject".
        b = max(2, int(0.06 * min(rgb.shape[:2])))
        edge = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
        rgb = np.linalg.norm(rgb - np.median(edge, 0), axis=-1, keepdims=True).repeat(3, -1).astype(np.float32)
    v = cell_field(rgb, rows, cols) * gain
    if local > 0:    # adaptive histogram equalisation at cell resolution: keeps structure in dark or busy photos
        q = np.clip(v / max(float(np.percentile(v, 99.5)), 1e-4), 0, 1)
        eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(max(2, cols // 12), max(2, rows // 8))).apply((q * 255).astype(np.uint8))
        v = v * (1 - local) + (eq.astype(np.float32) / 255 * float(np.percentile(v, 99.5))) * local
    lo, hi = float(np.percentile(v, 5)), float(np.percentile(v, 99.5))
    n = np.clip((v - lo) / max(hi - lo, 1e-4), 0, 1) ** gamma        # 0..1, gamma < 1 spreads, > 1 rarefies the top

    h = _hash01(rows, cols, seed)
    idx_map, tl = tiles(cell)
    # Band edges: the empty floor, then bands that give most of the body to the dim glyphs and keep 8 and blocks rare.
    edges = floor + (block - floor) * np.array([0, 0.42, 0.68, 0.84, 0.95, 1.0])
    band = np.clip(np.searchsorted(edges, n, side="right") - 1, 0, len(BANDS) - 1)
    idx = np.zeros((rows, cols), np.int64)
    for b, (c1, c2) in enumerate(BANDS):
        m = band == b
        pick = np.where(h < 0.5, idx_map[c1], idx_map[c2])
        idx[m] = pick[m]
    idx[n < floor] = 0
    idx[n >= block] = idx_map[BLOCK]

    # Colour: dim structure -> accent by brightness, blocks a warm near-white (never pure #fff, palette rule 5).
    ramp = _glyph_ramp(palette)
    col = ramp[np.clip((n * 255).astype(int), 0, 255)]
    if tint > 0:
        small = cv2.resize(rgb, (cols, rows), interpolation=cv2.INTER_AREA)
        small = small / max(float(small.max()), 1e-4)
        col = col * (1 - tint) + small * tint
    white = 0.96 * np.ones(3, np.float32) * 0.9 + 0.1 * palette.accent
    col = np.where((idx == idx_map[BLOCK])[..., None], white, col)
    dim = np.where(band[..., None] == 0, 0.78, 1.0)                    # the smallest glyphs sit back a little

    # Assemble: tile gather -> (rows*cell, cols*cell) mask, colour repeated per cell.
    mask = tl[idx].transpose(0, 2, 1, 3).reshape(rows * cell, cols * cell)
    cmap = np.repeat(np.repeat(col * dim, cell, 0), cell, 1)
    layer = cmap * mask[..., None]

    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = palette.canvas
    if trail_amount > 0 and trail_len > 0:
        k = trail_kernel(int(trail_len * W), trail_angle)
        pf = cv2.resize(np.clip((n ** 0.6), 0, 1).astype(np.float32), (cols * cell, rows * cell), interpolation=cv2.INTER_LINEAR)
        sm = cv2.filter2D(pf, -1, k, borderType=cv2.BORDER_CONSTANT)
        sm = cv2.GaussianBlur(sm, (0, 0), max(1.0, cell * 0.35))
        tc = palette.structure * 0.8 + palette.canvas * 0.2
        full = np.zeros((H, W, 3), np.float32)
        full[oy:oy + rows * cell, ox:ox + cols * cell] = (sm * trail_amount)[..., None] * tc
        canvas = canvas + full
    full_layer = np.zeros((H, W, 3), np.float32)
    full_mask = np.zeros((H, W, 1), np.float32)
    full_layer[oy:oy + rows * cell, ox:ox + cols * cell] = layer
    full_mask[oy:oy + rows * cell, ox:ox + cols * cell, 0] = mask
    out = canvas * (1 - full_mask) + full_layer
    if glow > 0:
        out = dk.glow(out, full_layer, max(1.0, cell * 0.45), glow)
    return np.clip(out, 0, 1).astype(np.float32)
