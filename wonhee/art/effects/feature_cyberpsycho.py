"""Cyberpsycho (Cyberpunk 2077 / Edgerunners): one still frame of a nervous system overloaded by implants.

Reality stays recognisable but is processed by failing hardware: a warped, sharpened source, colour bands that
flip between oversaturated crimson / cyan / toxic green / purple and desaturated frames, horizontal tears and
corrupted blocks, RGB channels split hardest at silhouettes, painful bloom, and a HUD that glitches on top.
Only what one frame can show is here; ghosting, frame desync, camera shake and audio need video/audio (see
DESIGN.md, "Cyberpsycho: video and audio parts"). Works on any source; without one a synthetic stand-in is used."""
from __future__ import annotations

import cv2
import numpy as np

from .. import features as F
from ..registry import effect
from .feature_common import prep, with_common, mixc, finish

# The four hues Muk named (OKLCH degrees). They are the effect's identity, so they are fixed; the palette still
# sets the shadow tint, the HUD base colour and the HUD accent, so changing it changes the whole picture.
HUES = {"crimson": 20.0, "cyan": 205.0, "toxic": 135.0, "purple": 305.0}
_HUE_LIST = list(HUES.values())
_WORDS = ["WARNING", "SYS ERR", "NEURAL LOAD", "OVERRIDE", "SANDEVISTAN", "NO SIGNAL", "CYBERPSYCHOSIS", "SYNC LOST"]


def _bands(rng, H, mean_h, spread=0.8):
    rows, y = [], 0
    while y < H:
        h = max(2, int(rng.lognormal(np.log(mean_h), spread)))
        rows.append((y, min(H, y + h)))
        y += h
    return rows


def _warp(img, rng, amount, s):
    """Spatial distortion: a few horizontal stretch/pinch bands and a smooth wobble, via one remap."""
    H, W = img.shape[:2]
    if amount <= 0:
        return img
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = np.zeros((H, W), np.float32)
    dy = np.zeros((H, W), np.float32)
    for _ in range(5):                                   # bulges spread over the frame, none at a fixed centre
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        r = rng.uniform(0.10, 0.22) * max(W, H)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        g = np.exp(-d2) * rng.choice([-1, 1]) * amount * 0.12 * r
        dx += g * (xx - cx) / r
        dy += g * (yy - cy) / r * 0.5
    for _ in range(3):                                   # horizontal stretch bands (faces smear sideways)
        y0 = rng.uniform(0, H)
        hh = rng.uniform(0.04, 0.12) * H
        w = np.exp(-(((yy - y0) / hh) ** 2))
        dx += w * rng.uniform(-1, 1) * amount * 0.08 * W
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _duplicate(img, rng, n, s):
    """A few translucent copies of patches (a face or object momentarily doubled)."""
    H, W = img.shape[:2]
    out = img.copy()
    for _ in range(n):
        bw, bh = int(rng.uniform(0.10, 0.25) * W), int(rng.uniform(0.10, 0.25) * H)
        x0, y0 = int(rng.uniform(0, W - bw)), int(rng.uniform(0, H - bh))
        x1 = int(np.clip(x0 + rng.normal(0, 0.12) * W, 0, W - bw))
        y1 = int(np.clip(y0 + rng.normal(0, 0.08) * H, 0, H - bh))
        out[y1:y1 + bh, x1:x1 + bw] = 0.45 * out[y1:y1 + bh, x1:x1 + bw] + 0.55 * img[y0:y0 + bh, x0:x0 + bw]
    return out


def _tear(img, rng, amount, s, t):
    """Digital tearing: slices shift sideways (busy rows tear harder), plus corrupted blocks."""
    H, W = img.shape[:2]
    if amount <= 0:
        return img
    e = F.edges_multiscale(t, (1.0, 2.0))
    out = img.copy()
    maxs = amount * W
    for a, b in _bands(rng, H, 20 * s):
        if rng.random() > 0.55:                          # some rows hold still, so tearing reads as tearing
            continue
        en = float(e[a:b].mean()) / (float(e.mean()) + 1e-9)
        sh = int(rng.choice([-1, 1]) * maxs * min(1.0, 0.25 + en / 2.5) * rng.random() ** 1.5)
        out[a:b] = np.roll(out[a:b], sh, 1)
    for _ in range(int(14 * amount * 10)):               # corrupted blocks: copied, quantised, or channel-swapped
        bw, bh = int(rng.uniform(0.03, 0.14) * W), int(rng.uniform(0.01, 0.05) * H) + 2
        x0, y0 = int(rng.uniform(0, W - bw)), int(rng.uniform(0, H - bh))
        blk = out[y0:y0 + bh, x0:x0 + bw]
        kind = rng.integers(0, 3)
        if kind == 0:
            x1 = int(np.clip(x0 + rng.normal(0, 0.15) * W, 0, W - bw))
            out[y0:y0 + bh, x0:x0 + bw] = out[y0:y0 + bh, x1:x1 + bw]
        elif kind == 1:
            q = float(rng.choice([3, 4, 6]))
            out[y0:y0 + bh, x0:x0 + bw] = np.round(blk * q) / q
        else:
            out[y0:y0 + bh, x0:x0 + bw] = blk[..., rng.permutation(3)]
    return out


def _aberrate(img, t, amount, s):
    """Chromatic aberration: R and B move apart, most at silhouettes (edge-driven) and a little more toward the
    frame edge (lens-like). G stays put."""
    H, W = img.shape[:2]
    if amount <= 0:
        return img
    e = F.blur(np.clip(F.edges_multiscale(t, (1.0, 2.0, 4.0)) * 1.6, 0, 1), 2.5 * s)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rad = (xx - W / 2) / (W / 2)
    d = amount * W * (0.35 + 1.4 * e + 0.5 * np.abs(rad))
    dy = 0.25 * d
    r = cv2.remap(img[..., 0], xx - d, yy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = cv2.remap(img[..., 2], xx + d, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.stack([r, img[..., 1], b], -1)


def _colour(img, rng, P, desat_frac, strength):
    """Colour distortion: bands (frames) re-keyed to one of the four hues at high chroma, some desaturated.
    Lightness comes from the source, so the picture stays readable."""
    H, W = img.shape[:2]
    lab = F.to_oklab(np.clip(img, 0, 1))
    L = lab[..., 0]
    C0 = np.hypot(lab[..., 1], lab[..., 2])
    h0 = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    # band id per pixel from a wavy row coordinate, so frames are ragged, not clean rectangles
    bands = _bands(rng, H, 0.11 * H, 0.6)
    edges_y = np.array([b for _, b in bands], np.float32)
    wob = cv2.resize(F.blur(rng.normal(0, 1, (H // 8 + 1, W // 8 + 1)).astype(np.float32), 0.06 * H / 8), (W, H))
    wob = wob / (wob.std() + 1e-9) * 0.035 * H
    yy = np.arange(H, dtype=np.float32)[:, None] + wob
    bid = np.clip(np.searchsorted(edges_y, yy, side="right"), 0, len(bands) - 1)
    order = rng.permutation(len(_HUE_LIST))
    desat = rng.random(len(bands)) < desat_frac
    base_h = np.array([_HUE_LIST[order[i % 4]] for i in range(len(bands))], np.float32)[bid]
    is_d = desat[bid]
    hue = np.where(is_d, h0, base_h) + 22 * (L - 0.5)    # hue drifts with lightness: shadows purple, lights cyan/red
    hot = 0.05 + 0.15 * F.smoothstep(0.15, 0.7, L)
    chroma = F.blur(np.where(is_d, C0 * 0.15, np.maximum(hot, C0 * 0.8)), 1.5)
    out = F.oklch_field(L, chroma, hue)
    # desaturated frames take the palette ramp (palette key shows through), live frames only in the shadows
    ramp = P.lut(np.clip(L * 1.1, 0, 1))
    out = mixc(out, 0.5 * ramp + 0.5 * L[..., None], F.blur(is_d.astype(np.float32), 2.0) * 0.85)
    shade = P.pal.canvas if P.dark else P.pal.structure * 0.35
    w = (1 - F.smoothstep(0.0, 0.5, L)) ** 1.3 * 0.75
    out = mixc(out, np.asarray(shade, np.float32) * (0.6 + 0.8 * L[..., None]), w)
    return mixc(img, out, strength)


def _bloom(img, amount, s):
    if amount <= 0:
        return img
    lum = F.luminance(img)
    hot = np.clip((lum - 0.55) / 0.45, 0, 1)[..., None] * img * 1.4
    H, W = img.shape[:2]
    q = 4                                                # wide blurs at quarter size: same look, a fraction of the time
    small = cv2.resize(hot, (W // q, H // q), interpolation=cv2.INTER_AREA)
    glow = sum(w * cv2.resize(F.blur(small, sg * s / q), (W, H), interpolation=cv2.INTER_LINEAR)
               for sg, w in ((6, 0.5), (16, 0.4), (40, 0.35)))
    out = img + amount * glow
    return _shoulder(out)


def _shoulder(x):
    """Soft highlight shoulder: bright stays bright but never clips to flat white."""
    k = 0.8
    return np.where(x < k, x, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k)))) * 0.97


def _tunnel(img, rng, amount, s):
    """Peripheral darkening consumed by noise. Off by default: it adds a focal point."""
    if amount <= 0:
        return img
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / 1.41
    edge = F.smoothstep(0.35, 1.0, r)
    noise = F.blur(rng.random((H, W)).astype(np.float32), 0.8 * s)
    m = np.clip(edge * amount * 1.6 + (noise - 0.5) * edge * amount, 0, 1)
    return img * (1 - 0.9 * m)[..., None] + (noise[..., None] * 0.25) * m[..., None] * 0.5


def _hud(img, rng, P, amount, s):
    """HUD corruption: reticles, brackets, diagnostic bars, warning words, flickering duplicates.
    One element per cell of a 4x3 grid so it is spread, not centred."""
    if amount <= 0:
        return img
    H, W = img.shape[:2]
    ov = np.zeros((H, W, 3), np.float32)
    m = np.zeros((H, W), np.float32)
    pal = P.pal
    cols = [np.asarray(pal.accent, np.float32), np.asarray(F.oklch_field(0.72, 0.2, 205.0), np.float32),
            np.asarray(F.oklch_field(0.62, 0.24, 20.0), np.float32), np.asarray(F.oklch_field(0.85, 0.2, 135.0), np.float32)]
    th = max(1, int(round(1.6 * s)))

    def line(p0, p1, c, w=th):
        cv2.line(ov, p0, p1, [float(v) for v in c], w, cv2.LINE_AA)
        cv2.line(m, p0, p1, 1.0, w, cv2.LINE_AA)

    # faint registration lattice over the whole frame (a diagnostic overlay): even detail, no focal point
    pitch = max(12, int(0.045 * H))
    lc = [float(v) for v in cols[rng.integers(0, len(cols))]]
    for gy in range(pitch // 2, H, pitch):
        for gx in range(pitch // 2 + int(rng.integers(0, pitch // 2)), W, pitch):
            if rng.random() < 0.8:
                tk = max(2, int(0.006 * H))
                cv2.line(ov, (gx - tk, gy), (gx + tk, gy), lc, 1, cv2.LINE_AA)
                cv2.line(ov, (gx, gy - tk), (gx, gy + tk), lc, 1, cv2.LINE_AA)
                cv2.line(m, (gx - tk, gy), (gx + tk, gy), 0.35, 1, cv2.LINE_AA)
                cv2.line(m, (gx, gy - tk), (gx, gy + tk), 0.35, 1, cv2.LINE_AA)
    cells = [(i, j) for i in range(4) for j in range(3)]
    for i, j in cells:
        if rng.random() > min(1.0, 0.25 + 0.7 * amount):       # nearly every cell gets one, so detail stays spread
            continue
        cx = int((i + 0.2 + 0.6 * rng.random()) * W / 4)
        cy = int((j + 0.2 + 0.6 * rng.random()) * H / 3)
        c = cols[rng.integers(0, len(cols))]
        kind = int(rng.choice(4, p=[0.35, 0.3, 0.2, 0.15]))   # words are the densest element: rarest
        r = int(rng.uniform(0.03, 0.055) * H)
        for dup in range(1 + int(rng.random() < 0.6)):   # flicker: a misregistered second copy
            ox, oy = (0, 0) if dup == 0 else (int(rng.normal(0, 0.02) * W), int(rng.normal(0, 0.02) * H))
            x, y = cx + ox, cy + oy
            cc = c if dup == 0 else cols[rng.integers(0, len(cols))]
            if kind == 0:                                # targeting reticle
                cv2.circle(ov, (x, y), r, [float(v) for v in cc], th, cv2.LINE_AA)
                cv2.circle(m, (x, y), r, 1.0, th, cv2.LINE_AA)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    line((x + dx * int(r * 0.6), y + dy * int(r * 0.6)), (x + dx * int(r * 1.5), y + dy * int(r * 1.5)), cc)
            elif kind == 1:                              # corner brackets
                w2, h2 = int(r * rng.uniform(1.2, 2.2)), int(r * rng.uniform(0.8, 1.6))
                k = int(0.35 * min(w2, h2))
                for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    px, py = x + sx * w2, y + sy * h2
                    line((px, py), (px - sx * k, py), cc, th + 1)
                    line((px, py), (px, py - sy * k), cc, th + 1)
            elif kind == 2:                              # diagnostic bars
                bw, bh = int(r * 2.4), max(3, int(r * 0.22))
                for n in range(3):
                    v = rng.random()
                    y0 = y + n * int(bh * 1.7)
                    cv2.rectangle(ov, (x, y0), (x + bw, y0 + bh), [float(q) for q in cc], th, cv2.LINE_AA)
                    cv2.rectangle(ov, (x, y0), (x + int(bw * v), y0 + bh), [float(q) for q in cc], max(1, bh // 3))
                    cv2.rectangle(m, (x, y0), (x + bw, y0 + bh), 0.5, -1)
            else:                                        # warning word in a box
                word = _WORDS[rng.integers(0, len(_WORDS))]
                fs = max(0.5, 0.8 * s * (0.8 + 0.6 * rng.random()))
                (tw, tht), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_DUPLEX, fs, th)
                cv2.rectangle(ov, (x - 8, y - tht - 8), (x + tw + 8, y + 10), [float(v) for v in cc], th, cv2.LINE_AA)
                cv2.rectangle(m, (x - 8, y - tht - 8), (x + tw + 8, y + 10), 0.55, -1)
                tm = np.zeros((H, W), np.uint8)          # putText only draws on uint8: draw a mask, then colour it
                cv2.putText(tm, word, (x, y), cv2.FONT_HERSHEY_DUPLEX, fs, 255, th, cv2.LINE_AA)
                a = F.blur(tm.astype(np.float32) / 255, 0.9 * s)[..., None] * 0.85
                ov = ov * (1 - a) + np.asarray(cc, np.float32) * a
    ov, m = F.blur(ov, 1.6 * s), F.blur(m, 1.6 * s)        # a lit HUD, not razor lines: also keeps detail spread
    glow = F.blur(ov, 5 * s)
    hole = np.clip(m * 1.5, 0, 1)[..., None]
    out = img * (1 - 0.4 * hole) + ov * hole * 1.1 + 0.5 * glow
    return _budget(img, out, 2.0)


def _budget(before, after, cap, tiles=8):
    """Keep the HUD from becoming a focal point: tiles whose detail exceeds `cap` x the frame mean (the metric in
    metrics.py) get their HUD weight scaled back, smoothly, so overlays stay spread over the whole frame."""
    H, W = after.shape[:2]
    L = F.blur(F.luminance(np.clip(after, 0, 1)), 1.0)
    gy, gx = np.gradient(L)
    mag = np.hypot(gx, gy)
    h, w = H // tiles, W // tiles
    e = mag[:h * tiles, :w * tiles].reshape(tiles, h, tiles, w).mean((1, 3))
    wt = np.clip(cap / (e / (e.mean() + 1e-9) + 1e-9), 0, 1).astype(np.float32)
    wmap = cv2.resize(wt, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return before + (after - before) * wmap


@effect("cyberpsycho", family="feature", tags=["source", "glitch", "cyberpunk", "cyberpsycho", "hud", "bloom", "chromatic"],
        params=with_common({
            "aberration": (0.010, "RGB channel split as a fraction of width, strongest at silhouettes"),
            "tear": (0.06, "max horizontal tear shift as a fraction of width (0 = none); also sets the corrupted-block count"),
            "bloom": (0.9, "extreme highlight bloom strength (0 = none)"),
            "colour": (0.7, "0..1 strength of the crimson / cyan / toxic green / purple colour bands"),
            "desat": (0.22, "fraction of colour bands that are desaturated frames"),
            "hud": (0.6, "0..1 HUD corruption amount (0 = none)"),
            "warp": (0.7, "spatial distortion: stretched, bulged and duplicated patches (0 = none)"),
            "sharp": (0.8, "hyperprocessed clarity: unsharp mask before the damage (0 = none)"),
            "tunnel": (0.0, "peripheral tunnel vision (0 = off; it adds a focal point, so it is opt-in)"),
            "grain": (0.4, "sensor noise amount"),
        }))
def cyberpsycho(ctx):
    """Cyberpsycho overload on a source image: sharpened, warped, colour-banded (crimson, cyan, toxic green, purple,
    some bands desaturated), torn and block-corrupted, RGB-split at silhouettes, bloomed, with an optional tunnel
    and a glitching HUD (reticles, brackets, bars, warning words). Palette sets the shadow tint and HUD accent; the
    four neon hues are fixed. Best on: faces, cities, interiors, screenshots. Fails on: flat sources (nothing for
    the edge-driven split to find). Single frame only: ghosting, desync, shake and audio are video/audio work."""
    P = prep(ctx, clip=2.0)
    rng = ctx.rng
    s = P.s
    img = P.img.astype(np.float32)
    sharp = float(ctx.p("sharp"))
    if sharp > 0:                                        # the "unnaturally sharp" half of the fluctuation
        img = np.clip(img + sharp * 1.2 * (img - F.blur(img, 2.0 * s)), 0, 1)
    img = _warp(img, rng, float(ctx.p("warp")), s)
    img = _duplicate(img, rng, int(round(3 * float(ctx.p("warp")))), s)
    t = F.stretch(F.luminance(img), 1, 99)
    img = _colour(img, rng, P, float(ctx.p("desat")), float(ctx.p("colour")))
    img = _tear(img, rng, float(ctx.p("tear")), s, t)
    img = _aberrate(img, t, float(ctx.p("aberration")), s)
    img = _bloom(img, float(ctx.p("bloom")), s)
    img = _tunnel(img, rng, float(ctx.p("tunnel")), s)
    img = _hud(img, rng, P, float(ctx.p("hud")), s)
    return finish(P, img, float(ctx.p("grain")), ctx.seed)
