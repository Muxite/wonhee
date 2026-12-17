"""Before/after sheets for photobash: the naive paste and the full pipeline side by side, numbers on the picture.

A reviewer should see the verdict without opening a JSON: each panel carries its pass/warn/fail chips (the measured
checks), and a zoom strip under the pair shows the element's edge and feet, where pastes fail first.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from wonhee.edit.text import FONTS

COL = {"pass": (46, 160, 90), "warn": (214, 150, 30), "fail": (205, 55, 55), "n/a": (110, 110, 110)}
LABEL = {"dL": "light", "dab": "cast", "halo": "halo", "grain": "grain", "blur": "blur", "overflow": "frame",
         "hole_frac": "holes", "stray_frac": "stray"}


def _font(px: int, mono: bool = False):
    from PIL import ImageFont
    f = ImageFont.truetype(str(FONTS / ("NotoSansMono-Regular.ttf" if mono else "Inter-VF.ttf")), px)
    if not mono:
        f.set_variation_by_name("Bold")
    return f


def _chips(d: ImageDraw.ImageDraw, x: int, y: int, chk: dict, px: int) -> int:
    f = _font(px)
    for k, v in chk.get("metrics", {}).items():
        if v is None:
            continue
        g = chk["grades"][k]
        txt = f"{LABEL.get(k, k)} {v:+.1f}" if k in ("dL", "grain", "blur") else f"{LABEL.get(k, k)} {v:.2f}" \
            if k in ("overflow", "hole_frac", "stray_frac") else f"{LABEL.get(k, k)} {v:.1f}"
        w = int(d.textlength(txt, font=f)) + px
        d.rounded_rectangle([x, y, x + w, y + int(px * 1.5)], radius=px // 2, fill=COL[g])
        d.text((x + px // 2, y + px * 0.2), txt, font=f, fill=(255, 255, 255))
        x += w + px // 3
    return x


def zoom_for(report: dict, aspect: float = 2.0) -> tuple[float, float, float, float] | None:
    """The strip to magnify: the element's lower part, its feet and its shadow (frame fractions)."""
    b, f = report.get("bbox"), report.get("foot")
    if not b or not f:
        return None
    eh = b[3] - b[1]
    zh = max(0.12, 0.55 * eh)
    zw = zh * aspect
    cx, cy = f[0], f[1] - 0.2 * zh
    x0, y0 = min(max(0.0, cx - zw / 2), max(0.0, 1 - zw)), min(max(0.0, cy - zh / 2), max(0.0, 1 - zh))
    return (x0, y0, min(1.0, x0 + zw), min(1.0, y0 + zh))


def before_after(naive: np.ndarray, full: np.ndarray, chk_naive: dict, chk_full: dict, dest: Path, *,
                 title: str = "", zoom_box: tuple[float, float, float, float] | None = None) -> Path:
    """Write a two-panel sheet (uint8 BGR in). `zoom_box` (fractions) picks the strip; default: the element's box
    from the check is not known here, so the centre-bottom third."""
    h, w = full.shape[:2]
    pw = 960
    k = pw / w
    ph = int(h * k)
    px = 22
    head = int(px * 2.6)
    zb = zoom_box or (0.25, 0.45, 0.75, 1.0)
    zx0, zy0, zx1, zy1 = int(zb[0] * w), int(zb[1] * h), int(zb[2] * w), int(zb[3] * h)
    zh = int((zy1 - zy0) * (pw / max(1, zx1 - zx0)))
    canvas = Image.new("RGB", (pw * 2 + 30, head + ph + zh + 30 + head // 2), (18, 18, 20))
    d = ImageDraw.Draw(canvas)
    for i, (im, chk, name) in enumerate(((naive, chk_naive, "NAIVE PASTE"), (full, chk_full, "PHOTOBASH"))):
        x = 10 + i * (pw + 10)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)), (x, head))
        crop = rgb[zy0:zy1, zx0:zx1]
        canvas.paste(Image.fromarray(cv2.resize(crop, (pw, zh), interpolation=cv2.INTER_LANCZOS4)), (x, head + ph + 10))
        res = chk.get("result", "n/a")
        d.text((x, 6), name, font=_font(px + 4), fill=(240, 240, 240))
        tw = int(d.textlength(name, font=_font(px + 4)))
        d.rounded_rectangle([x + tw + 12, 8, x + tw + 12 + 80, 8 + int(px * 1.4)], radius=8,
                            fill=COL.get(res, COL["n/a"]))
        d.text((x + tw + 22, 10), res.upper(), font=_font(px - 2), fill=(255, 255, 255))
        _chips(d, x, head + ph + zh + 18, chk, px - 6)
    if title:
        f = _font(px - 4)
        d.text((canvas.width - 10 - d.textlength(title, font=f), 12), title, font=f, fill=(150, 150, 160))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, quality=90)
    return dest


def grid(paths: list[Path], dest: Path, cols: int = 2, width: int = 2400) -> Path:
    """Stack sheets into one page (the dense example sheet for the docs)."""
    ims = [Image.open(p).convert("RGB") for p in paths]
    cw = width // cols
    ims = [im.resize((cw, int(im.height * cw / im.width)), Image.LANCZOS) for im in ims]
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    H = sum(max(im.height for im in r) for r in rows)
    page = Image.new("RGB", (width, H), (18, 18, 20))
    y = 0
    for r in rows:
        for j, im in enumerate(r):
            page.paste(im, (j * cw, y))
        y += max(im.height for im in r)
    dest.parent.mkdir(parents=True, exist_ok=True)
    page.save(dest, quality=88)
    return dest
