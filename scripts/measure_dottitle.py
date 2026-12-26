"""Measure the dotted title (AUT-498) from its PNGs, not from the engine's own numbers.

Run from anywhere:  uv run python scripts/measure_dottitle.py [OUTDIR]
Renders 10 strings x 2 boxes through `service.dot_title` (what `wonhee dottitle` calls), measures the ink on the
written PNG (alpha >= 128, and alpha > 0 as a second column), the dot size and neighbour spacing spread from
connected components, then the Hack the North title (992x152 box, "HERE WE GO": reference ink height 134 +-3).
Writes OUTDIR/*.png, OUTDIR/contact_360.png and prints one table with a verdict per row."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from wonhee import service

STRINGS = ["HERE WE GO", "A", "WONHEE", "HACK THE NORTH", "2026", "HELLO, WORLD!", "Café déjà vu", "A-B/C:1+2=3?",
           "THE QUICK BROWN FOX JUMPS", "I"]
BOXES = [(992, 152), (400, 300)]
SETTINGS = dict(dot=0.8, letter_spacing=1, word_gap=3)


def ink(png: Path, thr: int):
    a = np.asarray(Image.open(png).convert("RGBA"))[..., 3]
    ys, xs = np.nonzero(a >= thr) if thr else np.nonzero(a > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def dots(png: Path):
    a = (np.asarray(Image.open(png).convert("RGBA"))[..., 3] >= 128).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(a, connectivity=8)
    return st[1:], cen[1:]


def spreads(png: Path):
    st, cen = dots(png)
    size = max(st[:, 2].max() - st[:, 2].min(), st[:, 3].max() - st[:, 3].min()) if len(st) else 0
    gaps = []
    pitch = float(np.median(st[:, 2])) / SETTINGS["dot"]
    for i in range(len(cen)):  # nearest right / below neighbour on the same row / column, one pitch away
        for j in range(len(cen)):
            dx, dy = cen[j] - cen[i]
            if abs(dy) < 1 and 0 < dx < 1.5 * pitch:
                gaps.append(("x", dx))
            if abs(dx) < 1 and 0 < dy < 1.5 * pitch:
                gaps.append(("y", dy))
    sp = 0.0
    for ax in "xy":
        v = [g for k, g in gaps if k == ax]
        if v:
            sp = max(sp, max(v) - min(v))
    return int(size), float(sp), len(st)


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows, bad, tiles = [], 0, []
    print(f"{'text':28s} {'box':9s} {'ink a>=128':11s} {'ink a>0':11s} {'limit err':9s} {'size spread':11s} {'gap spread':10s} verdict")
    for bi, (bw, bh) in enumerate(BOXES):
        for si, s in enumerate(STRINGS):
            png = out / f"t{si:02d}_{bw}x{bh}.png"
            ok, _ = service.dot_title(s, str(png), box=f"{bw}x{bh}", colour="#ffffff", **SETTINGS)
            x0, y0, x1, y1 = ink(png, 128)
            ax0, ay0, ax1, ay1 = ink(png, 0)
            w, h = x1 - x0, y1 - y0
            errs = []
            if (ax0 < 0 or ay0 < 0 or ax1 > bw or ay1 > bh):
                errs.append("outside")
            err = min(abs(w - bw) / bw, abs(h - bh) / bh)  # the limiting side is the one closest to the box
            sz, gs, n = spreads(png)
            v = "ok" if err <= 0.01 and not errs and sz <= 1 and gs <= 1.0 + 1e-6 else "MISS"
            bad += v != "ok"
            print(f"{s:28s} {bw}x{bh:<5d} {w}x{h:<8d} {ax1-ax0}x{ay1-ay0:<8d} {err*100:7.2f}%  {sz:11d} {gs:10.2f} {v}")
            if bi == 0:
                tiles.append(Image.open(png))
    # the Hack the North title
    png = out / "htn_title.png"
    service.dot_title("HERE WE GO", str(png), box="992x152", **SETTINGS)
    x0, y0, x1, y1 = ink(png, 128)
    h = y1 - y0
    v = "ok" if abs(h - 134) <= 3 else "MISS"
    bad += v != "ok"
    print(f"HtN title 992x152: ink height {h} px (asked 134 +-3), width {x1-x0}: {v}")
    # contact sheet at phone width (360 px wide, blue band like the poster)
    sheet = Image.new("RGBA", (360, 8 + 44 * len(tiles)), "#1c3fe0")
    for i, t in enumerate(tiles):
        k = 344 / t.width
        th = max(1, round(t.height * k))
        sheet.alpha_composite(t.resize((344, th), Image.LANCZOS), (8, 8 + i * 44 + (36 - min(36, th)) // 2))
    sheet.convert("RGB").save(out / "contact_360.png")
    print("contact sheet:", out / "contact_360.png", "| misses:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/projects/2026-12-26-dotted-title/v1")))
