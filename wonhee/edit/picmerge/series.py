"""picmerge series: level -> picture, kept apart from the game so any ordered set of pictures can be played.

The built-in `smiley` is drawn procedurally (nothing third-party is checked in): a face that starts with a flat mouth and
grows a bigger, warmer smile with every level. `from_dir` takes any folder of ordered images (sorted by file name) and
centre-crops them to squares, so mixed sizes are fine."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class Series:
    images: list[np.ndarray]                      # RGB uint8, all (S, S, 3)

    def __post_init__(self):
        shapes = {im.shape for im in self.images}
        if len(shapes) > 1 or any(im.ndim != 3 or im.shape[0] != im.shape[1] for im in self.images):
            raise ValueError(f"series images must all be the same square RGB size, got {sorted(shapes)}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.images[i]


def _lerp(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def _face(t: float, S: int) -> np.ndarray:
    """One smiley at progress t in 0..1, drawn at 4x and downsampled."""
    Z = S * 4
    bg = _lerp((70, 78, 96), (255, 226, 160), t)
    im = Image.new("RGB", (Z, Z), bg)
    d = ImageDraw.Draw(im)
    rad = Z * (0.34 + 0.13 * t)                   # the face itself grows
    cx = cy = Z / 2
    skin = _lerp((168, 170, 176), (255, 204, 38), t)
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=skin, outline=_lerp((40, 40, 48), (190, 120, 10), t),
              width=max(2, Z // 64))
    ink = (40, 28, 20)
    ey, ex, er = cy - rad * 0.22, rad * 0.38, rad * (0.09 + 0.03 * t)
    for sx in (-1, 1):
        d.ellipse([cx + sx * ex - er, ey - er * (1.2 - 0.5 * t), cx + sx * ex + er, ey + er * (1.2 - 0.5 * t)], fill=ink)
    w, my = rad * (0.45 + 0.35 * t), cy + rad * 0.40          # mouth half-width and baseline: wider as it smiles
    depth = rad * 0.55 * t
    pts = [(cx + w * u, my + depth * (1 - u * u) - depth * 0.0) for u in np.linspace(-1, 1, 40)]
    if t < 0.7:
        d.line(pts, fill=ink, width=max(3, int(Z * 0.02 + Z * 0.01 * t)), joint="curve")
    else:                                         # a big open grin with teeth
        top = [(cx + w * u, my - depth * 0.15 * (1 - u * u)) for u in np.linspace(-1, 1, 40)]
        d.polygon(top + pts[::-1], fill=(120, 20, 30))
        teeth = [(cx + w * u, my - depth * 0.15 * (1 - u * u) + depth * 0.32) for u in np.linspace(-0.85, 0.85, 20)]
        d.polygon([(cx + w * u, my - depth * 0.15 * (1 - u * u)) for u in np.linspace(-0.85, 0.85, 20)] + teeth[::-1],
                  fill=(255, 255, 255))
        d.line(pts, fill=ink, width=max(3, int(Z * 0.02)), joint="curve")
    if t > 0.5:                                   # cheeks arrive with the bigger smiles
        cr = rad * 0.16 * (t - 0.4)
        for sx in (-1, 1):
            d.ellipse([cx + sx * rad * 0.66 - cr, cy + rad * 0.2 - cr, cx + sx * rad * 0.66 + cr, cy + rad * 0.2 + cr],
                      fill=(255, 150, 120))
    return np.asarray(im.resize((S, S), Image.LANCZOS), np.uint8).copy()


def smiley(levels: int = 11, size: int = 256) -> Series:
    """Procedural series: level 0 flat mouth, last level the biggest, warmest smile."""
    if levels < 2:
        raise ValueError("a series needs at least 2 levels")
    return Series([_face(k / (levels - 1), size) for k in range(levels)])


def from_dir(path: str, levels: int, size: int = 256) -> Series:
    """The first `levels` images of a folder, sorted by file name, centre-cropped to size x size."""
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in _EXT) if Path(path).is_dir() else []
    if len(files) < levels:
        raise ValueError(f"need {levels} images in {path}, found {len(files)}")
    out = []
    for p in files[:levels]:
        im = Image.open(p).convert("RGB")
        s = min(im.size)
        l, t = (im.width - s) // 2, (im.height - s) // 2
        out.append(np.asarray(im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS), np.uint8).copy())
    return Series(out)
