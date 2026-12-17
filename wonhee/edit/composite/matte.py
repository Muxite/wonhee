"""Cut-out for photobash: a clean alpha matte plus a foreground with the old backdrop pulled out of its fringe.

Why it exists: a mask that is only "subject vs not" leaves two seams in a composite. The edge is a few px too wide or
too hard, and the soft edge pixels still carry the colour of the backdrop they were shot against (a white halo on a
dark plate, a green rim from grass). Fixing the second needs the true foreground colour F in I = aF + (1-a)B, not
the photo I, so this module returns both alpha and F.

- Model (`mask.subject`): `birefnet-lite` by default (BiRefNet, MIT, 1024 px), `birefnet` (full, ~3x slower),
  `object` (IS-Net), `person` (U²-Net), or `text:<prompt>` (Grounding-DINO + SAM 2.1 on the GPU, CPU fallback).
- `refine`: model logits are crushed to hard 0 / 1 where confident and the uncertain band is re-solved with a
  guided filter on the full-resolution photo, so the edge follows real edges (sleeves, strands) not the 1024 grid.
- `foreground`: blur-fusion foreground estimation (Forte & Pitie, ICIP 2021): two box-blur passes, no solver, a few
  ms per megapixel. It is the decontamination step.
- `report`: coverage, fill, holes, stray pieces and edge softness, for the matte check.

Results are cached by (pixels, model, refine settings) under `<home>/cache/matte` because BiRefNet costs seconds.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from wonhee.edit import mask as mk
from wonhee.edit.composite.color import to_float

MODELS = ("birefnet-lite", "birefnet", "object", "person")
VERSION = 1  # bump when refine or foreground change their output (the cache key carries it)


@dataclass
class Cutout:
    fg: np.ndarray            # float32 BGR 0..1, decontaminated foreground (valid where alpha > 0)
    alpha: np.ndarray         # float32 0..1
    model: str
    report: dict = field(default_factory=dict)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def refine(alpha: np.ndarray, im: np.ndarray, *, radius: float = 0.004, eps: float = 2e-4,
           lo: float = 0.03, hi: float = 0.97) -> np.ndarray:
    """Snap confident pixels and re-solve the uncertain band with a guided filter guided by the photo (colour
    guide: the three channels are averaged into one grey guide, which is what mask.guided does)."""
    h, w = alpha.shape
    r = max(2, round(radius * max(h, w)))
    a = alpha.astype(np.float32)
    band = (a > lo) & (a < hi)
    band = cv2.dilate(band.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    g = mk.guided(a, (np.clip(im, 0, 1) * 255).astype(np.uint8) if im.dtype != np.uint8 else im, r, eps)
    out = np.where(band, g, a)
    out = np.where(out < lo, 0.0, np.where(out > hi, 1.0, out))
    return np.clip(out, 0, 1).astype(np.float32)


def _fb_blur_fusion(I, F, B, a, r):
    a3 = a[..., None]
    ba = _box(a, r)[..., None]
    bF = _box(F * a3, r) / (ba + 1e-5)
    bB = _box(B * (1 - a3), r) / ((1 - ba) + 1e-5)
    F = bF + a3 * (I - a3 * bF - (1 - a3) * bB)
    return np.clip(F, 0, 1), bB


def foreground(im: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Blur-fusion foreground estimate (Forte & Pitie 2021, the two-pass r=90 then r=6 schedule, r scaled to the
    image so a 1 MP photo matches the paper's). Opaque pixels keep the photo colour exactly."""
    I = to_float(im)
    h, w = alpha.shape
    big = int(np.clip(90 * max(h, w) / 2000, 8, 90))
    F, B = _fb_blur_fusion(I, I, I, alpha, big)
    F, _ = _fb_blur_fusion(I, F, B, alpha, max(3, big // 15))
    solid = (alpha >= 0.999)[..., None]
    return np.where(solid, I, F).astype(np.float32)


def report(alpha: np.ndarray) -> dict:
    """Matte facts for the check: how much of the frame and of its own box it fills, enclosed holes, stray
    pieces and how much of the edge is semi-transparent. Unknowns are None."""
    h, w = alpha.shape
    solid = (alpha > 0.5).astype(np.uint8)
    area = int(solid.sum())
    if area == 0:
        return {"coverage": 0.0, "fill": None, "holes": None, "hole_frac": None, "pieces": 0, "stray_frac": None,
                "soft": None, "bbox": None, "touches": []}
    ys, xs = np.nonzero(solid)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    main = int(sizes.max())
    # stray = specks, each under 0.5% of the subject: a bouquet's separate flower heads are real parts, not stray
    stray = int(sizes[(sizes < 0.005 * area) & (sizes < main)].sum())
    pieces = int((sizes > 0.005 * area).sum())
    # holes: background regions fully enclosed by the subject (flood the outside from a padded border)
    pad = np.pad(1 - solid, 1, constant_values=1)
    ff = pad.copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    enclosed = (ff[1:-1, 1:-1] == 1)
    hn, _, hst, _ = cv2.connectedComponentsWithStats(enclosed.astype(np.uint8), 8)
    hs = hst[1:, cv2.CC_STAT_AREA]
    big = hs[hs > 0.002 * area]
    edge = (alpha > 0.05) & (alpha < 0.95)
    touches = [s for s, hit in (("top", y0 == 0), ("bottom", y1 == h), ("left", x0 == 0), ("right", x1 == w)) if hit]
    return {"coverage": round(area / (h * w), 4), "fill": round(area / max(1, (x1 - x0) * (y1 - y0)), 4),
            "holes": int(big.size), "hole_frac": round(float(big.sum()) / area, 4), "pieces": pieces,
            "stray_frac": round(stray / area, 4),
            "soft": round(float(edge.sum()) / max(1, int((alpha > 0.05).sum())), 4),
            "bbox": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)], "touches": touches}


def _key(im: np.ndarray, model: str, do_refine: bool) -> str:
    h = hashlib.blake2b(im.tobytes(), digest_size=12)
    h.update(f"{im.shape}|{model}|{do_refine}|v{VERSION}".encode())
    return h.hexdigest()


def raw_alpha(im: np.ndarray, models_dir: Path, model: str = "birefnet-lite") -> np.ndarray:
    """The model's own mask, no refinement (also what the naive-paste baseline uses)."""
    if model.startswith("text:"):
        m = None
        if mk.gpu_available():
            m = mk.subject_text(im, model[5:], feather=0)
        return m if m is not None else mk.subject(im, models_dir, "birefnet-lite", feather=0)
    if model not in MODELS:
        raise ValueError(f"matte model must be one of {', '.join(MODELS)} or text:<prompt>, not {model!r}")
    return mk.subject(im, models_dir, model, feather=0)  # type: ignore[arg-type]


def cutout(im: np.ndarray, models_dir: Path, *, model: str = "birefnet-lite", do_refine: bool = True,
           decontam: bool = True, cache_dir: Path | None = None, alpha: np.ndarray | None = None) -> Cutout:
    """Cut the subject out of `im` (uint8 BGR, or BGRA whose alpha is used as is). `alpha` skips the model."""
    if alpha is None and im.ndim == 3 and im.shape[2] == 4:
        alpha = im[..., 3].astype(np.float32) / 255.0
        model = "alpha"
    im = np.ascontiguousarray(im[..., :3])
    if alpha is None:
        a = None
        path = cache_dir / f"{_key(im, model, do_refine)}.png" if cache_dir else None
        if path is not None and path.is_file():
            a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        if a is None:
            a = raw_alpha(im, models_dir, model)
            if do_refine:
                a = refine(a, im)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), (np.clip(a, 0, 1) * 65535 + 0.5).astype(np.uint16))
    else:
        a = refine(alpha, im) if do_refine and model != "alpha" else alpha.astype(np.float32)
    fg = foreground(im, a) if decontam else to_float(im)
    return Cutout(fg, a, model, report(a))


def save_rgba(c: Cutout, dest: Path) -> Path:
    """PNG with straight (not premultiplied) alpha, the decontaminated colour under it."""
    from wonhee.edit.composite.color import to_u8
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), np.dstack([to_u8(c.fg), to_u8(c.alpha)]))
    return dest
