"""Measured checks for a photobash composite: numbers with thresholds, not a vision model's opinion.

Per layer, from the finished composite, the clean plate and the layer's placed alpha:
- harmony: OKLab lightness gap (dL; only a gross-exposure screen: a white dog on dark grass is supposed to be
  brighter, and the ground-truth bench showed that pulling lightness toward the surroundings makes things worse) and
  cast gap (dab: distance between the element's and the ring's shades-of-grey
  illuminant chroma) between the element and the plate ring around it, x100. An element may be a different colour
  than its surroundings, so these are loose screens for "lit by other light", not a demand to match.
- halo: the compositing equation says an edge pixel is a mix of the element's own colour just inside and the plate
  just outside: C = aF + (1-a)B. The halo score is the mean OKLab distance (x100) of edge-band pixels from that
  segment. A fringe of the old backdrop (white rim, green spill) sits off the segment and scores high.
- grain: log2 of element vs ring noise (Immerkaer). 0 = matched; -1 = the element is half as noisy.
- blur: ring minus element defocus in px (re-blur estimate); positive = the element is sharper than the plate.
- matte: holes and stray pieces from the matte report.
- overflow: share of the element outside the frame (placement left it cut off).
Each metric gets pass / warn / fail by the thresholds in LIMITS. Unknowns are None and never fail.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from wonhee.edit.composite import color as C
from wonhee.edit.composite.harmonize import ring_weights

# (warn_above, fail_above) on the absolute value. Tuned on the CC0 bench (bench.py): the full pipeline passes them,
# a naive paste of the same scenes fails halo or harmony on most.
LIMITS = {"dL": (25.0, 45.0), "dab": (2.5, 5.0), "halo": (2.0, 4.0), "grain": (0.8, 1.5), "blur": (0.8, 1.8),
          "overflow": (0.02, 0.15), "hole_frac": (0.08, 0.25), "stray_frac": (0.02, 0.08)}


def _grade(name: str, v: float | None) -> str:
    if v is None:
        return "n/a"
    warn, fail = LIMITS[name]
    a = abs(v)
    return "fail" if a > fail else "warn" if a > warn else "pass"


def halo(comp: np.ndarray, plate: np.ndarray, alpha: np.ndarray) -> float | None:
    """Mean OKLab distance x100 of edge pixels from the segment between the inside colour and the plate colour."""
    band = (alpha > 0.06) & (alpha < 0.94)
    ys, xs = np.nonzero(alpha > 0.02)
    if band.sum() < 40 or not ys.size:
        return None
    pad = 12
    y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + pad)
    a, cp, pl, bd = alpha[y0:y1, x0:x1], comp[y0:y1, x0:x1], plate[y0:y1, x0:x1], band[y0:y1, x0:x1]
    core = cv2.erode((a > 0.97).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    if core.sum() < 20:
        return None
    side = max(a.shape)
    F = C.local_mean(cp, core, max(2.0, 0.01 * side))   # the element's own colour just inside, per pixel
    lc, lf, lb = C.lab(cp)[bd], C.lab(F)[bd], C.lab(pl)[bd]
    seg = lf - lb
    t = np.clip(((lc - lb) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-8), 0, 1)
    d = np.linalg.norm(lc - (lb + t[:, None] * seg), axis=-1)
    return round(float(d.mean()) * 100, 3)


def layer_metrics(comp: np.ndarray, plate: np.ndarray, alpha: np.ndarray, *, matte: dict | None = None,
                  overflow: float | None = None, ring: float = 0.6) -> dict:
    ys, xs = np.nonzero(alpha > 0.02)
    if not ys.size:
        return {"empty": True}
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    rw = ring_weights(alpha, max(4, int(ring * side)))
    if rw.sum() < 200:
        rw = ring_weights(alpha, 0, plate_only=True)
    ew = cv2.erode((alpha > 0.95).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    if ew.sum() < 200:
        ew = (alpha > 0.5).astype(np.float32)
    le, lr = C.lab(comp), C.lab(comp)
    (mL, _, _), _ = C.wstats(le, ew)
    (rL, _, _), _ = C.wstats(lr, rw)
    ie, ir = C.illuminant(comp, ew), C.illuminant(comp, rw)
    ce = C.lab(C.srgb(ie[None, None, :] * 0.5))[0, 0]
    cr = C.lab(C.srgb(ir[None, None, :] * 0.5))[0, 0]
    dab = float(np.hypot(ce[1] - cr[1], ce[2] - cr[2])) * 100
    g = C.luma(comp)
    ne, nr = C.noise_sigma(g, ew), C.noise_sigma(g, rw)
    grain = None
    # under 1.5/255 both count as clean: grain that faint does not show
    if ne is not None and nr is not None and max(ne, nr) > 1.5:
        grain = math.log2(max(ne, 0.75) / max(nr, 0.75))
    be, br = C.blur_sigma(g, ew), C.blur_sigma(g, rw)
    blur = None if be is None or br is None else br - be
    m = {"dL": round(float(mL - rL) * 100, 3), "dab": round(dab, 3), "halo": halo(comp, plate, alpha),
         "grain": None if grain is None else round(grain, 3), "blur": None if blur is None else round(blur, 3),
         "overflow": overflow,
         "hole_frac": (matte or {}).get("hole_frac"), "stray_frac": (matte or {}).get("stray_frac")}
    grades = {k: _grade(k, v) for k, v in m.items()}
    worst = "fail" if "fail" in grades.values() else "warn" if "warn" in grades.values() else "pass"
    return {"metrics": m, "grades": grades, "result": worst}


def summary(layers: list[dict]) -> str:
    rows = []
    for i, r in enumerate(layers):
        if r.get("empty"):
            rows.append(f"layer {i}: empty")
            continue
        bits = [f"{k}={v:.2f}({r['grades'][k]})" for k, v in r["metrics"].items() if v is not None]
        rows.append(f"layer {i}: {r['result'].upper()}  " + "  ".join(bits))
    return "\n".join(rows)
