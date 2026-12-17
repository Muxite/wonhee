"""Harmonization for photobash: make a placed cut-out read as lit, exposed and shot like the plate around it.

Measured (bench.py, 98 ground-truth cases): white balance helps (fMSE median 369 -> 307 at wb 0.5, better in 80%); every
transfer that pulls lightness or chroma toward the surroundings made the element WORSE (Reinhard x8, tone 0.5
x2.4), because an object's own brightness is not its surroundings'. So tone and saturation are knobs, off by default.

What gives a paste away, in the order a viewer notices it: a colour cast that does not match (white balance), the
wrong brightness and contrast, a clean element in a grainy photo, a sharp element in a soft one. Each is one step:

1. White balance: the grey-edge illuminant of the element and of the plate (whole frame: one sun per scene), a
   von Kries gain in linear light from one to the other at strength `wb` (an object keeps its own colours; only
   the light changes). Grey-edge, not grey-world: a big blue sky has no edges, so it does not vote.
2. Tone: OKLab lightness mean and spread toward the ring at strength `tone` (Reinhard-style, lightness only), the
   spread ratio clamped so a dark coat is not pushed to grey.
3. Saturation: OKLab chroma scaled toward the ring's at strength `saturation`, clamped.
4. Softness: if the plate is softer (re-blur defocus estimate), blur colour and alpha together by the difference.
5. Grain: if the plate is noisier (Immerkaer estimate), add seeded Gaussian grain in lightness (a little in
   chroma) so the noise floor matches. A clip draws new grain every frame, as film does. If the element is the
   noisier one (a phone photo in a clean plate), an edge-preserving bilateral smooth instead.
6. Shade (optional): a lightness ramp along the light direction, so the side facing the light is brighter.

`fit` measures and returns a `Correction`; `apply` only applies it. A still does both; a clip fits once (on a few
frames) and applies per frame, so the grade does not flicker.

The reference is the "ring": plate pixels in a band around where the element lands, the light it would actually be
in. `ref="plate"` uses the whole frame instead (for a small element on a uniform scene, or for a full-frame plate).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wonhee.edit.composite import color as C


class Harmony(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str = Field(default="ring", pattern="^(ring|plate)$")
    ring: float = Field(default=0.6, gt=0, le=3, description="ring width, x the element's larger side")
    wb: float = Field(default=0.5, ge=0, le=1, description="white balance transfer strength")
    illum: str = Field(default="grey", pattern="^(edge|grey)$", description="illuminant estimator: grey-edge "
                                                                             "or shades-of-grey")
    wb_ref: str = Field(default="plate", pattern="^(plate|ring)$", description="where the plate's light is read: "
                        "the whole plate (one sun per scene) or the ring")
    tone: float = Field(default=0.0, ge=0, le=1, description="exposure transfer strength (see tone_mode); off by "
                        "default: on the ground-truth bench every tone transfer made the element worse")
    tone_mode: str = Field(default="mean", pattern="^(mean|high|edge)$",
                           description="mean: OKLab lightness mean/spread toward the ring; high: linear exposure "
                                       "gain from the 95th-percentile luminance; edge: from mean edge energy")
    saturation: float = Field(default=0.0, ge=0, le=1, description="chroma transfer strength; off by default "
                              "(it hurt on the ground-truth bench)")
    grain: float = Field(default=1.0, ge=0, le=2, description="1 = match the plate's noise floor, 0 = off")
    blur: float = Field(default=1.0, ge=0, le=2, description="1 = match the plate's softness, 0 = off")
    shade: float = Field(default=0.0, ge=0, le=1, description="strength of the light-direction ramp")
    light_azimuth: float = Field(default=-45.0, description="where the light comes FROM, degrees (0 = right, "
                                                            "-90 = top), used by shade")


@dataclass
class Correction:
    gain: list[float]            # BGR linear-light white-balance gain
    L_from: tuple[float, float]  # element lightness mean, std (OKLab)
    L_to: tuple[float, float]
    chroma: float                # chroma multiplier
    blur_px: float               # Gaussian sigma to add
    grain: float                 # noise std to add, 0..255 units
    shade: float
    light_azimuth: float
    measured: dict
    denoise: float = 0.0         # element noise std to smooth away first (0..255 units), when it is the noisier one

    def to_json(self) -> dict:
        return asdict(self)


def ring_weights(alpha: np.ndarray, width_px: int, plate_only: bool = False) -> np.ndarray:
    """Plate weights in a band around the element (not under it). A distance transform, not a dilation: a ring
    600 px wide would be a 1200 px kernel (11 s a call, measured); the distance map is one linear pass."""
    solid = (alpha > 0.02).astype(np.uint8)
    if plate_only:
        return (1 - solid).astype(np.float32)
    d = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    return ((d > 2) & (d <= max(3, width_px))).astype(np.float32)


def _elem_weights(alpha: np.ndarray) -> np.ndarray:
    core = cv2.erode((alpha > 0.95).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return core if core.sum() > 200 else (alpha > 0.5).astype(np.float32)


def fit(fg: np.ndarray, alpha: np.ndarray, plate: np.ndarray, h: Harmony, bbox=None) -> Correction:
    """Measure element vs plate ring. fg/alpha are already placed on the plate canvas (same size as plate)."""
    if bbox is None:
        ys, xs = np.nonzero(alpha > 0.02)
        bbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if ys.size else (0, 0, 1, 1)
    side = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    rpx = max(4, int(h.ring * side))
    est = C.illuminant_edge if h.illum == "edge" else C.illuminant
    full_plate = h.ref == "plate"
    if h.wb_ref == "plate" or full_plate:
        # the scene's light, read on a small copy of the whole plate: one estimate, the same at any resolution
        k = min(1.0, 640 / max(alpha.shape))
        small = (lambda x: cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)) if k < 1 else (lambda x: x)
        ip_plate = est(small(plate), 1 - (small(alpha) > 0.02).astype(np.float32))
    # everything else only looks at the element and the ring around it: crop to that window (a 4K plate stays cheap)
    if not full_plate:
        H, W = alpha.shape
        m = rpx + 8
        y0, y1 = max(0, bbox[1] - m), min(H, bbox[3] + m)
        x0, x1 = max(0, bbox[0] - m), min(W, bbox[2] + m)
        fg, alpha, plate = fg[y0:y1, x0:x1], alpha[y0:y1, x0:x1], plate[y0:y1, x0:x1]
    rw = ring_weights(alpha, rpx, plate_only=full_plate)
    if rw.sum() < 200:  # the element fills the frame: fall back to all plate pixels it does not cover
        rw = ring_weights(alpha, 0, plate_only=True)
    ew = _elem_weights(alpha)
    ie = est(fg, ew)
    ip = ip_plate if h.wb_ref == "plate" else est(plate, rw)
    gain = (ip / np.maximum(ie, 1e-4)) ** h.wb
    # keep the element's own exposure here (tone handles brightness): rescale so its mean linear luminance stays put
    lf = C.lin(fg)
    before = float((C.luma(lf) * ew).sum())
    after = float((C.luma(lf * gain) * ew).sum())
    gain = (gain * (before / after if after > 1e-6 else 1.0)).astype(np.float32)
    expo = 1.0
    if h.tone_mode != "mean" and h.tone > 0:
        ye, yp = C.luma(lf * gain), C.luma(C.lin(plate))
        if h.tone_mode == "high":
            ve = float(np.percentile(ye[ew > 0.5], 95)) if (ew > 0.5).any() else 0.0
            vp = float(np.percentile(yp[rw > 0.5], 95)) if (rw > 0.5).any() else 0.0
        else:
            def energy(y, w):
                g = cv2.GaussianBlur(y, (0, 0), 1.0)
                m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
                return float((m * w).sum() / max(w.sum(), 1))
            ve, vp = energy(ye, ew), energy(yp, rw)
        if ve > 1e-5 and vp > 1e-5:
            expo = float(np.clip((vp / ve) ** h.tone, 0.25, 4.0))
        gain = (gain * expo).astype(np.float32)
    balanced = C.srgb(lf * gain)
    le, lp = C.lab(balanced), C.lab(plate)
    (mL, ma, mb), (sL, _, _) = C.wstats(le, ew)
    (pL, pa, pb), (psL, _, _) = C.wstats(lp, rw)
    ce = float((np.hypot(le[..., 1], le[..., 2]) * ew).sum() / max(ew.sum(), 1))
    cp = float((np.hypot(lp[..., 1], lp[..., 2]) * rw).sum() / max(rw.sum(), 1))
    ratio = float(np.clip(psL / max(sL, 1e-3), 0.6, 1.6))
    if h.tone_mode == "mean":
        L_to = (float(mL + h.tone * (pL - mL)), float(sL * ratio ** h.tone))
    else:  # the exposure gain already did the work, in linear light
        L_to = (float(mL), float(sL))
    chroma = float(np.clip((cp / max(ce, 1e-3)) ** h.saturation, 0.6, 1.5)) if ce > 0.01 else 1.0
    ge, gp = C.luma(fg), C.luma(plate)
    be, bp = (C.blur_sigma(ge, ew), C.blur_sigma(gp, rw)) if h.blur > 0 else (None, None)
    blur_px = math.sqrt(max(0.0, bp ** 2 - be ** 2)) * h.blur if be is not None and bp is not None else 0.0
    ne, np_ = (C.noise_sigma(ge, ew), C.noise_sigma(gp, rw)) if h.grain > 0 else (None, None)
    grain = math.sqrt(max(0.0, np_ ** 2 - ne ** 2)) * h.grain if ne is not None and np_ is not None else 0.0
    measured = {"illum_elem": [round(float(x), 4) for x in ie], "illum_plate": [round(float(x), 4) for x in ip],
                "L_elem": [round(float(mL), 4), round(float(sL), 4)], "L_ring": [round(float(pL), 4),
                                                                                   round(float(psL), 4)],
                "chroma_elem": round(ce, 4), "chroma_ring": round(cp, 4),
                "blur_elem": None if be is None else round(be, 3), "blur_plate": None if bp is None else round(bp, 3),
                "noise_elem": None if ne is None else round(ne, 3),
                "noise_plate": None if np_ is None else round(np_, 3),
                "ring_px": int(rw.sum()), "exposure": round(expo, 4)}
    # the other way round: a grainy phone cut-out in a clean plate gets an edge-preserving smooth, not more grain
    denoise = (ne if ne is not None and np_ is not None and ne > 1.5 * max(np_, 0.5) and ne > 1.5 else 0.0) * \
        min(h.grain, 1.0)
    return Correction([float(g) for g in gain], (float(mL), float(sL)), L_to, chroma, round(blur_px, 3),
                      round(grain, 3), h.shade, h.light_azimuth, measured, round(denoise, 3))


def apply(fg: np.ndarray, alpha: np.ndarray, c: Correction, *, seed: int = 0, bbox=None,
          grain: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Apply a Correction to a placed element. Returns (fg, alpha); alpha changes only when blur is added.
    `grain=False` leaves the grain out so a clip can grade once and call `add_grain` per frame."""
    if bbox is None:
        ys, xs = np.nonzero(alpha > 0.002)
        if not ys.size:
            return fg, alpha
        bbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    pad = int(3 * c.blur_px) + 4
    H, W = alpha.shape
    x0, y0 = max(0, bbox[0] - pad), max(0, bbox[1] - pad)
    x1, y1 = min(W, bbox[2] + pad), min(H, bbox[3] + pad)
    f, a = fg[y0:y1, x0:x1], alpha[y0:y1, x0:x1]   # work on the element's box only: a 4K plate stays cheap
    if c.denoise > 0:
        f = cv2.bilateralFilter(np.ascontiguousarray(f, np.float32), 5, 2.5 * c.denoise / 255.0, 2.0)
    f = C.srgb(C.lin(f) * np.asarray(c.gain, np.float32))
    lab = C.lab(f)
    mL, sL = c.L_from
    tL, tsL = c.L_to
    lab[..., 0] = (lab[..., 0] - mL) * (tsL / max(sL, 1e-4)) + tL
    lab[..., 1:] *= c.chroma
    if c.shade > 0:
        hh, ww = a.shape
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        az = math.radians(c.light_azimuth)
        t = ((xx - ww / 2) * math.cos(az) + (yy - hh / 2) * math.sin(az)) / max(hh, ww)
        lab[..., 0] *= 1 + c.shade * 0.5 * np.clip(t * 2, -1, 1)
    f = C.bgr(lab)
    if c.blur_px > 0.25:
        pre = cv2.GaussianBlur(f * a[..., None], (0, 0), c.blur_px)
        a = cv2.GaussianBlur(a, (0, 0), c.blur_px)
        f = np.where(a[..., None] > 1e-4, pre / np.maximum(a[..., None], 1e-4), 0)
    if grain:
        f = _grain(f, c.grain, seed)
    out_f, out_a = fg.copy(), alpha.copy()
    out_f[y0:y1, x0:x1] = np.clip(f, 0, 1)
    out_a[y0:y1, x0:x1] = np.clip(a, 0, 1)
    return out_f.astype(np.float32), out_a.astype(np.float32)


def _grain(f: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0.2:
        return f
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(f.shape[:2]).astype(np.float32) * (sigma / 255.0)
    nc = rng.standard_normal(f.shape).astype(np.float32) * (0.25 * sigma / 255.0)
    return f + n[..., None] + nc


def add_grain(fg: np.ndarray, alpha: np.ndarray, sigma: float, seed: int, bbox) -> np.ndarray:
    """Grain on the element's box only (a fresh draw per seed: per frame in a clip)."""
    if sigma <= 0.2 or bbox is None:
        return fg
    x0, y0, x1, y1 = bbox
    out = fg.copy()
    out[y0:y1, x0:x1] = np.clip(_grain(fg[y0:y1, x0:x1], sigma, seed), 0, 1)
    return out


def harmonize(fg, alpha, plate, h: Harmony, *, seed: int = 0, bbox=None):
    c = fit(fg, alpha, plate, h, bbox)
    f, a = apply(fg, alpha, c, seed=seed, bbox=bbox)
    return f, a, c
