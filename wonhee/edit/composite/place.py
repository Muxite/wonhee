"""Placement for photobash: where the cut-out lands on the plate, how big, and what stands in front of it.

Three ways to say where, in frame fractions (0..1):
- `at` + `height`: the foot point (bottom-centre of the element) and its height as a fraction of the frame.
- `at` + `horizon` + `real_height_m`: the ground-plane rule (Hoiem et al. 2006). For an object standing on the
  ground seen by a level camera at height `camera_height_m`, pixel height = (foot_y - horizon_y) * real / camera.
  So a 1.7 m person whose feet are halfway between the horizon and the bottom edge comes out the right size without
  guessing a number, and two elements on the same ground agree with each other.
- `quad`: four corners (tl, tr, br, bl) the element's box maps onto, a homography (a poster on a wall, a screen).

Warping is done on premultiplied colour so the resampled edge never picks up the black outside the element, and a
big shrink is pre-filtered with INTER_AREA so fine detail does not alias. `occlusion` uses a depth map of the plate:
plate pixels clearly nearer than the element's foot are drawn in front of it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from wonhee.edit import mask as mk


class Placement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    at: tuple[float, float] = Field(default=(0.5, 0.92), description="foot point (x, y) as frame fractions")
    height: float | None = Field(default=None, gt=0, le=4, description="element height, x frame height")
    scale: float | None = Field(default=None, gt=0, le=20, description="multiply the cut-out's own pixel size")
    horizon: float | None = Field(default=None, ge=-1, le=2, description="horizon line y as a frame fraction")
    real_height_m: float | None = Field(default=None, gt=0, le=500)
    camera_height_m: float = Field(default=1.6, gt=0, le=1000)
    quad: list[tuple[float, float]] | None = Field(default=None, description="tl, tr, br, bl corners (fractions)")
    rotate: float = Field(default=0.0, ge=-180, le=180, description="degrees, about the foot point")
    flip: bool = False
    anchor: str = Field(default="foot", pattern="^(foot|center)$")

    @model_validator(mode="after")
    def _one_size(self):
        if self.quad is not None and len(self.quad) != 4:
            raise ValueError("quad needs 4 corners: tl, tr, br, bl")
        if self.real_height_m is not None and self.horizon is None:
            raise ValueError("real_height_m needs horizon (the ground-plane rule)")
        return self


@dataclass
class Placed:
    fg: np.ndarray        # float32 BGR on the plate canvas (valid where alpha > 0)
    alpha: np.ndarray     # float32 on the plate canvas
    foot: tuple[float, float]   # px
    height_px: float
    bbox: tuple[int, int, int, int] | None   # px x0, y0, x1, y1 of alpha > 0.02 on the canvas, None if empty
    overflow: float       # share of the element's alpha mass that fell outside the frame
    scale: float


def _crop(fg: np.ndarray, alpha: np.ndarray):
    """Crop to the subject: the box of alpha > 0.1 (faint model noise far away must not count as the element's
    size, or a raw IS-Net mask would shrink the element) plus 2% for the soft edge."""
    ys, xs = np.nonzero(alpha > 0.1)
    if ys.size == 0:
        raise ValueError("the cut-out is empty: the matte found no subject")
    pad = max(2, int(0.02 * max(ys.max() - ys.min(), xs.max() - xs.min())))
    y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + 1 + pad)
    return fg[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


def target_height(p: Placement, frame_h: int, own_h: int) -> float:
    if p.height is not None:
        return p.height * frame_h
    if p.real_height_m is not None and p.horizon is not None:
        return max(2.0, (p.at[1] - p.horizon) * frame_h * p.real_height_m / p.camera_height_m)
    if p.scale is not None:
        return own_h * p.scale
    return 0.5 * frame_h


def place(fg: np.ndarray, alpha: np.ndarray, p: Placement, frame_hw: tuple[int, int]) -> Placed:
    H, W = frame_hw
    fg, alpha = _crop(fg, alpha)
    if p.flip:
        fg, alpha = fg[:, ::-1].copy(), alpha[:, ::-1].copy()
    h, w = alpha.shape
    pre = fg * alpha[..., None]
    sy, sx = np.nonzero(alpha > 0.5)
    solid_h = int(sy.max() - sy.min() + 1) if sy.size else h
    if p.quad is not None:
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[x * W, y * H] for x, y in p.quad])
        M = cv2.getPerspectiveTransform(src, dst)
        side = max(np.linalg.norm(dst[1] - dst[0]), np.linalg.norm(dst[2] - dst[1]))
        k = side / max(w, h)
        foot = (float((dst[2][0] + dst[3][0]) / 2), float((dst[2][1] + dst[3][1]) / 2))
        th = float(max(np.linalg.norm(dst[3] - dst[0]), np.linalg.norm(dst[2] - dst[1])))
    else:
        th = target_height(p, H, solid_h)
        k = th / solid_h  # "height" is the subject's, not the padded crop's
        fx, fy = p.at[0] * W, p.at[1] * H
        # the foot is where the solid part ends, not the padded crop's edge: anchoring the pad would float the
        # element a few px above its own contact shadow
        if sy.size:
            cx = (sx.min() + sx.max() + 1) / 2.0
            cy = float(sy.max() + 1) if p.anchor == "foot" else (sy.min() + sy.max() + 1) / 2.0
        else:
            cx, cy = w / 2.0, (h if p.anchor == "foot" else h / 2.0)
        a = math.radians(p.rotate)
        c, s = math.cos(a) * k, math.sin(a) * k
        M = np.float64([[c, -s, fx - (c * cx - s * cy)], [s, c, fy - (s * cx + c * cy)], [0, 0, 1]])
        foot = (fx, fy)
    if k < 0.7:  # shrink first with an area filter, then warp the remainder (no aliasing in hair or text)
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        S = np.float64([[w / nw, 0, 0], [0, h / nh, 0], [0, 0, 1]])
        M = np.asarray(M, np.float64) @ S
    kw = dict(flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a_out = cv2.warpPerspective(alpha, M, (W, H), **kw)
    p_out = cv2.warpPerspective(pre, M, (W, H), **kw)
    fg_out = p_out / np.maximum(a_out[..., None], 1e-4)
    fg_out = np.where(a_out[..., None] > 1e-4, np.clip(fg_out, 0, 1), 0).astype(np.float32)
    a_out = np.clip(a_out, 0, 1).astype(np.float32)
    total = float(alpha.sum()) * (k * k if k >= 0.7 else 1.0)
    inside = float(a_out.sum())
    overflow = max(0.0, 1.0 - inside / total) if total > 0 else 0.0
    ys, xs = np.nonzero(a_out > 0.02)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if ys.size else None
    return Placed(fg_out, a_out, foot, th, bbox, round(overflow, 4), float(k))


def occlusion(plate: np.ndarray, placed: Placed, depth_fn: Callable[[np.ndarray], np.ndarray], *,
              margin: float = 0.06, depth: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Alpha with plate pixels that are nearer than the element's foot cut out of it. `depth_fn` takes uint8 BGR
    and returns relative inverse depth 0..1 (1 = near), e.g. analyze.depth.depth. Only pixels above the foot line
    can occlude (the ground in front of the feet is nearer by definition and must not eat them)."""
    H, W = placed.alpha.shape
    d = depth if depth is not None else depth_fn((np.clip(plate, 0, 1) * 255).astype(np.uint8))
    d = cv2.resize(d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    fx, fy = int(np.clip(placed.foot[0], 0, W - 1)), int(np.clip(placed.foot[1], 0, H - 1))
    r = max(2, int(0.01 * max(H, W)))
    ref = float(np.median(d[max(0, fy - 2 * r):fy + 1, max(0, fx - r):fx + r + 1]))
    front = np.clip((d - ref - margin) / max(margin, 1e-3), 0, 1)
    front[min(H, fy + 1):] = 0
    if front.any():
        front = np.clip(mk.guided(front, (np.clip(plate, 0, 1) * 255).astype(np.uint8), max(2, r // 2)), 0, 1)
    covered = float((front * placed.alpha).sum() / max(placed.alpha.sum(), 1e-6))
    return (placed.alpha * (1 - front)).astype(np.float32), {"foot_depth": round(ref, 4),
                                                             "occluded": round(covered, 4)}
