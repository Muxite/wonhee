"""Grounding for photobash: the shadows that tie an element to the floor, and light wrap at its edge.

A pasted object floats because nothing under it gets darker. Two shadows fix that, both drawn from the element's own
alpha so their shape matches it:
- contact shadow: a tight, dark smear right where it meets the ground (ambient occlusion). Squash the bottom slice of
  the alpha flat onto the foot line and blur it a little.
- cast shadow: the alpha projected onto the ground away from the light. A pixel h px above the foot goes to
  foot + h * length * (cos az, sin az); one affine warp does every pixel. A real shadow is sharp where it touches the
  object and softer and fainter further away, so the blur and the fade grow with distance from the foot.
Both darken the plate by multiplication in linear light, tinted toward the plate's own shadow colour (skylight is
blue outdoors), never painted black on top.

Light wrap: the blurred plate bleeds a little into the element's inner edge (screen blend), the way a bright
background wraps around a real subject in a lens.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wonhee.edit.composite import color as C


class Shadow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cast: float = Field(default=0.5, ge=0, le=1, description="cast shadow opacity, 0 = off")
    azimuth: float = Field(default=-30.0, description="direction the cast shadow points in the image, degrees "
                                                      "(0 = right, 90 = toward the camera, -90 = away / up)")
    length: float = Field(default=0.6, ge=0.02, le=4, description="shadow length, x element height")
    softness: float = Field(default=0.5, ge=0, le=1)
    contact: float = Field(default=0.6, ge=0, le=1, description="contact shadow opacity, 0 = off")
    tint: str = Field(default="auto", description="auto (the plate's own shadow colour), none, or #rrggbb")


def tint(plate: np.ndarray, spec: str) -> np.ndarray:
    """Per-channel (BGR) shadow colour, unit mean: how a shadow on this plate is coloured."""
    if spec == "none":
        return np.ones(3, np.float32)
    if spec.startswith("#") and len(spec) == 7:
        rgb = np.array([int(spec[i:i + 2], 16) for i in (1, 3, 5)], np.float32)[::-1] / 255
        t = C.lin(rgb[None, None, :])[0, 0]
        return t / max(float(t.mean()), 1e-4)
    L = C.luma(plate)
    lo = L <= np.percentile(L, 12)
    if lo.sum() < 50:
        return np.ones(3, np.float32)
    t = C.lin(plate)[lo].mean(0)
    t = t / max(float(t.mean()), 1e-4)
    return np.clip(1 + 0.6 * (t - 1), 0.6, 1.4).astype(np.float32)  # half-strength: a hint of the colour, not a gel


def contact_shadow(alpha: np.ndarray, foot: tuple[float, float], height_px: float, softness: float) -> np.ndarray:
    H, W = alpha.shape
    fy = int(round(foot[1]))
    band = max(2, int(0.06 * height_px))
    y0 = max(0, fy - band)
    if fy <= 0 or y0 >= H:
        return np.zeros_like(alpha)
    sl = alpha[y0:min(H, fy + 1)]
    cols = sl.max(0)  # which columns touch down
    thick = max(1, int(0.025 * height_px))
    m = np.zeros_like(alpha)
    m[max(0, fy - thick):min(H, fy + thick)] = cols[None, :]
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, (0.01 + 0.02 * softness) * height_px), 0)
    return np.clip(m * 1.6, 0, 1)


def cast_shadow(alpha: np.ndarray, foot: tuple[float, float], height_px: float, s: Shadow) -> np.ndarray:
    H, W = alpha.shape
    fx, fy = foot
    az = math.radians(s.azimuth)
    dx, dy = math.cos(az) * s.length, math.sin(az) * s.length
    if abs(dy) < 0.08 * s.length:  # a shadow lying exactly sideways would collapse to a line: give it depth
        dy = math.copysign(0.08 * s.length, dy or -1)
    # (x, y) -> (x + (fy - y) dx, fy + (fy - y) dy)
    M = np.float32([[1, -dx, dx * fy], [0, -dy, fy + dy * fy]])
    sh = cv2.warpAffine(alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    span = max(1.0, height_px * s.length)
    d = np.clip(np.hypot(xx - fx, yy - fy) / span, 0, 1)
    s1 = max(0.6, (0.004 + 0.01 * s.softness) * height_px)
    s2 = max(1.0, (0.01 + 0.06 * s.softness) * height_px)
    near, far = cv2.GaussianBlur(sh, (0, 0), s1), cv2.GaussianBlur(sh, (0, 0), s2)
    out = near * (1 - d) + far * d
    return np.clip(out * (1 - 0.65 * d), 0, 1)


def shadow_mask(alpha: np.ndarray, foot, height_px: float, s: Shadow) -> np.ndarray:
    """Both shadows as one 0..1 darkening mask (max of the two, each at its opacity)."""
    m = np.zeros_like(alpha)
    if s.cast > 0:
        m = np.maximum(m, s.cast * cast_shadow(alpha, foot, height_px, s))
    if s.contact > 0:
        m = np.maximum(m, s.contact * contact_shadow(alpha, foot, height_px, s.softness))
    return m


def darken(plate: np.ndarray, m: np.ndarray, tint: np.ndarray) -> np.ndarray:
    """Multiply the plate down under mask m in linear light; a channel the shadow tint is rich in darkens less
    (blue skylight fills outdoor shadows)."""
    mult = np.clip(1 - m[..., None] * np.clip(1 - 0.35 * (tint - 1), 0.5, 1.0), 0, 1)
    return C.srgb(C.lin(plate) * mult)


def apply_shadows(plate: np.ndarray, alpha: np.ndarray, foot, height_px: float, s: Shadow) -> tuple[np.ndarray, dict]:
    if s.cast <= 0 and s.contact <= 0:
        return plate, {"shadow_px": 0}
    m = shadow_mask(alpha, foot, height_px, s)
    t = tint(plate, s.tint)
    return darken(plate, m, t), {"shadow_px": int((m > 0.05).sum()), "tint": [round(float(x), 3) for x in t]}


def light_wrap(comp: np.ndarray, plate: np.ndarray, alpha: np.ndarray, strength: float,
               height_px: float) -> np.ndarray:
    if strength <= 0:
        return comp
    r = max(1.0, 0.012 * height_px)
    inner = cv2.GaussianBlur((alpha > 0.5).astype(np.float32), (0, 0), r)
    band = np.clip(alpha * (1 - inner) * 2.0, 0, 1)
    bg = cv2.GaussianBlur(plate, (0, 0), 2 * r)
    screen = 1 - (1 - comp) * (1 - bg)
    k = (strength * band)[..., None]
    return comp * (1 - k) + screen * k
