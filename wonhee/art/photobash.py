"""photobash: several photos in, one finished picture out, by stacking existing art effects.

Why it exists: Muk's "photobashing" ask (AUT-232): take pictures, layer them with masks and blend modes, then push
the whole thing through looks and textures until it reads as one cool image. Every ``fx`` item here is an art
effect from the registry (``grade-*`` looks, ``feature-*``, ``print-*``, ``atmos-*``, ``cyberpsycho``, ...)
rendered with the photo as its source, so nothing in this module grades or textures on its own.

Spec (plain dict / JSON)::

    {"size": [1080, 1350], "seed": 0, "palette": "ember",
     "base":   {"image": 0, "fx": [{"effect": "grade-kodachrome"}]},
     "layers": [{"image": 1, "mask": "ellipse", "at": [0.7, 0.3], "scale": 0.6, "rotate": -8, "feather": 0.05,
                 "torn": 0.5, "blend": "screen", "opacity": 0.9, "fx": [{"effect": "feature-halftone-screen"}]}],
     "finish": [{"effect": "atmos-glow", "opacity": 0.5, "blend": "screen"}],
     "post":   [{"op": "grain", "amount": 0.4}]}

An fx item is ``{effect, params?, opacity?, blend?}``; in ``base`` / ``layer`` it is applied to that photo, in
``finish`` to the composite so far. Deterministic in (images, spec). No DB, no model.
"""
from __future__ import annotations

import copy
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import compose, features as F
from .collagekit import torn_alpha
from .registry import REGISTRY, discover

MASKS = ("full", "rect", "ellipse", "diamond", "stripe", "blob", "fade")
BLENDS = ("over", "screen", "multiply", "add", "overlay", "softlight", "difference")


def blend(base: np.ndarray, top: np.ndarray, mode: str, alpha: np.ndarray) -> np.ndarray:
    """Mix `top` onto `base` through `alpha` (H x W, 0..1) with a Photoshop-style mode."""
    if mode == "screen":
        mixed = 1 - (1 - base) * (1 - top)
    elif mode == "multiply":
        mixed = base * top
    elif mode == "add":
        mixed = base + top
    elif mode == "overlay":
        mixed = np.where(base < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    elif mode == "softlight":
        mixed = (1 - 2 * top) * base ** 2 + 2 * top * base
    elif mode == "difference":
        mixed = np.abs(base - top)
    elif mode == "over":
        mixed = top
    else:
        raise ValueError(f"unknown blend {mode!r}; one of {', '.join(BLENDS)}")
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    return np.clip(base * (1 - a) + np.clip(mixed, 0, 1) * a, 0, 1).astype(np.float32)


def _shape(name: str, u: np.ndarray, v: np.ndarray, rng: np.random.Generator, soft: float) -> np.ndarray:
    """Mask in box coordinates u, v in 0..1 (1 = keep). `soft` is the feather as a fraction of the box."""
    soft = max(soft, 1e-3)
    if name in ("full", "rect"):
        d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
        return np.clip(d / soft, 0, 1) if name == "rect" else (d >= 0).astype(np.float32)
    if name == "ellipse":
        r = np.hypot((u - 0.5) * 2, (v - 0.5) * 2)
        return np.clip((1 - r) / (2 * soft), 0, 1)
    if name == "diamond":
        r = np.abs(u - 0.5) * 2 + np.abs(v - 0.5) * 2
        return np.clip((1 - r) / (2 * soft), 0, 1)
    if name == "stripe":   # a diagonal band through the box
        d = np.abs((u - 0.5) * 0.7 + (v - 0.5) * 0.7)
        return np.clip((0.22 - d) / max(soft, 0.02), 0, 1)
    if name == "fade":     # opaque on the left, gone on the right
        return np.clip((1 - u) / max(soft * 4, 0.2), 0, 1)
    if name == "blob":
        n = ndi.gaussian_filter(rng.normal(0, 1, u.shape).astype(np.float32), max(u.shape) / 14)
        n = n / (n.std() + 1e-9)
        r = np.hypot((u - 0.5) * 2, (v - 0.5) * 2)
        return np.clip((0.9 - r * 0.7 + n * 0.35) / max(soft * 3, 0.1), 0, 1)
    raise ValueError(f"unknown mask {name!r}; one of {', '.join(MASKS)}")


def _fx(img: np.ndarray, stack: list[dict], size: tuple[int, int], seed: int, palette: Any) -> np.ndarray:
    """Run an fx stack with `img` as the source: each item is rendered then mixed back by blend and opacity."""
    for i, item in enumerate(stack or []):
        out = compose.render_effect(item["effect"], size=size, seed=item.get("seed", seed + 7 * i),
                                    palette=palette, params=item.get("params"), source=img)
        base = F.fit_cover(img, size, "center") if img.shape[:2] != size[::-1] else img
        img = blend(base, out, item.get("blend", "over"), np.full(base.shape[:2], float(item.get("opacity", 1.0)), np.float32))
    return img


def _place(canvas: np.ndarray, photo: np.ndarray, layer: dict, seed: int, palette: Any) -> np.ndarray:
    H, W = canvas.shape[:2]
    mask = layer.get("mask", "full")
    cx, cy = layer.get("at", (0.5, 0.5))
    scale = float(layer.get("scale", 1.0 if mask == "full" else 0.6))
    rot = float(layer.get("rotate", 0.0))
    ph, pw = photo.shape[:2]
    aspect = float(np.clip(layer.get("aspect", pw / ph), 0.5, 2.0)) if mask != "full" else W / H
    bw = max(8, int(round(W * scale)))
    bh = max(8, int(round(bw / aspect))) if mask != "full" else max(8, int(round(H * scale)))
    content = F.fit_cover(photo, (bw, bh), layer.get("crop", "center"))
    content = _fx(content, layer.get("fx", []), (bw, bh), seed, palette)
    # inverse map: canvas pixel -> box pixel, so mask shape and photo are sampled in one pass
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ct, st = np.float32(np.cos(np.deg2rad(rot))), np.float32(np.sin(np.deg2rad(rot)))
    dx, dy = xx - cx * W, yy - cy * H
    bx = dx * ct + dy * st + np.float32(bw / 2)
    by = -dx * st + dy * ct + np.float32(bh / 2)
    u, v = bx / bw, by / bh
    samp = cv2.remap(content, bx.astype(np.float32), by.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rng = np.random.default_rng(seed)
    alpha = _shape(mask, u, v, rng, float(layer.get("feather", 0.04))) * ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1))
    alpha = alpha.astype(np.float32)
    if layer.get("torn", 0) > 0:
        alpha = torn_alpha(alpha, float(layer["torn"]), max(W, H) / 1000, seed)
    alpha = alpha * float(layer.get("opacity", 1.0))
    return blend(canvas, samp, layer.get("blend", "over"), alpha)


def validate(spec: dict, n_images: int) -> None:
    """Raise ValueError naming the first thing wrong (unknown effect, mask, blend or image index)."""
    discover()
    def check_fx(stack, where):
        for item in stack or []:
            if item.get("effect") not in REGISTRY:
                raise ValueError(f"{where}: unknown effect {item.get('effect')!r} (python -m wonhee.art list)")
            if item.get("blend", "over") not in BLENDS:
                raise ValueError(f"{where}: unknown blend {item.get('blend')!r}")
    base = spec.get("base") or {}
    items = [("base", base)] + [(f"layers[{i}]", l) for i, l in enumerate(spec.get("layers", []))]
    for where, it in items:
        if not 0 <= int(it.get("image", 0)) < n_images:
            raise ValueError(f"{where}: image {it.get('image')} but only {n_images} image(s) given")
        if it.get("mask", "full") not in MASKS:
            raise ValueError(f"{where}: unknown mask {it.get('mask')!r}; one of {', '.join(MASKS)}")
        if it.get("blend", "over") not in BLENDS:
            raise ValueError(f"{where}: unknown blend {it.get('blend')!r}; one of {', '.join(BLENDS)}")
        check_fx(it.get("fx"), where)
    check_fx(spec.get("finish"), "finish")


def render(images: list[np.ndarray], spec: dict) -> np.ndarray:
    """Render a spec over float32 RGB images (0..1). Returns float32 H x W x 3."""
    if not images:
        raise ValueError("photobash needs at least one image")
    validate(spec, len(images))
    W, H = (int(x) for x in spec.get("size", (1080, 1350)))
    seed = int(spec.get("seed", 0))
    palette = compose._palette(spec.get("palette", "ember"))
    base = spec.get("base") or {"image": 0}
    img = F.fit_cover(images[int(base.get("image", 0))], (W, H), base.get("crop", "center"))
    img = _fx(img, base.get("fx", []), (W, H), seed, palette)
    for i, layer in enumerate(spec.get("layers", [])):
        img = _place(img, images[int(layer["image"])], layer, seed + 31 * (i + 1), palette)
    img = _fx(img, spec.get("finish", []), (W, H), seed + 997, palette)
    return compose.post(img, spec.get("post", []), seed)


# ---------------------------------------------------------------- styles: a seeded plan from the image count

STYLES: dict[str, dict] = {
    "dream": {"base": ["grade-pastel-dream"], "layer": ["grade-portra-warm", "atmos-haze"], "blends": ["screen", "softlight", "over"],
              "finish": [{"effect": "atmos-glow", "opacity": 0.5, "blend": "screen"}], "post": [{"op": "bloom", "amount": 0.35}, {"op": "grain", "amount": 0.3}]},
    "noir": {"base": ["grade-noir-bw"], "layer": ["grade-bleach-bypass", "grade-noir-bw"], "blends": ["multiply", "overlay", "over"],
             "finish": [{"effect": "grade-duotone-indigo", "opacity": 0.35, "blend": "over"}], "post": [{"op": "vignette", "amount": 0.6}, {"op": "grain", "amount": 0.6}]},
    "print": {"base": ["grade-faded-film"], "layer": ["feature-halftone-screen", "print-riso-dots"], "blends": ["multiply", "over", "difference"],
              "finish": [{"effect": "print-newsprint", "opacity": 0.3, "blend": "multiply"}], "post": [{"op": "grain", "amount": 0.4}]},
    "glitch": {"base": ["grade-cyber-neon"], "layer": ["feature-edge-glitch", "grade-cross-process"], "blends": ["screen", "difference", "add"],
               "finish": [{"effect": "cyberpsycho", "opacity": 0.5, "blend": "over"}], "post": [{"op": "bloom", "amount": 0.4}]},
    "film": {"base": ["grade-kodachrome"], "layer": ["grade-portra-warm", "grade-cinestill-800t"], "blends": ["screen", "softlight", "overlay"],
             "finish": [{"effect": "optics-flash", "opacity": 0.25, "blend": "screen"}], "post": [{"op": "grain", "amount": 0.5}, {"op": "vignette", "amount": 0.35}]},
}


def plan(n_images: int, style: str = "film", seed: int = 0, size: tuple[int, int] = (1080, 1350)) -> dict:
    """A seeded spec: image 0 is the base, the others become masked layers spread over the canvas."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; one of {', '.join(STYLES)}")
    st = copy.deepcopy(STYLES[style])
    rng = np.random.default_rng(seed)
    layers = []
    for k in range(1, n_images):
        layers.append({
            "image": k, "mask": str(rng.choice(["ellipse", "blob", "stripe", "rect", "diamond", "fade"])),
            "at": [round(float(rng.uniform(0.25, 0.75)), 2), round(float(rng.uniform(0.25, 0.75)), 2)],
            "scale": round(float(rng.uniform(0.55, 0.95)), 2), "rotate": round(float(rng.uniform(-14, 14)), 1),
            "feather": 0.08, "torn": round(float(rng.uniform(0, 0.8)), 2),
            "blend": str(rng.choice(st["blends"])), "opacity": round(float(rng.uniform(0.6, 1.0)), 2),
            "fx": [{"effect": str(rng.choice(st["layer"]))}],
        })
    return {"size": list(size), "seed": seed, "palette": "ember",
            "base": {"image": 0, "fx": [{"effect": e} for e in st["base"]]},
            "layers": layers, "finish": st["finish"], "post": st["post"]}
