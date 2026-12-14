"""Monocular depth for stills and clips: near/far for fake lens blur, fog, parallax and subject-first grades.

Depth Anything V2 Small (Apache-2.0, ~100 MB, 25M params) through `transformers`. It runs in well under 1 GB of
VRAM, and on the CPU when the GPU is taken. The bigger V2 checkpoints are CC-BY-NC, so they stay out.
Output is relative inverse depth normalised to 0..1 per image (1 = nearest), not metres. Stills only for now:
an image model flickers frame to frame; Video Depth Anything (Apache-2.0 Small) is the upgrade for clips.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
NEED_MB = 900
_m: dict[str, object] = {}
_lock = threading.Lock()


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _release() -> None:
    with _lock:
        _m.clear()


def load() -> dict:
    if _m:
        return _m
    with _lock:
        if not _m:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            from wonhee.edit.mask import _pretrained
            from wonhee.resources import cuda_fits
            dev = "cuda" if torch.cuda.is_available() and cuda_fits(NEED_MB) else "cpu"
            model = _pretrained(AutoModelForDepthEstimation, MODEL_ID).to(dev).eval()
            _m.update({"torch": torch, "dev": dev, "proc": _pretrained(AutoImageProcessor, MODEL_ID), "model": model})
    return _m


def depth(bgr: np.ndarray) -> np.ndarray:
    """float32 HxW in 0..1, 1 = nearest, same size as the input."""
    m = load()
    torch = m["torch"]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inputs = m["proc"](images=rgb, return_tensors="pt").to(m["dev"])
    with torch.inference_mode():
        pred = m["model"](**inputs).predicted_depth  # (1, h, w), relative inverse depth
    d = torch.nn.functional.interpolate(pred[:, None].float(), size=bgr.shape[:2], mode="bicubic",
                                        align_corners=False)[0, 0].cpu().numpy()
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)  # robust range: a stray pixel can't squash the rest
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def lens_blur(bgr: np.ndarray, d: np.ndarray, focus: float | None = None, strength: float = 1.0,
              max_radius: int | None = None) -> np.ndarray:
    """Fake shallow depth of field: sharp at depth `focus` (default: the nearest 10%), blurrier with distance
    from it. Blends a small stack of blurred copies by per-pixel radius, so edges stay clean."""
    h, w = d.shape
    if focus is None:
        focus = float(np.percentile(d, 90))
    rmax = max_radius or max(2, int(0.012 * max(h, w) * strength))
    amount = np.clip(np.abs(d - focus) * 2.0, 0, 1)  # 0 at the focus plane, 1 half the depth range away
    levels = [0, *np.unique(np.linspace(1, rmax, 5).astype(int))]
    pos = amount * (len(levels) - 1)
    out = np.zeros(bgr.shape, np.float32)
    for k, r in enumerate(levels):  # tent weights: each pixel mixes its two nearest blur levels, one level in RAM
        wk = np.clip(1 - np.abs(pos - k), 0, 1)
        if not wk.any():
            continue
        layer = bgr if r == 0 else cv2.GaussianBlur(bgr, (0, 0), r)
        out += layer.astype(np.float32) * wk[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def to_png16(d: np.ndarray) -> np.ndarray:
    return (np.clip(d, 0, 1) * 65535).astype(np.uint16)
