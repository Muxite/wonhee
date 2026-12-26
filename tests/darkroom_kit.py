"""Small made-up photos for the darkroom tests. Nothing here is a real photo: this repo is public."""
from __future__ import annotations

import numpy as np
from PIL import Image


def picture(w: int = 144, h: int = 96, seed: int = 0) -> np.ndarray:
    """A smooth colour gradient with a few soft blobs: no JPEG blocking, so a neutral edit can be compared to it."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.stack([40 + 170 * x / w, 60 + 120 * y / h, 200 - 120 * x / w], -1)
    rng = np.random.default_rng(seed)
    for _ in range(4):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, 24)
        a += 40 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))[..., None] * rng.uniform(-1, 1, 3)
    return np.clip(a, 0, 255).astype(np.uint8)


def jpeg(path, w: int = 144, h: int = 96, seed: int = 0):
    Image.fromarray(picture(w, h, seed)).save(path, quality=95, subsampling=0)
    return path


def raw_stub(path, seed: int = 0):
    """A file the engine treats as a camera raw. The bytes are not a raw; tests patch the developer (see `fake_dt`)."""
    path.write_bytes(b"ARW-STUB" + bytes([seed]) * 2048)
    return path


def textured_jpeg(path, w: int = 400, h: int = 300, seed: int = 0):
    """A photo with real fine detail (unlike `jpeg()`'s smooth gradient): `check.check` reads an unedited, very
    low-detail frame as if its detail had been smoothed away (see docs/specs/2026-12-26-darkroom-design.md › Drift
    and `test_check_false_positive_on_a_very_smooth_unedited_frame`), so tests of `check` on a clean edit need this."""
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path, quality=95)
    return path


def developed(w: int = 144, h: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """What darktable would hand back: linear float16, `plain` and a slightly smoother `clean`."""
    lin = (picture(w, h).astype(np.float32) / 255) ** 2.2 * 0.8
    return lin.astype(np.float16), (lin * 0.99).astype(np.float16)
