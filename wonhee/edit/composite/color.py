"""Colour helpers shared by the photobash stages: BGR <-> OKLab, linear light, masked statistics, estimators.

Images in this package are float32 BGR in 0..1 (OpenCV order, so cv2 calls need no conversion); OKLab comes from the
art library (`art.features.to_oklab`), the one conversion the repo already trusts.
"""
from __future__ import annotations

import cv2
import numpy as np

from wonhee.art.features import from_oklab, to_oklab

EPS = 1e-6


def to_float(im: np.ndarray) -> np.ndarray:
    """uint8 or float BGR -> float32 0..1 BGR (alpha dropped)."""
    im = im[..., :3]
    return im.astype(np.float32) / 255.0 if im.dtype == np.uint8 else im.astype(np.float32)


def to_u8(im: np.ndarray) -> np.ndarray:
    return np.clip(im * 255.0 + 0.5, 0, 255).astype(np.uint8)


def lab(bgr: np.ndarray) -> np.ndarray:
    """float BGR 0..1 -> OKLab (L, a, b)."""
    return to_oklab(bgr[..., ::-1])


def bgr(lab_: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(from_oklab(lab_)[..., ::-1])


def lin(bgr_: np.ndarray) -> np.ndarray:
    c = np.clip(bgr_, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb(lin_: np.ndarray) -> np.ndarray:
    c = np.clip(lin_, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def luma(bgr_: np.ndarray) -> np.ndarray:
    return (0.0722 * bgr_[..., 0] + 0.7152 * bgr_[..., 1] + 0.2126 * bgr_[..., 2]).astype(np.float32)


def wstats(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and std per channel of x (H,W,C) under weights w (H,W)."""
    s = float(w.sum())
    if s < EPS:
        return np.zeros(x.shape[-1], np.float32), np.zeros(x.shape[-1], np.float32)
    m = (x * w[..., None]).reshape(-1, x.shape[-1]).sum(0) / s
    v = (((x - m) ** 2) * w[..., None]).reshape(-1, x.shape[-1]).sum(0) / s
    return m.astype(np.float32), np.sqrt(np.maximum(v, 0)).astype(np.float32)


def illuminant(bgr_: np.ndarray, w: np.ndarray, p: float = 6.0) -> np.ndarray:
    """Shades-of-grey illuminant estimate (Finlayson & Trezzi 2004) in linear light under weights w: the Minkowski
    p-mean per channel, scaled to unit mean. p=6 sits between grey-world (p=1) and max-RGB (p=inf) and is the
    usual best single setting. Returned in BGR order."""
    L = lin(bgr_)
    s = float(w.sum())
    if s < EPS:
        return np.ones(3, np.float32)
    e = ((L ** p) * w[..., None]).reshape(-1, 3).sum(0) / s
    e = np.maximum(e, EPS) ** (1 / p)
    return (e / e.mean()).astype(np.float32)


def illuminant_edge(bgr_: np.ndarray, w: np.ndarray, p: float = 1.0, sigma: float = 1.5) -> np.ndarray:
    """Grey-edge illuminant estimate (van de Weijer et al. 2007): the Minkowski p-mean of each channel's gradient
    magnitude in linear light, unit mean, BGR. Big smooth areas (sky, a painted wall) have no edges and so do not
    vote, which is where shades-of-grey goes wrong on a landscape plate. The strongest 3% of edges are left out
    too: on a landscape they are the horizon, one sky-to-ground edge that would otherwise outvote the texture."""
    L = cv2.GaussianBlur(lin(bgr_), (0, 0), sigma)
    m = w > 0.5
    if m.sum() < 100:
        return np.ones(3, np.float32)
    mags = []
    for c in range(3):
        gx = cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1)
        mags.append(np.hypot(gx, gy))
    tot = mags[0] + mags[1] + mags[2]
    keep = m & (tot <= np.percentile(tot[m], 97))
    if keep.sum() < 50:
        keep = m
    e = np.array([(mg[keep] ** p).mean() ** (1 / p) for mg in mags], np.float32)
    e = np.maximum(e, EPS)
    return (e / e.mean()).astype(np.float32)


def local_mean(x: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: the w-weighted Gaussian mean of x around every pixel (fills holes in w smoothly)."""
    num = cv2.GaussianBlur(x * (w[..., None] if x.ndim == 3 else w), (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den[..., None] if x.ndim == 3 else den, EPS)


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(gray: np.ndarray, w: np.ndarray) -> float | None:
    """Noise standard deviation (in 0..255 units) of a grey image inside weights w, None if too few pixels.

    Immerkaer's operator (a Laplacian difference that cancels smooth shading; sum of squares 36), read only on the
    flattest half of the pixels (Sobel magnitude below its median) so texture and edges do not count as grain, and
    with a median instead of a mean so the leftover texture does not dominate."""
    g = gray.astype(np.float32) * 255.0
    r = np.abs(cv2.filter2D(g, -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    m = w > 0.5
    if m.sum() < 400:
        return None
    flat = m & (mag <= np.median(mag[m]))
    if flat.sum() < 200:
        return None
    return float(1.4826 * np.median(r[flat]) / 6.0)


def blur_sigma(gray: np.ndarray, w: np.ndarray, s0: float = 1.0) -> float | None:
    """Defocus estimate in px (Gaussian sigma) inside weights w, None without enough edges.

    Re-blur ratio (Zhuo & Sim 2011): at an edge blurred by sigma, |grad I| / |grad (I * g_s0)| = sqrt(s^2+s0^2)/s,
    so sigma = s0 / sqrt(R^2 - 1). Read on Canny edges, median over them: robust to a few texture edges."""
    g = gray.astype(np.float32)
    u8 = np.clip(g * 255, 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(u8, (0, 0), 0.8), 30, 90) > 0
    m = edges & (w > 0.5)
    if m.sum() < 60:
        return None
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    b = cv2.GaussianBlur(g, (0, 0), s0)
    bx, by = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    r = np.hypot(gx, gy)[m] / np.maximum(np.hypot(bx, by)[m], 1e-4)
    r = r[r > 1.01]
    if r.size < 30:
        return None
    sig = s0 / np.sqrt(r ** 2 - 1)
    return float(np.clip(np.median(sig), 0.0, 30.0))
