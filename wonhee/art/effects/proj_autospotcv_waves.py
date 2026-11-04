"""proj-autospotcv-waves: compact AutoSpotCV. A handful of identity-cluster blobs in
an embedding space (pooled from the 24 synthetic centres), seen as a few thick wave
lines that rise over each cluster. Two tones only: dim body, bright peaks."""
from __future__ import annotations

import cv2
import numpy as np

from ..registry import effect
from .physics_common import get_points


@effect("proj-autospotcv-waves", family="graph", tags=["embedding", "waves", "clusters", "all-over", "project", "compact"],
        params={"clusters": (6, "cluster blobs"), "lines": (12, "wave lines"), "amp": (1.6, "peak height in line pitches"),
                "width": (13.0, "line width px at 1500 wide"), "sigma": (0.19, "blob radius, fraction of frame height")})
def waves(ctx):
    """data: optional (x, y[, w]) centres in 0..1; they are k-means pooled to `clusters`."""
    W, H = ctx.size
    rng = ctx.rng
    s = W / 1500.0
    k = int(ctx.p("clusters"))
    xs, ys, _ = get_points(ctx, 24, rng, signed=False, margin=-0.02)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    cv2.setRNGSeed(int(ctx.seed))
    _, _, cen = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    sig = float(ctx.p("sigma")) * H
    f = np.zeros((H, W), np.float32)
    for cx, cy in cen:
        sg = sig * rng.uniform(0.85, 1.2)
        f = np.maximum(f, np.exp(-((X - cx * W) ** 2 + (Y - cy * H) ** 2) / (2 * sg ** 2)))
    P = ctx.palette
    n = int(ctx.p("lines"))
    pitch = H / n
    amp = float(ctx.p("amp")) * pitch
    ss = 2
    canvas = np.asarray(P.canvas, np.float32)
    big = np.empty((H * ss, W * ss, 3), np.float32)
    big[:] = canvas
    ramp = P.ramp(256, ("edge", "structure", "accent"))
    dim, bright = ramp[int(0.34 * 255)], ramp[int(0.92 * 255)]
    fill = canvas * 0.85 + np.asarray(ramp[int(0.10 * 255)], np.float32) * 0.15
    xx = np.arange(0, W, 4)
    lw = max(2, int(round(float(ctx.p("width")) * s * ss)))
    for i in range(n + 3):
        y0 = (i + 0.4) * pitch
        row = int(np.clip(y0, 0, H - 1))
        tv = f[row, xx]
        y = y0 - amp * tv
        p = np.stack([xx * ss, y * ss], 1)
        poly = np.concatenate([p, [[W * ss, (H + 3 * pitch) * ss], [0, (H + 3 * pitch) * ss]]]).astype(np.int32)
        cv2.fillPoly(big, [poly], [float(c) for c in fill])
        for j in range(len(xx) - 1):
            t = 1.0 if tv[j] > 0.45 else 0.0
            col = np.asarray(dim) * (1 - t) + np.asarray(bright) * t
            cv2.line(big, tuple(int(v) for v in p[j]), tuple(int(v) for v in p[j + 1]), [float(c) for c in col], lw, cv2.LINE_AA)
    out = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0, 1).astype(np.float32)
