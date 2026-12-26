"""2D tracking on CPU: points (callouts, loupes), planes (screens, walls) and dense flow. OpenCV only.

Taken, not written: pyramidal Lucas-Kanade with a forward-backward check (the opencv samples/python/lk_track.py
pattern), the planar tracker is OpenCV's own sample (vendor/plane_tracker.py, ORB + homography against a reference,
so it re-acquires every frame and does not drift), flow is cv2.DISOpticalFlow. AllTracker (MIT) is the planned
upgrade for both when fingers cover a screen or the camera whips (catalog methods alltracker, alltracker-ransac).
"""
from __future__ import annotations

import cv2
import numpy as np

from wonhee.fx.ease import smooth_path

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FB_MAX = 1.5   # px: a point whose backward track lands further than this from its start is lost


def _grey(f: np.ndarray) -> np.ndarray:
    return f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def track_points(frames: list[np.ndarray], points: list[tuple[float, float]], *, start: int = 0,
                 sigma: float = 1.5) -> list[list[tuple[float, float] | None]]:
    """Each point (frame `start` px) through every frame, forward and backward from `start`. A point that fails the
    forward-backward check is re-seeded from its neighbourhood's median motion, so one bad frame does not lose it.
    Returns per frame a list of (x, y); None only if every point is lost on frame 0's side. Smoothed by `sigma`."""
    n = len(frames)
    greys = [_grey(f) for f in frames]
    pts: list[np.ndarray | None] = [None] * n
    pts[start] = np.float32(points).reshape(-1, 1, 2)

    def step(a: int, b: int) -> None:
        p0 = pts[a]
        p1, st, _ = cv2.calcOpticalFlowPyrLK(greys[a], greys[b], p0, None, **LK)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(greys[b], greys[a], p1, None, **LK)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < FB_MAX)
        if ok.any():
            d = np.median((p1 - p0).reshape(-1, 2)[ok], axis=0)
            p1 = np.where(ok[:, None, None], p1, p0 + d.reshape(1, 1, 2))
        else:
            p1 = p0.copy()
        pts[b] = p1.astype(np.float32)

    for i in range(start, n - 1):
        step(i, i + 1)
    for i in range(start, 0, -1):
        step(i, i - 1)
    k = len(points)
    xs = [[float(pts[f][j, 0, 0]) for f in range(n)] for j in range(k)]
    ys = [[float(pts[f][j, 0, 1]) for f in range(n)] for j in range(k)]
    xs = [smooth_path(x, sigma) for x in xs]
    ys = [smooth_path(y, sigma) for y in ys]
    return [[(xs[j][f], ys[j][f]) for j in range(k)] for f in range(n)]


def track_box(frames: list[np.ndarray], box: tuple[float, float, float, float], *, start: int = 0,
              grid: int = 4, sigma: float = 1.5) -> list[tuple[float, float]]:
    """Centre of a box through the clip, from a grid of features inside it (more robust than one point)."""
    x0, y0, x1, y1 = box
    g = _grey(frames[start])
    mask = np.zeros_like(g)
    mask[int(y0):int(y1), int(x0):int(x1)] = 255
    feats = cv2.goodFeaturesToTrack(g, 40, 0.01, max(3, int(min(x1 - x0, y1 - y0) / 8)), mask=mask)
    seeds = [tuple(p) for p in feats.reshape(-1, 2)] if feats is not None else []
    if len(seeds) < 3:
        seeds = [(x0 + (x1 - x0) * (i + 0.5) / grid, y0 + (y1 - y0) * (j + 0.5) / grid)
                 for i in range(grid) for j in range(grid)]
    tr = track_points(frames, seeds, start=start, sigma=0)
    cx0, cy0 = (x0 + x1) / 2, (y0 + y1) / 2
    off = np.median(np.float32(seeds) - np.float32([cx0, cy0]), axis=0)
    cs = [np.median(np.float32(f), axis=0) - off for f in tr]
    xs = smooth_path([float(c[0]) for c in cs], sigma)
    ys = smooth_path([float(c[1]) for c in cs], sigma)
    return list(zip(xs, ys))


def track_plane(frames: list[np.ndarray], quad: list[tuple[float, float]], *, start: int = 0,
                sigma: float = 1.0, conf_out: list[bool] | None = None) -> list[np.ndarray | None]:
    """Four corners (TL, TR, BR, BL px on frame `start`) through the clip as a homography per frame.

    ORB re-acquisition against the reference frame (vendored OpenCV PlaneTracker) where it finds enough matches;
    otherwise the corners ride LK from the previous frame, so a plain screen with few features still tracks.
    Corners are smoothed over time. Returns a (4, 2) float32 per frame, None where it never locked. `conf_out`, if
    given, is filled in place (same length and order as the return) with True where the homography re-acquired the
    plane this frame and False where it only rode LK from the previous frame (a caller that must fail safe treats
    False as low confidence: grow the covered area instead of trusting the tight corners)."""
    from wonhee.fx.vendor.plane_tracker import PlaneTracker

    q0 = np.float32(quad)
    x0, y0 = q0.min(axis=0)
    x1, y1 = q0.max(axis=0)
    pt = PlaneTracker()
    # features on the frame around the screen too: a phone's bezel and hand carry the texture a blank screen lacks
    pad = 0.15 * max(x1 - x0, y1 - y0)
    pt.add_target(frames[start], (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    n = len(frames)
    out: list[np.ndarray | None] = [None] * n
    out[start] = q0
    locked = [False] * n
    locked[start] = True
    lk = track_points(frames, [tuple(p) for p in q0], start=start, sigma=0)
    for i in range(n):
        if i == start:
            continue
        found = pt.track(frames[i]) if len(pt.targets[0].keypoints) >= 10 else []
        if found:
            out[i] = cv2.perspectiveTransform(q0.reshape(1, -1, 2), found[0].H).reshape(4, 2)
            locked[i] = True
        else:
            out[i] = np.float32(lk[i])
            locked[i] = False
    if conf_out is not None:
        conf_out[:] = locked
    if sigma > 0:
        arr = np.stack(out)  # (n, 4, 2)
        for c in range(4):
            for d in range(2):
                arr[:, c, d] = smooth_path(arr[:, c, d].tolist(), sigma)
        out = [arr[i] for i in range(n)]
    return out


def flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dense flow a -> b (H, W, 2) with OpenCV DIS (medium preset)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(_grey(a), _grey(b), None)
