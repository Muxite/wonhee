"""Synthetic clips for blur_follow tests: a readable text panel that moves, turns and is partly hidden, and
cartoon faces. Ground truth comes back with the frames so a test can count leaked pixels, not eyeball them."""
from __future__ import annotations

import cv2
import numpy as np

W, H = 640, 360
PANEL = (300, 150)   # panel size in its own px


def _background(w: int, h: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0] = np.linspace(60, 120, w)[None]
    base[..., 1] = np.linspace(90, 50, h)[:, None]
    base[..., 2] = 80
    blobs = cv2.resize(rng.random((h // 24, w // 24)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    base += (blobs[..., None] - 0.5) * 70
    return np.clip(base, 0, 255).astype(np.uint8)


def panel_image(text: str = "PIN 4417 CHAT") -> tuple[np.ndarray, np.ndarray]:
    """(panel BGR, text-only mask) in panel px: white window, title bar, chat lines, the readable text."""
    pw, ph = PANEL
    im = np.full((ph, pw, 3), 245, np.uint8)
    cv2.rectangle(im, (0, 0), (pw, 22), (160, 90, 40), -1)
    for k in range(3):
        cv2.line(im, (12, 100 + k * 14), (pw - 40 - 30 * k, 100 + k * 14), (150, 150, 150), 3)
    tm = np.zeros((ph, pw), np.uint8)
    cv2.putText(im, text, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(tm, text, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 255, 5, cv2.LINE_AA)
    return im, tm


def panel_clip(n: int = 60, text: str = "PIN 4417 CHAT", occlude: bool = True, fps: int = 30):
    """Returns frames, gt (list of dicts: quad (4,2), text (H,W) bool visible text, panel (H,W) bool)."""
    bg = _background(W, H)
    pim, ptm = panel_image(text)
    pw, ph = PANEL
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    frames, gt = [], []
    for i in range(n):
        u = i / max(1, n - 1)
        cx = 150 + 340 * u
        cy = 180 + 40 * np.sin(u * 6.0)
        roll = np.radians(14 * np.sin(u * 4.0))
        yaw = 0.30 * np.sin(u * 5.0 + 0.5)   # perspective squeeze: one side recedes
        s = 0.8 + 0.25 * u
        dst = []
        for (x, y) in src - [pw / 2, ph / 2]:
            z = 1.0 + yaw * (x / (pw / 2)) * 0.5
            xr = (x * np.cos(roll) - y * np.sin(roll)) * s / z
            yr = (x * np.sin(roll) + y * np.cos(roll)) * s / z
            dst.append((cx + xr, cy + yr))
        dst = np.float32(dst)
        Hm = cv2.getPerspectiveTransform(src, dst)
        fr = bg.copy()
        warped = cv2.warpPerspective(pim, Hm, (W, H), flags=cv2.INTER_LINEAR)
        pm = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
        fr[pm] = warped[pm]
        tmask = cv2.warpPerspective(ptm, Hm, (W, H), flags=cv2.INTER_LINEAR) > 40
        occ = np.zeros((H, W), bool)
        if occlude and 0.35 <= u <= 0.75:
            # a hand-sized block sweeps across the panel's right half and hides part of it
            k = (u - 0.35) / 0.4
            ox = int(cx + 140 - 170 * k)
            cv2.rectangle(occ.view(np.uint8), (ox - 40, int(cy) - 70), (ox + 40, int(cy) + 20), 1, -1)
            occ = occ.view(np.uint8) > 0 if occ.dtype != bool else occ
            fr[occ] = (110, 150, 205)
        frames.append(fr)
        gt.append({"quad": dst, "text": tmask & ~occ, "panel": pm})
    return frames, gt


def face_img(size: int, tone=(150, 185, 230)) -> np.ndarray:
    """A cartoon face a detector can lock on: skin oval, hair, eyes with whites, brows, nose, mouth."""
    im = np.full((size, size, 3), 0, np.uint8)
    c = size // 2
    cv2.ellipse(im, (c, c), (int(size * .36), int(size * .46)), 0, 0, 360, tone, -1)
    cv2.ellipse(im, (c, int(c * .62)), (int(size * .37), int(size * .26)), 0, 180, 360, (30, 40, 60), -1)
    for dx in (-1, 1):
        ex = c + dx * int(size * .16)
        ey = int(c * .95)
        cv2.ellipse(im, (ex, ey), (int(size * .08), int(size * .045)), 0, 0, 360, (240, 240, 240), -1)
        cv2.circle(im, (ex, ey), int(size * .035), (40, 30, 20), -1)
        cv2.line(im, (ex - int(size * .09), ey - int(size * .08)), (ex + int(size * .09), ey - int(size * .08)),
                 (30, 40, 60), max(2, size // 40))
    cv2.line(im, (c, int(c * .98)), (c - size // 30, int(c * 1.22)), (110, 140, 185), max(2, size // 40))
    cv2.ellipse(im, (c, int(c * 1.45)), (int(size * .13), int(size * .05)), 0, 0, 180, (60, 60, 150), -1)
    return im


def faces_clip(n: int = 40, fps: int = 30):
    """Three faces drifting at different sizes. gt: per frame a list of (x0, y0, x1, y1, size) per face; the
    first is the largest."""
    bg = _background(W, H, seed=9)
    sizes = (150, 100, 80)
    out, gt = [], []
    for i in range(n):
        u = i / max(1, n - 1)
        fr = bg.copy()
        boxes = []
        for k, (s, x0, y0, dx, dy) in enumerate(zip(sizes, (60, 300, 470), (110, 40, 190), (60, -40, -50), (10, 40, -20))):
            x, y = int(x0 + dx * u), int(y0 + dy * u)
            f = face_img(s)
            m = f.sum(axis=2) > 0
            roi = fr[y:y + s, x:x + s]
            roi[m] = f[m]
            boxes.append((x, y, x + s, y + s, s))
        out.append(fr)
        gt.append(boxes)
    return out, gt


def write_mp4(frames, path, fps: int = 30) -> None:
    import subprocess
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0
