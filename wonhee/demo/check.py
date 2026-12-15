"""Full-frame motion check for a demo render: does the finished video ever stutter?

Two signatures of a bad screen recording, both measured on every frame of the encoded file (never on stills):
- a freeze: a frame identical to the one before while the frames around it are moving (a dropped frame or a stall
  shown on screen);
- a jump: a frame whose change is several times the change of its neighbours during motion (a skipped frame, a
  hitch, a camera snap).
Plus the camera's own path: the largest frame-to-frame acceleration of the global motion, which is what reads as
"jerky" even when no frame is dropped. `wonhee breakdown --full` gives the general ledger; this is the
demo-specific pass/fail.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np


def frames_gray(path, w=320, h=180):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint8)
    return a.reshape(-1, h, w).astype(np.float32)


def check(path, fps: float | None = None) -> dict:
    f = frames_gray(path)
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))          # mean abs change per frame step
    moving = d > 0.15
    freezes, jumps = [], []
    for i in range(2, len(d) - 2):
        around = np.r_[d[i - 2:i], d[i + 1:i + 3]]
        if d[i] < 0.02 and (around > 0.3).all():
            freezes.append(i + 1)
        med = np.median(around)
        if moving[i] and med > 0.15 and d[i] > 4 * med and d[i] > 1.0:
            jumps.append(i + 1)
    # cadence: short runs of identical frames (1-5) between changing ones are a recorder that cannot keep up (the
    # usual screencast delivers ~15 of 60 fps while the cursor glides). Longer holds are deliberate pauses, and a
    # hold next to a tiny change is the slow start or end of an eased move, not a drop: both sides must move.
    changed = d >= 0.02
    idx = np.nonzero(changed)[0]
    held_short = 0
    active = 0
    for a, b in zip(idx, idx[1:]):
        gap = b - a - 1
        if gap <= 5:
            active += gap + 1
            if gap and min(d[a], d[b]) > 0.1:
                held_short += gap
    stutter_share = held_short / active if active else 0.0
    # global motion smoothness: phase-correlation shift between consecutive frames, then its 2nd difference
    shifts = []
    for a, b in zip(f, f[1:]):
        A, B = np.fft.fft2(a), np.fft.fft2(b)
        r = A * np.conj(B)
        r /= np.abs(r) + 1e-9
        c = np.fft.ifft2(r).real
        y, x = np.unravel_index(np.argmax(c), c.shape)
        y = y - c.shape[0] if y > c.shape[0] // 2 else y
        x = x - c.shape[1] if x > c.shape[1] // 2 else x
        shifts.append((x, y))
    s = np.array(shifts, float)
    mag = np.hypot(s[:, 0], s[:, 1]) if len(s) else np.zeros(0)
    for i in range(2, len(mag) - 2):     # a pan that suddenly moves several times further than its neighbours
        around = np.r_[mag[i - 2:i], mag[i + 1:i + 3]]
        if mag[i] >= 3 and mag[i] > 3 * max(np.median(around), 0.5) and i + 1 not in jumps:
            jumps.append(i + 1)
    jumps.sort()
    acc = np.abs(np.diff(s, n=2, axis=0)).max(axis=1) if len(s) > 2 else np.zeros(1)
    return {"frames": int(len(f)), "freezes": freezes, "jumps": jumps, "moving_share": round(float(moving.mean()), 3),
            "pan_jerk_px_p99": round(float(np.percentile(acc, 99)), 2), "pan_jerk_px_max": round(float(acc.max()), 2),
            "stutter_share": round(float(stutter_share), 3),
            "verdict": "ok" if not freezes and not jumps and stutter_share <= 0.1 else "stutter"}


if __name__ == "__main__":
    import sys
    print(json.dumps(check(sys.argv[1]), indent=1))
