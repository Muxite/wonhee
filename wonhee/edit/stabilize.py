"""Steady a shaky handheld clip with ffmpeg's vidstab (two passes), keep the intended pan, leave no black edges.

Why here: `stabilize_shot` in the fx catalog (and `clone_twin`, `title_on_wall` behind it) needs a camera path that is
smooth but still goes where the shooter went. vidstab estimates per-frame shifts, low-passes the path over a window
and re-draws each frame; a window of about half a second removes hand shake and passes a pan. Black borders are
avoided with vidstab's own static optimal zoom, whose size we read back from its log; if that crop is more than
`max_crop` of the width the window is shortened until it fits (a shorter window follows the hand more, zooms less).
Plain functions on files; no DB. `shake_score` is the measuring half, also used by the tests.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

MEASURE_LONG = 480      # frames are measured at this width: shifts of a fraction of a pixel still show up
WINDOW = 15             # frames: the path is split into shake (above ~2 Hz at 30 fps) and intent by this window
BLACK_LUMA = 12.0       # an edge line darker than this on average is a black border


class StabilizeError(RuntimeError):
    pass


def _fps(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "default=nw=1:nk=1", str(src)], capture_output=True, text=True)
    num, _, den = r.stdout.strip().rstrip(",").partition("/")
    return float(num) / float(den or 1) if num and float(den or 1) else 30.0


def _has_audio(src: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of",
                        "default=nw=1:nk=1", str(src)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def _grey_frames(path: Path, width: int = MEASURE_LONG):
    from wonhee.fx.bundle import frames, probe
    w, h, _, _ = probe(path)
    size = (width, max(2, round(h * width / w) // 2 * 2)) if w > width else None
    yield from frames(path, size, grey=True)


def camera_path(path: Path) -> np.ndarray:
    """(n, 2) cumulative camera shift in measured pixels, from phase correlation of consecutive frames."""
    pos, prev, win = [np.zeros(2)], None, None
    for g in _grey_frames(Path(path)):
        g = g.astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
            pos.append(pos[-1] + (dx, dy))
        prev = g
    return np.array(pos)


def shake_score(path: Path) -> dict:
    """Shake = RMS (px, at MEASURE_LONG wide) of the camera path minus its own moving average: the part a hand does,
    not a pan. pan_speed = px per frame of a straight-line fit to the path (the intended move)."""
    p = camera_path(path)
    n = len(p)
    k = min(WINDOW, max(3, n // 4 * 2 - 1)) | 1
    pad = np.pad(p, ((k // 2, k // 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode="valid") for i in range(2)], axis=1)
    inner = slice(k // 2, n - k // 2)      # ends of a moving average are biased: judge the middle
    resid = (p - smooth)[inner]
    t = np.arange(n)
    slope = np.array([np.polyfit(t, p[:, i], 1)[0] for i in range(2)])
    return {"shake_px": float(np.sqrt((resid ** 2).sum(axis=1).mean())), "pan_px_per_frame": float(np.hypot(*slope)),
            "frames": n}


def black_edge_frames(path: Path, every: int = 1) -> int:
    """Frames whose outer 2 px on any side average darker than BLACK_LUMA."""
    bad = 0
    for i, g in enumerate(_grey_frames(Path(path), width=960)):
        if i % every:
            continue
        edges = (g[:2].mean(), g[-2:].mean(), g[:, :2].mean(), g[:, -2:].mean())
        bad += int(min(edges) < BLACK_LUMA)
    return bad


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise StabilizeError(f"ffmpeg failed: {r.stderr[-600:]}")
    return r.stderr


def smoothing_frames(strength: float, fps: float) -> int:
    """strength 0..1 -> vidstab's smoothing window (frames each side): 0.1 s at 0, 0.9 s at 1."""
    return max(1, round(fps * (0.1 + 0.8 * min(1.0, max(0.0, strength)))))


def stabilize(src: Path, dst: Path, *, strength: float = 0.6, max_crop: float = 0.10, shakiness: int = 10,
              keep_audio: bool = True) -> dict:
    """Write a steadied copy of `src` to `dst`; return {strength, smoothing, zoom_pct, crop_frac, retries, ...}.
    Audio is stream-copied (same bytes, same length). Raises StabilizeError if no window fits `max_crop`."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fps = _fps(src)
    sm = smoothing_frames(strength, fps)
    retries = 0
    with tempfile.TemporaryDirectory(prefix="wonhee-vidstab-") as tmp:
        trf = Path(tmp) / "t.trf"
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-vf",
              f"vidstabdetect=shakiness={int(shakiness)}:accuracy=15:stepsize=2:result={trf}", "-f", "null", "-"])
        while True:
            vf = f"vidstabtransform=input={trf}:smoothing={sm}:optzoom=1:interpol=bicubic"
            log = _run(["ffmpeg", "-v", "verbose", "-y", "-i", str(src), "-vf", vf, "-f", "null", "-"])
            m = re.search(r"Final zoom:\s*([-\d.]+)", log)
            zoom = float(m.group(1)) if m else 0.0
            crop = 1 - 1 / (1 + max(0.0, zoom) / 100)
            if crop <= max_crop:
                break
            if sm <= 2:
                raise StabilizeError(f"even the shortest window crops {crop:.0%} of the width (limit {max_crop:.0%}): "
                                     "the shake is bigger than a crop can hide")
            sm, retries = max(2, sm * 2 // 3), retries + 1
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf,
               "-map", "0:v:0", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p"]
        if keep_audio and _has_audio(src):
            cmd += ["-map", "0:a:0", "-c:a", "copy"]
        _run(cmd + [str(dst)])
    return {"strength": strength, "smoothing": sm, "zoom_pct": zoom, "crop_frac": crop, "retries": retries}
