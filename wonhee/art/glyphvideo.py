"""glyphvideo: run the glyph grid (glyphkit) over every frame of a video.

    uv run python -m wonhee.art.glyphvideo in.mp4 out.mp4 [--palette hue:18:dark:analogous] [--width 816]
        [--params '{"trail_len":0.25}'] [--fps 30] [--seed 0]

Why a separate runner: the art library renders stills. Glyph choice depends only on a cell's position and the seed, so
frames do not shimmer. Audio is copied from the input. Plain CPU, about 25-40 ms per 816x453 frame."""
from __future__ import annotations

import argparse
import json
import subprocess

import cv2
import numpy as np

from . import features as F
from . import glyphkit as gk
from .compose import _palette as resolve_palette


def run(src: str, dst: str, *, palette="ember", width: int = 816, fps: float | None = None, seed: int = 0,
        params: dict | None = None) -> int:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {src}")
    sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rate = fps or cap.get(cv2.CAP_PROP_FPS) or 30
    W = width - width % 2
    H = int(round(W * sh / sw)); H -= H % 2
    pal = resolve_palette(palette)
    p = dict(params or {})
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{rate}", "-i", "-",
         "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "copy",
         "-shortest", dst], stdin=subprocess.PIPE)
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = F.fit_cover(bgr[..., ::-1].astype(np.float32) / 255, (W, H), "center")
        out = gk.render(rgb, (W, H), pal, seed=seed, **p)
        enc.stdin.write((out * 255 + 0.5).astype(np.uint8).tobytes())
        n += 1
    enc.stdin.close()
    enc.wait()
    cap.release()
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wonhee.art.glyphvideo")
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--palette", default="ember"); ap.add_argument("--width", type=int, default=816)
    ap.add_argument("--fps", type=float); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="{}", help="glyphkit.render keyword arguments as JSON (cell, floor, gamma, block, trail_*, tint, glow, gain)")
    a = ap.parse_args(argv)
    n = run(a.src, a.dst, palette=a.palette, width=a.width, fps=a.fps, seed=a.seed, params=json.loads(a.params))
    print(f"{n} frames -> {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
