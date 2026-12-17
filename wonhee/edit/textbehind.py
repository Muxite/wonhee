"""Text behind the subject: a title drawn between the background and the person, so the person walks in front of it.

Why it exists: the "put text behind you" look is a three-layer sandwich (footage, text, person). A phone editor does it
by hand with a cutout per clip; here the person mask comes from the CPU u2net model, as in `chroma.py`. Two differences
from the chroma guard: the mask is blended between key frames instead of held (a person moving across a title would
otherwise lag the edge), and the text can start in FRONT of the person and switch behind (`front_until`), which is the
reveal beat of the reference reel. Plain functions on files and arrays; no DB. Spec: docs/DESIGN.md, "Text behind the
subject".
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from wonhee.edit.text import TextSpec, render_layer

PROC_LONG = 640        # the person mask is computed at this long side, then scaled up
MIN_PERSON = 0.02      # mean mask coverage under this (x frame area) means the model found nobody
MIN_OCCLUDED = 0.01    # fraction of the text pixels the person covers, below this the effect does not read


def _smooth(m: np.ndarray, lo: float = 0.25, hi: float = 0.75) -> np.ndarray:
    """Sharpen a soft mask with a smoothstep between lo and hi: the model's halo should not eat the letters."""
    t = np.clip((m - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a * (1 - t) + b * t


def key_masks(src: Path, frames: range, every: int, subject_fn: Callable[[np.ndarray], np.ndarray],
              proc_long: int = PROC_LONG) -> dict[int, np.ndarray]:
    """Person masks (float32, proc size) at every `every`-th frame of `frames`, plus the frame after the last one so
    the tail can be interpolated. Frames outside the range are decoded and skipped."""
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, proc_long / max(w, h))
    pw, ph = max(2, round(w * s)), max(2, round(h * s))
    want = {i for i in frames if (i - frames.start) % every == 0} | {frames.stop - 1}
    out: dict[int, np.ndarray] = {}
    i = 0
    while i <= max(want, default=-1):
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            small = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA) if s < 1 else fr
            out[i] = np.clip(subject_fn(small), 0, 1).astype(np.float32)
        i += 1
    cap.release()
    return out


def bundle_masks(bundle, prompt: str, frames: range, proc_long: int = PROC_LONG) -> dict[int, np.ndarray]:
    """Every frame's matte in `frames` from the clip bundle, at the proc size (exact per frame, no blending)."""
    from wonhee.fx.bundle import frames as grey_frames
    from wonhee.fx.bundle import probe
    w, h, _, _ = probe(bundle.src)
    s = min(1.0, proc_long / max(w, h))
    size = (max(2, round(w * s)), max(2, round(h * s)))
    out: dict[int, np.ndarray] = {}
    for i, m in enumerate(grey_frames(bundle.path("matte", prompt), size, grey=True)):
        if i >= frames.stop:
            break
        if i in frames:
            out[i] = m.astype(np.float32) / 255.0
    return out


def mask_at(keys: dict[int, np.ndarray], i: int) -> np.ndarray | None:
    """The mask for frame i: exact on a key frame, otherwise a linear blend of the two neighbouring key frames."""
    if i in keys:
        return keys[i]
    before = [k for k in keys if k < i]
    after = [k for k in keys if k > i]
    if not before and not after:
        return None
    if not before:
        return keys[min(after)]
    if not after:
        return keys[max(before)]
    a, b = max(before), min(after)
    return _blend(keys[a], keys[b], (i - a) / (b - a))


def text_behind(src: Path, out: Path, spec: TextSpec, *, start: float = 0.0, front_until: float | None = None,
                end: float | None = None, every: int = 3, models_dir: Path | None = None,
                subject_fn: Callable[[np.ndarray], np.ndarray] | None = None, sharpen: bool = True,
                bundle=None, prompt: str = "person") -> dict:
    """Write `src` to `out` (mp4, audio kept) with `spec` drawn behind the person from `start` to `end` seconds.

    From `start` to `front_until` the text is drawn over the person (the setup beat); from `front_until` it goes
    behind. `front_until=None` (or <= start) means behind from the first frame. Returns a report with the flags a
    reviewer should see. `bundle` (a wonhee.fx.bundle.Bundle) supplies the person matte for every frame instead of
    running the CPU model on key frames: the shared primitive the other techniques read (wonhee/fx)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"cannot read video {src}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total <= 0:
        raise ValueError(f"no frames in {src}")
    if every < 1:
        raise ValueError("every must be at least 1")
    f0 = max(0, round(start * fps))
    f1 = total if end is None else min(total, round(end * fps))
    fb = f0 if front_until is None or front_until <= start else min(f1, round(front_until * fps))
    if f1 <= f0:
        raise ValueError(f"empty window: start {start}s, end {end}s on a {total / fps:.1f}s clip")
    behind = range(fb, f1)
    if not len(behind):
        keys: dict[int, np.ndarray] = {}
    elif bundle is not None:
        keys = bundle_masks(bundle, prompt, behind)
    else:
        if subject_fn is None:
            if models_dir is None:
                raise ValueError("text_behind needs models_dir (or a subject_fn, or a bundle)")
            from wonhee.edit import mask as mk
            subject_fn = lambda im: mk.subject(im, models_dir, "person", 0.004)  # noqa: E731
        keys = key_masks(src, behind, every, subject_fn)

    layer = np.asarray(render_layer(spec, (w, h)), np.float32) / 255.0      # RGBA
    a_text = layer[..., 3]
    rgb_text = layer[..., :3][..., ::-1].copy()                            # to BGR
    text_px = float(a_text.sum())

    cap = cv2.VideoCapture(str(src))
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", f"{fps:.4f}", "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
         "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
         str(out)], stdin=subprocess.PIPE)
    person, covered, n_behind = 0.0, 0.0, 0
    try:
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if f0 <= i < f1:
                if i < fb:
                    a = a_text
                else:
                    m = mask_at(keys, i)
                    M = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) if m.shape[:2] != (h, w) else m
                    if sharpen:
                        M = _smooth(M)
                    a = a_text * (1 - M)
                    person += float(M.mean())
                    covered += float((a_text * M).sum()) / max(text_px, 1e-6)
                    n_behind += 1
                fr = (fr.astype(np.float32) * (1 - a[..., None]) + rgb_text * 255.0 * a[..., None]).astype(np.uint8)
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())
            i += 1
    finally:
        cap.release()
        enc.stdin.close()
        rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out}")
    rep = {"frames": total, "fps": round(fps, 3), "size": [w, h], "window_frames": [f0, f1],
           "front_frames": max(0, fb - f0), "behind_frames": n_behind, "key_masks": len(keys),
           "person_coverage": round(person / n_behind, 4) if n_behind else None,
           "text_occluded": round(covered / n_behind, 4) if n_behind else None, "flags": []}
    if n_behind:
        if rep["person_coverage"] < MIN_PERSON:
            rep["flags"].append("PERSON_NOT_FOUND")
        elif rep["text_occluded"] < MIN_OCCLUDED:
            rep["flags"].append("TEXT_NOT_OCCLUDED")
    return rep
