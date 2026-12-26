"""Hook and clarity techniques built on the clip bundle: each reads primitives (matte, face, words, tracks) instead of
computing its own, and each returns a report with deterministic checks.

    text_behind     title between the background and the subject; occluder mattes (a hand, a mug) held out above it;
                    drawn over the subject until `front_until`, then behind (the reveal)
    freeze_cutout   hold a frame, dim the rest, outline the subject and name them (the introduce-a-person hook)
    spotlight       dim and/or desaturate everything but the subject (selective desaturation is dim=0, desat=1)
    loupe           a magnified circle of a tracked spot, beside it or over it
    callout         dot + line + label parented to a tracked box or the face
    punch_in        eased zoom on emphasis words (or hard alternating zoom across jump cuts), never cropping the face
    vertical_reframe  landscape to a 9:16 window that follows a face, box or prompt, holds when it is lost, resets on cuts
    screen_insert   a picture or clip corner-pinned onto a tracked phone/monitor, fingers kept on top
    stabilize_shot  remove hand shake, keep the intended pan, no black edges (engine: edit/stabilize.py)
    blur_follow     blur/pixelate/solid cover that follows a tracked box, a bundle-matte prompt or faces; fails
                    safe (covers more, not less, when tracking is unsure) and reports low-confidence ranges

Selective on purpose (Muk, 2026-12-17): these serve a hook or make a point clearer. Polish-only looks live in vfx.py.
Frames stream (decode -> process -> encode) so a 1080x1920 clip never sits in RAM whole; only tracking keeps a list,
at `TRACK_LONG` px. All checks are numbers, no viewer: see each function's `checks`.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np

from wonhee.edit.text import TextSpec, render_layer
from wonhee.fx import ops
from wonhee.fx.bundle import Bundle, frames, probe
from wonhee.fx.ease import ease, smooth_path

TRACK_LONG = 960
MIN_SUBJECT = 0.02     # mean matte coverage under this: nobody was found
MIN_OCCLUDED = 0.01    # share of title pixels the subject covers, under this the effect does not read


class FxError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ plumbing

@dataclass
class Clip:
    src: Path
    w: int
    h: int
    fps: float
    n: int

    def frame_at(self, t: float) -> int:
        return max(0, min(self.n - 1 if self.n else 0, round(t * self.fps)))


def clip(src: Path) -> Clip:
    w, h, fps, n = probe(Path(src))
    return Clip(Path(src), w, h, fps, n)


class Writer:
    """BGR uint8 frames -> h264 mp4; audio copied from `audio_src` (or built by `audio_filter` on input 1)."""

    def __init__(self, dst: Path, size: tuple[int, int], fps: float, audio_src: Path | None = None,
                 audio_filter: str | None = None):
        w, h = size
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps:.6f}", "-i", "-"]
        if audio_src is not None and _has_audio(audio_src):
            cmd += ["-i", str(audio_src)]
            if audio_filter:
                cmd += ["-filter_complex", audio_filter, "-map", "0:v", "-map", "[aout]"]
            else:
                cmd += ["-map", "0:v", "-map", "1:a", "-shortest"]
            cmd += ["-c:a", "aac", "-b:a", "160k"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", str(dst)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.count = 0

    def write(self, f: np.ndarray) -> None:
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
        self.p.stdin.write(np.ascontiguousarray(f).tobytes())
        self.count += 1

    def close(self) -> None:
        self.p.stdin.close()
        err = self.p.stderr.read().decode(errors="replace")
        if self.p.wait():
            raise FxError(f"ffmpeg failed: {err[-600:]}")


def _has_audio(p: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of",
                        "csv=p=0", str(p)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def _grey_stream(path: Path | None, size: tuple[int, int]):
    if path is None:
        return iter(())
    return (f.astype(np.float32) / 255.0 for f in frames(path, size, grey=True))


def _hold_last(it):
    """A matte stream that repeats its last frame if it runs out before the picture does (one-frame rounding)."""
    last = None
    for x in it:
        last = x
        yield x
    while True:
        yield last


def _matte_path(b: Bundle | None, prompt: str | None) -> Path | None:
    if b is None or not prompt:
        return None
    return b.path("matte", prompt) if b.entry("matte", prompt) else None


def _need_matte(b: Bundle | None, prompt: str) -> Path:
    if b is None:
        raise FxError("this technique needs a clip bundle with a matte: `wonhee bundle <clip> --need matte`")
    return b.path("matte", prompt)


def _text(spec: TextSpec, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    lay = np.asarray(render_layer(spec, size), np.float32) / 255.0
    return lay[..., :3][..., ::-1].copy(), lay[..., 3].copy()


def _window(c: Clip, start: float, end: float | None) -> tuple[int, int]:
    f0 = c.frame_at(start)
    f1 = c.n if end is None else min(c.n, max(f0 + 1, round(end * c.fps)))
    if f1 <= f0:
        raise FxError(f"empty window {start}-{end} s on a {c.n / c.fps:.2f} s clip")
    return f0, f1


def _bbox(m: np.ndarray, thr: float = 0.5) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(m > thr)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _check(name: str, ok: bool, detail: str, warn_only: bool = False) -> dict:
    return {"check": name, "result": "pass" if ok else ("warn" if warn_only else "fail"), "detail": detail}


def _track_frames(c: Clip, f0: int, f1: int) -> tuple[list[np.ndarray], float]:
    """Frames f0..f1 at TRACK_LONG for tracking, and the scale from source px to track px."""
    s = min(1.0, TRACK_LONG / max(c.w, c.h))
    tw, th = max(2, round(c.w * s) // 2 * 2), max(2, round(c.h * s) // 2 * 2)
    out = [f for i, f in enumerate(frames(c.src, (tw, th))) if f0 <= i < f1]
    if not out:
        raise FxError("no frames in the window")
    return out, tw / c.w


def faces_per_frame(b: Bundle | None, c: Clip) -> list[tuple[float, float, float, float] | None]:
    """Face box per frame from the bundle's face samples (linear between samples, None away from any sample)."""
    if b is None or not b.entry("face"):
        return [None] * c.n
    d = b.json("face")
    fw, fh = d["size"]
    sx, sy = c.w / fw, c.h / fh
    samples = [(f["t"], [f["box"][0] * sx, f["box"][1] * sy, f["box"][2] * sx, f["box"][3] * sy]) for f in d["faces"]]
    if not samples:
        return [None] * c.n
    ts = np.array([t for t, _ in samples])
    gap = 1.5 / d.get("fps", 5.0)
    out = []
    for i in range(c.n):
        t = i / c.fps
        j = int(np.searchsorted(ts, t))
        lo, hi = max(0, j - 1), min(len(ts) - 1, j)
        if min(abs(ts[lo] - t), abs(ts[hi] - t)) > gap:
            out.append(None)
            continue
        if lo == hi or ts[hi] == ts[lo]:
            out.append(tuple(samples[lo][1]))
            continue
        k = (t - ts[lo]) / (ts[hi] - ts[lo])
        out.append(tuple(a + (bb - a) * k for a, bb in zip(samples[lo][1], samples[hi][1])))
    return out


# ------------------------------------------------------------------------------------------------ text behind

def text_behind(src: Path, dst: Path, spec: TextSpec, b: Bundle, *, subject: str = "person",
                occluders: tuple[str, ...] = (), start: float = 0.0, front_until: float | None = None,
                end: float | None = None, sharpen: bool = True, choke: float = 0.0) -> dict:
    """`spec` drawn behind the subject matte from `start` to `end`, over it until `front_until` (the reveal), with
    every occluder matte (e.g. "hand") always above the title. Checks: title pixels are hidden only where a matte is
    over 0.5 (no letters erased in open background) and none show on the subject (no halo)."""
    c = clip(src)
    f0, f1 = _window(c, start, end)
    fb = f0 if front_until is None or front_until <= start else min(f1, c.frame_at(front_until))
    size = (c.w, c.h)
    t_rgb, a_text = _text(spec, size)
    text_px = max(float(a_text.sum()), 1e-6)
    subj = _hold_last(_grey_stream(_need_matte(b, subject), size))
    occ = [_hold_last(_grey_stream(_need_matte(b, o), size)) for o in occluders]
    wr = Writer(dst, size, c.fps, src)
    cov, covered, wrong, shown, nb = 0.0, 0.0, 0.0, 0.0, 0
    try:
        for i, fr in enumerate(frames(src)):
            m = next(subj)
            os_ = [next(o) for o in occ]
            if not (f0 <= i < f1):
                wr.write(fr)
                continue
            M = ops.harden(m) if sharpen else m
            if choke:
                M = ops.choke(M, choke)
            O = ops.union(*[ops.harden(o) for o in os_]) if os_ else None
            a = a_text if i < fb else a_text * (1 - M)
            if O is not None:
                a = ops.holdout(a, O)
            wr.write(ops.over(t_rgb, a, fr))
            if i >= fb:
                nb += 1
                cover = M if O is None else np.maximum(M, O)
                hidden = a_text - a
                cov += float((m > 0.5).mean())
                covered += float((a_text * M).sum()) / text_px
                wrong += float((hidden * (cover <= 0.5)).sum()) / text_px
                shown += float((a * (cover > 0.5)).sum()) / text_px
    finally:
        wr.close()
    rep = {"technique": "text_behind", "frames": wr.count, "window": [f0, f1], "front_frames": fb - f0,
           "behind_frames": nb, "occluders": list(occluders), "flags": [], "checks": []}
    if nb:
        rep.update({"subject_coverage": round(cov / nb, 4), "text_occluded": round(covered / nb, 4),
                    "hidden_outside_matte": round(wrong / nb, 4), "shown_on_subject": round(shown / nb, 4)})
        rep["checks"] += [
            _check("hidden only under the matte", rep["hidden_outside_matte"] <= 0.02,
                   f"{rep['hidden_outside_matte']:.2%} of title pixels erased where no matte is over 0.5"),
            _check("no halo on the subject", rep["shown_on_subject"] <= 0.01,
                   f"{rep['shown_on_subject']:.2%} of title pixels drawn over the subject")]
        if rep["subject_coverage"] < MIN_SUBJECT:
            rep["flags"].append("PERSON_NOT_FOUND")
        elif rep["text_occluded"] < MIN_OCCLUDED:
            rep["flags"].append("TEXT_NOT_OCCLUDED")
    return rep


# ------------------------------------------------------------------------------------------------ freeze cutout

def _label_spot(box, w: int, h: int, width_frac: float) -> tuple[float, float]:
    """Label centre on the emptier side of the subject, near its top third, inside the frame."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2 / w
    x = (x1 / w + 1) / 2 if cx < 0.5 else x0 / w / 2
    x = min(1 - width_frac / 2 - 0.02, max(width_frac / 2 + 0.02, x))
    y = min(0.7, max(0.2, (y0 + 0.3 * (y1 - y0)) / h))
    return x, y


def freeze_cutout(src: Path, dst: Path, b: Bundle, *, at: float, hold: float = 1.6, label: str = "",
                  subject: str = "person", dim: float = 0.55, desat: float = 0.85, outline_frac: float = 0.006,
                  outline_colour: str = "#ffffff", pop: float = 0.04, label_preset: str = "sticker",
                  label_size: float = 0.036) -> dict:
    """Play to `at`, hold that frame for `hold` s (background dimmed and greyed, subject cut out with an outline,
    popping up by `pop`, `label` beside them), then play on. Audio gets `hold` s of silence at the same point.
    Checks: the outline lies outside the subject, the label stays off the subject, the subject was found."""
    c = clip(src)
    k = c.frame_at(at)
    size = (c.w, c.h)
    mats = _grey_stream(_need_matte(b, subject), size)
    M = None
    for i, m in enumerate(mats):
        if i == k:
            M = m
            break
    if M is None:
        raise FxError(f"no matte frame at {at} s")
    box = _bbox(M)
    hold_n = max(1, round(hold * c.fps))
    t_at = k / c.fps
    af = (f"[1:a]atrim=0:{t_at:.4f},asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo[a0];"
          f"anullsrc=r=48000:cl=stereo,atrim=0:{hold_n / c.fps:.4f}[s];"
          f"[1:a]atrim=start={t_at:.4f},asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo[a1];"
          f"[a0][s][a1]concat=n=3:v=0:a=1[aout]")
    wr = Writer(dst, size, c.fps, src, af)
    rep = {"technique": "freeze_cutout", "at_frame": k, "hold_frames": hold_n, "flags": [], "checks": []}
    try:
        for i, fr in enumerate(frames(src)):
            wr.write(fr)
            if i != k:
                continue
            F = ops.f32(fr)
            A = ops.harden(M, 0.3, 0.7)
            ring = ops.outline(A, outline_frac)
            grey = F.mean(axis=2, keepdims=True)
            bg = (F * (1 - desat) + grey * desat) * (1 - dim)
            col = np.array(_bgr(outline_colour), np.float32)
            t_rgb = t_a = None
            if label and box is not None:
                lx, ly = _label_spot(box, c.w, c.h, 0.42)
                t_rgb, t_a = _text(TextSpec(content=label, preset=label_preset, size_frac=label_size,  # type: ignore[arg-type]
                                            width_frac=0.42, at=(lx, ly)), size)
                rep["label_on_subject"] = round(float((t_a * (A > 0.5)).sum()) / max(float(t_a.sum()), 1e-6), 4)
            cx, cy = (((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else (c.w / 2, c.h / 2))
            for j in range(hold_n):
                tt = j / max(1, hold_n - 1)
                s = 1 + pop * ease(min(1.0, j / max(1, 0.2 * c.fps)), "out_back")
                Mx = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
                warp = lambda x: cv2.warpAffine(x, Mx, size, flags=cv2.INTER_LINEAR)  # noqa: E731
                out = ops.over(np.broadcast_to(col, F.shape), warp(ring), bg)
                out = ops.over(warp(F), warp(A), out)
                if t_a is not None:
                    out = ops.over(t_rgb, t_a * ease(min(1.0, tt / 0.15), "out"), out)
                wr.write(out)
            rep["outline_inside_subject"] = round(float((ring * (A > 0.5)).sum()) / max(float(ring.sum()), 1e-6), 4)
    finally:
        wr.close()
    rep["frames"] = wr.count
    rep["subject_coverage"] = round(float((M > 0.5).mean()), 4)
    rep["checks"].append(_check("subject found", rep["subject_coverage"] >= MIN_SUBJECT,
                                f"matte covers {rep['subject_coverage']:.1%} of the held frame"))
    rep["checks"].append(_check("outline outside the subject", rep.get("outline_inside_subject", 0) <= 0.02,
                                f"{rep.get('outline_inside_subject', 0):.1%} of the stroke on the subject"))
    if "label_on_subject" in rep:
        rep["checks"].append(_check("label off the subject", rep["label_on_subject"] <= 0.05,
                                    f"{rep['label_on_subject']:.1%} of the label over the subject", warn_only=True))
    if rep["subject_coverage"] < MIN_SUBJECT:
        rep["flags"].append("PERSON_NOT_FOUND")
    return rep


def _bgr(hex_: str) -> tuple[float, float, float]:
    h = hex_.lstrip("#")
    r, g, b_ = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return b_, g, r


# ------------------------------------------------------------------------------------------------ spotlight

def spotlight(src: Path, dst: Path, b: Bundle, *, subject: str = "person", dim: float = 0.6, desat: float = 0.0,
              start: float = 0.0, end: float | None = None, ramp: float = 0.3, feather: float = 0.008) -> dict:
    """Everything but the subject dimmed by `dim` and greyed by `desat`, easing in over `ramp` s and out again.
    Checks: the subject is left as it was; the background really changed."""
    c = clip(src)
    f0, f1 = _window(c, start, end)
    size = (c.w, c.h)
    mats = _hold_last(_grey_stream(_need_matte(b, subject), size))
    rn = max(1, round(ramp * c.fps))
    wr = Writer(dst, size, c.fps, src)
    d_subj, d_bg, n = 0.0, 0.0, 0
    try:
        for i, fr in enumerate(frames(src)):
            m = next(mats)
            if not (f0 <= i < f1):
                wr.write(fr)
                continue
            k = ease(min(1.0, (i - f0 + 1) / rn, (f1 - i) / rn), "in_out")
            F = ops.f32(fr)
            M = ops.feather(ops.choke(m, 0.003), feather)
            g = F.mean(axis=2, keepdims=True)
            bg = (F * (1 - desat) + g * desat) * (1 - dim)
            out = F * (1 - k) + ops.over(F, M, bg) * k
            wr.write(out)
            solid, empty = m > 0.9, m < 0.1
            if solid.any():
                d_subj += float(np.abs(out - F)[solid].mean())
            if empty.any():
                d_bg += float(np.abs(out - F)[empty].mean())
            n += 1
    finally:
        wr.close()
    rep = {"technique": "spotlight", "frames": wr.count, "window": [f0, f1], "flags": [],
           "subject_change": round(d_subj / max(n, 1), 4), "background_change": round(d_bg / max(n, 1), 4)}
    rep["checks"] = [_check("subject untouched", rep["subject_change"] <= 0.03,
                            f"mean |change| {rep['subject_change']:.3f} inside the solid matte"),
                     _check("background changed", rep["background_change"] >= 0.02,
                            f"mean |change| {rep['background_change']:.3f} outside the matte", warn_only=True)]
    return rep


# ------------------------------------------------------------------------------------------------ loupe

def _track_centres(c: Clip, f0: int, f1: int, box: tuple[float, float, float, float], start_frame: int
                   ) -> list[tuple[float, float]]:
    from wonhee.fx.track2d import track_box
    tf, s = _track_frames(c, f0, f1)
    tb = tuple(v * s for v in box)
    cs = track_box(tf, tb, start=start_frame - f0)  # type: ignore[arg-type]
    return [(x / s, y / s) for x, y in cs]


def loupe(src: Path, dst: Path, *, box: tuple[float, float, float, float], start: float = 0.0,
          end: float | None = None, zoom: float = 2.2, radius: float = 0.17, place: str = "beside",
          ring: str = "#ffffff", track: bool = True) -> dict:
    """A circle magnifying the box's centre (tracked from `start`), `zoom` x, `radius` x frame width, placed
    `beside` it (on the emptier side, a line back to the spot) or `over` it. Checks: the loupe stays in frame."""
    c = clip(src)
    f0, f1 = _window(c, start, end)
    centres = _track_centres(c, f0, f1, box, f0) if track else [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)] * (f1 - f0)
    R = max(8, round(radius * c.w))
    r_src = R / zoom
    yy, xx = np.mgrid[-R:R, -R:R]
    disk = np.clip(R - np.hypot(xx + 0.5, yy + 0.5), 0, 1).astype(np.float32)
    col = np.array(_bgr(ring), np.float32)
    wr = Writer(dst, (c.w, c.h), c.fps, src)
    side = -1 if np.mean([x for x, _ in centres]) > c.w / 2 else 1
    out_of, n = 0, 0
    try:
        for i, fr in enumerate(frames(src)):
            if not (f0 <= i < f1):
                wr.write(fr)
                continue
            px, py = centres[i - f0]
            k = ease(min(1.0, (i - f0 + 1) / max(1, 0.2 * c.fps), (f1 - i) / max(1, 0.12 * c.fps)), "out_back")
            F = ops.f32(fr)
            Mx = np.float32([[zoom, 0, R - zoom * px], [0, zoom, R - zoom * py]])
            mag = cv2.warpAffine(F, Mx, (2 * R, 2 * R), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            if place == "over":
                lx, ly = px, py
            else:
                lx, ly = px + side * (R * 1.35 + r_src), py - R * 0.4
            Rm = int(R * 1.11) + 2   # out_back overshoots ~10%: keep room so the pop never clips the frame
            lx = min(c.w - Rm, max(Rm, lx))
            ly = min(c.h - Rm, max(Rm, ly))
            rr = max(2, int(R * k))
            out = (F * 255).astype(np.uint8)
            if place != "over":
                cv2.line(out, (int(px), int(py)), (int(lx), int(ly)), tuple(int(v * 255) for v in col), max(2, R // 30),
                         cv2.LINE_AA)
                cv2.circle(out, (int(px), int(py)), max(3, int(r_src)), tuple(int(v * 255) for v in col),
                           max(2, R // 40), cv2.LINE_AA)
            magk = cv2.resize(mag, (2 * rr, 2 * rr)) if rr != R else mag
            dk = cv2.resize(disk, (2 * rr, 2 * rr)) if rr != R else disk
            x0, y0 = int(lx) - rr, int(ly) - rr
            roi = out[y0:y0 + 2 * rr, x0:x0 + 2 * rr].astype(np.float32) / 255
            if roi.shape[:2] == dk.shape:
                out[y0:y0 + 2 * rr, x0:x0 + 2 * rr] = (ops.over(magk, dk, roi) * 255 + 0.5).astype(np.uint8)
            cv2.circle(out, (int(lx), int(ly)), rr, tuple(int(v * 255) for v in col), max(3, R // 25), cv2.LINE_AA)
            out_of += int(not (0 <= x0 and 0 <= y0 and x0 + 2 * rr <= c.w and y0 + 2 * rr <= c.h))
            n += 1
            wr.write(out)
    finally:
        wr.close()
    return {"technique": "loupe", "frames": wr.count, "window": [f0, f1], "flags": [], "radius_px": R,
            "checks": [_check("loupe in frame", out_of == 0, f"{out_of} of {n} frames clip the circle")]}


# ------------------------------------------------------------------------------------------------ callout

def callout(src: Path, dst: Path, *, label: str, b: Bundle | None = None, box: tuple[float, float, float, float] | None
            = None, start: float = 0.0, end: float | None = None, colour: str = "#ffd60a",
            label_preset: str = "sticker", size_frac: float = 0.034) -> dict:
    """Dot on a tracked target (the box, tracked; or the bundle's face), a line drawn on to a label placed on the
    emptier side. The label is placed once (it must not chase the target) and checked against the target on every
    frame. Checks: the label never covers the target; the dot stays in frame."""
    c = clip(src)
    f0, f1 = _window(c, start, end)
    if box is not None:
        cs = _track_centres(c, f0, f1, box, f0)
        bw, bh = box[2] - box[0], box[3] - box[1]
        boxes = [(x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2) for x, y in cs]
    else:
        fb = faces_per_frame(b, c)[f0:f1]
        if not any(fb):
            raise FxError("callout needs a box, or a bundle with faces (`wonhee bundle <clip> --need face`)")
        first = next(f for f in fb if f)
        fb = [f or first for f in fb]
        xs = smooth_path([(f[0] + f[2]) / 2 for f in fb], 2.0)
        ys = smooth_path([(f[1] + f[3]) / 2 for f in fb], 2.0)
        boxes = [(x - (f[2] - f[0]) / 2, y - (f[3] - f[1]) / 2, x + (f[2] - f[0]) / 2, y + (f[3] - f[1]) / 2)
                 for x, y, f in zip(xs, ys, fb)]
        cs = list(zip(xs, ys))
    tgt = boxes[0]
    lx, ly = _label_spot(tuple(np.mean(np.array(boxes), axis=0)), c.w, c.h, 0.4)
    ly = max(0.16, ly - 0.12)
    t_rgb, t_a = _text(TextSpec(content=label, preset=label_preset, size_frac=size_frac, width_frac=0.4,  # type: ignore[arg-type]
                                at=(lx, ly), colours=None), (c.w, c.h))
    lb = _bbox(t_a, 0.2) or (int(lx * c.w), int(ly * c.h), int(lx * c.w) + 1, int(ly * c.h) + 1)
    col = tuple(int(v * 255) for v in _bgr(colour))
    wr = Writer(dst, (c.w, c.h), c.fps, src)
    over_target, off, n = 0, 0, 0
    try:
        for i, fr in enumerate(frames(src)):
            if not (f0 <= i < f1):
                wr.write(fr)
                continue
            j = i - f0
            px, py = cs[j]
            draw = ease(min(1.0, (j + 1) / max(1, 0.25 * c.fps)), "out")
            fade = ease(min(1.0, max(0.0, (j - 0.15 * c.fps) / max(1, 0.2 * c.fps)), (f1 - i) / max(1, 0.15 * c.fps)),
                        "out")
            ax = lb[0] if px < lb[0] else lb[2] if px > lb[2] else (lb[0] + lb[2]) / 2
            ay = lb[3] if py > lb[3] else lb[1] if py < lb[1] else (lb[1] + lb[3]) / 2
            ex, ey = px + (ax - px) * draw, py + (ay - py) * draw
            out = fr.copy()
            th = max(3, c.w // 220)
            cv2.line(out, (int(px), int(py)), (int(ex), int(ey)), col, th, cv2.LINE_AA)
            rdot = max(5, c.w // 90)
            cv2.circle(out, (int(px), int(py)), int(rdot * (1 + 0.25 * np.sin(j / c.fps * 6))), col, -1, cv2.LINE_AA)
            out = ops.over(t_rgb, t_a * fade, out)
            wr.write(out)
            bx = boxes[j]
            inter = max(0, min(lb[2], bx[2]) - max(lb[0], bx[0])) * max(0, min(lb[3], bx[3]) - max(lb[1], bx[1]))
            over_target += int(inter > 0.1 * max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1])))
            off += int(not (0 <= px < c.w and 0 <= py < c.h))
            n += 1
    finally:
        wr.close()
    return {"technique": "callout", "frames": wr.count, "window": [f0, f1], "label_box": list(lb), "target0": list(tgt),
            "flags": [], "checks": [_check("label off the target", over_target == 0,
                                           f"label covers >10% of the target on {over_target} of {n} frames"),
                                    _check("dot in frame", off == 0, f"{off} of {n} frames lose the dot")]}


# ------------------------------------------------------------------------------------------------ punch-in

def _norm(w: str) -> str:
    return "".join(ch for ch in w.lower() if ch.isalnum() or ch == "'")


def emphasis_hits(words: list[dict], emphasis: list[str], hold: float = 0.35) -> list[tuple[float, float]]:
    """(start, end) of each spoken word that matches an emphasis word (case and punctuation ignored)."""
    want = {_norm(e) for e in emphasis}
    return [(w["start"], w["end"] + hold) for w in words if _norm(w["text"]) in want]


def punch_plan(n: int, fps: float, size: tuple[int, int], *, hits: list[tuple[float, float]] = (),
               cuts: list[float] = (), faces: list | None = None, zoom: float = 1.15, ease_s: float = 0.14,
               curve: str = "out_expo", margin: float = 0.06) -> list[tuple[float, float, float]]:
    """Per frame (scale, cx, cy): eased punch-ins over `hits`, or a hard alternating zoom across jump `cuts`
    (segment 0 wide, 1 tight, ...). Centred on the face when known; the crop is clamped inside the frame and its
    scale lowered until the face (plus `margin`) fits, so a punch-in never cuts the face."""
    w, h = size
    faces = faces or [None] * n
    ek = max(1.0, ease_s * fps)
    out = []
    cut_frames = sorted(round(t * fps) for t in cuts)
    fx = smooth_path([None if f is None else (f[0] + f[2]) / 2 for f in faces] + [None], 3.0)[:n] if any(faces) else None
    fy = smooth_path([None if f is None else (f[1] + f[3]) / 2 for f in faces] + [None], 3.0)[:n] if any(faces) else None
    for i in range(n):
        t = i / fps
        s = 1.0
        if cut_frames:
            seg = sum(1 for cf in cut_frames if cf <= i)
            s = zoom if seg % 2 else 1.0
        for a, bnd in hits:
            if a - ek / fps <= t <= bnd + ek / fps:
                k_in = ease((t - a) * fps / ek + 1, curve) if t < a else 1.0
                k_out = 1 - ease((t - bnd) * fps / ek, "in_out") if t > bnd else 1.0
                s = max(s, 1 + (zoom - 1) * min(k_in, k_out))
        cx, cy = (fx[i], fy[i]) if fx is not None else (w / 2, h / 2)
        f = faces[i]
        if f is not None:
            fw, fh = (f[2] - f[0]) * (1 + 2 * margin), (f[3] - f[1]) * (1 + 2 * margin)
            s = min(s, max(1.0, min(w / max(fw, 1), h / max(fh, 1))))
        cw, ch = w / s, h / s
        cx = min(w - cw / 2, max(cw / 2, cx))
        cy = min(h - ch / 2, max(ch / 2, cy))
        if f is not None:  # slide the window to hold the face when the centre clamp pushed it off
            cx = min(max(cx, f[2] - cw / 2), f[0] + cw / 2) if f[2] - f[0] <= cw else cx
            cy = min(max(cy, f[3] - ch / 2), f[1] + ch / 2) if f[3] - f[1] <= ch else cy
            cx = min(w - cw / 2, max(cw / 2, cx))
            cy = min(h - ch / 2, max(ch / 2, cy))
        out.append((s, cx, cy))
    return out


def punch_in(src: Path, dst: Path, b: Bundle | None = None, *, emphasis: list[str] = (),
             times: list[tuple[float, float]] = (), cuts: list[float] = (), zoom: float = 1.15,
             ease_s: float = 0.14) -> dict:
    """Zoom in on emphasis words (from the bundle's words), explicit `times`, or alternate across jump `cuts`.
    Checks: the face is never cropped; the zoom never exceeds what was asked."""
    c = clip(src)
    hits = list(times)
    if emphasis:
        if b is None or not b.entry("words"):
            raise FxError("emphasis words need a bundle with words (`wonhee bundle <clip> --need words`)")
        hits += emphasis_hits(b.json("words")["words"], list(emphasis))
    if not hits and not cuts:
        raise FxError("punch_in needs emphasis words, times or cuts")
    faces = faces_per_frame(b, c)
    plan = punch_plan(c.n, c.fps, (c.w, c.h), hits=hits, cuts=cuts, faces=faces, zoom=zoom, ease_s=ease_s)
    wr = Writer(dst, (c.w, c.h), c.fps, src)
    cropped, top = 0, 1.0
    try:
        for i, fr in enumerate(frames(src)):
            s, cx, cy = plan[min(i, len(plan) - 1)]
            if s > 1.0005:
                Mx = np.float32([[s, 0, c.w / 2 - s * cx], [0, s, c.h / 2 - s * cy]])
                fr = cv2.warpAffine(fr, Mx, (c.w, c.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            wr.write(fr)
            top = max(top, s)
            f = faces[min(i, len(faces) - 1)]
            if f is not None and s > 1.0005:
                cw, ch = c.w / s, c.h / s
                if f[0] < cx - cw / 2 - 2 or f[2] > cx + cw / 2 + 2 or f[1] < cy - ch / 2 - 2 or f[3] > cy + ch / 2 + 2:
                    cropped += 1
    finally:
        wr.close()
    return {"technique": "punch_in", "frames": wr.count, "hits": [[round(a, 3), round(x, 3)] for a, x in hits],
            "cuts": list(cuts), "max_zoom": round(top, 4), "faces_known": sum(1 for f in faces if f), "flags": [],
            "checks": [_check("face never cropped", cropped == 0, f"{cropped} frames crop the face box"),
                       _check("zoom as asked", top <= zoom + 1e-3, f"max zoom {top:.3f} (asked {zoom})")]}


# ------------------------------------------------------------------------------------------------ screen insert

def _insert_frames(insert: Path, size: tuple[int, int]):
    """An image (held) or a video (looped) as BGRA float frames at `size`."""
    ext = Path(insert).suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        im = cv2.imread(str(insert), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FxError(f"cannot read {insert}")
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        while True:
            yield im
    while True:
        got = False
        for f in frames(insert, size):
            got = True
            yield f
        if not got:
            raise FxError(f"no frames in {insert}")


def screen_insert(src: Path, dst: Path, insert: Path, quad: list[tuple[float, float]], *, b: Bundle | None = None,
                  hand: str | None = "hand", start: float = 0.0, end: float | None = None, glare: float = 0.12,
                  track: bool = True) -> dict:
    """`insert` corner-pinned onto `quad` (TL, TR, BR, BL source px on the frame at `start`), tracked as a plane,
    with the bundle's `hand` matte (if any) kept on top and a little of the real screen's glare laid back over.
    Checks: no insert pixels over the hand; the tracked quad does not jump (area within 0.6-1.6 x the first)."""
    from wonhee.fx.track2d import track_plane
    c = clip(src)
    f0, f1 = _window(c, start, end)
    if track:
        tf, s = _track_frames(c, f0, f1)
        quads = [None if q is None else q / s for q in track_plane(tf, [(x * s, y * s) for x, y in quad])]
    else:
        quads = [np.float32(quad)] * (f1 - f0)
    q0 = np.float32(quad)
    qw = int(max(np.linalg.norm(q0[1] - q0[0]), np.linalg.norm(q0[2] - q0[3])))
    qh = int(max(np.linalg.norm(q0[3] - q0[0]), np.linalg.norm(q0[2] - q0[1])))
    ins = _insert_frames(Path(insert), (max(2, qw) // 2 * 2, max(2, qh) // 2 * 2))
    hand_p = _matte_path(b, hand)
    hands = _hold_last(_grey_stream(hand_p, (c.w, c.h))) if hand_p else None
    area0 = abs(cv2.contourArea(q0))
    wr = Writer(dst, (c.w, c.h), c.fps, src)
    leak, jumps, n = 0.0, 0, 0
    try:
        for i, fr in enumerate(frames(src)):
            hm = next(hands) if hands is not None else None
            if not (f0 <= i < f1) or quads[i - f0] is None:
                wr.write(fr)
                continue
            q = quads[i - f0]
            rgb, a = ops.corner_pin(next(ins), q, (c.w, c.h))
            if hm is not None:
                H = ops.harden(hm)
                a = ops.holdout(a, H)
                leak += float((a * (H > 0.5)).sum()) / max(float(a.sum()), 1e-6)
            F = ops.f32(fr)
            out = ops.over(rgb, a, F)
            if glare > 0:  # the real glass's highlights over the new picture: reads as a screen, not a sticker
                hi = np.clip((F - 0.6) / 0.4, 0, 1)
                out = 1 - (1 - out) * (1 - hi * glare * a[..., None])
            wr.write(out)
            ar = abs(cv2.contourArea(np.float32(q)))
            jumps += int(not (0.6 <= ar / max(area0, 1) <= 1.6))
            n += 1
    finally:
        wr.close()
    rep = {"technique": "screen_insert", "frames": wr.count, "window": [f0, f1], "hand_matte": bool(hand_p),
           "tracked": track, "lost": sum(1 for q in quads if q is None), "flags": []}
    rep["checks"] = [_check("quad steady", jumps == 0, f"{jumps} of {n} frames change the screen's area by >40%",
                            warn_only=True)]
    if hand_p:
        rep["insert_over_hand"] = round(leak / max(n, 1), 4)
        rep["checks"].append(_check("fingers on top", rep["insert_over_hand"] <= 0.005,
                                    f"{rep['insert_over_hand']:.2%} of insert pixels over the hand"))
    return rep


# ------------------------------------------------------------------------------------------------ vertical reframe

REFRAME_TRACK = 640    # px long side of the grey frames used for cut detection and box tracking


def _grey_frames(c: Clip) -> list[np.ndarray]:
    s = min(1.0, REFRAME_TRACK / max(c.w, c.h))
    return list(frames(c.src, (max(2, round(c.w * s) // 2 * 2), max(2, round(c.h * s) // 2 * 2)), grey=True))


def _subject_boxes(spec, c: Clip, b: Bundle | None, greys: list[np.ndarray], at: int
                   ) -> list[tuple[float, float, float, float] | None]:
    """One subject's box per frame (source px): "face" = the bundle's face, a [x0,y0,x1,y1] list = a box on frame
    `at` followed with the CPU point tracker, any other string = a prompt whose matte's bounding box is followed."""
    from wonhee.fx.track2d import track_box
    if spec == "face":
        return faces_per_frame(b, c)
    if isinstance(spec, str):
        mp = _need_matte(b, spec)
        out = []
        for m in _grey_stream(mp, (160, max(2, round(160 * c.h / c.w) // 2 * 2))):
            bb = _bbox(m)
            out.append(None if bb is None or m.mean() < 0.002 else
                       (bb[0] * c.w / 160, 0.0, bb[2] * c.w / 160, float(c.h)))
        return (out + [out[-1] if out else None] * c.n)[:c.n]
    box = [float(v) for v in spec]
    s = greys[0].shape[1] / c.w
    cs = track_box(greys, tuple(v * s for v in box), start=min(at, len(greys) - 1))
    bw, bh = box[2] - box[0], box[3] - box[1]
    return [(x / s - bw / 2, y / s - bh / 2, x / s + bw / 2, y / s + bh / 2) for x, y in cs][:c.n]


def vertical_reframe(src: Path, dst: Path, b: Bundle | None = None, *, subjects: list = ("face",), at: float = 0.0,
                     cuts: list[int] | None = None, out_width: int = 1080, deadband: float = 0.12,
                     max_step: float = 0.015, smooth_s: float = 0.1) -> dict:
    """Landscape to 9:16: a full-height window that follows the subject, written at `out_width` x (out_width*16/9).
    `subjects`: "face" (the bundle's face), a [x0,y0,x1,y1] box on the frame at `at` s (followed), or a prompt
    string (its matte, from the bundle). Several: both stay in when they fit, else the first one given. Lost =
    the crop holds still; a hard cut (detected, or pass `cuts` as frame numbers) resets the crop on that frame.
    Checks: the first subject stays in the middle 60% of the crop in 95% of the frames where it is seen; no crop
    step over 2% of the frame width inside a shot."""
    from wonhee.fx import reframe as rf
    c = clip(src)
    subs = list(subjects) or ["face"]
    cw = rf.crop_window(c.w, c.h)
    if cw >= c.w:
        raise FxError(f"{c.w}x{c.h} is already 9:16 or narrower: nothing to reframe")
    greys = _grey_frames(c)
    n = min(c.n or len(greys), len(greys))
    found = rf.detect_cuts([cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA) for g in greys]) \
        if cuts is None else sorted(int(x) for x in cuts)
    boxes = [_subject_boxes(sp, c, b, greys, c.frame_at(at))[:n] for sp in subs]
    focus = rf.focus_path(boxes, cw)
    path = rf.plan_crop(focus, c.w, cw, found, fps=c.fps, deadband=deadband, max_step=max_step, smooth_s=smooth_s)
    ow, oh = out_width // 2 * 2, int(round(out_width * 16 / 9 / 2)) * 2
    sc = oh / c.h
    wr = Writer(dst, (ow, oh), c.fps, src)
    try:
        for i, fr in enumerate(frames(src)):
            if i >= len(path):
                break
            x0 = path[i] - cw / 2
            M = np.float32([[sc, 0, -x0 * sc], [0, sc, 0]])
            wr.write(cv2.warpAffine(fr, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    finally:
        wr.close()
    cutset = set(found)
    steps = [abs(path[i] - path[i - 1]) / c.w for i in range(1, len(path)) if i not in cutset]
    seen = [i for i, bx in enumerate(boxes[0]) if bx is not None]
    inside = sum(1 for i in seen if abs((boxes[0][i][0] + boxes[0][i][2]) / 2 - path[i]) <= 0.3 * cw)
    pct = 100.0 * inside / len(seen) if seen else None
    dst.with_suffix(".crop.json").write_text(json.dumps({"width": c.w, "height": c.h, "crop_w": cw, "fps": c.fps,
                                                          "cuts": found, "centre_x": [round(v, 2) for v in path]}))
    top = max(steps) if steps else 0.0
    return {"technique": "vertical_reframe", "frames": wr.count, "crop_w": cw, "cuts": found,
            "subjects": [s if isinstance(s, str) else list(s) for s in subs],
            "seen_frames": len(seen), "lost_frames": n - len(seen), "flags": [] if seen else ["NO_SUBJECT_FOUND"],
            "checks": [_check("subject in the middle 60% of the crop", pct is not None and pct >= 95,
                              "no frame had the subject" if pct is None else f"{pct:.1f}% of {len(seen)} frames"),
                       _check("crop never jumps", top <= 0.02, f"largest step {100 * top:.2f}% of the frame width")]}
# ------------------------------------------------------------------------------------------------ blur follow

def blur_follow(src: Path, dst: Path, b: Bundle | None = None, *, box: tuple[float, float, float, float] | None = None,
                prompt: str | None = None, faces: str | None = None, style: str = "blur", pad: float = 0.16,
                start: float = 0.0, end: float | None = None, models_dir: Path | None = None) -> dict:
    """Blur, pixelate or solid-fill a target that moves through the clip: `box` (x, y, w, h on frame `start`,
    tracked as a turning plane so a panel held at an angle stays covered, not just its first pose), `prompt` (a
    bundle matte, e.g. "laptop screen"), or `faces` ("largest", "all-but:largest" or "all", detected on every
    frame, not sampled). Exactly one of the three.

    Fails safe: `wonhee.edit.censor` pads every cover box, and pads it further on a frame where tracking could
    not confirm the target (plane re-acquisition missed, or a face frame had no detection and is holding the last
    known boxes) rather than trusting a tight, possibly-wrong box. Those frames are reported as
    `low_confidence_ranges`. Checks: `full cover` fails if any frame in the window had a target to cover and
    nothing was painted over it."""
    from wonhee.edit import censor

    if sum(bool(v) for v in (box, prompt, faces)) != 1:
        raise FxError("blur_follow needs exactly one of box, prompt, faces")
    c = clip(src)
    f0, f1 = _window(c, start, end)

    if box is not None:
        tf, s = _track_frames(c, f0, f1)
        tbox = tuple(v * s for v in box)
        covers = censor.plane_cover(tf, tbox, w=round(c.w * s), h=round(c.h * s), start=0, pad=pad)
        targets = [[(tuple(v / s for v in bx), conf)] for bx, conf in covers]
        mode = f"box {tuple(round(v, 1) for v in box)}"
    elif faces is not None:
        from wonhee.analyze import faces as fz
        if models_dir is None:
            raise FxError("blur_follow faces= needs models_dir (the detector weights live under <home>/models)")
        raw, (fw, fh) = fz.track_all(src, models_dir, start=start, end=end)
        targets = censor.face_cover(raw, mode=faces, w=c.w, h=c.h, scale=(c.w / fw, c.h / fh), pad=pad)
        mode = f"faces {faces}"
    else:
        path = _need_matte(b, prompt)
        mstream = _hold_last(_grey_stream(path, (c.w, c.h)))
        for _ in range(f0):   # the matte video is one frame per source frame; skip to the window's start
            next(mstream)
        targets = []
        last = None
        for i in range(f1 - f0):
            m = next(mstream)
            bbox = _bbox(ops.harden(m))
            if bbox is not None:
                last = bbox
                targets.append([(censor.pad_box(bbox, c.w, c.h, pad), 1.0)])
            elif last is not None:
                targets.append([(censor.pad_box(last, c.w, c.h, pad * 1.8), 0.4)])
            else:
                targets.append([])
        mode = f"prompt {prompt!r}"

    wr = Writer(dst, (c.w, c.h), c.fps, src)
    viewed = uncovered = 0
    low_ranges: list[list[float]] = []
    cur_low: list[float] | None = None
    try:
        for i, fr in enumerate(frames(src)):
            if not (f0 <= i < f1):
                wr.write(fr)
                continue
            boxes = targets[i - f0]
            viewed += 1
            out = fr
            any_low = False
            for bx, conf in boxes:
                out = censor.apply_cover(out, bx, style=style)
                any_low = any_low or conf < 1.0
            if not boxes:
                uncovered += 1
            t = round(i / c.fps, 3)
            if any_low:
                cur_low = [t, t] if cur_low is None else [cur_low[0], t]
            elif cur_low is not None:
                low_ranges.append(cur_low)
                cur_low = None
            wr.write(out)
        if cur_low is not None:
            low_ranges.append(cur_low)
    finally:
        wr.close()
    rep = {"technique": "blur_follow", "frames": wr.count, "window": [f0, f1], "style": style, "target": mode,
           "low_confidence_ranges": low_ranges, "flags": [], "checks": []}
    rep["checks"].append(_check("full cover", uncovered == 0,
                                f"{uncovered} of {viewed} frames in view had no cover"))
    if low_ranges:
        rep["flags"].append(f"LOW_CONFIDENCE {len(low_ranges)} range(s) widened cover, see low_confidence_ranges")
    return rep


# ------------------------------------------------------------------------------------------------ dispatch

def stabilize_shot(src: Path, dst: Path, b: Bundle | None = None, *, strength: float = 0.6,
                   max_crop: float = 0.10) -> dict:
    """Steady a handheld clip (vidstab, two passes) and keep the pan: `strength` 0 (light, follows the hand) to 1
    (heavy, tripod-like). Checks: shake fell, crop within `max_crop` of the width, no black edge, audio copied."""
    from wonhee.edit import stabilize as st

    r = st.stabilize(src, dst, strength=strength, max_crop=max_crop)
    before, after = st.shake_score(src), st.shake_score(dst)
    black = st.black_edge_frames(dst)
    drop = 1 - after["shake_px"] / before["shake_px"] if before["shake_px"] > 0.05 else None   # a still clip has none
    rep = {"technique": "stabilize_shot", **r, "shake_before_px": before["shake_px"], "shake_after_px": after["shake_px"],
           "pan_before_px_per_frame": before["pan_px_per_frame"], "pan_after_px_per_frame": after["pan_px_per_frame"],
           "black_edge_frames": black, "flags": [], "checks": []}
    rep["checks"] += [
        {"check": "crop", "result": "pass" if r["crop_frac"] <= max_crop else "fail",
         "detail": f"{r['crop_frac']:.1%} of the width (limit {max_crop:.0%})"},
        {"check": "black_edges", "result": "pass" if black == 0 else "fail", "detail": f"{black} frames with a black edge"},
        {"check": "shake", "result": "pass" if drop is None or drop >= 0.7 else "warn",
         "detail": f"{before['shake_px']:.2f} -> {after['shake_px']:.2f} px" + (f" (-{drop:.0%})" if drop is not None
                                                                              else " (clip was steady)")}]
    return rep


TECHNIQUES = {"text_behind": text_behind, "freeze_cutout": freeze_cutout, "spotlight": spotlight, "loupe": loupe,
              "callout": callout, "punch_in": punch_in, "screen_insert": screen_insert,
              "stabilize_shot": stabilize_shot, "vertical_reframe": vertical_reframe, "blur_follow": blur_follow}
NEEDS = {"text_behind": ["matte"], "freeze_cutout": ["matte"], "spotlight": ["matte"], "loupe": [],
         "callout": ["face"], "punch_in": ["face", "words"], "screen_insert": [], "stabilize_shot": [],
         "vertical_reframe": ["face"], "blur_follow": []}
RETIMES = {"freeze_cutout"}   # changes the clip's length: cannot be an in-place step on a timeline entry
