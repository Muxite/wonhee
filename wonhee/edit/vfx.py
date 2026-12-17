"""Shot effects: looks a still filter cannot give video, run frame by frame on one shot.

Why it exists: Muk's references (2026-12-13) lean on processing that the colour grade in cut.py cannot do, because a
LUT acts on each pixel alone: a zoom blur that leaves the middle of the plate sharp, prism fringing, soft-light
diffusion, a background pushed into black behind a lit subject, on-camera flash at night, a key light that was never
there. Each of those needs neighbouring pixels, a subject mask, or both.

A stack is a list of steps, `[{"fx": "zoom_blur", "amount": 0.5}, {"fx": "filter", "knobs": {...}}]`, run in order on
float32 BGR frames (0..1). Steps that need to know where the subject is get a mask from `Masks`: the CPU ONNX models
of wonhee.edit.mask on every few frames, linearly interpolated and edge-guided, so the mask does not flicker or
crawl. `center` is a model-free ellipse for tests and for shots with no clear subject.

`propose` is the proposer: it measures a clip and picks a few stacks that fit what it sees, rendered side by side
with the original so Muk picks by watching, not by reading parameters.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from wonhee.edit import filters
from wonhee.edit import mask as masklib


class VfxError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers

def _side(x: np.ndarray) -> int:
    return max(x.shape[:2])


@lru_cache(maxsize=16)
def _geom(h: int, w: int, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel radius (units of the half-diagonal: 0 at (cx, cy), about 1 in the far corner) and angle, cached:
    every frame of a shot has the same size, and these are a third of prism's time when rebuilt each frame."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot((xx - cx * w) / (w / 2), (yy - cy * h) / (h / 2)) / np.sqrt(2)
    a = np.arctan2(yy - cy * h, xx - cx * w)
    r.flags.writeable = a.flags.writeable = False
    return r, a


@lru_cache(maxsize=8)
def _rainbow(h: int, w: int, cx: float, cy: float) -> np.ndarray:
    """Hue cycling twice around (cx, cy): the colour of prism's ghost at each pixel."""
    ang = _geom(h, w, cx, cy)[1]
    out = (0.5 + 0.5 * np.stack([np.cos(ang * 2 + p) for p in (4.19, 2.09, 0.0)], -1)).astype(np.float32)
    out.flags.writeable = False
    return out


def _radius(h: int, w: int, cx: float, cy: float) -> np.ndarray:
    return _geom(h, w, float(cx), float(cy))[0]


def _smooth(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _scale_about(x: np.ndarray, s: float, cx: float, cy: float) -> np.ndarray:
    h, w = x.shape[:2]
    px, py = cx * w, cy * h
    m = np.float32([[s, 0, px * (1 - s)], [0, s, py * (1 - s)]])
    return cv2.warpAffine(x, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _screen(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1 - (1 - a) * (1 - np.clip(b, 0, 1))


def _luma(x: np.ndarray) -> np.ndarray:
    return x[..., 0] * 0.114 + x[..., 1] * 0.587 + x[..., 2] * 0.299


def _centroid(m: np.ndarray) -> tuple[float, float]:
    s = float(m.sum())
    if s < 1e-3:
        return 0.5, 0.45
    h, w = m.shape
    yy, xx = np.mgrid[:h, :w]
    return float((m * xx).sum() / s / w), float((m * yy).sum() / s / h)


# ------------------------------------------------------------------ steps
# Every step: (frame float32 BGR 0..1, ctx) -> frame. ctx has "mask" (callable -> HxW float32, built only when a step
# asks), "i" (frame index) and "seed". Defaults are the amount that read as deliberate on Muk's references.

def zoom_blur(x, ctx, amount: float = 0.5, cx: float = 0.5, cy: float = 0.5, keep: float = 0.25, samples: int = 10):
    """Radial (zoom) blur: copies scaled about (cx, cy) averaged, the middle `keep` of the frame left sharp."""
    if amount <= 0:
        return x
    reach = 0.10 * amount  # the outermost copy is scaled by 1 + reach
    h, w = x.shape[:2]
    small = cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if min(h, w) >= 400 else x
    acc = np.zeros_like(small)  # the smeared part has no fine detail left, so it is built at half size (4x faster)
    for k in range(samples):
        acc += _scale_about(small, 1 + reach * k / max(samples - 1, 1), cx, cy)
    blur = cv2.resize(acc / samples, (w, h), interpolation=cv2.INTER_LINEAR)
    w = _smooth(keep, keep + 0.35, _radius(*x.shape[:2], cx, cy))[..., None]
    return x * (1 - w) + blur * w


def prism(x, ctx, amount: float = 0.5, keep: float = 0.3, cx: float = 0.5, cy: float = 0.5):
    """Prism / cheap-filter fringing: red, green and blue pulled apart radially plus a faint rainbow ghost, strongest
    toward the edges (the food plate in Muk's story, 2026-12-02)."""
    if amount <= 0:
        return x
    k = 0.035 * amount
    out = np.empty_like(x)
    for ch, s in ((2, 1 + k), (1, 1 + k * 0.35), (0, 1 - k * 0.6)):  # BGR: red outward, blue inward
        out[..., ch] = _scale_about(np.ascontiguousarray(x[..., ch]), s, cx, cy)
    ghost = cv2.GaussianBlur(_scale_about(x, 1 + 2.5 * k, cx, cy), (0, 0), _side(x) / 300)
    h, w = x.shape[:2]
    rainbow = _rainbow(h, w, float(cx), float(cy))
    r = _smooth(keep, keep + 0.4, _radius(h, w, cx, cy))[..., None]
    out = _screen(out, ghost * rainbow * 0.4 * amount * r)
    return x * (1 - r) + out * r


def soft_light(x, ctx, amount: float = 0.4, radius: float = 0.02, lift: float = 0.25):
    """Orton / pro-mist diffusion: a blurred copy laid over in soft-light, highlights bleeding a little. Skin and
    food read creamier; edges stay where they are."""
    if amount <= 0:
        return x
    soft = cv2.GaussianBlur(x, (0, 0), max(1.0, radius * _side(x)))
    blend = (1 - 2 * soft) * x * x + 2 * soft * x  # pegtop soft light, continuous everywhere
    hi = _smooth(0.55, 0.95, _luma(soft))[..., None] * soft
    out = _screen(blend, hi * lift)
    return np.clip(x * (1 - amount) + out * amount, 0, 1)


def separate(x, ctx, dim: float = 0.45, blur: float = 0.0, desat: float = 0.0, kind: str = "person"):
    """Pull the subject off the background: darken (`dim`), defocus (`blur`) and grey (`desat`) everything outside
    the subject mask. The crown-on-black and IU-poster lesson: one deliberate separation."""
    m = ctx["mask"](kind)[..., None]
    bg = x
    if blur > 0:  # blur only the background, normalised by its own weight, so the subject does not bleed out a halo
        sig = max(1.0, 0.018 * blur * _side(x))
        wbg = 1 - m
        norm = cv2.GaussianBlur(np.ascontiguousarray(wbg[..., 0]), (0, 0), sig)[..., None]
        bg = cv2.GaussianBlur(x * wbg, (0, 0), sig) / np.maximum(norm, 1e-3)
        bg = x * m + bg * wbg  # where the weight vanishes (deep inside the subject) the sharp pixel stays
    if desat > 0:
        g = _luma(bg)[..., None]
        bg = bg * (1 - desat) + g * desat
    bg = bg * (1 - dim)
    return x * m + bg * (1 - m)


def flash(x, ctx, amount: float = 0.6, falloff: float = 0.55, kind: str = "person"):
    """On-camera flash at night: the subject lifted and neutral with flattened shadows and a little sheen, the
    background falling off with distance from the subject (the flash-lit night references)."""
    if amount <= 0:
        return x
    m = ctx["mask"](kind)
    h, w = m.shape
    cx, cy = _centroid(m)
    fall = 1 / (1 + 3.0 * falloff * _radius(h, w, cx, cy) ** 2)  # inverse-square-ish, 1 at the subject
    lum = _luma(x)
    sub = x * (1 + 0.9 * amount)  # about +0.9 stop at amount 1
    sub = sub + (0.18 * amount) * (1 - _smooth(0.0, 0.5, lum))[..., None] * 0.35  # flash fills the shadows
    neutral = sub.mean(-1, keepdims=True)
    sub = sub * (1 - 0.25 * amount) + neutral * 0.25 * amount * np.float32([1.02, 1.0, 0.97])  # warm room -> neutral
    sheen = _smooth(0.6, 0.9, _luma(np.clip(sub, 0, 1)))[..., None] * 0.12 * amount
    sub = _screen(np.clip(sub, 0, 1), sheen)
    bg = x * (fall * (1 - 0.35 * amount) + (1 - fall) * (1 - 0.75 * amount))[..., None]
    return np.clip(sub * m[..., None] + bg * (1 - m[..., None]), 0, 1)


def relight(x, ctx, amount: float = 0.4, angle: float = 135.0, warmth: float = 0.3, kind: str = "person"):
    """A key light from `angle` degrees (0 = from the right, 90 = from above, 135 = upper left): the subject's shape is
    guessed from its mask (a soft dome) plus its own shading, lit side lifted and warmed, far side cooled a touch."""
    if amount <= 0:
        return x
    m = ctx["mask"](kind)
    s = _side(x)
    height = cv2.GaussianBlur(m, (0, 0), 0.04 * s) + 0.25 * cv2.GaussianBlur(_luma(x) * m, (0, 0), 0.01 * s)
    gy, gx = np.gradient(height)
    norm = np.sqrt(gx * gx + gy * gy + (2.0 / s) ** 2)
    a = np.deg2rad(angle)
    lx, ly = np.cos(a), -np.sin(a)  # image y grows downward
    shade = np.clip(-(gx * lx + gy * ly) / norm, -1, 1)  # +1 facing the light
    lit = (0.5 + 0.5 * shade) * m
    gain = 1 + amount * (1.1 * lit - 0.35 * (1 - lit) * m)
    warm = np.float32([1 - 0.06 * warmth, 1.0, 1 + 0.08 * warmth])  # BGR: lit side warmer
    cool = np.float32([1 + 0.04 * warmth, 1.0, 1 - 0.03 * warmth])
    tint = lit[..., None] * warm + (m * (1 - lit))[..., None] * cool + (1 - m)[..., None]
    return np.clip(x * gain[..., None] * (tint * amount + (1 - amount)), 0, 1)


def filter_step(x, ctx, knobs: dict | None = None, intensity: float = 1.0):
    """Every `wonhee filter` knob (fade, halation, bloom, glow, aberration, light leak, vignette, grain, split tone,
    ...), grain re-seeded each frame so it moves like film instead of sitting on the lens."""
    f = filters.Filter(**(knobs or {}))
    u8 = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    return filters.apply(u8, f, intensity, seed=ctx["seed"] + ctx["i"]).astype(np.float32) / 255


STEPS: dict[str, Callable] = {"zoom_blur": zoom_blur, "prism": prism, "soft_light": soft_light, "separate": separate,
                              "flash": flash, "relight": relight, "filter": filter_step}
MASKED = {"separate", "flash", "relight"}


def check(stack: list[dict]) -> list[dict]:
    """Refuse unknown steps or parameters before any decoding starts."""
    if not isinstance(stack, list):
        raise VfxError("a vfx stack is a list of steps")
    for st in stack:
        name = st.get("fx")
        if name not in STEPS:
            raise VfxError(f"unknown vfx step {name!r}; known: {sorted(STEPS)}")
        allowed = set(inspect.signature(STEPS[name]).parameters) - {"x", "ctx"}
        extra = set(st) - allowed - {"fx"}
        if extra:
            raise VfxError(f"vfx step {name!r}: unknown parameter(s) {sorted(extra)}; known: {sorted(allowed)}")
        if name == "filter":
            filters.Filter(**(st.get("knobs") or {}))  # validates the knobs
        if st.get("kind", "person") not in ("person", "object", "subject", "center"):
            raise VfxError(f"vfx step {name!r}: kind must be person, object, subject (both) or center")
    return stack


def kinds(stack: list[dict]) -> set[str]:
    return {st.get("kind", "person") for st in stack if st["fx"] in MASKED}


# ------------------------------------------------------------------ masks over time

def center_mask(h: int, w: int) -> np.ndarray:
    """Model-free subject guess: a soft upright ellipse a little above the middle (where phone subjects sit)."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    d = np.hypot((xx - 0.5 * w) / (0.30 * w), (yy - 0.47 * h) / (0.36 * h))
    return (1 - _smooth(0.75, 1.15, d)).astype(np.float32)


class Masks:
    """Subject masks for a run of frames: the model on every `every`-th frame at a small size, linearly interpolated
    between those, then edge-guided on the frame itself, so a mask neither flickers nor lags a moving subject much."""

    def __init__(self, frames_low: list[np.ndarray], models_dir: Path | None, every: int = 6,
                 subject: Callable | None = None, choke: float = 0.012):
        self.low, self.models_dir, self.every, self.choke = frames_low, models_dir, max(1, every), choke
        self.subject = subject or masklib.subject
        self.keys: dict[tuple[str, int], np.ndarray] = {}

    def _key(self, kind: str, k: int) -> np.ndarray:
        if (kind, k) not in self.keys:
            im = self.low[k]
            if kind == "center":
                m = center_mask(*im.shape[:2])
            elif kind == "subject":  # a person and what they hold: the person model drops a burrito in the hand
                m = np.maximum(self._key("person", k), self._key("object", k))
            else:
                if self.models_dir is None:
                    raise VfxError(f"a {kind} mask needs the models folder")
                m = self.subject(im, self.models_dir, kind)
            self.keys[(kind, k)] = m.astype(np.float32)
        return self.keys[(kind, k)]

    def at(self, kind: str, i: int, frame: np.ndarray) -> np.ndarray:
        n = len(self.low)
        a = min((i // self.every) * self.every, n - 1)
        b = min(a + self.every, n - 1)
        t = 0.0 if b == a else (i - a) / (b - a)
        m = self._key(kind, a) * (1 - t) + self._key(kind, b) * t
        h, w = frame.shape[:2]
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        if kind != "center":
            m = masklib.guided(m, np.clip(frame * 255, 0, 255).astype(np.uint8), max(2, round(_side(frame) * 0.006)))
            # choke: the models' soft edge reaches past the hair into the wall, so a darkened room left a bright rim
            # around the head (dayinlife chips clip). Pull the edge in by `choke` x the long side.
            r = max(1, round(self.choke * _side(frame)))
            m = cv2.erode(np.clip(m, 0, 1), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            m = cv2.GaussianBlur(m, (0, 0), max(1.0, r / 2))
        return np.clip(m, 0, 1)


class BundleMasks(Masks):
    """Masks read from the clip bundle (wonhee/fx/bundle.py) instead of running a model here: the shared matte every
    technique reads, exact per frame (no key-frame blend). Kinds the bundle lacks fall back to Masks' own models.
    `subject` and `person` read the bundle's person matte; `object` its object matte."""

    PROMPT = {"person": "person", "subject": "person", "object": "object"}

    def __init__(self, frames_low: list[np.ndarray], models_dir: Path | None, bundle, t_in: float, fps: float,
                 every: int = 6, subject: Callable | None = None, choke: float = 0.012):
        super().__init__(frames_low, models_dir, every, subject, choke)
        self.bundle, self.t_in, self.fps = bundle, t_in, fps
        self._grey: dict[str, list[np.ndarray]] = {}
        from wonhee.fx.bundle import probe
        self.src_fps = probe(bundle.src)[2]

    def _from_bundle(self, kind: str) -> list[np.ndarray] | None:
        prompt = self.PROMPT.get(kind)
        if prompt is None or not self.bundle.entry("matte", prompt):
            return None
        if prompt not in self._grey:
            from wonhee.fx.bundle import frames as grey_frames
            h, w = self.low[0].shape[:2]
            self._grey[prompt] = list(grey_frames(self.bundle.path("matte", prompt), (w, h), grey=True))
        return self._grey[prompt]

    def at(self, kind: str, i: int, frame: np.ndarray) -> np.ndarray:
        seq = self._from_bundle(kind)
        if seq is None:
            return super().at(kind, i, frame)
        j = min(len(seq) - 1, max(0, round((self.t_in + i / self.fps) * self.src_fps)))
        h, w = frame.shape[:2]
        m = cv2.resize(seq[j].astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
        r = max(1, round(self.choke * _side(frame)))   # same choke as the model path: no bright rim when darkening
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        return np.clip(cv2.GaussianBlur(m, (0, 0), max(1.0, r / 2)), 0, 1)


def run_stack(x: np.ndarray, stack: list[dict], mask_at: Callable[[str], np.ndarray], i: int = 0,
              seed: int = 0) -> np.ndarray:
    """One frame through the stack. `x` float32 BGR 0..1."""
    ctx = {"mask": mask_at, "i": i, "seed": seed}
    for st in stack:
        params = {k: v for k, v in st.items() if k != "fx"}
        x = STEPS[st["fx"]](x, ctx, **params)
    return np.clip(x, 0, 1).astype(np.float32)


def apply_image(im: np.ndarray, stack: list[dict], models_dir: Path | None = None, subject=None) -> np.ndarray:
    """A still (BGR uint8) through a stack; same steps as video, so a look can be tried on a frame first."""
    check(stack)
    x = im.astype(np.float32) / 255
    ms = Masks([_low(im)], models_dir, subject=subject)
    out = run_stack(x, stack, lambda kind: ms.at(kind, 0, x))
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ video

def _low(im: np.ndarray, side: int = 512) -> np.ndarray:
    h, w = im.shape[:2]
    s = side / max(h, w)
    return im if s >= 1 else cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _probe_fps(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip().splitlines()
    try:
        a, b = (r[0].strip(" ,") + "/1").split("/")[:2]
        return float(a) / float(b) if float(b) else 30.0
    except (IndexError, ValueError):
        return 30.0


def decode(src: Path, t_in: float = 0.0, dur: float | None = None, short_side: int = 1080, fps: float | None = None):
    """All frames of [t_in, t_in + dur) as BGR uint8, autorotated, the short side at most `short_side`."""
    fps = fps or float(max(1, round(_probe_fps(src))))
    vf = (f"fps={fps},scale='if(lt(iw,ih),min(iw,{short_side}),-2)':'if(lt(iw,ih),-2,min(ih,{short_side}))'"
          ":flags=area")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t_in:.3f}"] + (["-t", f"{dur:.3f}"] if dur else []) + [
        "-i", str(src), "-vf", vf, "-f", "image2pipe", "-vcodec", "ppm", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    frames, pos = [], 0
    while pos < len(raw):
        if raw[pos:pos + 2] != b"P6":
            break
        parts = raw[pos:pos + 64].split(maxsplit=4)
        w, h = int(parts[1]), int(parts[2])
        start = pos + len(b" ".join(parts[:4])) + 1
        frames.append(np.frombuffer(raw, np.uint8, w * h * 3, start).reshape(h, w, 3)[..., ::-1].copy())
        pos = start + w * h * 3
    if not frames:
        raise VfxError(f"no frames decoded from {src} at {t_in:.2f}s")
    return frames, fps


def encode(frames, dst: Path, fps: float, audio_from: Path | None = None, t_in: float = 0.0, crf: int = 14) -> None:
    h, w = frames[0].shape[:2]
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-"]
    if audio_from is not None:
        cmd += ["-ss", f"{t_in:.3f}", "-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p", str(dst)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    if p.wait():
        raise VfxError(f"encode failed for {dst}: {err[-800:]}")


def apply_clip(src: Path, dst: Path, stack: list[dict], t_in: float = 0.0, dur: float | None = None,
               models_dir: Path | None = None, every: int = 6, seed: int = 0, subject=None,
               short_side: int = 1080, bundle=None) -> dict:
    """`src` [t_in, t_in + dur) through the stack into `dst` (audio kept). Returns frame count and mask keyframes.
    `bundle` (wonhee.fx.bundle.Bundle of `src`) makes subject/person/object masks come from its mattes."""
    check(stack)
    frames, fps = decode(src, t_in, dur, short_side)
    low = [_low(f) for f in frames]
    ms = BundleMasks(low, models_dir, bundle, t_in, fps, every, subject) if bundle is not None else \
        Masks(low, models_dir, every, subject)
    out = []
    for i, f in enumerate(frames):
        x = f.astype(np.float32) / 255
        y = run_stack(x, stack, lambda kind, i=i, x=x: ms.at(kind, i, x), i, seed)
        out.append(np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8))
    encode(out, dst, fps, src, t_in)
    return {"frames": len(out), "fps": fps, "mask_keys": len(ms.keys)}


def stack_key(src: Path, t_in: float, t_out: float, stack: list[dict]) -> str:
    st = src.stat()
    blob = json.dumps([str(src.resolve()), st.st_size, int(st.st_mtime), round(t_in, 3), round(t_out, 3), stack],
                      sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ the proposer

PRESETS: dict[str, list[dict]] = {
    # food plate in Muk's story: zoom blur around a sharp middle, prism fringes, a soft glow
    "dreamy": [{"fx": "zoom_blur", "amount": 0.45, "keep": 0.28}, {"fx": "prism", "amount": 0.55},
               {"fx": "soft_light", "amount": 0.35}],
    # a fast punch for a beat cut: stronger zoom, tighter sharp centre
    "zoom_punch": [{"fx": "zoom_blur", "amount": 0.85, "keep": 0.16}],
    # the "vintage preset" night tower: milky blacks, halation and bloom on lights, fringing, living grain
    "vintage": [{"fx": "filter", "knobs": {"fade": 0.35, "contrast": -0.1, "temperature": 0.12, "halation": 0.45,
                                           "bloom": 0.35, "glow": 0.3, "aberration": 0.45, "grain": 0.35,
                                           "vignette": 0.3}}],
    # flash-lit night portrait: subject lifted and neutral, room falling off
    "flash": [{"fx": "flash", "amount": 0.6, "kind": "subject"}, {"fx": "filter", "knobs": {"grain": 0.15}}],
    # idol-stage softness: background down and defocused, a key from upper left, diffusion on top
    "portrait_soft": [{"fx": "separate", "dim": 0.3, "blur": 0.5, "kind": "subject"},
                      {"fx": "relight", "amount": 0.35},
                      {"fx": "soft_light", "amount": 0.3}],
    # crown on black: the subject alone, everything else pushed toward black and grey
    "spotlight": [{"fx": "separate", "dim": 0.7, "desat": 0.5, "kind": "object"}],
    # the same separation for a person: the room darker and greyer, the person untouched
    "moody": [{"fx": "separate", "dim": 0.55, "desat": 0.35, "kind": "subject"}, {"fx": "filter", "knobs": {"vignette": 0.3}}],
}


_DET: dict[str, object] = {}


def faces(im: np.ndarray, models_dir: Path | None, min_side: float = 0.04) -> int | None:
    """How many faces of a real size are in a frame (YuNet, CPU, a few ms), or None without the model. A face is a
    far safer sign of "a person is the subject" than the person mask, which also fires on white plates and cloth."""
    p = (models_dir / "face_detection_yunet_2023mar.onnx") if models_dir else None
    if p is None or not p.is_file():
        return None
    h, w = im.shape[:2]
    det = _DET.get(str(p))
    if det is None:
        det = _DET[str(p)] = cv2.FaceDetectorYN.create(str(p), "", (w, h), 0.7)
    det.setInputSize((w, h))
    _, found = det.detect(im)
    if found is None:
        return 0
    return int(sum(1 for f in found if max(f[2], f[3]) >= min_side * max(h, w)))


def measure(frames: list[np.ndarray], models_dir: Path | None, subject=None) -> dict:
    """What the proposer looks at: brightness, how much of the frame is hot light, colour, faces, and how much of
    the frame one salient object fills (object model on the middle frame)."""
    mid = _low(frames[len(frames) // 2])
    lab = cv2.cvtColor(mid, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] / 255 * 100, lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    out = {"luma": round(float(L.mean()), 1), "hot": round(float((L > 92).mean()), 3),
           "chroma": round(float(chroma.mean()), 1),
           "warm": round(float(((hue > 20) & (hue < 100) & (chroma > 15)).mean()), 3),
           "faces": faces(mid, models_dir), "object": None}
    if models_dir is not None:
        try:
            m = (subject or masklib.subject)(mid, models_dir, "object")
            out["object"] = round(float((m > 0.5).mean()), 3)
        except Exception:  # no model on this box: the proposer still works, it just cannot isolate objects
            out["object"] = None
    return out


def choose(m: dict, k: int = 4) -> list[tuple[str, str]]:
    """Stacks that fit the measurements, each with the reason, best first."""
    picks: list[tuple[str, str]] = []
    person = (m.get("faces") or 0) > 0
    obj = m.get("object")
    isolable = obj is not None and 0.05 < obj < 0.5  # one thing, not the whole frame and not a speck
    dark = m["luma"] < 38
    if person:
        if dark:
            picks.append(("flash", "a person in a dark frame: flash lifts them and lets the room fall away"))
        picks.append(("portrait_soft", "a person fills the frame: separate, key light, diffusion"))
    if dark and m["hot"] > 0.01:
        picks.append(("vintage", "night with bright lights: halation and bloom make the lights the subject"))
    if not person and m["warm"] > 0.12:
        picks.append(("dreamy", "warm, food-like colour: zoom blur and prism around a sharp plate"))
        picks.append(("zoom_punch", "a hard punch for a cut on the beat"))
    if not person and isolable:
        picks.append(("spotlight", "one object fills part of the frame: background toward black"))
    if not dark and not person:
        picks.append(("vintage", "a plain daylight frame gets character from film texture"))
    if person:  # zoom blur and prism bend a face at the frame edge: a person's fallbacks keep the face whole
        picks.append(("moody", "the person kept, the room darker and greyer"))
        fallback = [("vintage", "fallback"), ("flash", "fallback")]
    else:
        fallback = [("dreamy", "fallback"), ("vintage", "fallback"), ("zoom_punch", "fallback")]
    seen, out = set(), []
    for name, why in picks + fallback:
        if name not in seen:
            seen.add(name)
            out.append((name, why))
    return out[:k]


def _label(im: np.ndarray, text: str) -> np.ndarray:
    im = im.copy()
    s = im.shape[1] / 360
    cv2.rectangle(im, (0, 0), (im.shape[1], int(30 * s)), (0, 0, 0), -1)
    cv2.putText(im, text, (int(8 * s), int(21 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255),
                max(1, int(1.5 * s)), cv2.LINE_AA)
    return im


def propose(src: Path, out: Path, t_in: float = 0.0, dur: float = 3.0, models_dir: Path | None = None,
            names: list[str] | None = None, tile_w: int = 360, subject=None) -> dict:
    """Render one labelled side-by-side (original + up to four stacks) of `src` [t_in, t_in + dur) into `out`.
    `names` forces the stacks; otherwise `choose` picks them from the measurements. Nothing is applied to the edit."""
    frames, fps = decode(src, t_in, dur, short_side=tile_w)
    m = measure(frames, models_dir, subject)
    picked = [(n, "asked for") for n in names] if names else choose(m)
    for n, _ in picked:
        if n not in PRESETS:
            raise VfxError(f"unknown look {n!r}; known: {sorted(PRESETS)}")
    stacks = [(n, check(PRESETS[n])) for n, _ in picked]
    need = set().union(*(kinds(s) for _, s in stacks)) if stacks else set()
    mdir = models_dir if need - {"center"} else None
    if need - {"center"} and models_dir is None:
        raise VfxError("these looks need subject masks: pass the models folder")
    ms = Masks([_low(f) for f in frames], mdir, 6, subject)
    rows = []
    for i, f in enumerate(frames):
        x = f.astype(np.float32) / 255
        tiles = [_label(f, "original")]
        for n, st in stacks:
            y = run_stack(x, st, lambda kind, i=i, x=x: ms.at(kind, i, x), i)
            tiles.append(_label(np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8), n))
        rows.append(np.hstack(tiles))
    encode(rows, out, fps)
    return {"out": str(out), "measure": m, "looks": picked, "frames": len(rows)}
