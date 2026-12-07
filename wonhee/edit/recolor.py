"""Palette recolor: pull a small colour palette out of any reference picture and regrade a photo or video into it,
plus the "palette pull" demo reel (a product card where sampler rings lift colours off a reference, drop them into a
swatch strip, and the clip above wipes into the new grade).

Why it exists: the palette-recolor demo format (studied 2026-12-07 from a third-party product reel, breakdown in
docs/production/recolor.md) is a strong loop: every few seconds the same clip gets a new world. Nothing in it needs a
3D package or a model. The palette is OKLab k-means (colour quantization: the palette is a k-entry codebook), the
grade is a gradient map in OKLab baked into a 3D LUT, so a video regrade is one ffmpeg `lut3d` pass and the reel
renderer indexes one LUT per frame. No DB, no GPU.

Grade model, per pixel (OKLab): t = where the pixel's lightness sits in the source's own lightness range (2nd-98th
percentile), the palette sorted dark to light is a gradient, the target colour is that gradient at t. `keep_luma`
pulls the output lightness back toward the source so faces keep their shape, `keep_chroma` adds back part of the
source's own a/b so red and blue things stay apart, `strength` mixes with the original.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from wonhee.art.features import _kmeans, from_oklab, to_oklab
from wonhee.art.grading import write_cube
from wonhee.edit.text import FONTS

LUT_N = 128         # reel LUT size; indexed with uint8 >> 1, one gather per frame. 64 posterized dark hair (steep
#                    dark stops), 128 is clean on the 2026-12-07 sample at 6 MB and ~1 s build per palette


# ---------------------------------------------------------------- palette

@dataclass
class Palette:
    """Colours sorted dark to light (sRGB 0..1), their share of the picture, and where each sits in the picture
    (x, y in 0..1: a pixel of that cluster near its centre, for the sampler rings)."""
    colors: np.ndarray
    weights: list[float]
    points: list[tuple[float, float]]
    name: str = ""

    def hex(self) -> list[str]:
        return ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c) for c in self.colors]

    def to_json(self) -> dict:
        return {"name": self.name, "colors": self.hex(), "weights": [round(w, 4) for w in self.weights],
                "points": [[round(x, 4), round(y, 4)] for x, y in self.points]}


def load_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def extract(img: np.ndarray, k: int = 5, seed: int = 0, name: str = "") -> Palette:
    """k-means in OKLab on a downscaled copy. Deterministic for a given seed. Tiny clusters (< 1.5%) still count:
    accents are what make a palette read, so they are kept, not merged."""
    h, w = img.shape[:2]
    step = max(1, int(math.ceil(max(h, w) / 220)))
    small = img[::step, ::step]
    sh, sw = small.shape[:2]
    lab = to_oklab(small).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(lab), min(6000, len(lab)), replace=False)
    cent, _ = _kmeans(lab[pick].astype(np.float64), k, rng)
    d = ((lab[:, None, :] - cent[None]) ** 2).sum(-1)
    lab_all = d.argmin(1)
    order = np.argsort(cent[:, 0])                     # dark -> light
    colors, weights, points = [], [], []
    yy, xx = np.divmod(np.arange(len(lab)), sw)
    for j in order:
        m = lab_all == j
        weights.append(float(m.mean()))
        colors.append(from_oklab(cent[j][None].astype(np.float32))[0])
        if m.any():
            # nearest-to-centre pixels, then the one closest to the cluster's spatial median: a spot that is
            # visibly that colour, not a stray pixel on an edge
            idx = np.flatnonzero(m)
            near = idx[np.argsort(d[idx, j])[: max(8, len(idx) // 20)]]
            mx, my = np.median(xx[near]), np.median(yy[near])
            best = near[np.argmin((xx[near] - mx) ** 2 + (yy[near] - my) ** 2)]
            points.append(((xx[best] + 0.5) / sw, (yy[best] + 0.5) / sh))
        else:
            points.append((0.5, 0.5))
    return Palette(np.clip(np.array(colors, np.float32), 0, 1), weights, points, name)


def from_hex(colors: list[str], name: str = "") -> Palette:
    rgb = np.array([[int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)] for c in colors], np.float32)
    rgb = rgb[np.argsort(to_oklab(rgb[None])[0][:, 0])]
    n = len(rgb)
    return Palette(rgb, [1 / n] * n, [((i + 0.5) / n, 0.5) for i in range(n)], name)


# ---------------------------------------------------------------- grade

@dataclass
class Grade:
    strength: float = 1.0       # 0 = original, 1 = full palette grade
    keep_luma: float = 0.45     # 0 = lightness from the palette only, 1 = source lightness kept
    keep_chroma: float = 0.25   # share of the source's own a/b added back (keeps objects apart)
    lo: float = 0.15            # source OKLab L mapped to the darkest swatch (set by `levels`)
    hi: float = 0.92            # ... and to the lightest


def levels(frames: list[np.ndarray]) -> tuple[float, float]:
    """2nd and 98th percentile of OKLab lightness over sample frames: the source range the palette is stretched over."""
    L = np.concatenate([to_oklab(f[::4, ::4])[..., 0].ravel() for f in frames])
    lo, hi = np.percentile(L, [2, 98])
    return float(lo), float(max(hi, lo + 0.1))


def grade_fn(pal: Palette, g: Grade):
    stops = to_oklab(pal.colors[None])[0].astype(np.float64)       # (k, 3), sorted by L
    k = len(stops)

    def fn(rgb: np.ndarray) -> np.ndarray:
        src = to_oklab(rgb.reshape(1, -1, 3))[0].astype(np.float64)
        t = np.clip((src[:, 0] - g.lo) / (g.hi - g.lo), 0, 1) * (k - 1)
        i0 = np.minimum(t.astype(int), k - 2) if k > 1 else np.zeros(len(t), int)
        f = (t - i0)[:, None]
        f = f * f * (3 - 2 * f)                                    # smoothstep between stops: no banding seams
        tgt = stops[i0] * (1 - f) + stops[np.minimum(i0 + 1, k - 1)] * f
        out = tgt.copy()
        out[:, 0] = tgt[:, 0] * (1 - g.keep_luma) + src[:, 0] * g.keep_luma
        out[:, 1:] = tgt[:, 1:] + src[:, 1:] * g.keep_chroma
        res = from_oklab(out.astype(np.float32)[None])[0]
        return rgb * (1 - g.strength) + res * g.strength
    return fn


def lut(pal: Palette, g: Grade, n: int = LUT_N) -> np.ndarray:
    """(n, n, n, 3) float LUT indexed [b, g, r], the layout `grading.write_cube` writes."""
    s = np.linspace(0, 1, n, dtype=np.float32)
    b, gg, r = np.meshgrid(s, s, s, indexing="ij")
    grid = np.stack([r, gg, b], -1).reshape(-1, 3)
    return np.clip(grade_fn(pal, g)(grid), 0, 1).reshape(n, n, n, 3).astype(np.float32)


def lut_u8(table: np.ndarray) -> np.ndarray:
    return np.round(table * 255).astype(np.uint8)


def apply_u8(frame: np.ndarray, table_u8: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) through a LUT_N^3 uint8 LUT: one gather."""
    q = frame >> (8 - int(math.log2(table_u8.shape[0])))
    return table_u8[q[..., 2], q[..., 1], q[..., 0]]


def recolor_image(src: str | Path, ref: str | Path | None, dst: str | Path, *, colors: list[str] | None = None,
                  k: int = 5, g: Grade | None = None, seed: int = 0) -> Palette:
    img = load_rgb(src)
    pal = from_hex(colors) if colors else extract(load_rgb(ref, 800), k, seed)
    g = g or Grade()
    g.lo, g.hi = levels([img])
    out = apply_u8((img * 255).astype(np.uint8), lut_u8(lut(pal, g)))
    Image.fromarray(out).save(dst)
    return pal


def probe(path: str | Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    s = d["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": float(num) / float(den),
            "duration": float(d["format"]["duration"])}


def sample_frames(path: str | Path, n: int = 6, size: int = 320, start: float = 0.0,
                  seconds: float | None = None) -> list[np.ndarray]:
    dur = probe(path)["duration"]
    span = (seconds or (dur - start))
    out = []
    for i in range(n):
        t = start + span * (i + 0.5) / n
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                              "-vf", f"scale={size}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                             capture_output=True, check=True).stdout
        out.append(np.asarray(Image.open(__import__("io").BytesIO(raw)).convert("RGB"), np.float32) / 255)
    return out


def recolor_video(src: str | Path, ref: str | Path | None, dst: str | Path, *, colors: list[str] | None = None,
                  k: int = 5, g: Grade | None = None, seed: int = 0, cube: str | Path | None = None) -> Palette:
    """Whole-clip regrade: one LUT (levels measured on 6 frames), one ffmpeg lut3d pass, audio copied."""
    pal = from_hex(colors) if colors else extract(load_rgb(ref, 800), k, seed)
    g = g or Grade()
    g.lo, g.hi = levels(sample_frames(src))
    cube_path = Path(cube) if cube else Path(tempfile.mkstemp(suffix=".cube")[1])
    write_cube(lut(pal, g, 33), str(cube_path), title=f"wonhee recolor {pal.name or 'palette'}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"lut3d=file={cube_path}:interp=tetrahedral",
                    "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    str(dst)], check=True)
    if not cube:
        cube_path.unlink(missing_ok=True)
    return pal


# ---------------------------------------------------------------- demo reel ("palette pull")

class ReelPalette(BaseModel):
    """One beat. `ref`: a picture to pull from (path, relative to the spec). `colors`: fixed hex colours instead.
    `status`: the grey line after the palette lands (default: the hex codes)."""
    model_config = ConfigDict(extra="forbid")
    ref: str | None = None
    colors: list[str] | None = None
    name: str = ""
    status: str | None = None
    k: int = Field(5, ge=2, le=8)
    strength: float = Field(1.0, ge=0, le=1)
    keep_luma: float = Field(0.45, ge=0, le=1)
    keep_chroma: float = Field(0.25, ge=0, le=1)


class ReelSpec(BaseModel):
    """The palette-pull reel. 1080x1920, one clip (or a list played back to back) in the panel, one beat per palette.
    Times in seconds. `preroll`: how far into the first pull frame 0 already is (the hook: rings are moving at 0.0)."""
    model_config = ConfigDict(extra="forbid")
    clips: list[str]
    clip_start: float = 0.0
    palettes: list[ReelPalette]
    title: str = "Recolor"
    subtitle: str = "Pull a palette from anything. Grade anything with it."
    label: str = "Color palette"
    pulling: str = "Pulling the palette..."
    badge_before: str = "Original"
    badge_after: str = "Recolored"
    beat: float = Field(3.6, ge=1.5, le=12)
    pull: float = Field(1.25, ge=0.4, le=4)
    preroll: float = Field(0.35, ge=0, le=2)
    theme: Literal["light", "dark"] = "light"
    fps: int = Field(30, ge=12, le=60)
    seed: int = 0
    sfx: bool = True
    clip_audio: float = Field(0.0, ge=0, le=1, description="gain of the clips' own sound under the sfx (0 = muted)")
    loop: bool = True   # beat 0 starts from the last palette's grade and the reel ends one frame before beat 0
    #                     comes round again, so the IG replay is seamless except the clip itself (no "Original")


THEMES = {
    "light": {"bg": (250, 250, 249), "ink": (14, 14, 16), "dim": (118, 118, 124), "slot": (236, 236, 238),
              "ring": (255, 255, 255), "shadow": (0, 0, 0)},
    "dark": {"bg": (12, 12, 14), "ink": (244, 244, 246), "dim": (138, 138, 146), "slot": (30, 30, 34),
             "ring": (255, 255, 255), "shadow": (0, 0, 0)},
}

# Layout (1080x1920). The text block starts below the IG top safe line (12%) and the swatch row ends above 76%.
W, H = 1080, 1920
X0, X1 = 66, 1014
TITLE_Y, SUB_Y = 246, 326
PANEL = (X0, 392, X1, 1112)                     # video panel, ~4:3, rounded
LABEL_Y = 1176
ROW = (X0, 1236, X1, 1436)                      # reference thumb + swatch strip
SPLIT = 540                                     # thumb ends at SPLIT - 18, strip starts at SPLIT + 18
RADIUS = 34


def _font(name: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / name), size)
    if weight is not None:
        try:  # set every axis: Inter's are (optical size, weight); opsz follows the size, capped at the font's 32
            axes = f.get_variation_axes()
            vals = [weight if b"eight" in a["name"] else min(max(size, a["minimum"]), a["maximum"]) for a in axes]
            f.set_variation_by_axes(vals)
        except OSError:  # static font: use as is
            pass
    return f


def _rounded_mask(w: int, h: int, r: int) -> np.ndarray:
    m = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), r * 2, fill=255)
    return np.asarray(m.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255


def _cover(img: Image.Image, w: int, h: int, focus: tuple[float, float] = (0.5, 0.42)) -> Image.Image:
    s = max(w / img.width, h / img.height)
    im = img.resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.LANCZOS)
    x = int((im.width - w) * focus[0])
    y = int((im.height - h) * focus[1])
    return im.crop((x, y, x + w, y + h))


def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _ease_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


@dataclass
class _Beat:
    spec: ReelPalette
    pal: Palette
    table: np.ndarray                       # uint8 64^3 LUT
    thumb: Image.Image                      # reference fitted to the thumb box
    thumb_xy: list[tuple[int, int]] = field(default_factory=list)  # ring positions in canvas px
    status: str = ""


class _ClipReader:
    """Frames of the clips back to back, cover-fitted to the panel, read once through an ffmpeg pipe per clip."""

    def __init__(self, clips: list[Path], start: float, fps: int, w: int, h: int):
        self.clips, self.start, self.fps, self.w, self.h = clips, start, fps, w, h
        self.i, self.proc = 0, None
        self._open()

    def _open(self):
        if self.proc:
            self.proc.wait()
            self.proc.stdout.close()
        p = self.clips[self.i % len(self.clips)]
        ss = self.start if self.i == 0 else 0.0
        vf = (f"fps={self.fps},scale={self.w}:{self.h}:force_original_aspect_ratio=increase:flags=lanczos,"
              f"crop={self.w}:{self.h}:(iw-{self.w})/2:(ih-{self.h})*0.4")
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{ss:.3f}", "-i", str(p), "-vf", vf,
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

    def read(self) -> np.ndarray:
        n = self.w * self.h * 3
        for _ in range(len(self.clips) * 2 + 1):
            buf = self.proc.stdout.read(n)
            if len(buf) == n:
                return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            self.i += 1                                         # clip ended: next one (loops the list)
            self._open()
        raise RuntimeError("could not read frames from the clips")

    def close(self):
        if self.proc:   # stop the decoder we no longer read from (closing the pipe first makes it print EPIPE)
            self.proc.kill()
            self.proc.stdout.close()
            self.proc.wait()


def _status_for(spec: ReelPalette, pal: Palette) -> str:
    if spec.status:
        return spec.status
    return "Palette applied: " + " ".join(pal.hex())


def _sfx_track(spec: ReelSpec, beats: int, seconds: float, path: Path) -> Path:
    """Pops as each swatch lands, a whoosh on each wipe. Synthesized (wonhee.edit.sfx), seeded, -1 dBFS peak."""
    from wonhee.edit.sfx import sounds
    from wonhee.edit.sfx.dsp import SR
    from wonhee.edit.sfx.cues import write_wav

    out = np.zeros(int(seconds * SR) + SR, np.float64)

    def put(name: str, t: float, gain: float, seed: int):
        x, anchor = sounds.make(name, seed=seed, dur=0.6)
        i = int((t - anchor) * SR)
        if i < 0:
            x, i = x[-i:], 0
        j = min(len(out), i + len(x))
        out[i:j] += x[: j - i] * gain

    for b in range(beats):
        t0 = b * spec.beat - spec.preroll
        k = spec.palettes[b % len(spec.palettes)].k
        for s in range(k):
            land = t0 + spec.pull * (0.35 + 0.5 * (s + 1) / k)
            if 0 <= land < seconds:
                put("pop", land, 0.55, spec.seed * 101 + b * 13 + s)
        wipe = t0 + spec.pull + 0.05
        if 0 <= wipe < seconds:
            put("whoosh", wipe + 0.18, 0.5, spec.seed + b)
    out = out[: int(seconds * SR)]
    peak = np.abs(out).max() or 1.0
    mono = out / peak * 0.89
    return write_wav(path, np.stack([mono, mono]))


def render_reel(spec: ReelSpec, out: str | Path, *, base: Path | None = None, progress=None,
                stills: list[float] | None = None) -> dict:
    """Render the palette-pull reel to `out` (.mp4). Returns a report: seconds, frames, palettes (hex), levels.
    `stills`: reel times (s) to save as PNGs in the folder `out` instead of encoding (the storyboard pass)."""
    base = base or Path(".")
    th = THEMES[spec.theme]
    clips = [(base / c) if not Path(c).is_absolute() else Path(c) for c in spec.clips]
    for c in clips:
        if not c.exists():
            raise FileNotFoundError(c)
    pw, ph = PANEL[2] - PANEL[0], PANEL[3] - PANEL[1]
    tw = SPLIT - 18 - ROW[0]
    rh = ROW[3] - ROW[1]
    sx0, sx1 = SPLIT + 18, ROW[2]

    # source levels over all clips, so each palette stretches over the footage's real range
    samples = [f for c in clips for f in sample_frames(c, n=4, start=spec.clip_start if c == clips[0] else 0.0)]
    lo, hi = levels(samples)

    beats: list[_Beat] = []
    for bp in spec.palettes:
        if bp.colors:
            pal = from_hex(bp.colors, bp.name)
            thumb = Image.new("RGB", (tw, rh), tuple(int(v * 255) for v in pal.colors[len(pal.colors) // 2]))
        else:
            if not bp.ref:
                raise ValueError("each palette needs `ref` or `colors`")
            rp = (base / bp.ref) if not Path(bp.ref).is_absolute() else Path(bp.ref)
            src = Image.open(rp).convert("RGB")
            thumb = _cover(src, tw, rh, (0.5, 0.5))
            # pull from what the viewer sees (the thumb), so every ring lands on a visible spot
            pal = extract(np.asarray(thumb, np.float32) / 255, bp.k, spec.seed, bp.name)
        g = Grade(bp.strength, bp.keep_luma, bp.keep_chroma, lo, hi)
        b = _Beat(bp, pal, lut_u8(lut(pal, g)), thumb)
        b.thumb_xy = [(int(ROW[0] + x * tw), int(ROW[1] + y * rh)) for x, y in pal.points]
        b.status = _status_for(bp, pal)
        beats.append(b)

    n_beats = len(beats)
    seconds = n_beats * spec.beat if spec.loop else n_beats * spec.beat - spec.preroll
    n_frames = int(round(seconds * spec.fps))

    f_title = _font("Inter-VF.ttf", 58, 700)
    f_sub = _font("Inter-VF.ttf", 34, 420)
    f_label = _font("Inter-VF.ttf", 36, 600)
    f_status = _font("Inter-VF.ttf", 27, 450)
    f_badge = _font("Inter-VF.ttf", 32, 560)
    f_name = _font("Inter-VF.ttf", 34, 560)

    card = Image.new("RGB", (W, H), th["bg"])
    d = ImageDraw.Draw(card)
    d.text((X0, TITLE_Y), spec.title, font=f_title, fill=th["ink"])
    d.text((X0, SUB_Y), spec.subtitle, font=f_sub, fill=th["dim"])
    d.text((X0, LABEL_Y), spec.label, font=f_label, fill=th["ink"])
    label_w = d.textlength(spec.label, font=f_label)
    card_np = np.asarray(card, np.float32)

    panel_mask = _rounded_mask(pw, ph, RADIUS)
    thumb_mask = _rounded_mask(tw, rh, 24)
    strip_mask = _rounded_mask(sx1 - sx0, rh, 24)
    # soft shadow under the panel: draws the eye to the clip on a flat card
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).rounded_rectangle((PANEL[0], PANEL[1] + 14, PANEL[2], PANEL[3] + 14), RADIUS, fill=60)
    shadow = np.asarray(sh.filter(ImageFilter.GaussianBlur(22)), np.float32)[..., None] / 255
    if spec.theme == "light":
        card_np = card_np * (1 - shadow * 0.35)

    reader = _ClipReader(clips, spec.clip_start, spec.fps, pw, ph)
    if stills is not None:
        want = {min(n_frames - 1, max(0, int(round(t * spec.fps)))): t for t in stills}
        n_frames = max(want) + 1
        Path(out).mkdir(parents=True, exist_ok=True)
        saved = []
    tmp = Path(tempfile.mkdtemp(prefix="recolor-"))
    silent = tmp / "video.mp4"
    enc = None if stills is not None else subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(spec.fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(silent)], stdin=subprocess.PIPE)
    try:
        for fi in range(n_frames):
            t = fi / spec.fps + spec.preroll
            bi = int(t // spec.beat)
            tb = t - bi * spec.beat                                  # time inside this beat
            cur = beats[bi % len(beats)]
            prev = beats[(bi - 1) % len(beats)] if (bi > 0 or spec.loop) else None
            k = len(cur.pal.colors)
            frame = reader.read()

            # -- video panel: previous grade (or the original on beat 0) until the wipe, then the new grade
            wipe = _ease((tb - spec.pull - 0.05) / 0.5)
            old = apply_u8(frame, prev.table) if prev else frame
            if wipe <= 0:
                vid = old
            else:
                new = apply_u8(frame, cur.table)
                if wipe >= 1:
                    vid = new
                else:
                    # diagonal wipe with a soft 60 px edge, bottom-left to top-right
                    yy, xx = np.mgrid[0:ph, 0:pw]
                    diag = (xx + (ph - yy)) / (pw + ph)
                    a = np.clip((wipe * 1.12 - diag) / 0.06 + 0.5, 0, 1)[..., None]
                    vid = (new * a + old * (1 - a)).astype(np.uint8)
            canvas = card_np.copy()
            x0, y0 = PANEL[0], PANEL[1]
            canvas[y0:y0 + ph, x0:x0 + pw] = canvas[y0:y0 + ph, x0:x0 + pw] * (1 - panel_mask) + vid * panel_mask

            # -- reference thumb + strip
            ry0 = ROW[1]
            canvas[ry0:ry0 + rh, ROW[0]:ROW[0] + tw] = (canvas[ry0:ry0 + rh, ROW[0]:ROW[0] + tw] * (1 - thumb_mask)
                                                        + np.asarray(cur.thumb, np.float32) * thumb_mask)
            strip = np.empty((rh, sx1 - sx0, 3), np.float32)
            strip[:] = th["slot"]
            sw = (sx1 - sx0) / k
            for s in range(k):
                land = 0.35 + 0.5 * (s + 1) / k                     # fraction of `pull` when swatch s lands
                fill = _ease_out((tb / spec.pull - land) / 0.12)
                if fill > 0:
                    a, b_ = int(s * sw), int((s + 1) * sw) if s < k - 1 else sx1 - sx0
                    hgt = int(rh * fill)
                    strip[rh - hgt:, a:b_] = cur.pal.colors[s] * 255   # swatch rises from the bottom as it lands
            canvas[ry0:ry0 + rh, sx0:sx1] = canvas[ry0:ry0 + rh, sx0:sx1] * (1 - strip_mask) + strip * strip_mask

            img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
            dr = ImageDraw.Draw(img)
            # badge on the panel
            badge = spec.badge_before if (prev is None and wipe < 0.5) else spec.badge_after
            bw = dr.textlength(badge, font=f_badge)
            dr.text((PANEL[2] - 28 - bw + 2, PANEL[3] - 66 + 2), badge, font=f_badge, fill=(0, 0, 0))
            dr.text((PANEL[2] - 28 - bw, PANEL[3] - 66), badge, font=f_badge, fill=(255, 255, 255))
            # palette name on the thumb
            if cur.spec.name:   # on a dark pill: references are busy by nature (that is why they have a palette)
                nw = dr.textlength(cur.spec.name, font=f_name)
                bx1, by1 = SPLIT - 18 - 16, ROW[3] - 16
                bx0, by0 = bx1 - nw - 28, by1 - 52
                pill = Image.new("RGBA", img.size, (0, 0, 0, 0))
                ImageDraw.Draw(pill).rounded_rectangle((bx0, by0, bx1, by1), 26, fill=(0, 0, 0, 150))
                img.paste(pill, (0, 0), pill)
                dr = ImageDraw.Draw(img)
                dr.text((bx0 + 14, by0 + 7), cur.spec.name, font=f_name, fill=(255, 255, 255))
            # status line
            status = spec.pulling if tb < spec.pull else cur.status
            while dr.textlength(status, font=f_status) > X1 - (X0 + label_w + 16) and " " in status:
                status = status.rsplit(" ", 1)[0]             # drop trailing words (hex codes) until it fits
            dr.text((X0 + label_w + 16, LABEL_Y + 9), status, font=f_status, fill=th["dim"])

            # sampler rings: appear on the reference, hop around their spot, then fly into their slot
            for s in range(k):
                appear = _ease_out((tb / spec.pull - 0.04 * s) / 0.18)
                if appear <= 0:
                    continue
                land = 0.35 + 0.5 * (s + 1) / k
                fly = _ease((tb / spec.pull - (land - 0.28)) / 0.28)
                if fly >= 1:
                    continue
                px, py = cur.thumb_xy[s]
                jit = (1 - fly) * 6
                px += math.sin(tb * 7 + s * 1.7) * jit
                py += math.cos(tb * 6 + s * 2.3) * jit
                tx, ty = sx0 + (s + 0.5) * sw, ROW[1] + rh * 0.42
                arc = math.sin(fly * math.pi) * -48                     # hop over the gap, stays under the label
                cx, cy = px + (tx - px) * fly, py + (ty - py) * fly + arc
                r = (15 + 4 * (1 - abs(2 * fly - 1))) * appear
                col = tuple(int(v * 255) for v in cur.pal.colors[s])
                dr.ellipse((cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3), outline=(0, 0, 0), width=2)
                dr.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col, outline=th["ring"], width=4)

            if enc is None:
                if fi in want:
                    saved.append(str(Path(out) / f"still_{want[fi]:05.2f}.png"))
                    img.save(saved[-1])
                continue
            enc.stdin.write(img.tobytes())
            if progress and fi % spec.fps == 0:
                progress(f"frame {fi}/{n_frames}")
    finally:
        reader.close()
        if enc is not None:
            enc.stdin.close()
            enc.wait()
    if enc is None:
        tmp.rmdir()
        return {"stills": saved, "seconds": round(seconds, 2), "palettes": [b.pal.to_json() for b in beats]}

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(silent)]
    parts, labels = [], []
    if spec.sfx:
        cmd += ["-i", str(_sfx_track(spec, n_beats, seconds, tmp / "sfx.wav"))]
        parts.append(f"[{len(labels) + 1}:a]anull[a{len(labels)}]")
        labels.append(f"[a{len(labels)}]")
    if spec.clip_audio > 0:
        cmd += ["-ss", f"{spec.clip_start:.3f}", "-i", str(clips[0])]
        parts.append(f"[{len(labels) + 1}:a]volume={spec.clip_audio}[a{len(labels)}]")
        labels.append(f"[a{len(labels)}]")
    if parts:
        mix = f"{';'.join(parts)};{''.join(labels)}amix=inputs={len(labels)}:normalize=0,atrim=0:{seconds:.3f}[mix]"
        cmd += ["-filter_complex", mix, "-map", "0:v", "-map", "[mix]", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "copy", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    return {"out": str(out), "seconds": round(seconds, 2), "frames": n_frames,
            "palettes": [b.pal.to_json() for b in beats], "levels": [round(lo, 3), round(hi, 3)]}
