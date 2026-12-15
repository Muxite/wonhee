"""Illustrate a talking clip: a picture for every named thing, one-word captions, varied layouts.

Learned from the reel Muk named as "the kind of automated editing we want" (study:
docs/references/studies/sponge-hero-aresluna.md). Measured at 0.2 s on that reel:
- the speaker is on screen only ~35% of the time; every noun he names (Apple, Lisa, BlackBerry, Nokia, IBM, iOS,
  Windows, a book, a person) gets its own picture the moment it is said, held 0.6-2.4 s;
- captions are one word at a time in a big condensed editorial serif at ~57% height (the hook's first 3 s use a
  bold sans in 2-word chunks over a picture card);
- the vocabulary is small: card (a white-bordered picture over the lower half while he talks), band (a letterboxed
  16:9 picture on black), full (the picture fills the frame, handheld drift), stack (cards that pile up), credit
  (a dark panel with portraits and a label), a 1-frame white flash, and an end card that dims the last frame
  under the handle;
- hard cuts only, music bed ~18 dB under the voice.

Muk wants "better and more variety", so this engine adds split (picture top, speaker bottom), pip (speaker in a
corner over a full picture) and per-cue motion, and `plan` enforces a variety rule: no layout three times in a row,
full-frame runs for lists, the hook on a card.

A second style came from a math explainer Muk sent the same day (docs/references/studies/sponge-math-explainer.md):
`top` (screenshots, papers and book covers float in the upper third over his head), `eq` (TeX equations piling up
in the upper third), `plot` (a full-frame curve slide that draws on, points popping in after), `title` (heavy
yellow keyword caps: "STEP ONE", or a hook of white lines over one huge yellow line), `tier` (a tier board on the
lower half that fills in as each item is named), the `sans-word` caption and a 'Comment "WORD"' end. The generated
pieces live in `edit/explainer.py`; `Plan.preset("explainer")` sets the look.

The plan is plain JSON an agent can read and edit (`Plan`); `render` turns it into a 9:16 video frame by frame with
PIL and one ffmpeg encode. Frames, not seconds, are the unit when it matters: a cue starts on its word's first frame.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from pydantic import BaseModel, ConfigDict, Field

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
Layout = Literal["card", "stack", "band", "full", "split", "pip", "credit", "top", "layer", "eq", "plot", "title", "tier",
                 "none"]
Motion = Literal["push", "pull", "pan", "drift", "none"]
LAYOUTS = ("card", "stack", "band", "full", "split", "pip", "credit", "top", "layer", "eq", "plot", "title", "tier")
PICTURE_LAYOUTS = ("card", "stack", "band", "full", "split", "pip", "credit", "top", "layer")
NO_PICTURE = ("eq", "plot", "title")  # generated, never searched for
PILES = ("stack", "eq")  # consecutive cues of these layouts pile up instead of replacing each other


class Cue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str | None = Field(None, description="spoken word that starts the cue (case/punctuation-insensitive)")
    occ: int = Field(1, ge=1, description="which time the word is said")
    at: float | None = Field(None, ge=0, description="start in seconds (instead of word)")
    until: float | None = Field(None, description="end in seconds; default: the next cue's start, max hold")
    layout: Layout = "card"
    image: str | None = Field(None, description="picture or video file; filled by `collect` from query")
    query: str | None = Field(None, description="what to search for when image is empty")
    kind: Literal["photo", "logo", "screenshot"] = "photo"
    url: str | None = Field(None, description="screenshot this page instead of searching")
    motion: Motion = "drift"
    flash: bool = Field(False, description="1-2 white frames at the start")
    label: str | None = Field(None, description="credit layout: the line under the pictures")
    extra: list[str] = Field(default_factory=list, description="credit/stack/top: more pictures shown together")
    tex: str | None = Field(None, description="eq: the equation in TeX (mathtext subset), e.g. Av = \\lambda v")
    plot: dict | None = Field(None, description="plot: spec for edit.explainer.plot_layers (kind, eq/expr, points...)")
    highlight: list[list[float]] = Field(default_factory=list,
                                         description="yellow marker boxes on the picture, [x0,y0,x1,y1] fractions")
    tier: str | None = Field(None, description="tier: the row the item lands in (a Plan.tiers row name)")
    # composable overrides: any look of this sort is a plan, not new code
    track: int = Field(0, ge=0, le=9, description="cues on different tracks overlap; higher tracks draw on top")
    box: list[float] | None = Field(None, description="[cx, cy, w] fractions of the frame: where card/top/layer/eq/"
                                    "title/credit sit and how wide (overrides the layout's spot)")
    frame: Literal["card", "none", "round"] = Field("card", description="card/top/layer border: white card, bare "
                                                    "picture (logos, cut-outs) or rounded with no border")
    tilt: float = Field(0.0, ge=-30, le=30, description="degrees")
    opacity: float = Field(1.0, ge=0.05, le=1.0)
    color: str | None = Field(None, description="title/eq colour, e.g. #ffd400")


class Captions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    style: Literal["serif-word", "sans-word", "sans-chunk", "none"] = "serif-word"
    hook_s: float = Field(3.0, ge=0, description="first seconds use the hook style (sans, 2-word chunks)")
    y: float = Field(0.57, ge=0.05, le=0.95)
    size: int = 118
    hook_color: str = "#9ec0ff"
    font: str | None = Field(None, description="a file in wonhee/assets/fonts; default by style")
    color: str = "#ffffff"


class Tiers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[tuple[str, str]] = Field(description="(name, colour) top to bottom")
    at: float = Field(0.0, ge=0, description="the board appears at this second and stays")
    y: float = Field(0.53, description="top of the board, fraction of the height")
    h: float = Field(0.40, description="board height, fraction of the height")

    @classmethod
    def named(cls, names: list[str], **kw) -> "Tiers":
        from wonhee.edit.explainer import TIER_COLORS
        return cls(rows=[(n, TIER_COLORS[k % len(TIER_COLORS)]) for k, n in enumerate(names)], **kw)


class End(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handle: str = ""
    cta: str = Field("", description='call to action over the last seconds, e.g. Comment "MATH" (quoted part yellow)')
    seconds: float = Field(2.0, ge=0, le=8)
    dim: float = Field(0.6, ge=0, le=1)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video: str
    words: str | None = Field(None, description="words.json [{s, e, w}] in ms; made by `plan` if missing")
    size: tuple[int, int] = (1080, 1920)
    fps: float = 30.0
    max_hold: float = Field(2.6, description="longest a picture stays when nothing follows it")
    captions: Captions = Captions()
    cues: list[Cue] = []
    music: str | None = None
    music_db: float = -18.0
    end: End | None = None
    tiers: Tiers | None = None
    seed: int = 0

    def preset(self, name: str) -> "Plan":
        """Named looks. explainer: bold sans one-word captions low in the frame (above the board if there is one),
        no hook chunks (a `title` cue carries the hook), no dimming at the end."""
        if name == "explainer":
            self.captions = Captions(style="sans-word", hook_s=0.0, y=0.47 if self.tiers else 0.71, size=74)
            if self.end:
                self.end.dim = 0.0
        return self

    def resolve(self, base: Path) -> "Plan":
        def r(p):
            return p if p is None or Path(p).is_absolute() else str((base / p).resolve())
        self.video, self.words, self.music = r(self.video), r(self.words), r(self.music)
        for c in self.cues:
            c.image = r(c.image)
            c.extra = [r(x) for x in c.extra]
        return self


# ---- timing ---------------------------------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^\w']+", "", s.lower())


def find_word(words: list[dict], word: str, occ: int = 1) -> int | None:
    """Index of the occ-th spoken word matching `word`; multi-word cues match on their first word followed by the rest."""
    parts = [_norm(x) for x in word.split() if _norm(x)]
    if not parts:
        return None
    seen = 0
    for i in range(len(words)):
        if all(i + k < len(words) and _norm(words[i + k]["w"]) == parts[k] for k in range(len(parts))):
            seen += 1
            if seen == occ:
                return i
    return None


def windows(plan: Plan, words: list[dict], n_frames: int) -> tuple[list[tuple[int, int, Cue]], list[str]]:
    """(first_frame, last_frame, cue) per placed cue, in time order, plus the cues that could not be placed. A cue
    ends where the next starts, at `until`, or after max_hold, whichever is first."""
    fps = plan.fps
    starts, missing = [], []
    for c in plan.cues:
        if c.at is not None:
            starts.append((round(c.at * fps), c))
        elif c.word:
            i = find_word(words, c.word, c.occ)
            if i is None:
                missing.append(f"{c.word}#{c.occ}")
                continue
            starts.append((math.floor(words[i]["s"] / 1000 * fps), c))
        else:
            missing.append("cue with neither word nor at")
    starts.sort(key=lambda t: t[0])
    out = []
    end_limit = n_frames - 1 - (round(plan.end.seconds * fps) if plan.end else 0)
    for tr in sorted({c.track for _, c in starts}):
        mine = [(f0, c) for f0, c in starts if c.track == tr]
        for k, (f0, c) in enumerate(mine):
            nxt = mine[k + 1][0] - 1 if k + 1 < len(mine) else end_limit
            # an explicit `until` may hold past max_hold (a persistent layer); it still ends at the next cue
            f1 = min(nxt, round(c.until * fps) if c.until is not None else f0 + round(plan.max_hold * fps), end_limit)
            if f1 >= f0:
                out.append((f0, f1, c))
    out.sort(key=lambda w: (w[0], w[2].track))
    return out, missing


def caption_track(words: list[dict], cap: Captions, fps: float, n_frames: int) -> list[tuple[int, int, str, bool]]:
    """(first, last, text, is_hook) per caption event: one word each in the body (a short function word rides with
    the next one), 2-word chunks in the hook. A caption holds until the next one starts, at most 0.9 s past its word."""
    if cap.style == "none" or not words:
        return []
    small = {"a", "an", "the", "of", "to", "in", "on", "and", "for", "is", "it's", "i", "at", "by"}
    ev = []
    i = 0
    while i < len(words):
        w = words[i]
        hook = w["s"] / 1000 < cap.hook_s
        if hook or cap.style == "sans-chunk":
            j = min(i + 2, len(words))
            if hook and words[j - 1]["s"] / 1000 >= cap.hook_s:   # a chunk never straddles the hook's end
                j = i + 1
        else:
            j = i + 1
            if _norm(w["w"]) in small and i + 1 < len(words) and words[i + 1]["s"] - w["e"] < 150:
                j = i + 2
        text = " ".join(x["w"].strip() for x in words[i:j])
        ev.append([math.floor(words[i]["s"] / 1000 * fps), math.floor(words[j - 1]["e"] / 1000 * fps), text, hook])
        i = j
    for k in range(len(ev)):
        hold = ev[k][1] + round(0.9 * fps)
        ev[k][1] = min(hold, ev[k + 1][0] - 1 if k + 1 < len(ev) else n_frames - 1, n_frames - 1)
    return [tuple(e) for e in ev if e[1] >= e[0]]


# ---- drawing --------------------------------------------------------------------------------------------------------

def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def _cover(im: Image.Image, w: int, h: int, zoom: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> Image.Image:
    """Fill w x h with the picture (crop, uniform scale only), zoomed and shifted by fractions of the slack."""
    s = max(w / im.width, h / im.height) * zoom
    nw, nh = max(w, round(im.width * s)), max(h, round(im.height * s))
    big = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x = round((nw - w) / 2 + dx * (nw - w) / 2)
    y = round((nh - h) / 2 + dy * (nh - h) / 2)
    return big.crop((x, y, x + w, y + h))


def _fit(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    return im


def _card(im: Image.Image, w: int, h: int, border: int = 14, radius: int = 10) -> Image.Image:
    pic = _fit(im.convert("RGB"), w - 2 * border, h - 2 * border)
    card = Image.new("RGBA", (pic.width + 2 * border, pic.height + 2 * border), (255, 255, 255, 255))
    card.paste(pic, (border, border))
    mask = Image.new("L", card.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius, fill=255)
    card.putalpha(mask)
    return card


def _shadow(card: Image.Image, blur: int = 18, alpha: int = 110) -> Image.Image:
    pad = blur * 2
    sh = Image.new("RGBA", (card.width + 2 * pad, card.height + 2 * pad), (0, 0, 0, 0))
    a = card.getchannel("A").point(lambda v: alpha if v else 0)
    blk = Image.new("RGBA", card.size, (0, 0, 0, 255))
    blk.putalpha(a)
    sh.alpha_composite(blk, (pad, pad + blur // 3))
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    sh.alpha_composite(card, (pad, pad))
    return sh


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def _motion(m: Motion, t: float, seed: int) -> tuple[float, float, float]:
    """zoom, dx, dy at progress t in [0,1] (dx/dy are fractions of the crop slack, -1..1)."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 2)
    if m == "push":
        return 1.0 + 0.10 * t, 0.0, 0.0
    if m == "pull":
        return 1.10 - 0.10 * t, 0.0, 0.0
    if m == "pan":
        return 1.12, -0.8 + 1.6 * t, 0.0
    if m == "drift":  # the filmed-screen look: slow push plus a small handheld wander
        return (1.05 + 0.05 * t, 0.35 * math.sin(ph[0] + 2.1 * t * 3.14), 0.25 * math.sin(ph[1] + 1.7 * t * 3.14))
    return 1.0, 0.0, 0.0


class _Pics:
    """Picture cache (a video file gives one frame), plus `memo` for drawn pieces that do not change from frame to
    frame (a shadowed card at a given scale, a caption layer): blurring them per frame was 90% of render time."""

    def __init__(self):
        self._c: dict[str, Image.Image] = {}
        self._m: dict[tuple, object] = {}

    def memo(self, key: tuple, make):
        if key not in self._m:
            if len(self._m) > 400:
                self._m.clear()
            self._m[key] = make()
        return self._m[key]

    def get(self, path: str | None) -> Image.Image | None:
        if not path:
            return None
        if path not in self._c:
            p = Path(path)
            if not p.exists():
                return None
            try:
                self._c[path] = self._load(p)
            except Exception:  # noqa: BLE001 - an unreadable picture is reported as no_image, never a crash
                return None
        return self._c[path]

    def _load(self, p: Path) -> Image.Image:
        if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
            import io
            out = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(p), "-frames:v", "1", "-f",
                                  "image2pipe", "-vcodec", "png", "-"], capture_output=True)
            return Image.open(io.BytesIO(out.stdout)).convert("RGB")
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGBA")
        im.thumbnail((2200, 2200), Image.Resampling.LANCZOS)  # a 4000 px photo resized per frame is slow
        return im


def draw_cue(frame: Image.Image, c: Cue, pics: _Pics, t: float, f_in: int, stack: list[Cue], seed: int) -> Image.Image:
    """Compose one cue on top of the speaker frame. t: progress through the cue, f_in: frames since it started."""
    from wonhee.edit import explainer as ex
    W, H = frame.size
    pop = _ease(f_in / 4)  # cards land in 4 frames
    if c.layout == "plot" and c.plot:
        light = bool(c.plot.get("light"))
        base, marks = pics.memo(("plot", json.dumps(c.plot, sort_keys=True), W, H),
                                lambda: ex.plot_layers(c.plot, W, H, light=light))
        return ex.reveal(base, marks, t, light)
    if c.layout == "eq":
        out = frame.convert("RGBA")
        for k, s in enumerate(stack[-5:] if stack else [c]):
            if not s.tex:
                continue
            col = _hex(s.color) if s.color else (255, 255, 255)
            lay = pics.memo(("tex", s.tex, W, col), lambda s=s, col=col: ex.tex_layer(s.tex, round(H * 0.045), col))
            if lay.width > W * 0.86:
                lay = lay.resize((round(W * 0.86), max(1, round(lay.height * W * 0.86 / lay.width))))
            newest = s is c
            # a fixed spot per equation: first one centred high, later ones scattered round it
            r2 = np.random.default_rng(abs(hash(s.tex)) % 2**32)
            cx = 0.5 if k == 0 else float(r2.uniform(0.3, 0.7))
            cy = 0.09 + 0.06 * k + (float(r2.uniform(-0.01, 0.02)) if k else 0)
            if s.box:
                cx, cy = s.box[0], s.box[1]
            a = pop if newest else 0.75
            if a < 1:
                lay = lay.copy()
                lay.putalpha(lay.getchannel("A").point(lambda v, a=a: round(v * a)))
            out.alpha_composite(lay, (max(0, round(W * cx - lay.width / 2)), round(H * cy)))
        return out.convert("RGB")
    if c.layout == "title" and c.label:
        cx, cy, bw = c.box or (0.5, 0.60, 0.88)
        col = _hex(c.color) if c.color else ex.YELLOW
        lay = pics.memo(("title", c.label, W, bw, col), lambda: ex.title_layer(
            c.label, W, max_size=round(112 * W / 1080), width=bw, color=col))
        out = frame.convert("RGBA")
        sc = 0.9 + 0.1 * pop
        if sc < 0.999 or c.opacity < 1:
            lay = lay.resize((max(1, round(lay.width * sc)), max(1, round(lay.height * sc))))
            lay = _fade(lay, c.opacity)
        out.alpha_composite(lay, (round(W * cx - lay.width / 2), round(H * cy - lay.height / 2)))
        return out.convert("RGB")
    im = pics.get(c.image)
    if im is None:
        return frame
    if c.highlight:
        im = pics.memo(("hl", c.image, json.dumps(c.highlight)), lambda: ex.highlight(im, c.highlight))
    if c.layout in ("card", "top", "layer") and not c.extra and (
            c.layout == "layer" or c.box or c.frame != "card" or c.tilt or c.opacity < 1):
        # the general placed picture: any spot, size, border, tilt and opacity
        cx, cy, bw = c.box or {"card": (0.5, 0.76, 0.8), "top": (0.5, 0.15, 0.64), "layer": (0.5, 0.3, 0.5)}[c.layout]
        lay = pics.memo(("placed", c.image, json.dumps(c.highlight), W, H, bw, c.frame, c.tilt),
                        lambda: _framed(im, round(W * bw), round(H * 0.5), c.frame, c.tilt))
        sc = 0.92 + 0.08 * pop
        lay = _fade(lay.resize((max(1, round(lay.width * sc)), max(1, round(lay.height * sc)))), c.opacity * pop)
        z, dx, dy = _motion(c.motion, t, seed)
        out = frame.convert("RGBA")
        out.alpha_composite(lay, (round(W * cx - lay.width / 2 + dx * W * 0.01),
                                  round(H * cy - lay.height / 2 + dy * H * 0.006)))
        return out.convert("RGB")
    z, dx, dy = _motion(c.motion, t, seed)
    rgb = im.convert("RGB")
    if c.layout == "full":
        return _cover(rgb, W, H, z, dx, dy)
    if c.layout == "band":
        out = Image.new("RGB", (W, H), (0, 0, 0))
        bh = round(W * 9 / 16 * 1.05)
        out.paste(_cover(rgb, W, bh, z, dx, dy), (0, (H - bh) // 2 - round(H * 0.04)))
        return out
    if c.layout == "split":
        out = frame.copy()
        out.paste(_cover(rgb, W, H // 2, z, dx, dy), (0, 0))
        ImageDraw.Draw(out).rectangle((0, H // 2 - 3, W, H // 2 + 3), fill=(255, 255, 255))
        return out
    if c.layout == "pip":
        out = _cover(rgb, W, H, z, dx, dy)
        pw, ph = round(W * 0.34), round(H * 0.34 * 0.56)
        sp = _cover(frame, pw, round(pw * 16 / 9 * 0.6))
        sp = _card(sp, sp.width + 16, sp.height + 16, border=8)
        out = out.convert("RGBA")
        out.alpha_composite(_shadow(sp), (W - sp.width - round(W * 0.065), H - sp.height - round(H * 0.17)))
        return out.convert("RGB")
    out = frame.convert("RGBA")
    if c.layout in ("card", "stack"):
        group = stack if c.layout == "stack" else [c]
        rng = np.random.default_rng(seed)
        for k, s in enumerate(group):
            pim = pics.get(s.image)
            if pim is None:
                continue
            cw, ch = (round(W * 0.80), round(H * 0.34)) if c.layout == "card" else (round(W * 0.66), round(H * 0.28))
            ang = 0.0 if c.layout == "card" else float(rng.uniform(-4, 4))
            sc = round((0.92 + 0.08 * pop) if s is c else 1.0, 3)

            def make(pim=pim, sc=sc, ang=ang):
                card = _card(pim, cw, ch)
                card = card.resize((max(1, round(card.width * sc)), max(1, round(card.height * sc))))
                if ang:
                    card = card.rotate(ang, expand=True, resample=Image.Resampling.BICUBIC)
                return _shadow(card)
            sh = pics.memo(("card", s.image, cw, ch, sc, round(ang, 2)), make)
            x = (W - sh.width) // 2 + (k - (len(group) - 1) / 2) * round(W * 0.07)
            y = round(H * 0.76) - sh.height // 2 - k * round(H * 0.025)
            out.alpha_composite(sh, (int(x), int(y)))
        return out.convert("RGB")
    if c.layout == "top":
        group = [im, *[x for x in (pics.get(e) for e in c.extra) if x is not None]][:4]
        rng = np.random.default_rng(seed)
        if len(group) == 1:
            cw, ch = round(W * 0.64), round(H * 0.22)
            sh = pics.memo(("top", c.image, cw, ch, json.dumps(c.highlight)), lambda: _shadow(_card(im, cw, ch, 8, 8)))
            bob = round(H * 0.004 * math.sin(f_in / 9))
            out.alpha_composite(sh, ((W - sh.width) // 2, round(H * 0.035 + (1 - pop) * 30) + bob))
            return out.convert("RGB")
        n = len(group)
        for k, g in enumerate(group):
            cw, ch = round(W * 0.26), round(H * 0.15)
            ang = float(rng.uniform(-7, 7))
            key = ("topn", c.image, k, cw, ch, round(ang, 1))
            sh = pics.memo(key, lambda g=g, ang=ang: _shadow(_card(g, cw, ch, 6, 6).rotate(
                ang, expand=True, resample=Image.Resampling.BICUBIC)))
            appear = _ease((f_in - 3 * k) / 4)
            if appear <= 0:
                continue
            x = round(W * (0.06 + 0.88 * (k + 0.5) / n) - sh.width / 2)
            y = round(H * (0.03 + (0.07 if k % 2 else 0)) + (1 - appear) * 30)
            out.alpha_composite(sh, (x, y))
        return out.convert("RGB")
    if c.layout == "credit":
        panel = pics.memo(("credit", c.image, tuple(c.extra), c.label, W, H), lambda: _credit_panel(c, im, pics, W, H))
        y = round(H * 0.66 + (1 - pop) * 40)
        out.alpha_composite(panel, ((W - panel.width) // 2, y))
        return out.convert("RGB")
    return frame


def _hex(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _fade(lay: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return lay
    lay = lay.copy()
    lay.putalpha(lay.getchannel("A").point(lambda v: round(v * max(0.0, a))))
    return lay


def _framed(im: Image.Image, w: int, max_h: int, frame: str, tilt: float) -> Image.Image:
    """A picture at width w (height capped) as a white card, a rounded picture, or bare (alpha kept), tilted."""
    if frame == "none":
        lay = im.convert("RGBA").copy()
        lay.thumbnail((w, max_h), Image.Resampling.LANCZOS)
    elif frame == "round":
        pic = im.convert("RGB").copy()
        pic.thumbnail((w, max_h), Image.Resampling.LANCZOS)
        lay = pic.convert("RGBA")
        m = Image.new("L", lay.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, lay.width - 1, lay.height - 1), max(6, lay.width // 28), fill=255)
        lay.putalpha(m)
    else:
        lay = _card(im, w, max_h)
    if tilt:
        lay = lay.rotate(tilt, expand=True, resample=Image.Resampling.BICUBIC)
    return lay if frame == "none" else _shadow(lay)


def _credit_panel(c: Cue, im: Image.Image, pics: "_Pics", W: int, H: int) -> Image.Image:
    pw = round(W * 0.84)
    panel = Image.new("RGBA", (pw, round(H * 0.25)), (22, 22, 26, 235))
    m = Image.new("L", panel.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, panel.width - 1, panel.height - 1), 26, fill=255)
    panel.putalpha(m)
    faces = [x for x in [im, *[pics.get(e) for e in c.extra]] if x is not None][:3]
    tw = (pw - 40 - 12 * (len(faces) - 1)) // max(1, len(faces))
    for k, fimg in enumerate(faces):
        panel.paste(_cover(fimg.convert("RGB"), tw, round(panel.height * 0.68)), (20 + k * (tw + 12), 20))
    if c.label:
        f = _font("InterTight-VF.ttf", round(46 * W / 1080))
        d = ImageDraw.Draw(panel)
        tw2 = d.textlength(c.label, font=f)
        d.text(((pw - tw2) / 2, panel.height * 0.76), c.label, font=f, fill=(255, 255, 255))
    return _shadow(panel)


def draw_caption(frame: Image.Image, text: str, hook: bool, cap: Captions, pics: "_Pics | None" = None) -> Image.Image:
    """Draw one caption event. The serif style's blurred shadow + text is drawn once per event as a layer (memo)."""
    W, H = frame.size
    if cap.style == "sans-word" and not hook:
        from wonhee.edit import explainer as ex
        lay = (pics.memo(("sw", text, W, cap.size), lambda: ex.word_layer(text, W, cap.size)) if pics
               else ex.word_layer(text, W, cap.size))
        base = frame.convert("RGBA")
        base.alpha_composite(lay, ((W - lay.width) // 2, round(H * cap.y - lay.height / 2)))
        return base.convert("RGB")
    if pics is not None and not (hook or cap.style == "sans-chunk"):
        lay = pics.memo(("cap", text, W, H, cap.size, cap.y), lambda: _serif_layer(text, cap, W, H))
        base = frame.convert("RGBA")
        base.alpha_composite(lay[0], lay[1])
        return base.convert("RGB")
    d = ImageDraw.Draw(frame)
    if hook or cap.style == "sans-chunk":
        f = _font("Unbounded-VF.ttf", round(cap.size * 0.62))
        tw = d.textlength(text, font=f)
        d.text(((W - tw) / 2, H * 0.47), text, font=f, fill=cap.hook_color, stroke_width=max(3, round(7 * W / 1080)),
               stroke_fill=(20, 24, 48))
        return frame
    size = cap.size
    f = _font("InstrumentSerif-Regular.ttf", size)
    while d.textlength(text, font=f) > W * 0.94 and size > 50:
        size -= 6
        f = _font("InstrumentSerif-Regular.ttf", size)
    tw = d.textlength(text, font=f)
    # the reference's soft drop shadow: blurred dark copy under white
    sh = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text(((W - tw) / 2 + 3, H * cap.y - size * 0.55 + 5), text, font=f, fill=(0, 0, 0, 170))
    sh = sh.filter(ImageFilter.GaussianBlur(7))
    base = frame.convert("RGBA")
    base.alpha_composite(sh)
    ImageDraw.Draw(base).text(((W - tw) / 2, H * cap.y - size * 0.55), text, font=f, fill=(255, 255, 255))
    return base if frame.mode == "RGBA" else base.convert("RGB")


def _serif_layer(text: str, cap: Captions, W: int, H: int) -> tuple[Image.Image, tuple[int, int]]:
    lay = draw_caption(Image.new("RGBA", (W, H), (0, 0, 0, 0)), text, False, cap)
    box = lay.getbbox() or (0, 0, 1, 1)
    return lay.crop(box), (box[0], box[1])


def draw_end(frame: Image.Image, end: End, t: float) -> Image.Image:
    W, H = frame.size
    if end.cta:
        from wonhee.edit import explainer as ex
        lay = ex.cta_layer(end.cta, W, round(64 * W / 1080))
        a = _ease(t * 4)
        out = frame.convert("RGBA")
        if a < 1:
            lay.putalpha(lay.getchannel("A").point(lambda v: round(v * a)))
        out.alpha_composite(lay, ((W - lay.width) // 2, round(H * 0.22)))
        frame = out.convert("RGB")
    k = 1 - end.dim * _ease(t * 3)
    out = Image.fromarray((np.asarray(frame, dtype=np.float32) * k).astype(np.uint8))
    if end.handle:
        d = ImageDraw.Draw(out)
        f = _font("InterTight-VF.ttf", round(44 * W / 1080))
        tw = d.textlength(end.handle, font=f)
        a = round(255 * _ease(t * 3 - 0.3))
        lay = Image.new("RGBA", out.size, (0, 0, 0, 0))
        ImageDraw.Draw(lay).text(((W - tw) / 2, H * 0.31), end.handle, font=f, fill=(255, 255, 255, a))
        ImageDraw.Draw(lay).rounded_rectangle((W / 2 - 46, H * 0.31 - 120, W / 2 + 46, H * 0.31 - 28), 24,
                                              outline=(255, 255, 255, a), width=8)
        o = out.convert("RGBA")
        o.alpha_composite(lay)
        out = o.convert("RGB")
    return out


# ---- render ---------------------------------------------------------------------------------------------------------

def _probe(video: str) -> tuple[float, float, bool]:
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                   "format=duration:stream=codec_type,r_frame_rate", "-of", "json", video],
                                  capture_output=True, text=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    num, den = v["r_frame_rate"].split("/")
    return float(j["format"]["duration"]), float(num) / float(den), any(s["codec_type"] == "audio"
                                                                         for s in j["streams"])


def render(plan: Plan, out: Path, *, words: list[dict] | None = None, preview: bool = False,
           progress=None) -> dict:
    """Render the plan to `out` (H.264 + the source's audio, optional music bed). preview: half size, faster.
    Returns a report: placed cues, missing words, layout counts, frames."""
    W, H = plan.size
    if preview:
        W, H = W // 2, H // 2
    dur, src_fps, has_audio = _probe(plan.video)
    fps = plan.fps
    n = math.floor(dur * fps)
    if words is None:
        words = json.loads(Path(plan.words).read_text()) if plan.words and Path(plan.words).exists() else []
    wins, missing = windows(plan, words, n)
    cap = plan.captions.model_copy(update={"size": round(plan.captions.size * W / 1080)})
    caps = caption_track(words, cap, fps, n)
    pics = _Pics()
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", plan.video, "-vf",
                            f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = out.with_suffix(".video.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "19" if not preview else "26",
                            "-preset", "medium" if not preview else "veryfast", "-pix_fmt", "yuv420p", str(tmp_v)],
                           stdin=subprocess.PIPE)
    ci = 0
    stacks: dict[int, list[Cue]] = {}
    flashes = set()
    for f0, _, c in wins:
        if c.flash:
            flashes.update({f0, f0 + 1})
    last_frame = None
    try:
        for fi in range(n):
            raw = dec.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                if last_frame is None:
                    break
                fr = last_frame.copy()
            else:
                fr = Image.frombuffer("RGB", (W, H), raw)
                last_frame = fr
            cur = sorted([(f0, f1, c) for f0, f1, c in wins if f0 <= fi <= f1], key=lambda w: w[2].track)
            quiet = False  # a title or a named tier item replaces the word caption
            live_tracks = {c.track for _, _, c in cur}
            stacks = {tr: v for tr, v in stacks.items() if tr in live_tracks}
            for f0, f1, c in cur:
                stack = stacks.setdefault(c.track, [])
                if c.layout in PILES:
                    if not stack or stack[-1] is not c:
                        # a pile keeps growing while consecutive cues of the same layout follow each other
                        prev = [w for w in wins if w[1] == f0 - 1 and w[2].layout == c.layout and w[2].track == c.track]
                        if not prev or (stack and stack[-1].layout != c.layout):
                            stack.clear()
                        stack.append(c)
                else:
                    stack.clear()
                if c.layout != "tier":
                    fr = draw_cue(fr, c, pics, (fi - f0) / max(1, f1 - f0), fi - f0, stack, plan.seed + f0)
                quiet = quiet or c.layout == "title" or (c.layout == "tier" and (fi - f0) < 0.7 * (f1 - f0 + 1))
            if plan.tiers and fi >= round(plan.tiers.at * fps):
                fr = _draw_tiers(fr, plan.tiers, wins, fi, pics)
            if fi in flashes:
                fr = Image.blend(fr, Image.new("RGB", fr.size, (255, 255, 255)), 0.85)
            while ci < len(caps) and caps[ci][1] < fi:
                ci += 1
            if not quiet and ci < len(caps) and caps[ci][0] <= fi <= caps[ci][1]:
                fr = draw_caption(fr, caps[ci][2], caps[ci][3], cap, pics)
            if plan.end and fi >= n - round(plan.end.seconds * fps):
                fr = draw_end(fr, plan.end, (fi - (n - round(plan.end.seconds * fps))) / max(1, plan.end.seconds * fps))
            enc.stdin.write(fr.tobytes())
            if progress and fi % 150 == 0:
                progress(f"illustrate: frame {fi}/{n}")
    finally:
        enc.stdin.close()
        enc.wait()
        dec.stdout.close()
        dec.wait()
    # audio: the source's voice, plus an optional bed ducked under it
    args = ["ffmpeg", "-v", "error", "-y", "-i", str(tmp_v)]
    if has_audio:
        args += ["-i", plan.video]
    if plan.music:
        args += ["-stream_loop", "-1", "-i", plan.music]
    if has_audio and plan.music:
        args += ["-filter_complex", f"[2:a]volume={plan.music_db}dB[m];[1:a][m]amix=inputs=2:normalize=0:"
                 "duration=first[a]", "-map", "0:v", "-map", "[a]"]
    elif has_audio:
        args += ["-map", "0:v", "-map", "1:a"]
    elif plan.music:
        args += ["-map", "0:v", "-map", "1:a", "-shortest"]
    args += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(out)]
    subprocess.run(args, check=True)
    tmp_v.unlink(missing_ok=True)
    counts: dict[str, int] = {}
    for _, _, c in wins:
        counts[c.layout] = counts.get(c.layout, 0) + 1
    covered = sum(f1 - f0 + 1 for f0, f1, c in wins if c.layout in ("full", "band", "pip", "split", "plot"))
    return {"out": str(out), "frames": n, "fps": fps, "cues": len(wins), "missing": missing,
            "layouts": counts, "captions": len(caps),
            "speaker_hidden_share": round(covered / max(1, n), 2),
            "no_image": [c.word or c.at for _, _, c in wins if c.layout in PICTURE_LAYOUTS and not pics.get(c.image)]}


def _draw_tiers(frame: Image.Image, tiers: Tiers, wins, fi: int, pics: _Pics) -> Image.Image:
    """The board with every item whose cue has ended placed in its row; the item being named pops up as a card
    over the board (yellow name above it), then flies into its slot over the last 30% of its cue."""
    from wonhee.edit import explainer as ex
    W, H = frame.size
    names = [r[0].lower() for r in tiers.rows]
    tier_cues = [(f0, f1, c) for f0, f1, c in wins if c.layout == "tier"]
    done = [(c, names.index(c.tier.lower())) for f0, f1, c in tier_cues
            if f1 < fi and c.tier and c.tier.lower() in names]

    def thumb(c: Cue) -> Image.Image:
        return pics.memo(("tierthumb", c.image, c.label), lambda: ex.item_card(pics.get(c.image), c.label or "", W))

    def make():
        items = [[thumb(c) for c, r in done if r == k] for k in range(len(names))]
        return ex.tier_board(list(tiers.rows), items, W, H, y=tiers.y, h=tiers.h)
    board, (bx, by), slots = pics.memo(("tiers", W, H, tuple(id(c) for c, _ in done)), make)
    out = frame.convert("RGBA")
    out.alpha_composite(board, (bx, by))
    live = [(f0, f1, c) for f0, f1, c in tier_cues if f0 <= fi <= f1]
    if live:
        f0, f1, c = live[0]
        t = (fi - f0) / max(1, f1 - f0)
        card = thumb(c)
        row = names.index(c.tier.lower()) if c.tier and c.tier.lower() in names else None
        if t < 0.7 or row is None:
            sc = 0.85 + 0.15 * ex.ease((fi - f0) / 4)
            cx, cy, cw = W / 2, H * 0.60, card.width * sc
            if c.label:
                lay = pics.memo(("tiername", c.label, W), lambda: ex.word_layer(c.label, W, round(66 * W / 1080),
                                                                                  ex.YELLOW))
                out.alpha_composite(lay, ((W - lay.width) // 2, round(H * 0.47 - lay.height / 2)))
        else:
            k = ex.ease((t - 0.7) / 0.3)
            x0, y0, x1, y1 = slots[row]
            tw = (y1 - y0) * card.width / card.height
            cx = ex.lerp(W / 2, bx + x0 + tw / 2, k)
            cy = ex.lerp(H * 0.60, by + (y0 + y1) / 2, k)
            cw = ex.lerp(card.width, tw, k)
        ch = cw * card.height / card.width
        im = card.resize((max(1, round(cw)), max(1, round(ch))))
        out.alpha_composite(_shadow(im, blur=10) if cw > W * 0.3 else im,
                            (round(cx - im.width / 2) - (20 if cw > W * 0.3 else 0),
                             round(cy - im.height / 2) - (20 if cw > W * 0.3 else 0)))
    return out.convert("RGB")


# ---- planning helpers -------------------------------------------------------------------------------------------------

def vary(cues: list[Cue], seed: int = 0) -> list[Cue]:
    """The variety rule: no layout three times in a row (the third is swapped for the least-used fitting one), the
    first cue is a card (the hook keeps the face), and a run of 3+ cues under 1.2 s apart stays full-frame (a list
    montage reads best full)."""
    rng = np.random.default_rng(seed)
    for i, c in enumerate(cues):
        if c.layout not in PICTURE_LAYOUTS:
            continue  # generated layouts (eq, plot, title, tier) follow the talk, not the variety rule
        if i == 0 and c.layout in ("full", "band"):
            c.layout = "card"
        if i >= 2 and cues[i - 1].layout == c.layout == cues[i - 2].layout and c.layout != "full":
            used = {lay: sum(1 for x in cues if x.layout == lay) for lay in ("band", "split", "pip", "card", "full")}
            opts = sorted(used, key=lambda k: (used[k], rng.random()))
            c.layout = next(o for o in opts if o != c.layout)
    return cues


def sheet(video: Path, out: Path, fps: float = 2.0, cols: int = 10, tile_w: int = 160) -> Path:
    """A contact sheet of the render (2 fps by default) for a quick look."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                    f"fps={fps},scale={tile_w}:-2,drawtext=fontfile={FONTS / 'NotoSans-Bold.ttf'}:"
                    f"text='%{{pts\\:hms}}':x=3:y=3:fontsize=13:fontcolor=yellow:box=1:boxcolor=black@0.6,"
                    f"tile={cols}x{max(1, math.ceil(_probe(str(video))[0] * fps / cols))}",
                    "-frames:v", "1", str(out)], check=True)
    return out
