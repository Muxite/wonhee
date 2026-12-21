"""Board carousels: a title in the middle of a slide, cards placed around it, a short caption under each card.

The format is the "one method per card" teaching carousel (spec: docs/specs/2026-12-15-board-carousel.md). The engine
only lays out, draws and measures. The copy, the numbers in a chart and the pictures come from the deck JSON, so a model
writing a deck can never invent a value on a card it did not put in the spec.

Four looks ship as presets (`style`): `elegant` (black, condensed serif, slight tilts, one yellow accent), `chaos`
(consistent chaos: overlapping taped cards, paper captions, marker scribbles, two colours), `y2k` (2000s/2010s chaos:
glossy gradient, retro window chrome, chrome title, sparkles, starbursts, digicam grade) and `techpunk` (noise shader
background, HUD frames, mono type, glitch title, scanlines). A preset is only a default theme; every field can be
overridden in the deck.

Tiles are drawn at 2x and downsampled after rotation, so tilted text stays crisp. PIL, numpy and matplotlib; no DB.
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
from pydantic import BaseModel, ConfigDict, Field, field_validator

from wonhee.edit.text import font_for

SS = 2  # supersampling for tiles and decor
SIZES = {"3:4": (1080, 1440), "4:5": (1080, 1350), "1:1": (1080, 1080), "9:16": (1080, 1920)}


def _mono_path(bold: bool) -> str:
    import matplotlib
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name)


def font(role: str, px: int) -> ImageFont.FreeTypeFont:
    px = max(6, int(px))
    if role in ("mono", "mono_bold"):
        return ImageFont.truetype(_mono_path(role == "mono_bold"), px)
    return font_for(role, px)


def rgb(c: str | tuple, alpha: int | None = None) -> tuple:
    if isinstance(c, tuple):
        t = c
    else:
        t = ImageOps.colorize(Image.new("L", (1, 1)), c, c).getpixel((0, 0))  # any PIL colour string
    return (*t[:3], alpha) if alpha is not None else tuple(t[:3])


# --------------------------------------------------------------------------------------------------------- spec


class Theme(BaseModel):
    """Colours, fonts and finish. `bg` is one colour or a list (a vertical gradient). `bg_art` names a wonhee.art effect
    (or `shader:warp|fbm|bands`, a built-in noise shader) drawn over `bg` at `bg_art_opacity`."""
    model_config = ConfigDict(extra="forbid")
    bg: str | list[str] = "#000000"
    bg_art: str | None = None
    bg_art_palette: str = "hue:160:dark:analogous"
    bg_art_opacity: float = Field(default=1.0, ge=0, le=1)
    grain: float = Field(default=0.0, ge=0, le=0.3)
    scanlines: float = Field(default=0.0, ge=0, le=0.6)
    ink: str = "#ffffff"
    muted: str = "#797979"
    accent: str = "#f0c824"
    accent2: str = "#e5653e"
    card: str = "#111111"
    card_line: str = "#262626"
    title_role: str = "editorial"
    title_fx: Literal["none", "chrome", "glitch", "shadow", "outline", "hard"] = "none"
    title_case: Literal["none", "upper", "lower"] = "none"
    title_line_height: float = 0.86
    title_tracking: float = 0.0
    kicker_role: str = "grotesk"
    caption_role: str = "grotesk"
    caption_tracking: float = -0.035
    caption_size: float = Field(default=0.0375, gt=0.01, le=0.08)  # glyph size, fraction of the slide width
    caption_case: Literal["none", "upper", "lower"] = "none"
    caption_box: Literal["none", "paper", "band", "glow", "tag", "tip"] = "none"
    caption_prefix: str = ""
    ui_role: str = "ui"
    handle_role: str = "ui_medium"
    tilt: float = Field(default=4.0, ge=0, le=25)  # seeded tilt range (degrees) for tiles without `rotate`
    radius: float = Field(default=0.018, ge=0, le=0.08)  # card corner radius, fraction of the width
    shadow: float = Field(default=0.55, ge=0, le=1)
    frame: Literal["plain", "tape", "polaroid", "window", "hud", "sticker", "phone", "torn", "win98"] = "plain"
    image_fx: str | None = None  # a wonhee.art grade applied to every image tile without its own `fx`
    chart_cmap: str = "plasma"
    chart_font: str = "mono"


STYLES: dict[str, dict[str, Any]] = {
    "elegant": {},
    "chaos": {
        "bg": "#efe9df", "ink": "#141414", "muted": "#6b655c", "accent": "#ff3b1f", "accent2": "#1f4dff",
        "card": "#fbfaf6", "card_line": "#d9d2c4", "title_role": "condensed", "title_case": "upper",
        "title_line_height": 0.84, "title_fx": "shadow", "kicker_role": "marker", "caption_role": "grotesk",
        "caption_box": "paper", "caption_size": 0.034, "tilt": 9.0, "radius": 0.004, "shadow": 0.35, "frame": "tape",
        "grain": 0.06, "chart_cmap": "autumn", "handle_role": "marker",
    },
    "y2k": {
        "bg": ["#9fd8ff", "#e9c6ff", "#ffd1ec"], "ink": "#14143c", "muted": "#5b5b8a", "accent": "#ff2fb4",
        "accent2": "#1aa7ff", "card": "#ffffff", "card_line": "#7a8bd8", "title_role": "extended", "title_fx": "chrome",
        "title_line_height": 0.95, "kicker_role": "pixel", "caption_role": "caption_round", "caption_box": "glow",
        "caption_tracking": -0.01, "caption_size": 0.034, "tilt": 7.0, "radius": 0.012, "shadow": 0.4,
        "frame": "window", "image_fx": "grade-y2k-digicam", "chart_cmap": "cool", "chart_font": "pixel",
        "handle_role": "pixel", "grain": 0.03,
    },
    "techpunk": {
        "bg": "#050608", "bg_art": "shader:warp", "bg_art_opacity": 0.42, "bg_art_palette": "hue:150:dark:mono", "ink": "#e8ffe9", "muted": "#5f7466",
        "accent": "#b6ff1f", "accent2": "#ff2a55", "card": "#07090b", "card_line": "#1f3a2a", "title_role": "extended",
        "title_fx": "glitch", "title_case": "upper", "title_line_height": 0.9, "title_tracking": -0.02,
        "kicker_role": "mono", "caption_role": "mono_bold", "caption_case": "upper", "caption_tracking": 0.0,
        "caption_size": 0.029, "caption_box": "tag", "caption_prefix": "// ", "tilt": 0.0, "radius": 0.0,
        "shadow": 0.0, "frame": "hud", "scanlines": 0.25, "grain": 0.05, "chart_cmap": "viridis",
        "handle_role": "mono", "image_fx": "feature-edge-glitch",
    },
    # International Typographic Style: white ground, black bold grotesk set tight, one red, a flat grid, no tilt,
    # no shadow, no rounded corners. Pictures stay square-cut and ungraded.
    # Windows 98 desktop: flat teal ground, grey bevelled windows, navy title bars, yellow tooltip captions. Hard-edged,
    # no glow, no gradient except the title bar. The frame (bevel windows, taskbar, dialogs) is what reads as Win98.
    "win98": {
        "bg": "#008080", "ink": "#ffffff", "muted": "#d4f0f0", "accent": "#ffff00", "accent2": "#ff8080",
        "card": "#c0c0c0", "card_line": "#808080", "title_role": "sys", "title_fx": "hard", "title_line_height": 0.95,
        "title_tracking": -0.01, "kicker_role": "sys", "caption_role": "sys", "caption_tracking": 0.0,
        "caption_size": 0.034, "caption_box": "tip", "tilt": 0.0, "radius": 0.0, "shadow": 0.0, "frame": "win98",
        "chart_cmap": "Blues", "chart_font": "ui", "handle_role": "sys",
    },
    "swiss": {
        "bg": "#f4f3ef", "ink": "#111111", "muted": "#555555", "accent": "#e30613", "accent2": "#111111",
        "card": "#ffffff", "card_line": "#111111", "title_role": "grotesk", "title_case": "lower",
        "title_line_height": 0.86, "title_tracking": -0.045, "kicker_role": "grotesk", "caption_role": "grotesk",
        "caption_tracking": -0.02, "caption_size": 0.03, "tilt": 0.0, "radius": 0.0, "shadow": 0.0,
        "frame": "plain", "chart_cmap": "Greys", "chart_font": "ui", "handle_role": "ui_medium",
    },
}


class Badge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    pos: Literal["tl", "tr", "bl", "br"] = "tl"
    style: Literal["light", "dark", "accent"] = "light"


class Chart(BaseModel):
    """Numbers drawn as a dark chart. Every value comes from here: the engine never makes one up."""
    model_config = ConfigDict(extra="forbid")
    type: Literal["bar", "line", "lines", "scatter", "area", "heat", "hist"] = "bar"
    title: str = ""
    x: list[float | str] | None = None
    y: list[float] | None = None
    series: list[list[float]] | None = None
    names: list[str] | None = None
    matrix: list[list[float]] | None = None
    xlabel: str = ""
    ylabel: str = ""
    log_x: bool = False
    log_y: bool = False
    cmap: str | None = None
    color: str | None = None
    bins: int = 30
    labels_every: int = 0  # bar: label every n-th bar with its value (0 = none)


class Tile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["image", "fan", "chart", "code", "prompt", "toggle", "pill", "stat", "flow", "files", "words",
                  "metrics", "text", "dialog"]
    at: tuple[float, float] | None = None  # centre, fractions of the slide; None = the next ring slot
    w: float = Field(default=0.27, gt=0.03, le=1.2)  # width, fraction of the slide width
    aspect: float | None = Field(default=None, gt=0.05, le=4)  # height / width; None = natural
    rotate: float | None = Field(default=None, ge=-45, le=45)
    caption: str = ""
    caption_side: Literal["below", "above"] = "below"
    caption_w: float | None = None  # wrap width, fraction of the slide width (default: max(tile, 0.3))
    frame: Literal["auto", "none", "plain", "tape", "polaroid", "window", "hud", "sticker", "phone", "torn", "win98"] = "auto"
    label: str = ""  # window title / HUD label
    z: int = 0
    # image / fan
    src: str | None = None
    srcs: list[str] | None = None
    grade: Literal["none", "mono", "dim"] = "none"
    fx: str | None = None  # a wonhee.art effect applied with the image as its source ("none" disables the style's)
    focus: tuple[float, float] = (0.5, 0.5)
    badges: list[Badge] = []
    # chart
    chart: Chart | None = None
    # code / prompt / text / words / files / flow / pill / stat / toggle
    path: str = ""
    text: str = ""
    lines: list[str] | None = None
    size: float | None = Field(default=None, gt=0.01, le=1.0)  # glyph size, fraction of the tile width
    role: str | None = None
    colour: str | None = None
    align: Literal["left", "center", "right"] = "center"
    items: list[str] | None = None
    hi: int = 0
    on: bool = True
    suffix: str = ""
    attach: str | None = None  # prompt: an attached file's name
    attach_src: str | None = None
    # metrics
    title: str = ""
    tabs: list[str] | None = None
    range: str = ""
    boxes: list[tuple[str, str]] | None = None
    spark: list[float] | None = None
    time: str = ""

    @field_validator("src", "attach_src")
    @classmethod
    def _src(cls, v):
        return v


class Decor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["tape", "burst", "sparkle", "scribble", "arrow", "cross", "barcode", "stamp", "label", "brackets",
                  "star", "dots", "taskbar", "icon", "cursor", "hourglass"]
    at: tuple[float, float] = (0.5, 0.5)
    to: tuple[float, float] | None = None  # arrow end
    w: float = Field(default=0.12, gt=0.005, le=1.2)
    h: float | None = None
    rotate: float = 0.0
    text: str = ""
    colour: str | None = None
    z: int = 1  # 0: under the tiles, 1: over them


class Slide(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = ""
    kicker: str = ""
    sub: str = ""
    title_at: tuple[float, float] = (0.5, 0.5)
    title_w: float = Field(default=0.34, gt=0.05, le=0.95)  # the widest title line, fraction of the width
    title_max: float = Field(default=0.16, gt=0.02, le=0.4)  # cap on the title glyph size, fraction of the width
    handle: bool = True
    tiles: list[Tile] = []
    decor: list[Decor] = []
    seed: int | None = None


class Deck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    style: Literal["elegant", "chaos", "y2k", "techpunk", "swiss", "win98"] = "elegant"
    size: str = "3:4"
    theme: dict[str, Any] = {}
    handle: str = ""
    seed: int = 0
    slides: list[Slide] = Field(min_length=1, max_length=20)

    def resolved_theme(self) -> Theme:
        return Theme(**{**STYLES[self.style], **self.theme})

    def canvas(self) -> tuple[int, int]:
        if self.size in SIZES:
            return SIZES[self.size]
        w, h = (int(v) for v in self.size.lower().split("x"))
        return w, h

    def resolve(self, base: Path) -> None:
        """Make relative image paths absolute, relative to the deck file first, then the working directory."""
        def fix(p: str | None) -> str | None:
            if not p or p.startswith(("art:", "shader:")):
                return p
            m = VIDEO_AT.match(p)
            at = f"@{m.group(2)}" if m else ""
            q = Path(m.group(1) if m else p).expanduser()
            if not q.is_absolute() and (base / q).exists():
                return str(base / q) + at
            return str(q) + at
        for s in self.slides:
            for t in s.tiles:
                t.src, t.attach_src = fix(t.src), fix(t.attach_src)
                if t.srcs:
                    t.srcs = [fix(p) for p in t.srcs]

    def image_paths(self) -> list[str]:
        out = []
        for s in self.slides:
            for t in s.tiles:
                out += [VIDEO_AT.sub(r"\1", p) for p in [t.src, t.attach_src, *(t.srcs or [])]
                        if p and not p.startswith(("art:", "shader:"))]
        return out


# --------------------------------------------------------------------------------------------------------- text


def _case(s: str, case: str) -> str:
    return s.upper() if case == "upper" else s.lower() if case == "lower" else s


def parse_rich(text: str) -> list[tuple[str, str]]:
    """`*word*` -> accent, `~word~` -> accent2, rest -> ink. Returns [(run, key)]."""
    out, key, buf = [], "ink", ""
    for ch in text:
        if ch in "*~":
            target = "accent" if ch == "*" else "accent2"
            if buf:
                out.append((buf, key))
            buf, key = "", ("ink" if key == target else target)
        else:
            buf += ch
    if buf:
        out.append((buf, key))
    return out


def _run_w(f: ImageFont.FreeTypeFont, s: str, track: float) -> float:
    if not s:
        return 0.0
    if track == 0:
        return f.getlength(s)
    return sum(f.getlength(c) for c in s) + track * f.size * (len(s) - 1)


def layout_rich(text: str, f: ImageFont.FreeTypeFont, max_w: float, track: float = 0.0) -> list[list[tuple[str, str]]]:
    """Greedy word wrap keeping colour runs. Explicit newlines break lines."""
    lines: list[list[tuple[str, str]]] = []
    for para in text.split("\n"):
        words: list[tuple[str, str]] = []
        for run, key in parse_rich(para):
            for i, part in enumerate(re.split(r"( )", run)):
                if part:
                    words.append((part, key))
        line: list[tuple[str, str]] = []
        for word, key in words:
            trial = line + [(word, key)]
            if line and _run_w(f, "".join(w for w, _ in trial).rstrip(), track) > max_w and word != " ":
                while line and line[-1][0] == " ":
                    line.pop()
                lines.append(line)
                line = [] if word == " " else [(word, key)]
            else:
                line = trial
        while line and line[-1][0] == " ":
            line.pop()
        lines.append(line)
    return lines


def draw_rich(d: ImageDraw.ImageDraw, lines, f, cx: float, y: float, colours: dict[str, tuple], *, track: float = 0.0,
              pitch: float = 1.0, align: str = "center", left: float | None = None) -> tuple[float, float, float, float]:
    """Draw laid-out lines; returns the ink box (x0, y0, x1, y1)."""
    asc, desc = f.getmetrics()
    lh = f.size * pitch
    x0s, x1s = [], []
    top = y
    for li, line in enumerate(lines):
        lw = _run_w(f, "".join(w for w, _ in line), track)
        if align == "center":
            x = cx - lw / 2
        elif align == "left":
            x = left if left is not None else cx
        else:
            x = cx - lw
        x0s.append(x)
        x1s.append(x + lw)
        yy = y + li * lh
        for word, key in line:
            col = colours.get(key, colours["ink"])
            if track == 0:
                d.text((x, yy), word, font=f, fill=col)
                x += f.getlength(word)
            else:
                for c in word:
                    d.text((x, yy), c, font=f, fill=col)
                    x += f.getlength(c) + track * f.size
    bottom = y + (len(lines) - 1) * lh + asc + desc
    return (min(x0s or [cx]), top, max(x1s or [cx]), bottom)


def text_block_size(lines, f, track: float, pitch: float) -> tuple[float, float]:
    asc, desc = f.getmetrics()
    w = max((_run_w(f, "".join(w for w, _ in ln), track) for ln in lines), default=0)
    return w, (len(lines) - 1) * f.size * pitch + asc + desc


# --------------------------------------------------------------------------------------------------------- images


_ART_CACHE: dict[tuple, np.ndarray] = {}


def art_image(spec: str, size: tuple[int, int], seed: int = 0, source: np.ndarray | None = None) -> Image.Image:
    """`art:<effect>[?palette=..&seed=..]` or `shader:<name>` -> an RGB image of `size`."""
    name, _, query = spec.split(":", 1)[1].partition("?")
    q = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
    seed = int(q.pop("seed", seed))
    palette = q.pop("palette", "ember")
    if spec.startswith("shader:"):
        return shader(name, size, seed, palette)
    from wonhee.art.compose import render_effect
    from wonhee.art.registry import discover
    discover()
    params = {k: (float(v) if re.fullmatch(r"-?[\d.]+", v) else v) for k, v in q.items()}
    key = (name, size, seed, palette, tuple(sorted(params.items())), None if source is None else source.tobytes()[:64])
    if key not in _ART_CACHE:
        _ART_CACHE[key] = render_effect(name, size=size, seed=seed, palette=palette, params=params, source=source)
    arr = _ART_CACHE[key]
    return Image.fromarray((arr * 255 + 0.5).astype(np.uint8)).resize(size, Image.LANCZOS)


def _value_noise(h: int, w: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.random((cells + 1, int(cells * w / h) + 2)).astype(np.float32)
    im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255


def shader(name: str, size: tuple[int, int], seed: int, palette: str) -> Image.Image:
    """Built-in noise shaders (numpy, deterministic): `warp` domain-warped fbm cut into thin contour bands with a
    pixel-sorted streak field; `fbm` soft fractal noise; `bands` hard posterised noise. Coloured from the art palette."""
    from wonhee.art.compose import _palette
    W, H = size
    rng = np.random.default_rng(seed)
    fbm = lambda: sum(_value_noise(H, W, c, rng) / (i + 1) for i, c in enumerate((3, 7, 15, 31))) / 2.083
    n = fbm()
    if name in ("warp", "bands"):
        wx, wy = fbm() - 0.5, fbm() - 0.5
        yy, xx = np.mgrid[0:H, 0:W]
        sx = np.clip(xx + wx * W * 0.25, 0, W - 1).astype(int)
        sy = np.clip(yy + wy * H * 0.25, 0, H - 1).astype(int)
        n = n[sy, sx]
    pal = _palette(palette)
    ramp = pal.ramp(256)
    if name == "warp":
        bands = np.abs(((n * 18) % 1.0) - 0.5) * 2  # thin contour lines where the band value wraps
        line = np.clip(1 - bands / 0.08, 0, 1)
        t = n * 0.55 + line * 0.45
        # pixel-sort streaks: rows of bright runs smeared sideways, the "shader glitch" texture
        streak = np.asarray(Image.fromarray((t * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(0)), np.float32) / 255
        rows = rng.random(H) < 0.08
        streak[rows] = np.maximum.accumulate(streak[rows], axis=1) * 0.9
        t = np.clip(np.maximum(t, streak * 0.8), 0, 1)
    elif name == "bands":
        t = np.floor(n * 7) / 6
    else:
        t = n
    t = np.clip((t - t.min()) / max(1e-6, t.max() - t.min()), 0, 1)
    arr = ramp[(t * 255).astype(int)]
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


VIDEO_AT = re.compile(r"^(.+\.(?:mp4|mov|mkv|webm|m4v))@([\d.]+)$", re.I)


def video_frame(path: str, t: float) -> Image.Image:
    """One real frame of a video at `t` seconds (ffmpeg, accurate seek)."""
    import subprocess
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ss", f"{t:.3f}", "-frames:v", "1", "-f", "image2pipe",
                        "-vcodec", "png", "-"], capture_output=True, check=True)
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


def load_picture(src: str, size: tuple[int, int], focus=(0.5, 0.5), seed: int = 0) -> Image.Image:
    if src.startswith(("art:", "shader:")):
        return art_image(src, size, seed)
    m = VIDEO_AT.match(src)
    if m:
        return ImageOps.fit(video_frame(m.group(1), float(m.group(2))), size, Image.LANCZOS, centering=focus)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return ImageOps.fit(im, size, Image.LANCZOS, centering=focus)


def apply_fx(im: Image.Image, fx: str | None, seed: int) -> Image.Image:
    if not fx or fx == "none":
        return im
    if fx.startswith("board:"):
        return board_fx(im, fx.split(":", 1)[1], seed)
    src = np.asarray(im.convert("RGB"), np.float32) / 255
    name, _, query = fx.partition("?")
    return art_image(f"art:{name}?{query}" if query else f"art:{name}", im.size, seed, source=src)


def board_fx(im: Image.Image, name: str, seed: int) -> Image.Image:
    """Small looks the art library does not have: `jpeg` (a re-saved low-quality phone photo), `rgb` (channel
    split), `dither` (1-bit ordered dither in the image's own two extremes), `halftone`."""
    if name == "jpeg":
        small = im.resize((max(8, im.width // 3), max(8, im.height // 3)), Image.BILINEAR)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=12)
        return Image.open(buf).convert("RGB").resize(im.size, Image.NEAREST)
    if name == "rgb":
        r, g, b = im.split()
        k = max(2, im.width // 120)
        return Image.merge("RGB", (ImageChops.offset(r, k, 0), g, ImageChops.offset(b, -k, 0)))
    if name == "pixelate":  # chunky mosaic: hides burned-in text (a teaser that must not spoil)
        k = max(6, im.width // 14)
        return im.resize((max(2, im.width // k), max(2, im.height // k)), Image.BOX).resize(im.size, Image.NEAREST)
    if name == "dither":
        return im.convert("L").convert("1").convert("RGB")
    if name == "halftone":
        g = im.convert("L")
        cell = max(4, im.width // 90)
        out = Image.new("L", im.size, 255)
        d = ImageDraw.Draw(out)
        a = np.asarray(g.resize((im.width // cell + 1, im.height // cell + 1), Image.BOX), np.float32) / 255
        for j in range(a.shape[0]):
            for i in range(a.shape[1]):
                r = (1 - a[j, i]) * cell * 0.62
                if r > 0.4:
                    cx, cy = i * cell + cell / 2, j * cell + cell / 2
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=0)
        return out.convert("RGB")
    raise ValueError(f"unknown board fx '{name}' (jpeg, rgb, pixelate, dither, halftone)")


def rounded_mask(size: tuple[int, int], r: float) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=max(0, int(r)), fill=255)
    return m


# --------------------------------------------------------------------------------------------------------- tiles


class Ctx:
    def __init__(self, theme: Theme, W: int, seed: int):
        self.t, self.W, self.seed = theme, W, seed
        self.handle = ""
        self.col = {"ink": rgb(theme.ink), "accent": rgb(theme.accent), "accent2": rgb(theme.accent2),
                    "muted": rgb(theme.muted)}


def _chart(t: Tile, c: Ctx, size: tuple[int, int]) -> Image.Image:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    ch = t.chart or Chart()
    th = c.t
    dpi = 100
    fw, fh = size[0] / dpi, size[1] / dpi
    fpath = _mono_path(False) if th.chart_font == "mono" else None
    fprop = font_manager.FontProperties(fname=fpath) if fpath else None
    if th.chart_font != "mono":
        from wonhee.edit.text import FONTS, ROLES
        fprop = font_manager.FontProperties(fname=str(FONTS / ROLES[th.chart_font].file))
    base = size[0] / 34  # tick text in px at the tile's width
    fig = plt.figure(figsize=(fw, fh), dpi=dpi, facecolor=th.card)
    ax = fig.add_axes((0.13, 0.15, 0.82, 0.72))
    ax.set_facecolor(th.card)
    ink, muted, line = th.ink, th.muted, th.card_line
    for s in ax.spines.values():
        s.set_color(muted)
        s.set_linewidth(size[0] / 900)
    ax.tick_params(colors=muted, labelsize=base * 0.72, width=size[0] / 900, length=size[0] / 160)
    ax.grid(True, color=line, linewidth=size[0] / 1100)
    ax.set_axisbelow(True)
    cmap = plt.get_cmap(ch.cmap or th.chart_cmap)
    acc = ch.color or th.accent
    lw = size[0] / 360
    if ch.type == "bar":
        y = np.asarray(ch.y or [], float)
        x = np.arange(len(y)) if not ch.x else (np.arange(len(y)) if isinstance(ch.x[0], str) else np.asarray(ch.x))
        cols = [acc] * len(y) if ch.color else [cmap(0.15 + 0.8 * v) for v in (y / max(y.max(), 1e-9) if len(y) else y)]
        ax.bar(x, y, color=cols, width=0.72)
        if ch.x and isinstance(ch.x[0], str):
            ax.set_xticks(x, ch.x, rotation=0)
        if ch.labels_every:
            for i in range(0, len(y), ch.labels_every):
                ax.text(x[i], y[i], f"{y[i]:,.0f}", ha="center", va="bottom", color=ink, fontsize=base * 0.6,
                        fontproperties=fprop)
    elif ch.type in ("line", "lines"):
        ser = ch.series or [ch.y or []]
        for i, s in enumerate(ser):
            xs = ch.x if ch.x and not isinstance(ch.x[0], str) else np.arange(len(s))
            colr = acc if len(ser) == 1 else cmap(0.15 + 0.75 * i / max(1, len(ser) - 1))
            ax.plot(xs[:len(s)], s, color=colr, linewidth=lw, label=(ch.names or [None] * len(ser))[i])
        if ch.names:
            leg = ax.legend(frameon=False, fontsize=base * 0.6, labelcolor=muted)
            if fprop:
                for txt in leg.get_texts():
                    txt.set_fontproperties(fprop)
    elif ch.type == "scatter":
        x, y = np.asarray(ch.x or [], float), np.asarray(ch.y or [], float)
        v = np.log10(np.maximum(y, 1)) if ch.log_y else y
        ax.scatter(x, y, c=v, cmap=cmap, s=(size[0] / 110) ** 2, linewidths=0)
    elif ch.type == "area":
        y = np.asarray(ch.y or [], float)
        x = np.arange(len(y))
        for i in range(len(y)):
            ax.fill_between([i, i + 1], [y[i]] * 2, color=cmap(1 - i / max(1, len(y))), step="pre", linewidth=0)
        ax.set_xlim(0, len(y) * 1.03)
    elif ch.type == "heat":
        m = np.asarray(ch.matrix or [[0]], float)
        ax.imshow(m, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.grid(False)
    elif ch.type == "hist":
        ax.hist(np.asarray(ch.y or [], float), bins=ch.bins, color=acc)
    from matplotlib.ticker import MaxNLocator
    if ch.type in ("bar", "line", "lines", "area") and not (ch.x and isinstance(ch.x[0], str)):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    if ch.log_y:
        ax.set_yscale("log")
    if ch.log_x:
        ax.set_xscale("log")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        if fprop:
            lab.set_fontproperties(fprop)
            lab.set_fontsize(base * 0.72)
    if ch.title:
        ax.set_title(ch.title, color=ink, fontsize=base, pad=base * 0.8, fontproperties=fprop)
        if fprop:
            ax.title.set_fontsize(base)
    for setter, txt in ((ax.set_xlabel, ch.xlabel), (ax.set_ylabel, ch.ylabel)):
        if txt:
            setter(txt, color=muted, fontsize=base * 0.72, fontproperties=fprop)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=th.card)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize(size, Image.LANCZOS)


CODE_TAG = re.compile(r'(<\/?[\w.]+|\/?>|"[^"]*"|\{[^}]*\}|\w+=)')


def _code(t: Tile, c: Ctx, w: int, natural: bool) -> Image.Image:
    th = c.t
    px = int(w * (t.size or 0.045))
    f, fb = font("mono", px), font("mono_bold", px)
    lines = t.lines if t.lines is not None else t.text.split("\n")
    pad = int(w * 0.06)
    bar = int(px * 2.6) if t.path or th.frame != "window" else 0
    # wrap long lines by characters
    cw = f.getlength("M")
    cols = max(8, int((w - 2 * pad) / cw))
    wrapped: list[str] = []
    for ln in lines:
        while len(ln) > cols:
            cut = ln.rfind(" ", 0, cols)
            cut = cut if cut > cols // 3 else cols
            wrapped.append(ln[:cut])
            ln = "  " + ln[cut:].lstrip()
        wrapped.append(ln)
    lh = int(px * 1.55)
    h = bar + pad + lh * len(wrapped) + pad // 2
    if t.aspect and not natural:
        h = int(w * t.aspect)
    im = Image.new("RGB", (w, h), rgb(th.card))
    d = ImageDraw.Draw(im)
    ink, mut, acc = c.col["ink"], c.col["muted"], c.col["accent"]
    dim = tuple(int(v * 0.78 + m * 0.22) for v, m in zip(ink, mut))
    if bar:
        d.line((0, bar, w, bar), fill=rgb(th.card_line), width=max(1, px // 12))
        r = px * 0.32
        for i in range(3):
            cx = pad + i * r * 3.2
            d.ellipse((cx - r, bar / 2 - r, cx + r, bar / 2 + r), fill=rgb(th.card_line) if True else mut)
        if t.path:
            head, _, tail = t.path.rpartition("/")
            x = pad + r * 9
            fp = font(th.ui_role, int(px * 1.05))
            fpm = font("ui_medium", int(px * 1.05))
            if head:
                d.text((x, bar / 2), head + " / ", font=fpm, fill=mut, anchor="lm")
                x += fpm.getlength(head + " / ")
            d.text((x, bar / 2), tail, font=fp, fill=ink, anchor="lm")
    y = bar + pad * 0.8
    for ln in wrapped:
        x = pad
        s = ln
        if s.startswith("#"):
            hashes = len(s) - len(s.lstrip("#"))
            d.text((x, y), "#" * hashes, font=fb, fill=acc)
            d.text((x + fb.getlength("#" * hashes + " "), y), s[hashes:].strip(), font=fb, fill=ink)
        elif s.strip() in ("---", "```"):
            d.text((x, y), s, font=f, fill=mut)
        elif re.match(r"^\s*[-*] ", s):
            ind = len(s) - len(s.lstrip())
            d.text((x + cw * ind, y), "-", font=f, fill=acc)
            _code_inline(d, s.lstrip()[2:], x + cw * (ind + 2), y, f, fb, dim, ink)
        elif re.match(r"^[\w.-]+:\s", s) and "<" not in s:
            k, _, v = s.partition(":")
            d.text((x, y), k + ":", font=f, fill=mut)
            _code_inline(d, v, x + f.getlength(k + ":"), y, f, fb, ink, ink)
        elif "<" in s or "=" in s:
            for part in CODE_TAG.split(s):
                if not part:
                    continue
                col = acc if part.startswith('"') else (mut if part.endswith("=") or part.startswith("{") else ink)
                d.text((x, y), part, font=f, fill=col)
                x += f.getlength(part)
        elif s.startswith("$ ") or s.startswith("> "):
            d.text((x, y), s[:2], font=fb, fill=acc)
            d.text((x + f.getlength(s[:2]), y), s[2:], font=f, fill=ink)
        else:
            _code_inline(d, s, x, y, f, fb, dim, ink)
        y += lh
    return im


def _code_inline(d, s, x, y, f, fb, base, bold):
    for i, part in enumerate(re.split(r"\*\*", s)):
        ff, col = (fb, bold) if i % 2 else (f, base)
        d.text((x, y), part, font=ff, fill=col)
        x += ff.getlength(part)


def _prompt(t: Tile, c: Ctx, w: int) -> Image.Image:
    th = c.t
    px = int(w * (t.size or 0.062))
    pad = int(w * 0.055)
    f = font("ui_medium", px)
    lines = layout_rich(t.text, f, w - 2 * pad)
    tw, tht = text_block_size(lines, f, 0, 1.25)
    chip_h = int(px * 2.5) if t.attach else 0
    btn = int(px * 1.9)
    h = pad + chip_h + (pad // 2 if chip_h else 0) + int(tht) + pad + btn + pad
    light = sum(rgb(th.card)) > 380
    body = rgb(th.card) if light else (40, 40, 40)
    im = Image.new("RGB", (w, h), body)
    d = ImageDraw.Draw(im)
    y = pad
    if t.attach:
        cw = int(min(w - 2 * pad, f.getlength(t.attach) + chip_h * 1.6))
        d.rounded_rectangle((pad, y, pad + cw, y + chip_h), radius=px // 2, fill=tuple(max(0, v - 14) for v in body),
                            outline=tuple(min(255, v + 22) for v in body) if not light else rgb(th.card_line))
        th_sz = chip_h - px // 2
        if t.attach_src:
            thumb = load_picture(t.attach_src, (th_sz, th_sz), seed=c.seed)
            im.paste(thumb, (pad + px // 4, y + px // 4), rounded_mask(thumb.size, px * 0.3))
        d.text((pad + chip_h + px * 0.2, y + chip_h / 2), t.attach, font=f, fill=c.col["ink"] if light else (220, 220, 220),
               anchor="lm")
        y += chip_h + pad // 2
    ink = c.col["ink"] if light else (236, 236, 236)
    box = draw_rich(d, lines, f, pad, y, {**c.col, "ink": ink}, pitch=1.25, align="left", left=pad)
    # caret after the last glyph of the LAST line (box[2] is the widest line, wrong for wrapped text)
    last_end = pad + (f.getlength("".join(wd for wd, _ in lines[-1])) if lines else 0)
    box = (box[0], box[1], last_end, box[3])
    d.rectangle((box[2] + px * 0.12, box[3] - px * 1.15, box[2] + px * 0.2, box[3] - px * 0.05), fill=ink)
    by = h - pad - btn
    edge = tuple(min(255, v + 30) for v in body) if not light else rgb(th.card_line)
    d.rounded_rectangle((pad, by, pad + btn, by + btn), radius=btn // 3, outline=edge, width=max(1, px // 14))
    m = btn / 2
    d.line((pad + m, by + btn * 0.28, pad + m, by + btn * 0.72), fill=ink, width=max(1, px // 12))
    d.line((pad + btn * 0.28, by + m, pad + btn * 0.72, by + m), fill=ink, width=max(1, px // 12))
    bx = w - pad - btn
    d.rounded_rectangle((bx, by, bx + btn, by + btn), radius=btn // 4, fill=c.col["accent2"])
    ax_ = bx + btn / 2
    d.line((ax_, by + btn * 0.75, ax_, by + btn * 0.27), fill=(255, 255, 255), width=max(2, px // 8))
    d.line((ax_ - btn * 0.2, by + btn * 0.45, ax_, by + btn * 0.25, ax_ + btn * 0.2, by + btn * 0.45),
           fill=(255, 255, 255), width=max(2, px // 8), joint="curve")
    return im


def _metrics(t: Tile, c: Ctx, w: int) -> Image.Image:
    th = c.t
    px = int(w * (t.size or 0.05))
    pad = int(w * 0.06)
    fT, fs, fv = font(th.ui_role, int(px * 1.5)), font("ui_medium", int(px * 0.82)), font("ui_medium", int(px * 1.25))
    h = int(w * (t.aspect or 0.85))
    body = rgb(th.card) if sum(rgb(th.card)) > 380 else (22, 24, 27)
    im = Image.new("RGB", (w, h), body)
    d = ImageDraw.Draw(im)
    ink = c.col["ink"] if sum(body) > 380 else (240, 240, 240)
    sub = c.col["muted"]
    y = pad * 0.7
    if t.time:
        tw = fs.getlength(t.time) + px
        d.rounded_rectangle((pad, y, pad + tw, y + px * 1.4), radius=px, fill=(52, 199, 89))
        d.text((pad + tw / 2, y + px * 0.7), t.time, font=fs, fill=(255, 255, 255), anchor="mm")
        y += px * 2.6
    d.text((pad, y), t.title or "Insights", font=fT, fill=ink)
    y += px * 2.6
    if t.tabs:
        x = pad
        for i, tab in enumerate(t.tabs):
            d.text((x, y), tab, font=fs, fill=ink if i == 0 else sub)
            if i == 0:
                d.line((x, y + px * 1.35, x + fs.getlength(tab), y + px * 1.35), fill=ink, width=max(2, px // 8))
            x += fs.getlength(tab) + px * 1.6
        y += px * 2.6
    if t.range:
        d.text((w - pad, y), t.range + "  v", font=fs, fill=sub, anchor="ra")
        y += px * 2.0
    boxes = t.boxes or []
    if boxes:
        bw = (w - 2 * pad - px * 0.6 * (len(boxes) - 1)) / max(1, len(boxes))
        bh = px * 3.4
        for i, (lab, val) in enumerate(boxes):
            x0 = pad + i * (bw + px * 0.6)
            fill = tuple(min(255, v + 12) for v in body)
            d.rounded_rectangle((x0, y, x0 + bw, y + bh), radius=px * 0.6, fill=fill,
                                outline=ink if i == 0 else None, width=max(2, px // 7))
            d.text((x0 + px * 0.7, y + px * 0.5), lab, font=font("ui_medium", int(px * 0.62)), fill=sub)
            vf = fv
            while vf.getlength(val) > bw - px * 1.2 and vf.size > 8:
                vf = font("ui_medium", vf.size - 2)
            d.text((x0 + px * 0.7, y + px * 1.6), val, font=vf, fill=ink)
        y += bh + px
    if t.spark:
        s = np.asarray(t.spark, float)
        top, bot = y + px, h - pad * 0.6
        s = (s - s.min()) / max(1e-9, s.max() - s.min())
        xs = np.linspace(pad, w - pad, len(s))
        pts = [(x, bot - v * (bot - top)) for x, v in zip(xs, s)]
        d.line((pad, top, w - pad, top), fill=tuple(min(255, v + 18) for v in body), width=1)
        d.line(pts, fill=ink, width=max(2, px // 7), joint="curve")
    return im


def _bare(w: int, h: int) -> Image.Image:
    return Image.new("RGBA", (max(1, int(w)), max(1, int(h))), (0, 0, 0, 0))


def _toggle(t: Tile, c: Ctx, w: int) -> Image.Image:
    px = int(w * (t.size or 0.3))
    f = font(c.t.title_role, px)
    lw = f.getlength(t.text) if t.text else 0
    th = int(px * 0.92)
    tw = int(th * 1.85)
    gap = int(px * 0.15) if t.text else 0
    total = lw + gap + tw
    im = _bare(total + 4, max(th, px * 1.2) + 4)
    d = ImageDraw.Draw(im)
    cy = im.height / 2
    if t.text:
        d.text((0, cy), t.text, font=f, fill=c.col["ink"], anchor="lm")
    x0 = lw + gap
    on_col = c.col["accent"] if t.on else c.col["muted"]
    d.rounded_rectangle((x0, cy - th / 2, x0 + tw, cy + th / 2), radius=th // 2, fill=on_col)
    r = th * 0.36
    kx = x0 + tw - th / 2 if t.on else x0 + th / 2
    d.ellipse((kx - r, cy - r, kx + r, cy + r), fill=rgb(c.t.bg if isinstance(c.t.bg, str) else c.t.bg[0]))
    return im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)


def _pill(t: Tile, c: Ctx, w: int) -> Image.Image:
    px = int(w * (t.size or 0.085))
    f = font(c.t.ui_role, px)
    text = t.text + (" →" if t.suffix == "arrow" else "")
    while px > 10 and f.getlength(text) > w - px * 2.4:  # the text always fits inside the pill (AUT-290 v1 spilled)
        px -= 2
        f = font(c.t.ui_role, px)
    h = int(px * 2.35)
    im = _bare(w, h + 4)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((2, 2, w - 3, h), radius=h // 2, outline=c.col["accent"], width=max(3, px // 9))
    d.text((w / 2, h / 2 + 2), text, font=f, fill=c.col["ink"], anchor="mm")
    return im


def _stat(t: Tile, c: Ctx, w: int) -> Image.Image:
    f = font(t.role or c.t.title_role, 100)
    fs = font(t.role or c.t.title_role, 50)
    tw = f.getlength(t.text) + fs.getlength(t.suffix) * 1.05
    scale = w / max(tw, 1)
    f, fs = font(t.role or c.t.title_role, int(100 * scale)), font(t.role or c.t.title_role, int(50 * scale))
    asc, desc = f.getmetrics()
    im = _bare(w, asc + desc)
    d = ImageDraw.Draw(im)
    d.text((0, asc), t.text, font=f, fill=c.col["ink"], anchor="ls")
    d.text((f.getlength(t.text) + 2, asc), t.suffix, font=fs, fill=c.col["accent"], anchor="ls")
    return im


def _words(t: Tile, c: Ctx, w: int, flow: bool) -> Image.Image:
    items = t.items or []
    px = int(w * (t.size or 0.26))
    f = font(t.role or c.t.title_role, px)
    while f.size > 10 and max((f.getlength(s) for s in items), default=0) > w:
        f = font(t.role or c.t.title_role, f.size - 4)
    asc, desc = f.getmetrics()
    arrow = int(f.size * 0.9) if flow else 0
    row = int(f.size * (0.98 if not flow else 1.0))
    h = len(items) * row + (len(items) - 1) * arrow + desc
    im = _bare(w, h + 4)
    d = ImageDraw.Draw(im)
    y = 0
    for i, s in enumerate(items):
        col = c.col["accent"] if i == t.hi else (c.col["ink"] if flow else c.col["muted"])
        d.text((w / 2, y), s, font=f, fill=col, anchor="ma")
        y += row
        if flow and i < len(items) - 1:
            x = w / 2
            lw = max(2, f.size // 22)
            d.line((x, y + arrow * 0.15, x, y + arrow * 0.85), fill=c.col["muted"], width=lw)
            d.line((x - arrow * 0.2, y + arrow * 0.62, x, y + arrow * 0.85, x + arrow * 0.2, y + arrow * 0.62),
                   fill=c.col["muted"], width=lw)
            y += arrow
    return im


def _files(t: Tile, c: Ctx, w: int) -> Image.Image:
    items = t.items or []
    px = int(w * (t.size or 0.13))
    f = font(t.role or "ui_medium", px)
    while f.size > 10 and max((f.getlength(s) for s in items), default=0) + px * 1.4 > w:
        f = font(t.role or "ui_medium", f.size - 2)
    px = f.size
    row = int(px * 1.45)
    im = _bare(w, row * len(items) + 4)
    d = ImageDraw.Draw(im)
    for i, s in enumerate(items):
        y = i * row + row / 2
        tri = px * 0.42
        col = c.col["accent"] if i == t.hi else c.col["muted"]
        d.polygon([(px * 0.1, y - tri), (px * 0.1, y + tri), (px * 0.1 + tri * 1.5, y)], fill=col)
        d.text((px * 1.1, y), s, font=f, fill=c.col["ink"] if i == t.hi else tuple(int(v * 0.8) for v in c.col["ink"]),
               anchor="lm")
    return im


def _text(t: Tile, c: Ctx, w: int) -> Image.Image:
    px = int(w * (t.size or 0.14))
    role = t.role or c.t.title_role
    f = font(role, px)
    lines = layout_rich(t.text, f, w)
    tw, th = text_block_size(lines, f, 0, 1.0)
    im = _bare(w, th + 4)
    d = ImageDraw.Draw(im)
    cols = {**c.col, "ink": rgb(t.colour) if t.colour else c.col["ink"]}
    cx = w / 2 if t.align == "center" else (0 if t.align == "left" else w)
    draw_rich(d, lines, f, cx, 0, cols, align=t.align, left=0)
    return im


def _image(t: Tile, c: Ctx, w: int) -> Image.Image:
    asp = t.aspect
    if asp is None and t.src and not t.src.startswith(("art:", "shader:")):
        m = VIDEO_AT.match(t.src)
        if m:
            fr = video_frame(m.group(1), float(m.group(2)))
            asp = fr.height / fr.width
        else:
            with Image.open(t.src) as im0:
                im0 = ImageOps.exif_transpose(im0)
                asp = im0.height / im0.width
    asp = asp or 1.25
    size = (w, int(w * asp))
    im = load_picture(t.src or "art:wave-ripple", size, t.focus, c.seed)
    fx = t.fx if t.fx is not None else c.t.image_fx
    im = apply_fx(im, fx, c.seed)
    if t.grade == "mono":
        im = ImageOps.grayscale(im).convert("RGB")
    elif t.grade == "dim":
        im = Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), 0.35)
    if t.badges:
        im = im.convert("RGBA")
        d = ImageDraw.Draw(im)
        for b in t.badges:
            px = int(w * 0.075)
            f = font(c.t.ui_role, px)
            bw, bh = f.getlength(b.text) + px * 0.9, px * 1.5
            m = w * 0.045
            x = m if b.pos in ("tl", "bl") else w - m - bw
            y = m if b.pos in ("tl", "tr") else size[1] - m - bh
            fill = {"light": (255, 255, 255), "dark": (12, 12, 12), "accent": c.col["accent"]}[b.style]
            ink = (12, 12, 12) if b.style != "dark" else (255, 255, 255)
            d.rounded_rectangle((x, y, x + bw, y + bh), radius=px * 0.28, fill=fill)
            d.text((x + bw / 2, y + bh / 2), b.text, font=f, fill=ink, anchor="mm")
        im = im.convert("RGB")
    return im


def _fan(t: Tile, c: Ctx, w: int) -> Image.Image:
    srcs = t.srcs or []
    n = max(1, len(srcs))
    cw = int(w / (1 + 0.62 * (n - 1)))
    ch = int(cw * (t.aspect or 1.6))
    canvas = _bare(w + cw // 4, ch * 1.25)
    for i, s in enumerate(srcs):
        sub = Tile(kind="image", src=s, aspect=t.aspect or 1.6, fx=t.fx, grade=t.grade)
        im = _image(sub, c, cw).convert("RGBA")
        r = c.t.radius * c.W * SS * 1.4
        im.putalpha(rounded_mask(im.size, r))
        ang = (i - (n - 1) / 2) * 5
        border = int(cw * 0.012)
        bg = Image.new("RGBA", (im.width + 2 * border, im.height + 2 * border), (0, 0, 0, 0))
        ImageDraw.Draw(bg).rounded_rectangle((0, 0, bg.width - 1, bg.height - 1), radius=r + border,
                                             fill=(30, 30, 30, 255))
        bg.alpha_composite(im, (border, border))
        rot = bg.rotate(-ang, resample=Image.BICUBIC, expand=True)
        x = int(i * cw * 0.62)
        y = int(canvas.height / 2 - rot.height / 2 + abs(i - (n - 1) / 2) * ch * 0.03)
        canvas.alpha_composite(rot, (x, max(0, y)))
    return canvas


CARD_KINDS = {"image", "chart", "code", "prompt", "metrics"}


def render_tile(t: Tile, c: Ctx) -> tuple[Image.Image, bool]:
    """The tile's content at SS x, RGBA. Returns (image, is_card)."""
    w = int(t.w * c.W * SS)
    k = t.kind
    if k == "image":
        return _image(t, c, w).convert("RGBA"), True
    if k == "dialog":
        return _dialog(t, c, w), True
    if k == "chart":
        return _chart(t, c, (w, int(w * (t.aspect or 0.72)))).convert("RGBA"), True
    if k == "code":
        return _code(t, c, w, natural=t.aspect is None).convert("RGBA"), True
    if k == "prompt":
        return _prompt(t, c, w).convert("RGBA"), True
    if k == "metrics":
        return _metrics(t, c, w).convert("RGBA"), True
    if k == "fan":
        return _fan(t, c, w), False
    if k == "toggle":
        return _toggle(t, c, w), False
    if k == "pill":
        return _pill(t, c, w), False
    if k == "stat":
        return _stat(t, c, w), False
    if k in ("flow", "words"):
        return _words(t, c, w, flow=k == "flow"), False
    if k == "files":
        return _files(t, c, w), False
    return _text(t, c, w), False


def frame_card(im: Image.Image, frame: str, t: Tile, c: Ctx, rng: np.random.Generator) -> Image.Image:
    """Wrap a card in its frame. All sizes in SS pixels."""
    th = c.t
    r = th.radius * c.W * SS
    w, h = im.size
    if frame in ("plain", "tape"):
        out = im.copy()
        out.putalpha(rounded_mask(im.size, r))
        if frame == "tape":
            out = _pad(out, int(w * 0.06))
            sides = [0, 1] if rng.random() < 0.5 else [int(rng.random() < 0.5)]
            for side in sides:
                _tape(out, (int(w * (0.18 if side == 0 else 0.82) + w * 0.06), int(w * 0.06)), int(w * 0.32),
                      -35 + 70 * side + rng.uniform(-8, 8), th, rng)
        return out
    if frame == "torn":  # a ripped paper edge: white margin with a ragged outline, the chaos look's alternative to tape
        b = int(w * 0.035)
        out = Image.new("RGBA", (w + 2 * b, h + 2 * b), (0, 0, 0, 0))
        pts, n = [], 90
        W2, H2 = out.width, out.height
        for k in range(n):  # walk the perimeter with jitter
            u = k / n * 2 * (W2 + H2)
            if u < W2:
                x, y = u, 0
            elif u < W2 + H2:
                x, y = W2, u - W2
            elif u < 2 * W2 + H2:
                x, y = W2 - (u - W2 - H2), H2
            else:
                x, y = 0, H2 - (u - 2 * W2 - H2)
            jx, jy = rng.uniform(0, b * 0.9), rng.uniform(0, b * 0.9)
            pts.append((min(max(x, jx), W2 - jx), min(max(y, jy), H2 - jy)))
        ImageDraw.Draw(out).polygon(pts, fill=(252, 250, 244, 255))
        out.paste(im.convert("RGB"), (b, b))
        return out
    if frame == "polaroid":
        b = int(w * 0.05)
        out = Image.new("RGBA", (w + 2 * b, h + b + int(b * 3.2)), (250, 250, 246, 255))
        out.paste(im, (b, b))
        if t.label:
            f = font("marker", int(b * 1.8))
            ImageDraw.Draw(out).text((out.width / 2, h + b + b * 1.6), t.label, font=f, fill=(30, 30, 30), anchor="mm")
        return out
    if frame == "sticker":
        b = int(w * 0.03)
        inner = im.copy()
        inner.putalpha(rounded_mask(im.size, r))
        out = Image.new("RGBA", (w + 2 * b, h + 2 * b), (0, 0, 0, 0))
        ImageDraw.Draw(out).rounded_rectangle((0, 0, out.width - 1, out.height - 1), radius=r + b, fill=(255, 255, 255, 255))
        out.alpha_composite(inner, (b, b))
        return out
    if frame == "phone":
        b = int(w * 0.035)
        out = Image.new("RGBA", (w + 2 * b, h + 2 * b), (0, 0, 0, 0))
        R = max(r, w * 0.1)
        ImageDraw.Draw(out).rounded_rectangle((0, 0, out.width - 1, out.height - 1), radius=R + b, fill=(48, 48, 50, 255))
        ImageDraw.Draw(out).rounded_rectangle((b * 0.4, b * 0.4, out.width - 1 - b * 0.4, out.height - 1 - b * 0.4),
                                              radius=R + b * 0.6, fill=(14, 14, 15, 255))
        inner = im.copy()
        inner.putalpha(rounded_mask(im.size, R))
        out.alpha_composite(inner, (b, b))
        return out
    if frame == "window":
        bar = int(w * 0.085)
        b = max(2, int(w * 0.008))
        out = Image.new("RGBA", (w + 2 * b, h + bar + 2 * b), (0, 0, 0, 0))
        d = ImageDraw.Draw(out)
        d.rectangle((0, 0, out.width - 1, out.height - 1), fill=(236, 238, 246, 255), outline=rgb(th.card_line), width=b)
        a1, a2 = np.asarray(rgb(th.accent2), float), np.asarray(rgb(th.accent), float)
        for x in range(b, out.width - b):  # glossy title bar gradient, left to right, with a white sheen on the top half
            col = a1 + (a2 - a1) * (x / out.width)
            d.line((x, b, x, b + bar), fill=tuple(int(v) for v in col))
        sheen = Image.new("RGBA", (out.width - 2 * b, bar // 2), (255, 255, 255, 70))
        out.alpha_composite(sheen, (b, b))
        f = font("pixel", int(bar * 0.36))
        d.text((b + bar * 0.35, b + bar / 2), (t.label or t.kind).lower() + ".exe", font=f, fill=(255, 255, 255),
               anchor="lm")
        s = bar * 0.62
        for i, glyph in enumerate(("x", "□", "_")):
            x1 = out.width - b - bar * 0.2 - i * (s + bar * 0.12)
            d.rectangle((x1 - s, b + (bar - s) / 2, x1, b + (bar + s) / 2), fill=(240, 240, 250), outline=(90, 90, 140),
                        width=max(1, b // 2))
            d.text((x1 - s / 2, b + bar / 2), glyph, font=font("pixel", int(s * 0.5)), fill=(40, 40, 90), anchor="mm")
        out.paste(im.convert("RGB"), (b, b + bar))
        return out
    if frame == "win98":
        return _w98_window(im.convert("RGB"), t.label or (t.kind + ".exe"), w / 190, sunken=True).convert("RGBA")
    if frame == "hud":
        g = int(w * 0.035)
        out = Image.new("RGBA", (w + 2 * g, h + 2 * g + int(g * 1.4)), (0, 0, 0, 0))
        out.paste(im.convert("RGB"), (g, g + int(g * 1.4)))
        d = ImageDraw.Draw(out)
        acc = c.col["accent"]
        lw = max(2, int(w * 0.004))
        y0 = g + int(g * 1.4)
        d.rectangle((g, y0, g + w - 1, y0 + h - 1), outline=rgb(th.card_line), width=lw)
        L = g * 1.6
        for (x, y, sx, sy) in ((g, y0, 1, 1), (g + w, y0, -1, 1), (g, y0 + h, 1, -1), (g + w, y0 + h, -1, -1)):
            d.line((x - sx * g * 0.5, y, x + sx * L, y), fill=acc, width=lw * 2)
            d.line((x, y - sy * g * 0.5, x, y + sy * L), fill=acc, width=lw * 2)
        lab = (t.label or f"{t.kind.upper()}_{rng.integers(10, 99):02d}")
        f = font("mono", int(g * 0.9))
        d.text((g, g * 0.95), f"[{lab}]", font=f, fill=acc, anchor="lm")
        d.text((g + w, g * 0.95), f"0x{rng.integers(0x1000, 0xffff):04X}", font=f, fill=rgb(th.muted), anchor="rm")
        return out
    out = im.copy()
    return out


# --------------------------------------------------------------------------------------------------------- win98
# The Windows 98 look: every shape is flat and hard-edged (rectangles, 1-2 px bevels at the design scale), the one
# gradient is the title bar. `u` is the design pixel: the width of the thing being drawn divided by its Win98 width.

W98_GREY, W98_WHITE, W98_LIGHT, W98_SHADE, W98_BLACK = (192, 192, 192), (255, 255, 255), (223, 223, 223), (128, 128, 128), (0, 0, 0)
W98_NAVY, W98_BLUE = (0, 0, 128), (16, 132, 208)


def _w98_bevel(d: ImageDraw.ImageDraw, box, k: int, *, sunken: bool = False, fill=None) -> None:
    """The classic two-line bevel (outer + inner) around `box` (inclusive pixels), `k` px per line."""
    x0, y0, x1, y1 = (int(v) for v in box)
    if fill is not None:
        d.rectangle((x0, y0, x1, y1), fill=fill)
    tl_o, br_o, tl_i, br_i = ((W98_SHADE, W98_WHITE, W98_BLACK, W98_LIGHT) if sunken
                              else (W98_WHITE, W98_BLACK, W98_LIGHT, W98_SHADE))
    for i, (tl, br) in enumerate(((tl_o, br_o), (tl_i, br_i))):
        a, b, c_, e = x0 + i * k, y0 + i * k, x1 - i * k, y1 - i * k
        d.rectangle((a, b, c_, b + k - 1), fill=tl)
        d.rectangle((a, b, a + k - 1, e), fill=tl)
        d.rectangle((a, e - k + 1, c_, e), fill=br)
        d.rectangle((c_ - k + 1, b, c_, e), fill=br)


def _w98_button(d, box, k: int, label: str, f, *, default: bool = False, pressed: bool = False) -> None:
    x0, y0, x1, y1 = (int(v) for v in box)
    if default:  # the default button of a dialog gets a black outline
        d.rectangle((x0, y0, x1, y1), outline=W98_BLACK, width=k)
        x0, y0, x1, y1 = x0 + k, y0 + k, x1 - k, y1 - k
    _w98_bevel(d, (x0, y0, x1, y1), k, sunken=pressed, fill=W98_GREY)
    cx, cy = (x0 + x1) / 2 + (k if pressed else 0), (y0 + y1) / 2 + (k if pressed else 0)
    d.text((cx, cy), label, font=f, fill=W98_BLACK, anchor="mm")
    if default:  # dotted focus rectangle
        m = k * 3
        for x in range(x0 + m, x1 - m, k * 2):
            d.rectangle((x, y0 + m, x + k - 1, y0 + m + k - 1), fill=W98_BLACK)
            d.rectangle((x, y1 - m - k + 1, x + k - 1, y1 - m), fill=W98_BLACK)
        for y in range(y0 + m, y1 - m, k * 2):
            d.rectangle((x0 + m, y, x0 + m + k - 1, y + k - 1), fill=W98_BLACK)
            d.rectangle((x1 - m - k + 1, y, x1 - m, y + k - 1), fill=W98_BLACK)


def _w98_window(body: Image.Image, title: str, u: float, *, buttons: tuple[str, ...] = ("min", "max", "close"),
                sunken: bool = False) -> Image.Image:
    """A grey bevelled window around `body` (RGB): navy-to-blue title bar, white bold title, min/max/close buttons."""
    k = max(1, int(u))
    fr = int(3 * u)
    tb = int(18 * u)
    if sunken:  # the content sits in a sunken well (picture, code, chart)
        well = Image.new("RGB", (body.width + 4 * k, body.height + 4 * k), W98_GREY)
        _w98_bevel(ImageDraw.Draw(well), (0, 0, well.width - 1, well.height - 1), k, sunken=True)
        well.paste(body, (2 * k, 2 * k))
        body = well
    gap = int(2 * u)
    W, H = body.width + 2 * fr, fr + tb + gap + body.height + fr
    out = Image.new("RGB", (W, H), W98_GREY)
    d = ImageDraw.Draw(out)
    _w98_bevel(d, (0, 0, W - 1, H - 1), k)
    x0, y0, x1, y1 = fr, fr, W - fr - 1, fr + tb - 1
    a, b = np.asarray(W98_NAVY, float), np.asarray(W98_BLUE, float)
    for x in range(x0, x1 + 1):
        d.line((x, y0, x, y1), fill=tuple(int(v) for v in a + (b - a) * (x - x0) / max(1, x1 - x0)))
    d.text((x0 + 3 * u, (y0 + y1) / 2), title, font=font("sys", int(11 * u)), fill=W98_WHITE, anchor="lm")
    bw, bh = int(16 * u), int(14 * u)
    by = y0 + int(2 * u)
    bx = x1 - int(2 * u) - bw
    for name in reversed(buttons):  # close first (rightmost), then max, then min, close set apart from the others
        _w98_bevel(d, (bx, by, bx + bw - 1, by + bh - 1), max(1, k // 2 or 1), fill=W98_GREY)
        cx, cy = bx + bw / 2, by + bh / 2
        g = max(2, int(u * 1.6))
        if name == "close":
            for sgn in (1, -1):
                d.line((cx - 4 * u, cy - 3.5 * u * sgn, cx + 4 * u, cy + 3.5 * u * sgn), fill=W98_BLACK, width=g)
            bx -= bw + int(2 * u)
        elif name == "max":
            d.rectangle((cx - 4.5 * u, cy - 4 * u, cx + 4.5 * u, cy + 4 * u), outline=W98_BLACK, width=max(1, int(u)))
            d.rectangle((cx - 4.5 * u, cy - 4 * u, cx + 4.5 * u, cy - 2 * u), fill=W98_BLACK)
            bx -= bw
        else:
            d.rectangle((cx - 4 * u, cy + 2 * u, cx + 2 * u, cy + 4 * u), fill=W98_BLACK)
            bx -= bw
    out.paste(body, (fr, fr + tb + gap))
    return out


def _w98_glyph(kind: str, s: int) -> Image.Image:
    """A dialog icon (error / warn / info / question) as RGBA, s px square."""
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ow = max(2, s // 16)
    if kind == "warn":
        d.polygon([(s / 2, ow), (s - ow, s - ow * 2), (ow, s - ow * 2)], fill=(255, 255, 0), outline=W98_BLACK, width=ow)
        d.text((s / 2, s * 0.64), "!", font=font("sys", int(s * 0.58)), fill=W98_BLACK, anchor="mm")
    elif kind == "error":
        d.ellipse((ow, ow, s - ow, s - ow), fill=(255, 0, 0), outline=(128, 0, 0), width=ow)
        m = s * 0.3
        for sgn in (1, -1):
            d.line((m, s / 2 - (s / 2 - m) * sgn, s - m, s / 2 + (s / 2 - m) * sgn), fill=W98_WHITE, width=max(3, s // 7))
    else:  # info / question: white bubble, blue glyph
        d.ellipse((ow, ow, s - ow, s - ow), fill=W98_WHITE, outline=W98_BLACK, width=ow)
        d.text((s / 2, s * 0.52), "i" if kind == "info" else "?", font=font("sys", int(s * 0.7)), fill=(0, 0, 200),
               anchor="mm")
    return im


def _dialog(t: Tile, c: Ctx, w: int) -> Image.Image:
    """A Win98 message box: title bar, icon, message (`text`), buttons (`items`; `hi` = the default one).
    `role` picks the icon: error | warn | info | question (default error)."""
    u = w / 190
    k = max(1, int(u))
    fr = int(3 * u)
    inner_w = w - 2 * fr
    fs = int(w * (t.size or 0.058))
    f = font("autocaption", fs)
    pad = int(9 * u)
    s = int(fs * 2.1)
    text_w = inner_w - pad * 3 - s
    lines = layout_rich(t.text, f, text_w)
    cols = {"ink": W98_BLACK, "accent": (160, 0, 0), "accent2": (0, 0, 160), "muted": (90, 90, 90)}
    _, tht = text_block_size(lines, f, 0, 1.22)
    labels = t.items or ["OK"]
    bf = font("autocaption", int(fs * 0.92))
    bw = int(max(fs * 4.6, max(bf.getlength(x) for x in labels) + fs * 1.8))
    bh = int(fs * 1.9)
    gap = int(fs * 0.55)
    bw = int(min(bw, (inner_w - 2 * pad - (len(labels) - 1) * gap) / len(labels)))  # a row of buttons never overflows
    body_h = int(pad + max(s, tht) + pad * 1.4 + bh + pad)
    if t.aspect:  # a fixed outer height (height / width) so dialogs side by side line up whatever their text
        body_h = max(body_h, int(w * t.aspect) - (2 * fr + int(18 * u) + int(2 * u)))
    body = Image.new("RGB", (inner_w, body_h), W98_GREY)
    d = ImageDraw.Draw(body)
    body.paste(_w98_glyph(t.role or "error", s), (pad, pad), _w98_glyph(t.role or "error", s))
    draw_rich(d, lines, f, 0, pad + max(0, (s - tht) / 2) if tht < s else pad, cols, pitch=1.22, align="left",
              left=pad * 2 + s)
    row_w = len(labels) * bw + (len(labels) - 1) * gap
    x = (inner_w - row_w) / 2
    y = body_h - pad - bh
    for i, lab in enumerate(labels):
        _w98_button(d, (x, y, x + bw - 1, y + bh - 1), k, lab, bf, default=i == t.hi)
        x += bw + gap
    return _w98_window(body, t.label or "agent.exe", u, buttons=("close",)).convert("RGBA")


def _w98_taskbar(w: int, h: int, text: str) -> Image.Image:
    """Bottom taskbar. `text` = "clock | task | task": the first task is the active (pressed, dithered) one."""
    u = h / 26
    k = max(1, int(u))
    im = Image.new("RGB", (w, h), W98_GREY)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w - 1, k - 1), fill=W98_LIGHT)
    d.rectangle((0, k, w - 1, 2 * k - 1), fill=W98_WHITE)
    parts = [p.strip() for p in text.split("|")] if text else ["11:59 PM"]
    clock, tasks = parts[0], parts[1:]
    f = font("sys", int(h * 0.42))
    top, bot = int(4 * u), h - int(4 * u)
    # Start button: four-colour flag + bold "Start"
    sw = int(f.getlength("Start") + 34 * u)
    _w98_button(d, (int(2 * u), top, int(2 * u) + sw, bot), k, "", f)
    fx0, fy0, q = int(2 * u) + int(7 * u), (top + bot) // 2 - int(6 * u), int(5.5 * u)
    for i, col in enumerate(((255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 200, 0))):
        d.rectangle((fx0 + (i % 2) * (q + k), fy0 + (i // 2) * (q + k), fx0 + (i % 2) * (q + k) + q, fy0 + (i // 2) * (q + k) + q), fill=col)
    d.text((fx0 + 2 * q + 5 * u, (top + bot) / 2), "Start", font=f, fill=W98_BLACK, anchor="lm")
    x = int(2 * u) + sw + int(6 * u)
    d.line((x, top, x, bot), fill=W98_SHADE, width=k)
    d.line((x + k, top, x + k, bot), fill=W98_WHITE, width=k)
    x += int(6 * u)
    cw = int(f.getlength(clock) + 22 * u)
    tray = (w - int(2 * u) - cw, top, w - int(2 * u), bot)
    avail = tray[0] - int(6 * u) - x
    tw = int(min(110 * u, avail / max(1, len(tasks)) - 3 * u)) if tasks else 0
    for i, name in enumerate(tasks):
        box = (x, top, x + tw, bot)
        if i == 0:
            _w98_bevel(d, box, k, sunken=True, fill=W98_GREY)
            px = np.asarray(im).copy()
            yy, xx = np.mgrid[box[1] + 2 * k:box[3] - 2 * k, box[0] + 2 * k:box[2] - 2 * k]
            chk = ((xx // k + yy // k) % 2 == 0)
            px[yy[chk], xx[chk]] = W98_WHITE  # the dithered "pressed" fill
            im = Image.fromarray(px)
            d = ImageDraw.Draw(im)
        else:
            _w98_bevel(d, box, k, fill=W98_GREY)
        label = name
        bf = font("sys", int(h * 0.42))
        while label and bf.getlength(label) > tw - 10 * u:
            label = label[:-2]
        if i == 0:  # text on the dither sits on a grey chip so it stays readable
            lw_ = bf.getlength(label)
            d.rectangle((x + tw / 2 - lw_ / 2 - 2 * k, (top + bot) / 2 - h * 0.2, x + tw / 2 + lw_ / 2 + 2 * k, (top + bot) / 2 + h * 0.2), fill=W98_GREY)
        d.text((x + tw / 2, (top + bot) / 2), label, font=bf, fill=W98_BLACK, anchor="mm")
        x += tw + int(3 * u)
    _w98_bevel(d, tray, k, sunken=True)
    d.text(((tray[0] + tray[2]) / 2 + 6 * u, (top + bot) / 2), clock, font=f, fill=W98_BLACK, anchor="mm")
    sx, sy = tray[0] + 9 * u, (top + bot) / 2  # a speaker glyph
    d.polygon([(sx - 3 * u, sy - 2 * u), (sx, sy - 2 * u), (sx + 3 * u, sy - 5 * u), (sx + 3 * u, sy + 5 * u), (sx, sy + 2 * u),
               (sx - 3 * u, sy + 2 * u)], fill=W98_BLACK)
    return im.convert("RGBA")


def _w98_icon_art(kind: str, s: int) -> Image.Image:
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    o = max(2, s // 22)
    if kind == "folder":
        d.rectangle((s * 0.08, s * 0.26, s * 0.42, s * 0.38), fill=(255, 255, 0), outline=W98_BLACK, width=o)
        d.rectangle((s * 0.08, s * 0.34, s * 0.92, s * 0.84), fill=(255, 255, 0), outline=W98_BLACK, width=o)
    elif kind == "doc":
        d.polygon([(s * .2, s * .08), (s * .62, s * .08), (s * .8, s * .26), (s * .8, s * .92), (s * .2, s * .92)], fill=W98_WHITE,
                  outline=W98_BLACK)
        d.line([(s * .62, s * .08), (s * .62, s * .26), (s * .8, s * .26)], fill=W98_BLACK, width=o)
        for i in range(4):
            d.line((s * .3, s * (.42 + i * .12), s * .7, s * (.42 + i * .12)), fill=W98_SHADE, width=o)
    elif kind == "bin":
        d.rectangle((s * .22, s * .24, s * .78, s * .9), fill=(200, 220, 220), outline=W98_BLACK, width=o)
        d.rectangle((s * .16, s * .14, s * .84, s * .26), fill=W98_GREY, outline=W98_BLACK, width=o)
        for i in range(3):
            d.line((s * (.36 + i * .14), s * .34, s * (.36 + i * .14), s * .8), fill=W98_SHADE, width=o)
    elif kind == "err":
        return _w98_glyph("error", s)
    else:  # pc
        d.rectangle((s * .1, s * .1, s * .9, s * .68), fill=W98_GREY, outline=W98_BLACK, width=o)
        d.rectangle((s * .2, s * .2, s * .8, s * .58), fill=(0, 128, 128), outline=W98_SHADE, width=o)
        d.rectangle((s * .3, s * .7, s * .7, s * .8), fill=W98_GREY, outline=W98_BLACK, width=o)
        d.rectangle((s * .15, s * .8, s * .85, s * .9), fill=W98_GREY, outline=W98_BLACK, width=o)
    return im


def _w98_desktop_icon(w: int, h: int, text: str) -> Image.Image:
    """A desktop icon: `text` = "folder|doc|bin|pc|err:Label". Art on top, white label under it."""
    kind, _, label = text.partition(":")
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    s = int(w * 0.6)
    im.alpha_composite(_w98_icon_art(kind or "pc", s), ((w - s) // 2, 0))
    d = ImageDraw.Draw(im)
    f = font("sys", max(8, int(w * 0.19)))
    lines = layout_rich(label, f, w * 1.02)
    draw_rich(d, lines, f, w / 2, s + w * 0.08, {"ink": W98_WHITE, "accent": (255, 255, 0), "accent2": W98_WHITE}, pitch=1.05)
    return im


def _w98_cursor(w: int, h: int) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pts = [(0, 0), (0, 16), (4, 12.2), (7, 19), (9.6, 17.8), (6.6, 11.2), (11.5, 11.2)]
    sc = min(w / 12.5, h / 19.5)
    d = ImageDraw.Draw(im)
    poly = [(x * sc + 1, y * sc + 1) for x, y in pts]
    d.polygon(poly, fill=W98_WHITE, outline=W98_BLACK, width=max(2, int(sc * 1.1)))
    return im


def _w98_hourglass(w: int, h: int) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    o = max(2, w // 12)
    m = w * 0.1
    d.polygon([(m, h * .1), (w - m, h * .1), (w * .56, h * .5), (w - m, h * .9), (m, h * .9), (w * .44, h * .5)], fill=W98_WHITE,
              outline=W98_BLACK)
    d.polygon([(w * .3, h * .62), (w * .7, h * .62), (w * .78, h * .86), (w * .22, h * .86)], fill=(255, 255, 0))
    d.rectangle((0, h * .02, w, h * .1), fill=W98_BLACK)
    d.rectangle((0, h * .9, w, h * .98), fill=W98_BLACK)
    d.line([(m, h * .1), (w * .44, h * .5), (m, h * .9)], fill=W98_BLACK, width=o)
    d.line([(w - m, h * .1), (w * .56, h * .5), (w - m, h * .9)], fill=W98_BLACK, width=o)
    return im


def _pad(im: Image.Image, p: int) -> Image.Image:
    out = Image.new("RGBA", (im.width + 2 * p, im.height + 2 * p), (0, 0, 0, 0))
    out.alpha_composite(im, (p, p))
    return out


def _tape(canvas: Image.Image, at: tuple[int, int], length: int, angle: float, th: Theme, rng) -> None:
    tw, tht = length, int(length * 0.3)
    strip = Image.new("RGBA", (tw, tht), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    col = rgb(th.accent) if rng.random() < 0.35 else (236, 226, 196)
    d.rectangle((0, 0, tw, tht), fill=(*col, 170))
    for x in (0, tw - 1):  # ragged torn ends
        for y in range(0, tht, max(2, tht // 8)):
            dx = int(rng.integers(0, max(2, tht // 6)))
            d.rectangle((x - dx if x else 0, y, x + dx if not x else tw, y + tht // 8), fill=(0, 0, 0, 0))
    rot = strip.rotate(angle, resample=Image.BICUBIC, expand=True)
    canvas.alpha_composite(rot, (int(at[0] - rot.width / 2), int(at[1] - rot.height / 2)))


# --------------------------------------------------------------------------------------------------------- decor


def render_decor(dc: Decor, c: Ctx, rng) -> Image.Image:
    th = c.t
    w = int(dc.w * c.W * SS)
    h = int((dc.h or dc.w) * c.W * SS)
    col = rgb(dc.colour) if dc.colour else c.col["accent"]
    im = _bare(w, h)
    d = ImageDraw.Draw(im)
    lw = max(3, w // 40)
    k = dc.kind
    if k == "tape":
        im = _bare(w, int(w * 0.32))
        _tape(im, (w // 2, im.height // 2), int(w * 0.95), 0, th.model_copy(update={"accent": dc.colour or th.accent}), rng)
    elif k == "taskbar":
        im = _w98_taskbar(w, h, dc.text)
    elif k == "icon":
        im = _w98_desktop_icon(w, h, dc.text)
    elif k == "cursor":
        im = _w98_cursor(w, h)
    elif k == "hourglass":
        im = _w98_hourglass(w, h)
    elif k in ("burst", "star"):
        n = 14 if k == "burst" else 5
        pts = []
        for i in range(n * 2):
            a = math.pi * i / n - math.pi / 2
            rr = (0.5 if i % 2 == 0 else (0.36 if k == "burst" else 0.2)) * min(w, h)
            pts.append((w / 2 + rr * math.cos(a), h / 2 + rr * math.sin(a)))
        d.polygon(pts, fill=col, outline=c.col["ink"], width=max(2, lw // 2))
        if dc.text:
            f = font(th.kicker_role if th.kicker_role != "marker" else "extended", int(w * 0.16))
            lines = layout_rich(dc.text, f, w * 0.62)
            draw_rich(d, lines, f, w / 2, h / 2 - text_block_size(lines, f, 0, 1.0)[1] / 2, {**c.col, "ink": c.col["ink"]})
    elif k == "sparkle":
        cx, cy, R = w / 2, h / 2, min(w, h) / 2
        for s, op in ((1.0, 255), (0.45, 255)):
            pts = []
            for i in range(8):
                a = math.pi * i / 4
                rr = R * s * (1 if i % 2 == 0 else 0.16)
                pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
            d.polygon(pts, fill=(*col, op) if s == 1 else (255, 255, 255, 255))
    elif k == "scribble":  # a hand loop around a point, drawn as 2 offset ellipse passes
        for p in range(2):
            pts = []
            for i in range(60):
                a = 2 * math.pi * i / 59 * 1.08 + p * 0.4
                jx = rng.uniform(-0.02, 0.02) * w
                pts.append((w / 2 + (w / 2 - lw * 2) * math.cos(a) + jx, h / 2 + (h / 2 - lw * 2) * math.sin(a) * (0.92 + 0.05 * p)))
            d.line(pts, fill=col, width=lw, joint="curve")
    elif k == "cross":
        d.line((w / 2, 0, w / 2, h), fill=col, width=max(2, lw // 2))
        d.line((0, h / 2, w, h / 2), fill=col, width=max(2, lw // 2))
        r = min(w, h) * 0.28
        d.ellipse((w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r), outline=col, width=max(2, lw // 2))
    elif k == "barcode":
        x = 0
        while x < w:
            bw = int(rng.integers(1, 5)) * max(2, w // 120)
            if rng.random() < 0.6:
                d.rectangle((x, 0, x + bw, h * 0.8), fill=col)
            x += bw + max(2, w // 120)
        if dc.text:
            d.text((0, h * 0.84), dc.text, font=font("mono", int(h * 0.14)), fill=col)
    elif k == "stamp":
        f = font("condensed", int(h * 0.5))
        d.rounded_rectangle((lw, lw, w - lw, h - lw), radius=h * 0.12, outline=col, width=lw)
        d.text((w / 2, h / 2), dc.text, font=f, fill=col, anchor="mm")
        # worn ink: knock out random specks
        a = np.asarray(im).copy()
        holes = rng.random(a.shape[:2]) < 0.12
        a[holes, 3] = 0
        im = Image.fromarray(a)
    elif k == "label":
        role = th.kicker_role if th.kicker_role in ("mono", "pixel", "marker") else "mono"
        f = font(role, int(h * 0.5))
        d.text((0, h / 2), dc.text, font=f, fill=col, anchor="lm")
    elif k == "brackets":
        L = min(w, h) * 0.18
        for (x, y, sx, sy) in ((0, 0, 1, 1), (w - 1, 0, -1, 1), (0, h - 1, 1, -1), (w - 1, h - 1, -1, -1)):
            d.line((x, y, x + sx * L, y), fill=col, width=lw)
            d.line((x, y, x, y + sy * L), fill=col, width=lw)
    elif k == "dots":
        step = max(6, w // 14)
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                r = step * 0.18
                d.ellipse((x - r, y - r, x + r, y + r), fill=col)
    return im


def _arrow(canvas: Image.Image, dc: Decor, c: Ctx, W: int, H: int, rng) -> tuple:
    """A hand-drawn curved arrow from `at` to `to`, drawn straight on the slide (1x)."""
    d = ImageDraw.Draw(canvas)
    col = rgb(dc.colour) if dc.colour else c.col["accent"]
    (x0, y0), (x1, y1) = (dc.at[0] * W, dc.at[1] * H), ((dc.to or dc.at)[0] * W, (dc.to or dc.at)[1] * H)
    mx, my = (x0 + x1) / 2 - (y1 - y0) * 0.25, (y0 + y1) / 2 + (x1 - x0) * 0.25
    pts = [((1 - s) ** 2 * x0 + 2 * (1 - s) * s * mx + s * s * x1, (1 - s) ** 2 * y0 + 2 * (1 - s) * s * my + s * s * y1)
           for s in np.linspace(0, 1, 40)]
    lw = max(3, int(W * 0.005))
    d.line(pts, fill=col, width=lw, joint="curve")
    ang = math.atan2(pts[-1][1] - pts[-4][1], pts[-1][0] - pts[-4][0])
    L = W * 0.03
    for s in (-1, 1):
        a = ang + math.pi - s * 0.45
        d.line((x1, y1, x1 + L * math.cos(a), y1 + L * math.sin(a)), fill=col, width=lw)
    return (min(x0, x1, mx), min(y0, y1, my), max(x0, x1, mx), max(y0, y1, my))


# --------------------------------------------------------------------------------------------------------- slide


RING = [(0.2, 0.17), (0.8, 0.17), (0.2, 0.52), (0.8, 0.5), (0.2, 0.82), (0.8, 0.82), (0.5, 0.16), (0.5, 0.84)]


def background(th: Theme, W: int, H: int, seed: int) -> Image.Image:
    if isinstance(th.bg, list) and len(th.bg) > 1:
        stops = [np.asarray(rgb(s), float) for s in th.bg]
        t = np.linspace(0, len(stops) - 1, H)
        i = np.clip(t.astype(int), 0, len(stops) - 2)
        f = (t - i)[:, None]
        rows = np.array([stops[a] for a in i]) * (1 - f) + np.array([stops[a + 1] for a in i]) * f
        bg = Image.fromarray(np.repeat(rows[:, None, :], W, axis=1).astype(np.uint8))
    else:
        bg = Image.new("RGB", (W, H), rgb(th.bg if isinstance(th.bg, str) else th.bg[0]))
    if th.bg_art:
        spec = th.bg_art if ":" in th.bg_art and th.bg_art.split(":")[0] in ("art", "shader") else f"art:{th.bg_art}"
        if "palette=" not in spec:
            spec += ("&" if "?" in spec else "?") + f"palette={th.bg_art_palette}"
        art = art_image(spec, (W, H), seed)
        bg = Image.blend(bg, art, th.bg_art_opacity)
    return bg


def finish(im: Image.Image, th: Theme, seed: int) -> Image.Image:
    if th.scanlines:
        a = np.asarray(im, np.float32)
        a[::3] *= 1 - th.scanlines
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if th.grain:
        rng = np.random.default_rng(seed + 99)
        a = np.asarray(im, np.float32) + rng.normal(0, 255 * th.grain * 0.5, (im.height, im.width, 1))
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return im


def _title_layer(s: Slide, th: Theme, c: Ctx, W: int, H: int) -> tuple[Image.Image, tuple]:
    """The title (with kicker, sub and handle) as an RGBA layer, and its ink box (x0, y0, x1, y1)."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not (s.title or s.kicker or s.sub):
        return layer, (0, 0, 0, 0)
    d = ImageDraw.Draw(layer)
    title = _case(s.title, th.title_case)
    # size: the widest line fills title_w, capped by title_max
    probe = font(th.title_role, 200)
    widest = max((_run_w(probe, "".join(w for w, _ in ln), th.title_tracking) for ln in layout_rich(title, probe, 1e9)),
                 default=1)
    px = min(int(200 * s.title_w * W / max(widest, 1)), int(s.title_max * W))
    f = font(th.title_role, px)
    lines = layout_rich(title, f, 1e9)
    tw, tht = text_block_size(lines, f, th.title_tracking, th.title_line_height)
    kf = font(th.kicker_role, int(W * 0.052 if th.kicker_role != "pixel" else W * 0.03))
    klines = layout_rich(s.kicker, kf, W * 0.8) if s.kicker else []
    kw, kh = text_block_size(klines, kf, -0.02, 1.0) if klines else (0, 0)
    slines = layout_rich(s.sub, kf, W * 0.8) if s.sub else []
    sw, sh = text_block_size(slines, kf, -0.02, 0.95) if slines else (0, 0)
    gap = W * 0.025
    hf = font(th.handle_role, int(W * 0.028 if th.handle_role != "pixel" else W * 0.018))
    show_handle = s.handle and c.handle
    hh = hf.size * 1.2 if show_handle else 0
    total = kh + (gap if kh else 0) + tht + (gap if sh else 0) + sh + (gap * 1.4 + hh if show_handle else 0)
    cx, cy = s.title_at[0] * W, s.title_at[1] * H
    y = cy - total / 2
    boxes = []
    if klines:
        boxes.append(draw_rich(d, klines, kf, cx, y, c.col, track=-0.02 if th.kicker_role != "pixel" else 0))
        y += kh + gap
    tl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    tbox = draw_rich(ImageDraw.Draw(tl), lines, f, cx, y, c.col, track=th.title_tracking, pitch=th.title_line_height)
    tl = _title_fx(tl, th, f.size, c)
    layer.alpha_composite(tl)
    boxes.append(tbox)
    y += tht + gap
    if slines:
        boxes.append(draw_rich(d, slines, kf, cx, y, c.col, track=-0.02 if th.kicker_role != "pixel" else 0, pitch=0.95))
        y += sh + gap
    if show_handle:
        y += gap * 0.4
        d.text((cx, y), c.handle, font=hf, fill=c.col["muted"], anchor="ma")
        hw = hf.getlength(c.handle)
        boxes.append((cx - hw / 2, y, cx + hw / 2, y + hh))
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return layer, box


def _title_fx(tl: Image.Image, th: Theme, px: int, c: Ctx) -> Image.Image:
    fx = th.title_fx
    if fx == "none":
        return tl
    alpha = tl.getchannel("A")
    W, H = tl.size
    if fx == "shadow":
        sh = Image.new("RGBA", tl.size, (*c.col["accent"], 255))
        sh.putalpha(alpha)
        out = Image.new("RGBA", tl.size, (0, 0, 0, 0))
        k = max(3, px // 16)
        out.alpha_composite(sh, (k, k))
        out.alpha_composite(tl)
        return out
    if fx == "hard":  # a flat black offset shadow, no blur (Win98 desktop title)
        sh = Image.new("RGBA", tl.size, (0, 0, 0, 255))
        sh.putalpha(alpha)
        out = Image.new("RGBA", tl.size, (0, 0, 0, 0))
        k = max(3, px // 14)
        out.alpha_composite(sh, (k, k))
        out.alpha_composite(tl)
        return out
    if fx == "outline":
        edge = alpha.filter(ImageFilter.MaxFilter(max(3, (px // 22) | 1)))
        out = Image.new("RGBA", tl.size, (*c.col["accent"], 0))
        out.putalpha(edge)
        hole = Image.new("RGBA", tl.size, (0, 0, 0, 0))
        out = Image.composite(hole, out, alpha)
        return out
    if fx == "chrome":
        ys = np.linspace(0, 1, H)[:, None]
        # chrome: bright top, a hard horizon at the middle of each glyph row, blue-dark bottom, bright rim
        a = np.asarray(alpha, np.float32) / 255
        rows = np.where(a.max(1) > 0)[0]
        top, bot = (rows.min(), rows.max()) if len(rows) else (0, H)
        lines = max(1, round((bot - top) / (px * th.title_line_height)))
        tt = ((np.arange(H) - top) / max(1, (bot - top) / lines)) % 1.0
        g = np.where(tt < 0.52, 1.0 - tt * 0.55, 0.30 + (tt - 0.52) * 1.2)[:, None]
        hi = np.asarray(rgb("#ffffff"), float)
        lo = np.asarray(rgb(th.accent2), float) * 0.55
        col = lo + (hi - lo) * g[..., None]
        col = np.repeat(col, W, axis=1)
        fill = Image.fromarray(col.clip(0, 255).astype(np.uint8)).convert("RGBA")
        fill.putalpha(alpha)
        edge = alpha.filter(ImageFilter.MaxFilter(max(3, (px // 14) | 1)))
        out = Image.new("RGBA", tl.size, (*rgb(th.ink), 0))
        out.putalpha(edge)
        glow = Image.new("RGBA", tl.size, (*c.col["accent"], 0))
        glow.putalpha(edge.filter(ImageFilter.GaussianBlur(px / 7)).point(lambda v: min(255, v * 2)))
        res = Image.new("RGBA", tl.size, (0, 0, 0, 0))
        res.alpha_composite(glow)
        shadow = Image.new("RGBA", tl.size, (20, 20, 60, 0))
        shadow.putalpha(edge)
        res.alpha_composite(shadow, (0, max(2, px // 18)))
        res.alpha_composite(out)
        res.alpha_composite(fill)
        return res
    if fx == "glitch":
        rng = np.random.default_rng(int(px))
        out = Image.new("RGBA", tl.size, (0, 0, 0, 0))
        k = max(3, px // 22)
        for dx, colr in ((-k, c.col["accent2"]), (k, (60, 220, 255))):
            ghost = Image.new("RGBA", tl.size, (*colr, 0))
            ghost.putalpha(alpha.point(lambda v: v * 0.85))
            out.alpha_composite(ghost, (dx, 0))
        out.alpha_composite(tl)
        a = np.asarray(out).copy()
        rows = np.where(np.asarray(alpha).max(1) > 0)[0]
        if len(rows):
            # slice displacement, kept thin and short: the first renders (AUT-291 v1) shifted slices by up to px/5,
            # which made two-line titles unreadable on a phone
            for _ in range(4):
                y0 = int(rng.integers(rows.min(), rows.max()))
                hgt = int(rng.integers(max(2, px // 40), max(3, px // 16)))
                shift = int(rng.choice([-1, 1]) * rng.integers(max(2, px // 40), max(3, px // 14)))
                a[y0:y0 + hgt] = np.roll(a[y0:y0 + hgt], shift, axis=1)
        return Image.fromarray(a)
    return tl


def _caption(d_layer: Image.Image, text: str, th: Theme, c: Ctx, cx: float, y: float, max_w: float, above: bool) -> tuple:
    W = c.W
    text = th.caption_prefix + _case(text, th.caption_case)
    f = font(th.caption_role, int(th.caption_size * W))
    lines = layout_rich(text, f, max_w, th.caption_tracking)
    tw, tht = text_block_size(lines, f, th.caption_tracking, 0.95)
    pad = f.size * 0.35
    if above:
        y = y - tht - (2 * pad if th.caption_box in ("paper", "tag", "band", "tip") else 0)
    d = ImageDraw.Draw(d_layer)
    cols = dict(c.col)
    box = th.caption_box
    if box in ("paper", "band", "tag", "tip"):
        bg = {"paper": (250, 248, 242), "band": (0, 0, 0), "tag": rgb(th.accent), "tip": (255, 255, 225)}[box]
        ink = {"paper": (20, 20, 20), "band": (255, 255, 255), "tag": (0, 0, 0), "tip": (0, 0, 0)}[box]
        cols["ink"] = ink
        if box == "tip":  # a Win98 tooltip: pale yellow, 1 px black border, no shadow
            cols["accent"], cols["accent2"] = (0, 0, 128), (170, 0, 0)
        if box == "tag":
            cols["accent"] = rgb(th.accent2)
        x0, x1 = cx - tw / 2 - pad * 1.4, cx + tw / 2 + pad * 1.4
        if box == "paper":
            sh = Image.new("RGBA", d_layer.size, (0, 0, 0, 0))
            ImageDraw.Draw(sh).rectangle((x0 + 5, y + 7, x1 + 5, y + tht + 2 * pad + 7), fill=(0, 0, 0, 70))
            d_layer.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
        d.rectangle((x0, y, x1, y + tht + 2 * pad), fill=bg, outline=(0, 0, 0) if box == "tip" else None, width=2)
        draw_rich(d, lines, f, cx, y + pad * 0.85, cols, track=th.caption_tracking, pitch=0.95)
        return (x0, y, x1, y + tht + 2 * pad)
    if box == "glow":
        g = Image.new("RGBA", d_layer.size, (0, 0, 0, 0))
        draw_rich(ImageDraw.Draw(g), lines, f, cx, y, {k: (255, 255, 255) for k in cols}, track=th.caption_tracking,
                  pitch=0.95)
        halo = g.getchannel("A").filter(ImageFilter.MaxFilter(max(3, (f.size // 6) | 1))).filter(
            ImageFilter.GaussianBlur(f.size / 8))
        hl = Image.new("RGBA", d_layer.size, (255, 255, 255, 0))
        hl.putalpha(halo)
        d_layer.alpha_composite(hl)
    bx = draw_rich(d, lines, f, cx, y, cols, track=th.caption_tracking, pitch=0.95)
    return bx


def _seeded_rotate(t: Tile, th: Theme, rng) -> float:
    if t.rotate is not None:
        return t.rotate
    if th.tilt == 0:
        return 0.0
    r = rng.uniform(0.35, 1.0) * th.tilt
    return r if rng.random() < 0.5 else -r


def render_slide(s: Slide, deck: Deck, idx: int) -> tuple[Image.Image, dict]:
    th = deck.resolved_theme()
    W, H = deck.canvas()
    seed = s.seed if s.seed is not None else deck.seed * 101 + idx
    rng = np.random.default_rng(seed)
    c = Ctx(th, W, seed)
    c.handle = deck.handle
    im = background(th, W, H, seed).convert("RGBA")
    rects: dict[str, list] = {"tiles": [], "captions": [], "decor": []}

    def settle(layer: Image.Image, rot: float) -> Image.Image:
        rr = layer.rotate(-rot, resample=Image.BICUBIC, expand=True) if rot else layer
        return rr.resize((max(1, rr.width // SS), max(1, rr.height // SS)), Image.LANCZOS)

    def place(layer: Image.Image, cx: float, cy: float, rot: float, shadow: float, settled: bool = False,
              solid: bool = False) -> tuple:
        rr = layer if settled else settle(layer, rot)
        x, y = int(cx - rr.width / 2), int(cy - rr.height / 2)
        if shadow:
            a = rr.getchannel("A").point(lambda v: int(v * shadow))
            sh = Image.new("RGBA", rr.size, (0, 0, 0, 0))
            sh.putalpha(a)
            pad = int(W * 0.03)
            shp = _pad(sh, pad).filter(ImageFilter.GaussianBlur(W * 0.012))
            _paste_clip(im, shp, x - pad, y - pad + int(W * 0.008))
        _paste_clip(im, rr, x, y)
        a = np.asarray(rr.getchannel("A")) > 40
        if solid and a.any():
            # a framed card counts as solid between its left and right edge on every row: a HUD label strip or a
            # polaroid's empty margin is still part of the card (AUT-291 v2: a caption sat on a HUD label and passed)
            rows_ = a.any(1)
            first = np.where(rows_, a.argmax(1), 0)
            last = np.where(rows_, a.shape[1] - 1 - a[:, ::-1].argmax(1), -1)
            cols = np.arange(a.shape[1])
            a = (cols[None, :] >= first[:, None]) & (cols[None, :] <= last[:, None])
        ys, xs = np.where(a)
        if not len(xs):
            return (x, y, x, y), None
        return (x + xs.min(), y + ys.min(), x + xs.max(), y + ys.max()), (a, x, y)

    for dc in (d for d in s.decor if d.z == 0):
        _draw_decor(im, dc, c, W, H, rng, place, rects)
    title_layer, title_box = _title_layer(s, th, c, W, H)
    im.alpha_composite(title_layer)
    slot = 0
    caps = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    order = sorted(range(len(s.tiles)), key=lambda i: s.tiles[i].z)
    masks = []
    for i in order:
        t = s.tiles[i]
        if t.at is None:
            t = t.model_copy(update={"at": RING[slot % len(RING)]})
            slot += 1
        content, is_card = render_tile(t, c)
        frame = t.frame if t.frame != "auto" else (th.frame if is_card else "none")
        if t.kind == "fan" and frame == "phone" or t.kind == "dialog":
            frame = "none"
        if frame != "none" and (is_card or t.frame != "auto"):
            content = frame_card(content.convert("RGB") if frame in ("window", "hud", "polaroid", "torn", "win98") else content, frame, t, c, rng)
        rot = _seeded_rotate(t, th, rng)
        rr = settle(content, rot)
        cx, cy = t.at[0] * W, t.at[1] * H
        # keep the card and its caption on the slide: nudge the centre, never shrink (a nudge is reported)
        cap_h = 0.0
        if t.caption:
            cf = font(th.caption_role, int(th.caption_size * W))
            cl = layout_rich(th.caption_prefix + _case(t.caption, th.caption_case), cf, (t.caption_w or max(t.w, 0.3)) * W,
                             th.caption_tracking)
            cap_h = text_block_size(cl, cf, th.caption_tracking, 0.95)[1] + W * 0.028 + \
                (cf.size * 0.7 if th.caption_box in ("paper", "tag", "band", "tip") else 0)
        cw_half = max(rr.width, (t.caption_w or max(t.w, 0.3)) * W * 0.9 if t.caption else 0) / 2
        m_ = 0.02 * W
        top_need = rr.height / 2 + (cap_h if t.caption_side == "above" else 0)
        bot_need = rr.height / 2 + (cap_h if t.caption_side == "below" else 0)
        ncx = min(max(cx, m_ + cw_half), W - m_ - cw_half) if t.kind != "image" or t.caption else cx
        ncy = min(max(cy, m_ + top_need), H - m_ - bot_need)
        if t.caption and (abs(ncx - cx) > 1 or abs(ncy - cy) > 1):
            rects.setdefault("nudged", []).append({"i": i, "dx": round(ncx - cx), "dy": round(ncy - cy)})
            cx, cy = ncx, ncy
        box, m = place(rr, cx, cy, rot, th.shadow if (is_card or frame not in ("none",)) else 0, settled=True,
                       solid=is_card or frame != "none")
        rects["tiles"].append({"i": i, "kind": t.kind, "box": [round(v) for v in box]})
        if m is not None:
            masks.append(("tile", i, m))
        if t.caption:
            cw = (t.caption_w or max(t.w, 0.3)) * W
            if t.caption_side == "below":
                cb = _caption(caps, t.caption, th, c, (box[0] + box[2]) / 2, box[3] + W * 0.028, cw, False)
            else:
                cb = _caption(caps, t.caption, th, c, (box[0] + box[2]) / 2, box[1] - W * 0.028, cw, True)
            rects["captions"].append({"i": i, "box": [round(v) for v in cb], "text": t.caption})
    im.alpha_composite(caps)
    for dc in (d for d in s.decor if d.z >= 1):
        _draw_decor(im, dc, c, W, H, rng, place, rects)
    out = finish(im.convert("RGB"), th, seed)
    info = {"title_box": [round(v) for v in title_box], **rects, "caption_px": int(th.caption_size * W),
            "solid_bg": not th.bg_art and isinstance(th.bg, str), "bg": th.bg if isinstance(th.bg, str) else th.bg[0],
            "tile_masks": masks}
    return out, info


def _paste_clip(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    sx0, sy0 = max(0, -x), max(0, -y)
    if sx0 >= src.width or sy0 >= src.height:
        return
    crop = src.crop((sx0, sy0, min(src.width, dst.width - x), min(src.height, dst.height - y)))
    if crop.width > 0 and crop.height > 0:
        dst.alpha_composite(crop, (max(0, x), max(0, y)))


def _draw_decor(im, dc: Decor, c: Ctx, W, H, rng, place, rects) -> None:
    if dc.kind == "arrow":
        box = _arrow(im, dc, c, W, H, rng)
    else:
        layer = render_decor(dc, c, rng)
        box, _ = place(layer, dc.at[0] * W, dc.at[1] * H, dc.rotate, 0)
    rects["decor"].append({"kind": dc.kind, "box": [round(v) for v in box]})


# --------------------------------------------------------------------------------------------------------- check


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _mask_overlap(box, masks, skip: int | None) -> float:
    """Pixels of `box` covered by a tile's real (rotated) mask, not its bounding box."""
    x0, y0, x1, y1 = (int(v) for v in box)
    tot = 0
    for _, i, (a, mx, my) in masks:
        if i == skip:
            continue
        ax0, ay0 = max(x0, mx), max(y0, my)
        ax1, ay1 = min(x1, mx + a.shape[1]), min(y1, my + a.shape[0])
        if ax1 > ax0 and ay1 > ay0:
            tot += int(a[ay0 - my:ay1 - my, ax0 - mx:ax1 - mx].sum())
    return tot


def check_slide(img: Image.Image, info: dict, W: int, H: int) -> dict:
    """Measured review of one slide. Bands come from the 8 reference slides (spec table)."""
    issues = []
    a = np.asarray(img.convert("L"), np.float32)
    bg_l = float(np.mean(rgb(info["bg"]))) if info["solid_bg"] else None
    coverage = float((np.abs(a - bg_l) > 30).mean()) if bg_l is not None else None
    if coverage is not None and not 0.06 <= coverage <= 0.26 and bg_l < 40:
        issues.append(["warn", "INK_COVERAGE", f"ink covers {coverage:.0%} of the slide; the reference band is 6-26%"])
    m = 0.015 * W
    tb = info["title_box"]
    for cap in info["captions"]:
        b = cap["box"]
        ca = max(1.0, _area(b))
        if b[0] < m or b[1] < m or b[2] > W - m or b[3] > H - m:
            issues.append(["fail", "CAPTION_OUTSIDE", f"caption '{cap['text'][:30]}' leaves the {m:.0f}px margin"])
        if _area(tb) and _inter(b, tb) / ca > 0.02:
            issues.append(["fail", "CAPTION_ON_TITLE", f"caption '{cap['text'][:30]}' overlaps the title"])
        over = _mask_overlap(b, info["tile_masks"], cap["i"]) / ca
        if over > 0.02:
            issues.append(["fail", "CAPTION_ON_TILE", f"caption '{cap['text'][:30]}' is {over:.0%} covered by a card"])
        for other in info["captions"]:
            if other is not cap and other["i"] > cap["i"] and _inter(b, other["box"]) / ca > 0.02:
                issues.append(["fail", "CAPTION_ON_CAPTION", f"captions {cap['i']} and {other['i']} overlap"])
    if _area(tb):
        tover = _mask_overlap(tb, info["tile_masks"], None) / _area(tb)
        if tover > 0.03:
            issues.append(["warn", "TILE_ON_TITLE", f"cards cover {tover:.0%} of the title box"])
    for t in info["tiles"]:
        b = t["box"]
        if b[0] < -0.02 * W or b[1] < -0.02 * H or b[2] > W * 1.02 or b[3] > H * 1.02:
            issues.append(["warn", "TILE_BLEEDS", f"tile {t['i']} ({t['kind']}) runs off the slide"])
    texts = [("title", tb)] + [(f"caption '{c['text'][:24]}'", c["box"]) for c in info["captions"]]
    for dc in info["decor"]:  # frames and marks meant to sit on text are exempt
        if dc["kind"] in ("scribble", "brackets", "cross", "dots"):
            continue
        for name, b in texts:
            if _area(b) and _inter(dc["box"], b) / _area(b) > 0.04:
                issues.append(["warn", "DECOR_ON_TEXT", f"{dc['kind']} covers part of the {name}"])
    if info["caption_px"] < 0.028 * W and info["captions"]:
        issues.append(["warn", "CAPTION_SMALL", f"caption glyphs are {info['caption_px']}px (< 2.8% of the width)"])
    quads = None
    if bg_l is not None:
        ink = np.abs(a - bg_l) > 30
        q = [ink[:H // 2, :W // 2].mean(), ink[:H // 2, W // 2:].mean(), ink[H // 2:, :W // 2].mean(), ink[H // 2:, W // 2:].mean()]
        quads = [round(float(v), 3) for v in q]
        if np.mean(q) > 0 and min(q) < 0.25 * np.mean(q):
            issues.append(["warn", "UNBALANCED", f"one quadrant holds {min(q) / np.mean(q):.0%} of the mean ink"])
    return {"coverage": None if coverage is None else round(coverage, 3), "quadrants": quads,
            "fails": sum(1 for i in issues if i[0] == "fail"), "issues": issues}


# --------------------------------------------------------------------------------------------------------- deck


def render_deck(deck: Deck, out_dir: Path, stem: str = "slide") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = deck.canvas()
    report = {"style": deck.style, "size": [W, H], "slides": []}
    pngs = []
    for i, s in enumerate(deck.slides):
        img, info = render_slide(s, deck, i)
        p = out_dir / f"{stem}-{i + 1}.png"
        img.save(p)
        pngs.append(p)
        chk = check_slide(img, info, W, H)
        info.pop("tile_masks")
        report["slides"].append({"png": str(p), **chk, "layout": info})
    sheet = contact_sheet(pngs)
    sheet.save(out_dir / "sheet.png")
    report["sheet"] = str(out_dir / "sheet.png")
    report["fails"] = sum(s["fails"] for s in report["slides"])
    return report


def contact_sheet(pngs: list[Path], h: int = 720) -> Image.Image:
    ims = [Image.open(p).convert("RGB") for p in pngs]
    ims = [im.resize((int(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    gap = 16
    sheet = Image.new("RGB", (sum(im.width for im in ims) + gap * (len(ims) + 1), h + 2 * gap), (128, 128, 128))
    x = gap
    for im in ims:
        sheet.paste(im, (x, gap))
        x += im.width + gap
    return sheet
