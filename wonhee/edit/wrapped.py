"""Wrapped-style story cards: a 1080x1920 card in the layout of the year-end music recap stories people share, with any
picture and any text dropped in, so a meme can wear the format. Rendered as a still or as a short seamless loop where
only the gradient moves.

Geometry, sizes and colours were measured on friends' shared story screenshots (2026-12-02, 1080 px wide, card from
y=150) and on clean 1080x1920 exports (2026-12-03): see docs/specs/2026-12-02-wrapped-cards.md. Text is Figtree (closest
bundled lookalike of the original geometric grotesk), Unbounded for the extended headings, Archivo condensed for the
artist card; the caption label is the Instagram Classic stand-in (Inter ExtraBold on a black box). PIL/numpy, no DB.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, ConfigDict, Field, field_validator

from wonhee.edit.text import FONTS

W, H = 1080, 1920
BG = (31, 32, 30)  # measured card background between the text blocks
ACCENTS = {  # measured median of value-text pixels; labels and the footer are drawn dimmer, as in the original
    "green": (209, 246, 132),
    "pink": (239, 150, 144),
    "purple": (163, 158, 224),
}
GRADIENT_FOR = {"profile": "blob", "stats": "holo", "songs": "corner", "artist": "night", "brick": "blob"}
ACCENT_FOR = {"profile": "green", "stats": "pink", "songs": "pink", "artist": "purple", "brick": "green"}
LOW = 4  # the gradient is computed at 1/LOW resolution and upscaled: it is soft anyway, and this keeps video cheap


class Caption(BaseModel):
    """An Instagram-style text label (white on a black box) laid over the card. x, y: centre of the box in card px."""
    model_config = ConfigDict(extra="forbid")
    text: str
    x: int = 540
    y: int | None = None  # None: just under the picture
    size: int = 62
    font: Literal["classic", "tight"] = "classic"  # classic: Inter ExtraBold; tight: Inter Tight SemiBold, narrower
    fill: str = "#ffffff"
    box: str = "#000000"


class Card(BaseModel):
    """One card. `fields` per template:

    profile: left, right, wide = [label, value]           (Listening Age / Sound Status / Listening Place)
    stats:   left_list, right_list = [label, [item, ...]]  (Top Artists / Top Songs, up to 5 each)
             left, right = [label, value]                  (Minutes Listened / Top Genre)
    songs:   title = [heading]                             (My Top Songs)
             items = [[title, subtitle, image], ...]       (up to 5 rows; image optional, picture shrinks per row)
    artist:  title = [heading], name = [big name]          (My Top Artist / the artist; the picture is the circle)
             stats = [[label, value, tag], [..]]           (Top Fan % / Global Fan #; tag is the small pill, "" = none)
             side = [rank text, number], year = [text]     (1ST TOP ARTIST / 741, 2026WRAPPED on the card's edge)
    brick:   lines = [sentence, ...]                       (one dense block of Instagram-label text, sized to fill)
    """
    model_config = ConfigDict(extra="forbid")
    template: Literal["profile", "stats", "songs", "artist", "brick"]
    image: str | None = None
    focus: tuple[float, float] = (0.5, 0.5)  # which part of the picture to keep when cropping, as fractions
    accent: str | None = None  # None: the template's own
    gradient: Literal["blob", "holo", "corner", "night"] | None = None  # None: the template's own
    seed: int = 0
    fields: dict[str, list] = Field(default_factory=dict)
    captions: list[Caption] = Field(default_factory=list)
    footer: bool = True
    footer_text: str = "SPOTIFY.COM/WRAPPED"

    @field_validator("accent")
    @classmethod
    def _accent(cls, v: str | None) -> str | None:
        if v is not None and v not in ACCENTS and not (v.startswith("#") and len(v) == 7):
            raise ValueError(f"accent is one of {', '.join(ACCENTS)} or #rrggbb")
        return v

    def rgb(self) -> tuple[int, int, int]:
        a = self.accent or ACCENT_FOR[self.template]
        if a in ACCENTS:
            return ACCENTS[a]
        return tuple(int(a[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]

    def image_paths(self) -> list[str]:
        """Every picture the card reads: the main one, plus the songs rows' thumbnails."""
        rows = self.fields.get("items", []) if self.template == "songs" else []
        return [p for p in [self.image] + [r[2] for r in rows if len(r) > 2] if p]

    def resolve(self, base: Path) -> None:
        """Make relative picture paths relative to `base` (the spec's folder) when the file is there."""
        def fix(p):
            return str(base / p) if p and not Path(p).is_absolute() and (base / p).exists() else p
        self.image = fix(self.image)
        if self.template == "songs":
            self.fields["items"] = [list(r[:2]) + [fix(r[2])] if len(r) > 2 else r for r in self.fields.get("items", [])]


# ---------------------------------------------------------------- fonts and text

def _font(file: str, weight: str, px: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / file), px)
    f.set_variation_by_name(weight)
    return f


def sans(weight: str, px: int) -> ImageFont.FreeTypeFont:
    return _font("Figtree-VF.ttf", weight, px)


def wide(weight: str, px: int) -> ImageFont.FreeTypeFont:
    """The extended display face of the headings and song titles. Unbounded is the closest free match (round, wide)."""
    return _font("Unbounded-VF.ttf", weight, px)


def narrow(weight: int, px: int, width: int = 62) -> ImageFont.FreeTypeFont:
    """The tall condensed face of the artist name and stat numbers: Archivo at its narrowest width."""
    f = ImageFont.truetype(str(FONTS / "Archivo-VF.ttf"), px)
    f.set_variation_by_axes([weight, width])  # axis order in the file: Weight, Width
    return f


def text_width(s: str, font, tracking: float = 0.0) -> float:
    return font.getlength(s) + tracking * font.size * max(len(s) - 1, 0)


def draw_text(d: ImageDraw.ImageDraw, xy, s: str, font, fill, tracking: float = 0.0, anchor: str = "ls") -> None:
    """Text with letter spacing (em). Each glyph is placed at the advance of the prefix so kerning survives."""
    if not tracking:
        d.text(xy, s, font=font, fill=fill, anchor=anchor)
        return
    x, y = xy
    if anchor[0] == "r":
        x -= text_width(s, font, tracking)
    elif anchor[0] == "m":
        x -= text_width(s, font, tracking) / 2
    for i, ch in enumerate(s):
        d.text((x + font.getlength(s[:i]) + tracking * font.size * i, y), ch, font=font, fill=fill, anchor="l" + anchor[1])


def wrap(s: str, font, width: float, tracking: float = 0.0) -> list[str]:
    lines, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if cur and text_width(trial, font, tracking) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def ellipsize(s: str, font, width: float, tracking: float = 0.0) -> str:
    if text_width(s, font, tracking) <= width:
        return s
    while s and text_width(s.rstrip() + "...", font, tracking) > width:
        s = s[:-1]
    return s.rstrip() + "..."


def _mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(round(x * (1 - t) + y * t) for x, y in zip(a, b))  # type: ignore[return-value]


# ---------------------------------------------------------------- gradients

# Cyclic palettes, (position, rgb). Picked by eye against the screenshots: the "blob" is the thermal-looking swirl
# behind the round picture, "holo" the oil-slick foil behind the square one.
PALETTES = {
    "blob": [(0.00, (38, 92, 40)), (0.14, (96, 178, 72)), (0.28, (64, 196, 186)), (0.37, (214, 252, 246)),
             (0.45, (124, 138, 255)), (0.58, (156, 112, 236)), (0.70, (255, 112, 150)), (0.80, (226, 62, 76)),
             (0.90, (60, 120, 52)), (1.00, (38, 92, 40))],
    "holo": [(0.00, (214, 40, 46)), (0.14, (244, 132, 46)), (0.27, (226, 226, 90)), (0.40, (64, 206, 96)),
             (0.53, (60, 206, 232)), (0.66, (70, 92, 236)), (0.80, (200, 64, 206)), (0.92, (232, 50, 110)),
             (1.00, (214, 40, 46))],
}


def _palette(name: str, v: np.ndarray) -> np.ndarray:
    stops = PALETTES[name]
    xs = np.array([p for p, _ in stops])
    cols = np.array([c for _, c in stops], np.float32)
    v = np.mod(v, 1.0)
    return np.stack([np.interp(v, xs, cols[:, i]) for i in range(3)], -1)


def _waves(rng: np.random.Generator, n: int, freq: tuple[float, float], aniso: float = 1.0):
    """n random plane waves: direction, spatial frequency, phase, and the phase of each wave's sway over the loop."""
    ang = rng.uniform(0, 2 * np.pi, n)
    f = rng.uniform(*freq, n)
    kx, ky = np.cos(ang) * f * aniso, np.sin(ang) * f
    return kx, ky, rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)


SWAY = 1.1  # radians each wave's phase swings over one loop: a slow drift, not a reshuffle


def _sum(waves, x, y, t: float) -> np.ndarray:
    """Each wave's phase swings sinusoidally with t, so t=0 and t=1 give the same field and the video loops."""
    kx, ky, ph, sway = waves
    out = np.zeros_like(x)
    for i in range(len(kx)):
        out += np.sin(kx[i] * x + ky[i] * y + ph[i] + SWAY * np.sin(2 * np.pi * t + sway[i]))
    return out / math.sqrt(len(kx))


def _smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def gradient(kind: str, seed: int, t: float = 0.0, edge: float = 0.52) -> np.ndarray:
    """The card background as float RGB (H, W, 3) in 0..255: dark base, the swirl in the top part with a soft organic
    edge near `edge` (fraction of height). t in [0, 1) is the loop phase; t=0 and t=1 are the same frame."""
    rng = np.random.default_rng(seed)
    h, w = H // LOW, W // LOW
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w, y / w  # square units: x 0..1, y 0..1.78
    if kind == "blob":
        warp = (_waves(rng, 5, (3, 6)), _waves(rng, 5, (3, 6)))
        x2 = x + 0.16 * _sum(warp[0], x, y, t)
        y2 = y + 0.16 * _sum(warp[1], x, y, t)
        v = _sum(_waves(rng, 6, (2.5, 5.5)), x2, y2, t)
        rgb = _palette("blob", v * 1.2 + 0.3)
        lum = 0.82 + 0.18 * np.cos(v * 6.0)
        border = _sum(_waves(rng, 4, (2, 4)), x, y, t) * 0.07
        mask = _smooth(edge * H / W + border - y, -0.03, 0.14)
        rim = np.exp(-((edge * H / W + border - y + 0.01) / 0.05) ** 2)  # green glow where the swirl meets the dark
        base = np.array(BG, np.float32)
        out = base + (rgb * lum[..., None] - base) * mask[..., None]
        out += np.array([60, 120, 40], np.float32) * (rim * (1 - mask))[..., None] * 0.6
    elif kind == "corner":  # a swirl band across the top-left corner, warm glow low right (the songs list card)
        warp = (_waves(rng, 5, (2, 5)), _waves(rng, 5, (2, 5)))
        x2 = x + 0.12 * _sum(warp[0], x, y, t)
        y2 = y + 0.12 * _sum(warp[1], x, y, t)
        v = _sum(_waves(rng, 5, (2, 4.5)), x2, y2, t)
        rgb = _palette("blob", v * 1.0 + 0.35)
        edge_y = 0.42 * (1 - x) ** 1.3 + 0.10 + 0.05 * _sum(_waves(rng, 3, (3, 6)), x, y, t)
        mask = _smooth(edge_y - y, -0.02, 0.16)
        base = np.array(BG, np.float32)
        out = base + (rgb * 0.95 - base) * mask[..., None]
        glow = np.exp(-(((x - 0.95) / 0.55) ** 2 + ((y - 1.25) / 0.45) ** 2))
        out += np.array([55, 22, 16], np.float32) * glow[..., None]
    elif kind == "night":  # dark navy with slow purple light top and bottom (the top artist card)
        v = _sum(_waves(rng, 4, (1.5, 3)), x, y, t)
        top = np.exp(-((y - 0.0) / 0.35) ** 2) * (0.7 + 0.3 * v)
        bot = np.exp(-((y - 1.78) / 0.45) ** 2) * (0.8 + 0.2 * v) * (0.5 + 0.5 * x)
        out = np.array([30, 30, 40], np.float32) + np.array([22, 16, 48], np.float32) * top[..., None]
        out = out + np.array([50, 40, 100], np.float32) * bot[..., None]
    else:
        warp = (_waves(rng, 4, (2, 4), 0.6), _waves(rng, 4, (2, 4), 0.6))
        x2 = x + 0.22 * _sum(warp[0], x, y, t)
        y2 = y + 0.22 * _sum(warp[1], x, y, t)
        v = _sum(_waves(rng, 5, (1.5, 3.5)), x2 * 0.7 + y2 * 0.7, y2 - x2 * 0.3, t)
        fold = _sum(_waves(rng, 5, (3, 7)), x2, y2, t)
        rgb = _palette("holo", v * 0.9 + 0.1 * fold) * 0.92
        lum = 0.06 + 0.94 * np.abs(np.sin(fold * 1.1 + v)) ** 1.5  # dark creases between the foil bands
        curve = edge * H / W - 0.10 * x + 0.04 * np.sin(np.pi * x)  # the foil ends in a tilted arc
        mask = _smooth(curve - y, -0.015, 0.09)
        rim = np.exp(-((curve - y) / 0.02) ** 2)
        base = np.array(BG, np.float32)
        out = base + (rgb * lum[..., None] - base) * mask[..., None]
        out += _palette("holo", x * 1.2 + v * 0.2) * (rim * 0.55)[..., None]
    big = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return np.asarray(big.filter(ImageFilter.GaussianBlur(3)), np.float32)


def grain(seed: int, amount: float = 7.0) -> np.ndarray:
    return np.random.default_rng(seed + 991).normal(0, amount, (H, W, 1)).astype(np.float32)


# ---------------------------------------------------------------- pictures

def cover(img: Image.Image, size: tuple[int, int], focus=(0.5, 0.5)) -> Image.Image:
    """Crop to the aspect of `size` around `focus`, then resize: the picture fills the slot, nothing is squashed."""
    w, h = img.size
    tw, th = size
    s = max(tw / w, th / h)
    cw, ch = tw / s, th / s
    cx = min(max(focus[0] * w, cw / 2), w - cw / 2)
    cy = min(max(focus[1] * h, ch / 2), h - ch / 2)
    return img.crop((round(cx - cw / 2), round(cy - ch / 2), round(cx + cw / 2), round(cy + ch / 2))).resize(
        size, Image.LANCZOS)


def placeholder(size: tuple[int, int], text: str = "your meme here") -> Image.Image:
    im = Image.new("RGB", size, (20, 20, 20))
    d = ImageDraw.Draw(im)
    d.text((size[0] / 2, size[1] / 2), text, font=sans("Bold", 54), fill=(230, 230, 230), anchor="mm")
    return im


def _picture(card: Card, size) -> Image.Image:
    if not card.image:
        return placeholder(size)
    return cover(Image.open(card.image).convert("RGB"), size, card.focus)


# ---------------------------------------------------------------- layout

CIRCLE = (540, 490, 378)  # centre x, centre y, radius
SQUARE = (162, 105, 756)  # left, top, side
COLS = (80, 565)
TRACK_VALUE = -0.035  # the original's bold is set tight


def _label(d, x, y, s, card: Card, px=35):
    draw_text(d, (x, y), s, sans("Medium", px), _mix(card.rgb(), (215, 215, 215), 0.35) + (255,))


def _value(d, x, y, s, card: Card, width: float, px=68, pitch=77) -> int:
    f = sans("ExtraBold", px)
    for i, line in enumerate(wrap(s, f, width, TRACK_VALUE)):
        draw_text(d, (x, y + i * pitch), line, f, card.rgb() + (255,), TRACK_VALUE)
    return len(wrap(s, f, width, TRACK_VALUE))


def _pair(card: Card, key: str, default: tuple[str, str]) -> tuple[str, str]:
    v = card.fields.get(key)
    if v is None:
        return default
    if len(v) != 2:
        raise ValueError(f"fields.{key} is [label, value]")
    return str(v[0]), str(v[1])


def _profile(card: Card, layer: Image.Image) -> int:
    cx, cy, r = CIRCLE
    pic = _picture(card, (2 * r, 2 * r))
    m = Image.new("L", (8 * r, 8 * r), 0)  # supersampled mask for a clean round edge
    ImageDraw.Draw(m).ellipse((0, 0, 8 * r - 1, 8 * r - 1), fill=255)
    layer.paste(pic, (cx - r, cy - r), m.resize((2 * r, 2 * r), Image.LANCZOS))
    d = ImageDraw.Draw(layer)
    for col, key, dflt in ((0, "left", ("Listening Age", "25")), (1, "right", ("Sound Status", "It's Complicated"))):
        lab, val = _pair(card, key, dflt)
        _label(d, COLS[col], 1133, lab, card)
        _value(d, COLS[col], 1225, val, card, 440)
    lab, val = _pair(card, "wide", ("Listening Place", "A parking lot after midnight"))
    _label(d, COLS[0], 1435, lab, card)
    _value(d, COLS[0], 1525, val, card, 850)
    return cy + r  # bottom of the picture


def _stats(card: Card, layer: Image.Image) -> int:
    x0, y0, s = SQUARE
    layer.paste(_picture(card, (s, s)), (x0, y0))
    d = ImageDraw.Draw(layer)
    item = sans("Bold", 42)
    for col, key, dflt in ((0, "left_list", ("Top Artists", ["Artist One", "Artist Two", "Artist Three", "Artist Four",
                                                              "Artist Five"])),
                           (1, "right_list", ("Top Songs", ["Song One", "Song Two", "Song Three",
                                                            "Song Four", "A Song With A Very Long Title"]))):
        v = card.fields.get(key)
        lab, items = (dflt if v is None else (str(v[0]), [str(i) for i in v[1]]))
        if len(items) > 5:
            raise ValueError(f"fields.{key} holds at most 5 items")
        x = COLS[col]
        _label(d, x, 1112, lab, card, px=33)
        for i, it in enumerate(items):
            y = 1180 + i * 56
            draw_text(d, (x, y), str(i + 1), item, card.rgb() + (255,))
            draw_text(d, (x + 41, y), ellipsize(it, item, 440 - 41, -0.025), item, card.rgb() + (255,), -0.025)
    for col, key, dflt in ((0, "left", ("Minutes Listened", "12,345")), (1, "right", ("Top Genre", "Pop"))):
        lab, val = _pair(card, key, dflt)
        _label(d, COLS[col], 1532, lab, card, px=33)
        px = 70  # a value too wide shrinks first (a huge number should stay whole), then ends in "..."
        while px > 44 and text_width(val, sans("ExtraBold", px), TRACK_VALUE) > 445:
            px -= 2
        f = sans("ExtraBold", px)
        draw_text(d, (COLS[col], 1620), ellipsize(val, f, 445, TRACK_VALUE), f, card.rgb() + (255,), TRACK_VALUE)
    return y0 + s


def _one(card: Card, key: str, default: str) -> str:
    v = card.fields.get(key)
    return default if not v else str(v[0])


def _thumb(path: str | None, side: int) -> Image.Image:
    if not path:
        return placeholder((side, side), "")
    return cover(Image.open(path).convert("RGB"), (side, side))


SONG_ROWS = (507, 244, 24, 2)  # first row top, first picture side, shrink per row, gap between pictures


def _songs(card: Card, layer: Image.Image) -> int:
    d = ImageDraw.Draw(layer)
    col = card.rgb() + (255,)
    draw_text(d, (540, 428), _one(card, "title", "My Top Songs"), wide("Bold", 53), col, -0.02, anchor="ms")
    rows = card.fields.get("items") or [["Song One", "Artist One", None], ["Song Two", "Artist Two", None],
                                        ["A Song With A Longer Title", "Artist Three", None],
                                        ["SONG FOUR", "Artist Four", None], ["Song Five", "Artist Five", None]]
    if len(rows) > 5:
        raise ValueError("fields.items holds at most 5 rows")
    top, side, shrink, gap = SONG_ROWS
    num, ttl, sub = sans("Regular", 50), wide("Bold", 39), sans("Regular", 36)
    for i, r in enumerate(rows):
        if len(r) < 2:
            raise ValueError("fields.items rows are [title, subtitle, image]")
        sd = side - i * shrink
        layer.paste(_thumb(r[2] if len(r) > 2 else None, sd), (140, top))
        cy, tx = top + sd / 2, 140 + sd + 33
        draw_text(d, (93, cy), str(i + 1), num, col, anchor="mm")
        draw_text(d, (tx, cy - 11), ellipsize(str(r[0]), ttl, W - 60 - tx, -0.02), ttl, col, -0.02)
        draw_text(d, (tx, cy + 35), ellipsize(str(r[1]), sub, W - 60 - tx), sub, col)
        top += sd + gap
    return top


# The top artist card is a tilted, rounded trading card. Coordinates are on the card before the tilt.
ART = dict(box=(92, 318, 997, 1578), tilt=-2.4, corner=330, radius=46, strip=848, circle=(475, 686, 306))
CARD_STOPS = [(0.00, (240, 196, 108)), (0.12, (238, 224, 172)), (0.24, (208, 236, 232)), (0.36, (150, 192, 242)),
              (0.48, (112, 102, 216)), (0.68, (88, 72, 182)), (0.84, (84, 112, 206)), (1.00, (150, 192, 150))]


def _card_fill(seed: int, w: int, h: int) -> Image.Image:
    """The pastel foil of the card: top-left warm, through pale cyan and blue to violet, light again at the bottom."""
    rng = np.random.default_rng(seed + 7)
    yy, xx = np.mgrid[0:h // 4, 0:w // 4].astype(np.float32)
    tx, ty = xx / (w // 4), yy / (h // 4)
    s = 0.86 * ty + 0.14 * tx + 0.04 * _sum(_waves(rng, 4, (2, 5)), tx, ty, 0.0)
    xs = np.array([p for p, _ in CARD_STOPS])
    cols = np.array([c for _, c in CARD_STOPS], np.float32)
    rgb = np.stack([np.interp(s, xs, cols[:, i]) for i in range(3)], -1)
    strip = (tx > (ART["strip"] - ART["box"][0]) / w)[..., None]
    rgb = np.where(strip, rgb + (255 - rgb) * 0.18, rgb)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(6))


def _card_mask(w: int, h: int) -> Image.Image:
    k = 4  # supersampled for clean curves
    m = Image.new("L", (w * k, h * k), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=ART["radius"] * k, fill=255)
    c = ART["corner"] * k  # the big top-left curve
    d.rectangle((0, 0, c, c), fill=0)
    d.pieslice((0, 0, 2 * c, 2 * c), 180, 270, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def _sparkles(d: ImageDraw.ImageDraw, rng, box, n: int) -> None:
    x0, y0, x1, y1 = box
    for _ in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        r = rng.choice([0.8, 1.2, 1.8, 2.6], p=[0.45, 0.3, 0.17, 0.08])
        a = int(rng.uniform(110, 255))
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, a))
        if r > 2.5:  # a few four-point glints
            d.line((x - 4 * r, y, x + 4 * r, y), fill=(255, 255, 255, a // 2), width=1)
            d.line((x, y - 4 * r, x, y + 4 * r), fill=(255, 255, 255, a // 2), width=1)


def _rotated(d_layer: Image.Image, s: str, font, fill, tracking=0.0) -> Image.Image:
    """Text set on its side, reading top to bottom (as on the card's edge)."""
    w = round(text_width(s, font, tracking)) + 8
    a, b = font.getmetrics()
    im = Image.new("RGBA", (w, a + b), (0, 0, 0, 0))
    draw_text(ImageDraw.Draw(im), (4, a), s, font, fill, tracking)
    return im.rotate(-90, expand=True, resample=Image.BICUBIC)


TALL = 1.2  # the card's condensed face is taller for its width than Archivo: stretch it vertically


def _draw_tall(base: Image.Image, xy, s: str, font, fill, tracking=0.0) -> None:
    """Text stretched TALL times vertically, baseline kept at xy."""
    a, b = font.getmetrics()
    w = round(text_width(s, font, tracking)) + 10
    im = Image.new("RGBA", (w, a + b), (0, 0, 0, 0))
    draw_text(ImageDraw.Draw(im), (5, a), s, font, fill, tracking)
    im = im.resize((w, round((a + b) * TALL)), Image.LANCZOS)
    base.alpha_composite(im, (round(xy[0] - 5), round(xy[1] - a * TALL)))


def _artist(card: Card, layer: Image.Image) -> int:
    col = card.rgb() + (255,)
    draw_text(ImageDraw.Draw(layer), (540, 197), _one(card, "title", "My Top Artist"), wide("Bold", 50), col, -0.02,
              anchor="ms")
    x0, y0, x1, y1 = ART["box"]
    w, h = x1 - x0, y1 - y0
    cardim = _card_fill(card.seed, w, h).convert("RGBA")
    cd = ImageDraw.Draw(cardim)
    rng = np.random.default_rng(card.seed + 3)
    cx, cy, r = ART["circle"][0] - x0, ART["circle"][1] - y0, ART["circle"][2]
    fx = Image.new("RGBA", (w, h), (0, 0, 0, 0))  # translucent marks go on their own layer: drawing alpha straight
    fd = ImageDraw.Draw(fx)                         # onto the card would punch holes in it
    _sparkles(fd, rng, (30, cy - r, w - 190, 1000), 500)
    _sparkles(fd, rng, (30, cy + r * 0.6, w - 190, 980), 500)  # the dust is densest under the picture
    cardim.alpha_composite(fx)
    ring = Image.new("L", (8 * (r + 7), 8 * (r + 7)), 0)
    ImageDraw.Draw(ring).ellipse((0, 0, 8 * (r + 7) - 1, 8 * (r + 7) - 1), fill=255)
    cardim.paste((214, 216, 228, 255), (cx - r - 7, cy - r - 7), ring.resize((2 * (r + 7), 2 * (r + 7)), Image.LANCZOS))
    m = Image.new("L", (8 * r, 8 * r), 0)
    ImageDraw.Draw(m).ellipse((0, 0, 8 * r - 1, 8 * r - 1), fill=255)
    cardim.paste(_picture(card, (2 * r, 2 * r)), (cx - r, cy - r), m.resize((2 * r, 2 * r), Image.LANCZOS))
    # the seam between the main panel and the edge strip: straight, then a soft S out to the right
    sx = ART["strip"] - x0
    path = [(sx, 0), (sx, 520)] + [(sx + 32 * (1 - math.cos(math.pi * k / 20)) / 2, 520 + 4 * k) for k in range(21)]
    path += [(sx + 32, h)]
    seam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(seam).line(path, fill=(60, 50, 120, 80), width=3)
    cardim.alpha_composite(seam)
    ink = (14, 14, 22, 255)
    spotify_mark(cd, w - 72, 92, 30, ink, (220, 236, 236, 255))
    year = _rotated(cardim, _one(card, "year", "2026WRAPPED"), narrow(800, 72), ink, -0.01)
    cardim.alpha_composite(year, (w - 72 - year.width // 2, 128))
    side = card.fields.get("side") or ["1ST TOP ARTIST", "741"]
    t1 = _rotated(cardim, str(side[0]), sans("Regular", 30), ink, 0.02)
    cardim.alpha_composite(t1, (w - 76 - t1.width // 2, 660))
    cd.line((w - 92, 1040, w - 56, 1040), fill=(70, 70, 110, 255), width=2)
    if len(side) > 1:
        t2 = _rotated(cardim, str(side[1]), sans("SemiBold", 28), ink)
        cardim.alpha_composite(t2, (w - 76 - t2.width // 2, 1140))
    name = _one(card, "name", "ARTIST NAME")
    px = 152
    while px > 50 and text_width(name, narrow(700, px), -0.01) > sx - 70:
        px -= 4
    _draw_tall(cardim, (36, 932), name, narrow(700, px), (250, 250, 255, 255), -0.01)
    cd.line((30, 1030, sx - 30, 1030), fill=(250, 250, 255, 255), width=4)
    stats = card.fields.get("stats") or [["TOP FAN %", "0.5%", ""], ["GLOBAL FAN #", "126,887", "TIED"]]
    if len(stats) > 2:
        raise ValueError("fields.stats holds at most 2 entries")
    for i, st in enumerate(stats):
        lx = 28 + i * 295
        draw_text(cd, (lx, 1075), str(st[0]).upper(), wide("Bold", 22), (250, 250, 255, 255), -0.02)
        _draw_tall(cardim, (lx, 1150), str(st[1]), narrow(700, 70), (250, 250, 255, 255), -0.01)
        if len(st) > 2 and st[2]:
            tf = wide("Bold", 13)
            tw = text_width(str(st[2]).upper(), tf)
            cd.rounded_rectangle((lx, 1188, lx + tw + 20, 1208), radius=10, fill=(250, 250, 255, 255))
            draw_text(cd, (lx + 10, 1198), str(st[2]).upper(), tf, (80, 70, 170, 255), anchor="lm")
    cardim.putalpha(Image.fromarray(np.minimum(np.asarray(cardim.getchannel("A")),
                                               np.asarray(_card_mask(w, h)))))
    pad = 60
    big = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    big.alpha_composite(cardim, (pad, pad))
    big = big.rotate(ART["tilt"], resample=Image.BICUBIC, expand=False)
    layer.alpha_composite(big, (x0 - pad, y0 - pad))
    return y1


def spotify_mark(d: ImageDraw.ImageDraw, cx: int, cy: int, r: int, fill, ink) -> None:
    """The round three-arc mark, drawn from geometry (no logo file): a disc with three arcs, widest on top."""
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill)
    for dy, half, wid in ((-0.42, 0.70, 0.17), (-0.08, 0.58, 0.14), (0.24, 0.47, 0.12)):
        ax, ay = cx + 0.02 * r, cy + dy * r
        bow = 0.55 * r * half
        box = (ax - half * r, ay - 0.10 * r, ax + half * r, ay - 0.10 * r + 2 * bow)
        d.arc(box, 200, 340, fill=ink, width=max(2, round(wid * r)))


def _footer(card: Card, layer: Image.Image) -> None:
    d = ImageDraw.Draw(layer)
    col = _mix(card.rgb(), (0, 0, 0), 0.12) + (255,)
    spotify_mark(d, 120, 1835, 52, col, ((48, 44, 86) if card.template == "artist" else BG) + (255,))
    draw_text(d, (1013, 1853), card.footer_text, sans("ExtraBold", 51), col, -0.04, anchor="rs")


def caption_layer(c: Caption, default_y: int) -> tuple[Image.Image, tuple[int, int]]:
    """An Instagram Classic-style label: one black box per line, lines touching, centred text. Without a y, the box
    top sits at `default_y`."""
    f = _font("Inter-VF.ttf", "ExtraBold", c.size) if c.font == "classic" else _font("InterTight-VF.ttf", "SemiBold", c.size)
    lines = c.text.split("\n")
    pad_x, line_h = round(0.36 * c.size), round(1.30 * c.size)
    widths = [f.getlength(s) for s in lines]
    bw = round(max(widths) + 2 * pad_x)
    bh = line_h * len(lines) + round(0.30 * c.size)
    im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    top = round(0.15 * c.size)
    for i, (s, wd) in enumerate(zip(lines, widths)):
        lx = (bw - wd) / 2 - pad_x
        y0 = 0 if i == 0 else top + i * line_h
        y1 = bh if i == len(lines) - 1 else top + (i + 1) * line_h
        d.rounded_rectangle((lx, y0, lx + wd + 2 * pad_x, y1), radius=round(0.22 * c.size), fill=c.box)
    for i, s in enumerate(lines):
        d.text((bw / 2, top + i * line_h + line_h / 2), s, font=f, fill=c.fill, anchor="mm")
    y = c.y if c.y is not None else default_y + bh // 2
    return im, (round(c.x - bw / 2), round(y - bh / 2))


BRICK = (90, 110, 1720)  # side margin, top, bottom of the area the block may fill


def _brick(card: Card, layer: Image.Image) -> int:
    """A wall of Instagram Classic labels: the sentences run on as one paragraph, wrapped, at the largest size that
    fills the area. One black box per line, as Instagram draws a multi-line label."""
    text = " ".join(str(x) for x in card.fields.get("lines", ["I love docker."]))
    side, top, bottom = BRICK
    best = None
    for px in range(96, 20, -2):
        f = _font("Inter-VF.ttf", "ExtraBold", px)
        lines = wrap(text, f, W - 2 * side - 0.72 * px)
        if round(1.30 * px) * len(lines) + round(0.30 * px) <= bottom - top:
            best = (px, lines)
            break
    if best is None:
        raise ValueError("fields.lines is too long to fit")
    px, lines = best
    im, _ = caption_layer(Caption(text="\n".join(lines), size=px), 0)
    layer.alpha_composite(im, ((W - im.width) // 2, top + (bottom - top - im.height) // 2))
    return bottom


def overlay(card: Card) -> Image.Image:
    """Everything that does not move: picture, text, footer, captions, as one RGBA layer."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # default caption top, as in the screenshots: a little under the circle; on the square, touching its bottom edge
    bottom = {"profile": lambda: _profile(card, layer) + 34, "stats": lambda: _stats(card, layer) - 8,
              "songs": lambda: _songs(card, layer) + 30, "artist": lambda: _artist(card, layer) + 30,
              "brick": lambda: _brick(card, layer)}[card.template]()
    if card.footer:
        _footer(card, layer)
    for c in card.captions:
        im, at = caption_layer(c, bottom)
        layer.alpha_composite(im, at)
    return layer


def _kind(card: Card) -> str:
    return card.gradient or GRADIENT_FOR[card.template]


def _edge(card: Card) -> float:
    return 0.535 if card.template == "profile" else 0.50


def compose(card: Card, layer: Image.Image, t: float, noise: np.ndarray) -> Image.Image:
    bg = gradient(_kind(card), card.seed, t, _edge(card)) + noise
    base = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")
    base.alpha_composite(layer)
    return base.convert("RGB")


def render(card: Card) -> Image.Image:
    return compose(card, overlay(card), 0.0, grain(card.seed))


POST = (1080, 1350)  # Instagram feed post, 4:5


def to_post(story: Image.Image, margin: int = 40, radius: int = 34) -> Image.Image:
    """The story card as a 4:5 feed post: the whole card, rounded like the shared original, centred on a blurred and
    darkened copy of itself, so nothing is cropped or relaid."""
    pw, ph = POST
    bg = story.resize((pw, round(story.height * pw / story.width)), Image.LANCZOS)
    bg = bg.crop((0, (bg.height - ph) // 2, pw, (bg.height - ph) // 2 + ph)).filter(ImageFilter.GaussianBlur(40))
    bg = Image.eval(bg, lambda v: int(v * 0.55))
    h = ph - 2 * margin
    w = round(story.width * h / story.height)
    card = story.resize((w, h), Image.LANCZOS)
    k = 4
    m = Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=radius * k, fill=255)
    bg.paste(card, ((pw - w) // 2, margin), m.resize((w, h), Image.LANCZOS))
    return bg


def render_video(card: Card, out: str | Path, seconds: float = 6.0, fps: int = 30, crf: int = 18) -> dict:
    """A seamless loop: the gradient drifts through one full period, everything else holds still. H.264 yuv420p."""
    layer, noise = overlay(card), grain(card.seed)
    n = max(1, round(seconds * fps))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            p.stdin.write(compose(card, layer, i / n, noise).tobytes())  # type: ignore[union-attr]
    finally:
        p.stdin.close()  # type: ignore[union-attr]
        rc = p.wait()
    if rc:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out}")
    return {"frames": n, "fps": fps, "seconds": n / fps, "size": [W, H]}
