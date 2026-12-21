"""Text layers for reels and slides: Pillow-rendered, colour emoji and CJK included (libass can do neither well).

Adapted from slopcut/text.py, plus per-run font fallback: emoji runs are drawn with Noto Color Emoji
(embedded colour, no stroke), CJK/Hangul runs with Noto Sans CJK, everything else with the preset's font.
`render_layer` returns a full-frame RGBA layer, so callers can overlay it with ffmpeg in the same pass as a look.

Font roles, tracking, line height and a background box (docs/specs/2026-10-20-reel-styles-design.md §4) are optional
TextSpec fields; with all of them at their defaults a spec renders exactly as it did before they existed.
"""
from __future__ import annotations

import re

import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
SANS_BOLD = FONTS / "NotoSans-Bold.ttf"
SCRIPT = FONTS / "DancingScript.ttf"
EMOJI = Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf")
CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
CJK_FACE = {"kr": 1, "sc": 2}  # .ttc face index: 0 JP, 1 KR, 2 SC, 3 TC
EMOJI_PX = 109  # the only size the bitmap emoji font loads at; glyphs are scaled afterwards

@dataclass(frozen=True)
class FontRole:
    """A bundled font file plus how to pick its instance: a named instance, or axis values (by axis name) for a
    variable font. Axes not listed keep the font's default."""
    file: str
    name: str | None = None
    axes: tuple[tuple[str, float], ...] = ()


# spec §4: templates name a role, never a file. All files are bundled under assets/fonts with their licences.
ROLES: dict[str, FontRole] = {
    "sans": FontRole("NotoSans-Bold.ttf"),
    "mono": FontRole("NotoSansMono-Regular.ttf"),
    "script": FontRole("DancingScript.ttf", name="Bold"),
    "headline": FontRole("BarlowCondensed-SemiBold.ttf"),
    "transcript": FontRole("Tinos-Bold.ttf"),
    "editorial": FontRole("InstrumentSerif-Regular.ttf"),
    "editorial_italic": FontRole("InstrumentSerif-Italic.ttf"),
    "grotesk": FontRole("InterTight-VF.ttf", name="Bold"),
    "ui": FontRole("Inter-VF.ttf", name="Bold"),
    "ui_medium": FontRole("Inter-VF.ttf", name="Medium"),
    "caption": FontRole("Figtree-VF.ttf", name="SemiBold"),
    "caption_bold": FontRole("Figtree-VF.ttf", name="ExtraBold"),
    "caption_round": FontRole("Poppins-SemiBold.ttf"),
    "soft_serif": FontRole("Fraunces-VF.ttf", axes=(("Optical Size", 72), ("Weight", 800), ("Softness", 100), ("Wonky", 0))),
    "numeral": FontRole("Fraunces-VF.ttf", axes=(("Optical Size", 144), ("Weight", 900), ("Softness", 0), ("Wonky", 0))),
    "marker": FontRole("CaveatBrush-Regular.ttf"),
    "marker_alt": FontRole("GochiHand-Regular.ttf"),
    "hand": FontRole("Mansalva-Regular.ttf"),
    "autocaption": FontRole("Arimo-VF.ttf", name="Regular"),
    "pixel": FontRole("PressStart2P-Regular.ttf"),
    "sys": FontRole("Arimo-VF.ttf", name="Bold"),  # Win98 system-font stand-in (board win98 look)
    "extended": FontRole("Unbounded-VF.ttf", name="Bold"),  # wide round display face (Wrapped headings)
    "condensed": FontRole("Archivo-VF.ttf", axes=(("Weight", 700), ("Width", 62))),  # tall narrow (Wrapped artist)
    # Instagram text-style lookalikes (edit/igtext.py; measured 2026-11-29): Classic = Inter at 800, Modern = Oswald.
    "ig_classic": FontRole("Inter-VF.ttf", name="ExtraBold"),
    "ig_modern": FontRole("Oswald-VF.ttf", name="Regular"),
}


def font_for(role: str, px: int) -> ImageFont.FreeTypeFont:
    """The bundled font for a role at `px`, with its variable-font instance selected. ValueError on an unknown role."""
    if role not in ROLES:
        raise ValueError(f"unknown font role '{role}'; known: {', '.join(ROLES)}")
    r = ROLES[role]
    f = ImageFont.truetype(str(FONTS / r.file), px)
    if r.name:
        f.set_variation_by_name(r.name)
    elif r.axes:
        want = dict(r.axes)
        f.set_variation_by_axes([want.get(a["name"].decode() if isinstance(a["name"], bytes) else a["name"], a["default"])
                                 for a in f.get_variation_axes()])
    return f


Preset = Literal["outline", "band", "script", "sticker"]
BoxKind = Literal["none", "box", "pill", "paper"]
Position = Literal["top", "upper", "center", "lower", "bottom"]
# Instagram's reel UI, measured on a 1080x2181 phone (2026-10-20): header ~7.5% of the screen, caption block from ~79%,
# buttons over the right 13% from 37-86%. A 9:16 video can sit low on a 20:9 screen, so these are the worst case.
SAFE_TOP, SAFE_BOTTOM = 0.12, 0.76
BUTTONS_Y = (0.35, 0.88)  # where the like/comment/share strip is, as a fraction of a tall frame's height
BUTTONS_WRAP = 0.72  # a centred block within the middle 72% clears the strip on both sides
TALL = 1.7  # h/w at or above this is a reel/story frame; feed photos (1:1, 4:5) have no strip over the image
ANCHOR_Y = {"upper": 0.30, "center": 0.50, "lower": 0.66}


@dataclass(frozen=True)
class TextSpec:
    content: str
    preset: Preset = "outline"
    position: Position = "upper"
    size_frac: float | None = None  # glyph size as a fraction of frame height; None = preset default
    width_frac: float = 0.84  # wrap width as a fraction of frame width
    band: Literal["dark", "light"] = "dark"  # band preset only: white-on-black or black-on-white
    # colours: outline/script take (fill, stroke); sticker takes (fill, inner stroke, outer stroke). Emoji keep their own colours.
    # sticker preset only (docs/specs/2026-10-20-meme-and-popart-formats-design.md, building block 1): fill, inner
    # stroke and outer stroke colours (any PIL colour), the drop shadow's offset as a fraction of the glyph size, and
    # a slant in degrees (clamped to 12, the spec's ceiling).
    colours: tuple[str, ...] | None = None
    slant: float = 0.0
    drop: float = 0.06
    align: Literal["left", "center", "right"] = "center"
    # spec §4. role: a key of ROLES replacing the preset's font (None = the preset's own). tracking_em: extra letter
    # spacing in em (-0.1..0.2). line_height: line pitch in em of the glyph size (0.8..1.6; None = the preset's own).
    # box: a background per line behind the text: "box" (rounded rectangle), "pill" (fully rounded), "paper" (a ragged
    # strip with a soft shadow). box_colour: any PIL colour (None = a per-kind default). box_pad_em: horizontal padding
    # in em (vertical is 0.6 of it). box_radius_em: corner radius for "box" (None = 0.2; pill is always fully round).
    role: str | None = None
    tracking_em: float = 0.0
    line_height: float | None = None
    box: BoxKind = "none"
    box_colour: str | None = None
    box_pad_em: float = 0.25
    box_radius_em: float | None = None
    # stroke_em: outline width in em (0..0.15) for outline/band/script text; None = the preset's own (a box defaults to 0).
    stroke_em: float | None = None

    min_size_px: int = 10  # bounded finishing copy must stay readable
    # at: the block's exact centre as (x, y) fractions of the frame, overriding `position`; clamped into the safe band
    # and the 2% margin. None (the default) keeps the position's anchor and centres horizontally.
    at: tuple[float, float] | None = None
    # Rich text (reference study 2026-12-13, DfUTSXviQ0W): `accent` words (matched case-insensitively, punctuation
    # ignored) are drawn in `accent_colour`, slanted like an italic when `accent_italic`; `line_x` puts each line's left
    # edge at that fraction of the frame width (a staggered, zig-zag block; the last value repeats), overriding the
    # centring and `at`'s x.
    accent: tuple[str, ...] = ()
    accent_colour: str = "#ffd60a"
    accent_italic: bool = True
    line_x: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.at is not None and not all(0 <= v <= 1 for v in self.at):
            raise ValueError(f"at {self.at} outside the unit square")
        if self.role is not None and self.role not in ROLES:
            raise ValueError(f"unknown font role '{self.role}'; known: {', '.join(ROLES)}")
        if not -0.1 <= self.tracking_em <= 0.2:
            raise ValueError(f"tracking_em {self.tracking_em} outside -0.1..0.2")
        if self.line_height is not None and not 0.8 <= self.line_height <= 1.6:
            raise ValueError(f"line_height {self.line_height} outside 0.8..1.6")
        if self.stroke_em is not None and not 0 <= self.stroke_em <= 0.15:
            raise ValueError(f"stroke_em {self.stroke_em} outside 0..0.15")
        if self.box not in ("none", "box", "pill", "paper"):
            raise ValueError(f"unknown box '{self.box}'; known: none, box, pill, paper")


DEFAULT_SIZE = {"outline": 0.040, "band": 0.034, "script": 0.052, "sticker": 0.060}
STICKER_COLOURS = ("#ffe600", "#5b21d6", "#ff3fa4")  # fill, inner stroke, outer stroke: only used when none are given
MAX_SLANT = 12.0


def available() -> dict[str, bool]:
    return {"sans": SANS_BOLD.exists(), "script": SCRIPT.exists(), "emoji": EMOJI.exists(), "cjk": CJK.exists(),
            "bundled fonts": all((FONTS / r.file).exists() for r in ROLES.values())}


# ---- classification ------------------------------------------------------------------------------------------

def _is_emoji(ch: str) -> bool:
    cp = ord(ch)
    return (0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF or 0x2B00 <= cp <= 0x2BFF
            or cp in (0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122, 0x2139, 0x3030, 0x303D))


def _is_emoji_joiner(ch: str) -> bool:  # ZWJ, variation selectors, skin tones, keycap
    cp = ord(ch)
    return cp in (0x200D, 0xFE0F, 0xFE0E, 0x20E3) or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x1100 <= cp <= 0x11FF or 0x2E80 <= cp <= 0x9FFF or 0xA960 <= cp <= 0xA97F or 0xAC00 <= cp <= 0xD7FF
            or 0xF900 <= cp <= 0xFAFF or 0xFF00 <= cp <= 0xFFEF or 0x20000 <= cp <= 0x2FA1F)


def runs(text: str) -> list[tuple[str, str]]:
    """Split into (kind, text) runs: kind is 'emoji', 'cjk' or 'base'. Joiners stay with their emoji."""
    out: list[list[str]] = []
    for ch in text:
        if out and out[-1][0] == "emoji" and _is_emoji_joiner(ch):
            kind = "emoji"
        elif _is_emoji(ch):
            kind = "emoji"
        elif _is_cjk(ch):
            kind = "cjk"
        else:
            kind = "base"
        if out and out[-1][0] == kind:
            out[-1][1] += ch
        else:
            out.append([kind, ch])
    return [(k, s) for k, s in out]


# ---- drawing ---------------------------------------------------------------------------------------------------

class _Fonts:
    def __init__(self, preset: str, px: int, text: str, role: str | None = None, tracking: float = 0.0):
        self.tracking = tracking * px  # extra px after every glyph
        if role is not None:
            self.base = font_for(role, px)
        elif preset == "script":
            self.base = ImageFont.truetype(str(SCRIPT), px)
            self.base.set_variation_by_name("Bold")
        else:
            self.base = ImageFont.truetype(str(SANS_BOLD), px)
        hangul = any(0xAC00 <= ord(c) <= 0xD7AF or 0x1100 <= ord(c) <= 0x11FF for c in text)
        self.cjk = ImageFont.truetype(str(CJK), px, index=CJK_FACE["kr" if hangul else "sc"]) if CJK.exists() else self.base
        self.emoji = ImageFont.truetype(str(EMOJI), EMOJI_PX) if EMOJI.exists() else None
        self.px = px

    def font(self, kind: str):
        return self.cjk if kind == "cjk" else self.base


@dataclass
class _Style:
    fill: str
    stroke: int
    stroke_fill: str
    stroke2: int = 0  # sticker: a second, outer stroke
    stroke2_fill: str = "black"
    drop: int = 0  # sticker: shadow offset in px, down and right
    shadow: str = "#000000aa"

    @property
    def pad(self) -> int:  # room a piece keeps around its glyphs for strokes and the shadow
        return self.stroke + self.stroke2 + self.drop


def _style(spec: TextSpec, px: int) -> _Style:
    if spec.preset == "sticker":
        fill, s1, s2 = (tuple(spec.colours or ()) + STICKER_COLOURS[len(spec.colours or ()):])[:3]
        return _Style(fill, max(2, round(px * 0.09)), s1, max(2, round(px * 0.09)), s2, round(px * spec.drop), "#000000b0")
    if spec.preset == "band":
        return _Style("white" if spec.band == "dark" else "black", 0, "black")
    fill = spec.colours[0] if spec.colours else "white"  # compose's text layers: fill, then stroke colour
    stroke = spec.colours[1] if spec.colours and len(spec.colours) > 1 else "black"
    if spec.stroke_em is not None:
        return _Style(fill, round(px * spec.stroke_em), stroke)
    if spec.box != "none":  # the box is the contrast: no outline on top of it unless stroke_em asks for one
        return _Style(fill, 0, stroke)
    if spec.preset == "script":
        return _Style(fill, max(2, round(px * 0.06)), stroke)
    return _Style(fill, max(2, round(px * 0.09)), stroke)


def _emoji_img(fonts: _Fonts, s: str, height: int) -> Image.Image | None:
    if fonts.emoji is None:
        return None
    w = max(1, round(fonts.emoji.getlength(s)))
    im = Image.new("RGBA", (w + 8, EMOJI_PX + 32), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4, 4), s, font=fonts.emoji, embedded_color=True)
    box = im.getbbox()
    if box is None:
        return None
    im = im.crop(box)
    return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)


def _piece(fonts: _Fonts, st: _Style, kind: str, s: str, line_h: int, base_y: int) -> Image.Image:
    """One run as an RGBA strip of the line's height, drawn on the shared baseline."""
    if kind == "emoji":
        h = round(fonts.px * 1.05)
        em = _emoji_img(fonts, s, h)
        if em is not None:
            strip = Image.new("RGBA", (em.width + max(2, fonts.px // 12), line_h), (0, 0, 0, 0))
            strip.alpha_composite(em, (0, max(0, base_y - h + round(fonts.px * 0.12))))
            return strip
        kind = "base"  # no emoji font: fall back to the base font (likely tofu, but never crash)
    f = fonts.font(kind)
    if fonts.tracking:
        return _tracked_piece(fonts, st, f, s, line_h, base_y)
    w = round(f.getlength(s)) + 2 * st.pad + 2
    strip = Image.new("RGBA", (max(1, w), line_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    x = st.pad + 1 - st.drop  # the shadow sits drop px right/down of the glyphs, inside the padding
    if st.stroke2:
        both = st.stroke + st.stroke2
        if st.drop:
            d.text((x + st.drop, base_y + st.drop), s, font=f, fill=st.shadow, anchor="ls", stroke_width=both,
                   stroke_fill=st.shadow)
        d.text((x, base_y), s, font=f, fill=st.stroke2_fill, anchor="ls", stroke_width=both,
               stroke_fill=st.stroke2_fill)
    d.text((x, base_y), s, font=f, fill=st.fill, anchor="ls", stroke_width=st.stroke, stroke_fill=st.stroke_fill)
    return strip


def _tracked_piece(fonts: _Fonts, st: _Style, f, s: str, line_h: int, base_y: int) -> Image.Image:
    """A text run with letter spacing: each glyph sits at its kerned position plus `tracking` px per glyph before it."""
    t = fonts.tracking
    w = round(f.getlength(s) + t * len(s)) + 2 * st.pad + 2
    strip = Image.new("RGBA", (max(1, w), line_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    x0 = st.pad + 1
    for i, ch in enumerate(s):
        x = x0 + f.getlength(s[:i]) + t * i
        d.text((x, base_y), ch, font=f, fill=st.fill, anchor="ls", stroke_width=st.stroke, stroke_fill=st.stroke_fill)
    return strip


def _tokens(text: str) -> list[tuple[str, bool]]:
    """Wrap units: (text, space_before). Words stay whole; each CJK character is its own unit; '\\n' forces a break."""
    out: list[tuple[str, bool]] = []
    for li, line in enumerate(text.split("\n")):
        if li:
            out.append(("\n", False))
        for wi, word in enumerate(line.split(" ")):
            if not word:
                continue
            first = True
            buf = ""
            for kind, s in runs(word):
                if kind == "cjk":
                    if buf:
                        out.append((buf, first and wi > 0))
                        first, buf = False, ""
                    for ch in s:
                        out.append((ch, first and wi > 0))
                        first = False
                else:
                    buf += s
            if buf:
                out.append((buf, first and wi > 0))
    return out


def _render_lines(spec: TextSpec, size: tuple[int, int]) -> tuple[list[Image.Image], int]:
    W, H = size
    px = max(10, round(H * (spec.size_frac or DEFAULT_SIZE[spec.preset])))
    fonts = _Fonts(spec.preset, px, spec.content, spec.role, spec.tracking_em)
    st = _style(spec, px)
    line_h = round(px * 1.32) + 2 * st.pad
    base_y = round(px * 1.02) + st.pad
    space = round(fonts.base.getlength(" ") + fonts.tracking)
    max_w = W * spec.width_frac

    pad = 2 * st.pad + 2  # each text strip carries its stroke on both sides; neighbours overlap by it

    accents = {re.sub(r"[^\w]", "", a).lower() for a in spec.accent}
    st_acc = replace(st, fill=spec.accent_colour)

    def unit(s: str) -> list[tuple[Image.Image, int]]:
        hot = bool(accents) and re.sub(r"[^\w]", "", s).lower() in accents
        out_parts = []
        for k, t in runs(s):
            im = _piece(fonts, st_acc if hot else st, k, t, line_h, base_y)
            if hot and spec.accent_italic and k != "emoji":
                im = _shear(im, 11.0)
            out_parts.append((im, 0 if k == "emoji" else pad))
        return out_parts

    def advance(parts) -> int:
        return sum(im.width - p for im, p in parts)

    lines: list[list[tuple[Image.Image, int]]] = [[]]
    widths = [0]
    for tok, space_before in _tokens(spec.content.strip()):
        if tok == "\n":
            lines.append([])
            widths.append(0)
            continue
        parts = unit(tok)
        gap = space if space_before and lines[-1] else 0
        if lines[-1] and widths[-1] + gap + advance(parts) > max_w:
            lines.append([])
            widths.append(0)
            gap = 0
        if gap:
            lines[-1].append((Image.new("RGBA", (gap, line_h), (0, 0, 0, 0)), 0))
        lines[-1].extend(parts)
        widths[-1] += gap + advance(parts)
    out = []
    for pieces in lines:
        if not pieces:
            continue
        img = Image.new("RGBA", (advance(pieces) + pieces[-1][1], line_h), (0, 0, 0, 0))
        x = 0
        for im, p in pieces:
            img.alpha_composite(im, (x, 0))
            x += im.width - p
        if spec.preset == "sticker" and spec.slant:
            img = _shear(img, min(abs(spec.slant), MAX_SLANT) * (1 if spec.slant > 0 else -1))
        if spec.box != "none":
            img = _boxed(img, spec, px, base_y, fonts.base)
        out.append(img)
    return out, px


BOX_DEFAULT = {"box": "#00000099", "pill": "#00000099", "paper": "#f4f2ee"}


def _pad_px(spec: TextSpec, px: int) -> tuple[int, int]:
    return round(spec.box_pad_em * px), round(spec.box_pad_em * px * 0.6)


def _boxed(line: Image.Image, spec: TextSpec, px: int, base_y: int, font) -> Image.Image:
    """The line over its background. The box hugs the glyphs (ascent above the baseline, descent below) plus padding."""
    import random
    px_, py_ = _pad_px(spec, px)
    asc, desc = font.getmetrics()
    top, bottom = max(0, base_y - asc), min(line.height, base_y + desc)
    ink = line.getbbox()
    x0, x1 = (ink[0], ink[2]) if ink else (0, line.width)
    out = Image.new("RGBA", (x1 - x0 + 2 * px_, line.height + 2 * py_), (0, 0, 0, 0))
    colour = spec.box_colour or BOX_DEFAULT[spec.box]
    rect = (0, top, out.width - 1, bottom + 2 * py_)
    d = ImageDraw.Draw(out)
    if spec.box == "paper":
        rng = random.Random(spec.content)  # ragged but deterministic: the same words always tear the same way
        jit = max(1, round(px * 0.04))
        n = max(4, (rect[2] - rect[0]) // max(4, px // 3))
        xs = [round(rect[0] + (rect[2] - rect[0]) * i / n) for i in range(n + 1)]
        topline = [(x, rect[1] + rng.randint(0, jit)) for x in xs]
        botline = [(x, rect[3] - rng.randint(0, jit)) for x in reversed(xs)]
        shadow = Image.new("RGBA", out.size, (0, 0, 0, 0))
        off = max(1, round(px * 0.04))
        ImageDraw.Draw(shadow).polygon([(x + off, y + off) for x, y in topline + botline], fill="#00000055")
        out.alpha_composite(shadow)
        d.polygon(topline + botline, fill=colour)
    else:
        r = spec.box_radius_em if spec.box_radius_em is not None else 0.2
        radius = (rect[3] - rect[1]) / 2 if spec.box == "pill" else r * px
        d.rounded_rectangle(rect, radius=radius, fill=colour)
    out.alpha_composite(line.crop((x0, 0, x1, line.height)), (px_, py_))
    return out


def _line_gap(spec: TextSpec, px: int) -> int:
    """Pixels between consecutive line images. Default is the preset's own 0.08 em; `line_height` sets the pitch of the
    text lines (em of the glyph size), whatever the stroke or box padding adds to each line image."""
    if spec.line_height is None:
        return round(px * 0.08)
    own = round(px * 1.32) + 2 * _style(spec, px).pad
    if spec.box != "none":
        own += 2 * _pad_px(spec, px)[1]
    return round(px * spec.line_height) - own


def _shear(img: Image.Image, degrees: float) -> Image.Image:
    """Slant a line to the right (positive degrees): the top leans right, the baseline stays put."""
    import math
    k = math.tan(math.radians(degrees))
    extra = math.ceil(abs(k) * img.height)
    w, h = img.width + extra, img.height
    c = -k * h if k > 0 else 0.0  # source x = x' + k*y + c
    return img.transform((w, h), Image.AFFINE, (1, k, c, 0, 1, 0), resample=Image.BICUBIC)


def _place(spec: TextSpec, size: tuple[int, int]):
    """Rendered lines and where the block's top goes for this position."""
    W, H = size
    lines, px = _render_lines(spec, size)
    gap = _line_gap(spec, px)
    block_h = sum(l.height for l in lines) + gap * (len(lines) - 1)
    if spec.at is not None:  # an exact centre overrides the position; the clamps below still apply
        y0 = round(H * spec.at[1] - block_h / 2)
    elif spec.position == "top":
        y0 = round(H * SAFE_TOP)
    elif spec.position == "bottom":
        y0 = round(H * SAFE_BOTTOM) - block_h
    else:
        y0 = round(H * ANCHOR_Y[spec.position] - block_h / 2)
    # every position stays inside the safe band; a block too tall for it starts at the top of the band
    y0 = max(round(H * SAFE_TOP), min(y0, round(H * SAFE_BOTTOM) - block_h))
    y0 = max(round(H * 0.02), min(y0, H - block_h - round(H * 0.02)))
    return lines, px, gap, block_h, y0


def render_layer(spec: TextSpec, size: tuple[int, int]) -> Image.Image:
    """A full-frame transparent RGBA layer with the text block placed per preset and position."""
    W, H = size
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not spec.content.strip():
        return layer
    lines, px, gap, block_h, y0 = _place(spec, size)
    if H / W >= TALL and spec.width_frac > BUTTONS_WRAP and y0 + block_h > H * BUTTONS_Y[0] and y0 < H * BUTTONS_Y[1]:
        # the block reaches the button strip: re-wrap narrower rather than shift it, so the position still means the same
        lines, px, gap, block_h, y0 = _place(replace(spec, width_frac=BUTTONS_WRAP), size)
    if spec.preset == "band":
        pad = round(px * 0.55)
        colour = (0, 0, 0, 235) if spec.band == "dark" else (255, 255, 255, 240)
        ImageDraw.Draw(layer).rectangle((0, y0 - pad, W, y0 + block_h + pad), fill=colour)
    if spec.line_x:
        xs = [round(W * spec.line_x[min(i, len(spec.line_x) - 1)]) for i in range(len(lines))]
        xs = [max(0, min(x, W - l.width)) for x, l in zip(xs, lines)]
    elif spec.at is None:
        xs = [max(0, (W - l.width) // 2) for l in lines]
    else:  # the block (widest line) is centred on at[0], then kept inside the same 2% margin as the height
        bw, m = max(l.width for l in lines), round(W * 0.02)
        bx = max(m, min(round(W * spec.at[0] - bw / 2), W - m - bw))
        xs = [bx + (bw - l.width) // 2 for l in lines]
    y = y0
    for l, x in zip(lines, xs):
        layer.alpha_composite(l, (x, y))
        y += l.height + gap
    return layer


def draw_on(base: Image.Image, spec: TextSpec) -> Image.Image:
    """Composite a text block onto an image (RGB in, RGB out)."""
    rgba = base.convert("RGBA")
    rgba.alpha_composite(render_layer(spec, rgba.size))
    return rgba.convert("RGB")


def render_block(spec: TextSpec, size: tuple[int, int], ref_h: int | None = None) -> Image.Image:
    """The text as an RGBA image of exactly `size`, shrunk until every line fits inside it (compose's text and sticker
    layers: a sticker's text never leaves its box, at any slant). `spec.size_frac` is a fraction of `ref_h` (the
    canvas height; default the box height). Lines are aligned by `spec.align` and the block is centred vertically."""
    import math
    W, H = size
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not spec.content.strip():
        return out
    ref = ref_h or H
    frac = spec.size_frac or DEFAULT_SIZE[spec.preset]
    k = math.tan(math.radians(min(abs(spec.slant), MAX_SLANT))) if spec.preset == "sticker" else 0.0
    for _ in range(40):
        sp = replace(spec, size_frac=frac, width_frac=1.0)
        px = max(10, round(ref * frac))
        if px < spec.min_size_px:
            raise ValueError(f"caption cannot fit at {spec.min_size_px}px; shorten the copy")
        lines, px = _render_lines(replace(sp, width_frac=max(0.2, 1 - k * px * 1.5 / max(W, 1))), (W, ref))
        gap = _line_gap(sp, px)
        block_h = sum(l.height for l in lines) + gap * max(0, len(lines) - 1)
        if lines and max(l.width for l in lines) <= W and block_h <= H:
            break
        if px <= spec.min_size_px:
            if spec.min_size_px > 10:
                raise ValueError("caption cannot fit; shorten the copy")
            break
        frac = max(spec.min_size_px / ref, frac * 0.93)
    y = max(0, (H - block_h) // 2)
    for l in lines:
        x = {"left": 0, "right": W - l.width}.get(spec.align, (W - l.width) // 2)
        out.alpha_composite(l, (max(0, x), y))
        y += l.height + gap
    return out
