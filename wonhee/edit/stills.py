"""Movie stills: flexible subtitles, frames, Y2K overlays and film looks on Muk's own photos (AUT-614, Muk
2026-12-26: "make modifications to its caption tools and filters to allow for a y2k aesthetic and much more
flexibility so it can learn to make interesting movielike shots from gems and tops").

One **set** (a JSON spec) is a list of **slides**, each one or two framed photos plus text lines plus a look
stack. Every control (canvas, still shape/crop, frame, text, Y2K overlay, look) has a set-level default and
every slide can override any of it, so a spec is a combination of independent knobs, never a single template
(the movie-screenshot-caption trend study: `docs/playbooks/` has no page yet, read the Drive study first).

No DB, no GPU, no network: PIL + numpy, reusing `wonhee.art.grading.render_look` (named film/Y2K grades),
`wonhee.edit.filters` (raw colour knobs) and `wonhee.edit.text.font_for` (bundled fonts, variable-font axes).
`wonhee.analyze.legible` gives the contrast check for free (it already draws the "with caption" / "without
caption" diff this format needs). Presets are small JSON files under `stills_presets/`, mixable by name.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from wonhee.analyze import legible
from wonhee.art import features as artfeat
from wonhee.edit.filters import Filter
from wonhee.edit.filters import apply as apply_filter
from wonhee.edit.text import FONTS, font_for

PRESETS = Path(__file__).with_name("stills_presets")

CANVAS_SIZES = {"4:5": (1080, 1350), "3:4": (1080, 1440), "9:16": (1080, 1920), "1:1": (1080, 1080),
                 "16:9": (1920, 1080)}
SHAPE_ASPECTS = {"16:9": 16 / 9, "1.85": 1.85, "2.39": 2.39, "4:3": 4 / 3, "3:2": 3 / 2}  # "full" and a number
# handled separately in _aspect()


def _size(name: str) -> tuple[int, int]:
    if name in CANVAS_SIZES:
        return CANVAS_SIZES[name]
    m = re.fullmatch(r"(\d+)x(\d+)", name.lower())
    if not m:
        raise ValueError(f"unknown canvas '{name}'; known: {', '.join(CANVAS_SIZES)}, or WxH")
    return int(m.group(1)), int(m.group(2))


def _aspect(shape: str, canvas_ar: float) -> float | None:
    """w/h of the still's own crop; None for 'full' (adopt the canvas aspect: no separate letterbox)."""
    if shape == "full":
        return None
    if shape in SHAPE_ASPECTS:
        return SHAPE_ASPECTS[shape]
    try:
        return float(shape)
    except ValueError:
        pass
    m = re.fullmatch(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)", shape.lower())
    if m:
        return float(m.group(1)) / float(m.group(2))
    raise ValueError(f"unknown still shape '{shape}'; known: {', '.join(SHAPE_ASPECTS)}, full, a number, or WxH")


# ---- spec ------------------------------------------------------------------------------------------------------

class Crop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    focus_x: float = Field(default=0.5, ge=0, le=1)
    focus_y: float = Field(default=0.5, ge=0, le=1)
    zoom: float = Field(default=1.0, ge=1, le=6)


class Frame(BaseModel):
    """How the still's own crop (`shape`) sits inside its cell (the whole canvas, or half of it when a slide
    has two photos). `kind="none"` fills the cell edge to edge (no bars, no border; `shape` is then only an
    intermediate crop before the final cover-fit)."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["bars", "border", "none"] = "bars"
    colour: str = "#000000"
    thickness_px: int = Field(default=0, ge=0, le=200)  # border only; bars use the cell's leftover space
    position: Literal["top", "center", "bottom"] = "center"  # the still's vertical placement in its cell


class Overlay(BaseModel):
    """Y2K / camcorder on-screen-display elements, each independently on or off. `date_stamp` needs a real
    capture time (from the photo's EXIF, or `date_stamp_text`); refused rather than inventing one."""
    model_config = ConfigDict(extra="forbid")
    date_stamp: bool = False
    date_stamp_text: str | None = None  # overrides EXIF when given (e.g. an edited slide with no EXIF left)
    rec_dot: bool = False
    timecode: bool = False
    timecode_text: str | None = None  # default: a seeded fake HH:MM:SS
    battery: bool = False
    battery_pct: int = Field(default=68, ge=0, le=100)
    tape_counter: bool = False
    tape_counter_n: int | None = None  # default: a seeded fake number
    frame_corners: bool = False
    colour: str = "#ff9d00"  # the classic orange camcorder LCD


Position = Literal["over_photo", "lower_bar", "upper_bar"]


class TextStyle(BaseModel):
    """Everything about how a line is drawn. `role` is a key of `wonhee.edit.text.ROLES`, plus two added here:
    `subtitle_narrow` (Archivo at width ~82, the brief's narrow sans) and `typewriter` (NotoSansMono)."""
    model_config = ConfigDict(extra="forbid")
    role: str = "subtitle_narrow"
    size_px: float = 46.0  # at a 1080-wide canvas; scaled by actual width / 1080
    weight: float | None = None   # variable-font Weight axis (role-dependent range); None = the role's default
    width: float | None = None    # variable-font Width axis; None = the role's default
    letter_spacing_em: float = 0.0
    line_height_em: float = 1.25
    colour: str = "#ffffff"
    outline_px: float = 0.0
    outline_colour: str = "#000000"
    shadow: bool = False
    shadow_offset: tuple[float, float] = (0.0, 2.0)
    shadow_blur: float = 4.0
    shadow_colour: str = "#000000"
    shadow_opacity: float = Field(default=0.6, ge=0, le=1)
    box: bool = False
    box_colour: str = "#000000"
    box_opacity: float = Field(default=0.55, ge=0, le=1)
    align: Literal["left", "center", "right"] = "center"
    position: Position = "lower_bar"
    at: tuple[float, float] | None = None  # exact centre, fractions of the canvas; overrides `position`
    max_width_frac: float = 0.8
    case: Literal["none", "upper", "lower", "sentence"] = "none"


class Line(BaseModel):
    """One text element. `kind` picks which fields apply; the engine ignores fields that don't belong to it."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["narration", "dialogue", "sfx", "second_lang", "premise"]
    text: str = ""                              # narration, sfx
    turns: list[tuple[str, str]] | None = None   # dialogue: (speaker, line); dash-prefixed, stacked
    speaker_colours: dict[str, str] | None = None
    primary: str = ""                            # second_lang
    secondary: str = ""
    secondary_above: bool = False                 # else under
    secondary_style: TextStyle | None = None
    variant: Literal["justified", "tight_centered", "typed_cursor"] = "tight_centered"  # premise only
    style: TextStyle | None = None                # overrides the slide/set default for this one line
    under_look: bool = False                      # draw this line before the look stack (tape styles)


class LookStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None            # a wonhee.art Look (render_look), e.g. "y2k-digicam", "vhs", "cinestill-800t"
    filter: dict | None = None         # raw wonhee.edit.filters.Filter knobs instead of (or after) a named look
    strength: float = Field(default=1.0, ge=0, le=1)
    params: dict = {}


class Photo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    src: str
    shape: str | None = None   # None = the slide/set default
    crop: Crop | None = None
    facts: dict | None = None  # {"true": bool, "source": str} or {"ask_muk": "..."}; or "person": "recognizable"/"none"/"unclear"


class Slide(BaseModel):
    model_config = ConfigDict(extra="forbid")
    photos: list[Photo] = Field(min_length=1, max_length=2)
    canvas: str | None = None
    frame: Frame | None = None
    text: TextStyle | None = None   # default style for lines on this slide that don't set their own
    lines: list[Line] = []
    looks: list[LookStep] | None = None
    overlay: Overlay | None = None
    facts: dict | None = None       # a slide-level fact when it is not per-photo


class StillsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    canvas: str = "4:5"
    frame: Frame = Field(default_factory=Frame)
    text: TextStyle = Field(default_factory=TextStyle)
    looks: list[LookStep] = []
    overlay: Overlay = Field(default_factory=Overlay)
    slides: list[Slide] = Field(min_length=1, max_length=40)

    def resolve(self, base: Path) -> "StillsSpec":
        """Photo paths relative to the spec file become absolute."""
        for s in self.slides:
            for p in s.photos:
                if not Path(p.src).is_absolute():
                    p.src = str((base / p.src).resolve())
        return self

    def image_paths(self) -> list[str]:
        return [p.src for s in self.slides for p in s.photos]


# ---- presets ---------------------------------------------------------------------------------------------------

def _merge(d: dict, patch: dict) -> dict:
    out = dict(d)
    out.update(patch)
    return out


def load_preset(kind: str, name: str) -> dict:
    """`kind`: text, frame, or look. Raises if unknown; `wonhee stills example --preset list` shows the names."""
    p = PRESETS / kind / f"{name}.json"
    if not p.exists():
        known = sorted(f.stem for f in (PRESETS / kind).glob("*.json")) if (PRESETS / kind).is_dir() else []
        raise ValueError(f"no {kind} preset '{name}'; known: {', '.join(known)}")
    return json.loads(p.read_text(encoding="utf-8"))


def presets(kind: str | None = None) -> dict[str, list[str]]:
    kinds = [kind] if kind else ["text", "frame", "look"]
    return {k: sorted(f.stem for f in (PRESETS / k).glob("*.json")) if (PRESETS / k).is_dir() else [] for k in kinds}


def apply_preset_args(spec_dict: dict, names: list[str]) -> dict:
    """`--preset subtitle/yellow-narrow look/night-film frame/white`: each `kind/name` patches that section of
    the set-level defaults (not a slide), applied in order so later presets win on any field they set."""
    out = dict(spec_dict)
    for token in names:
        kind, _, name = token.partition("/")
        patch = load_preset(kind, name)
        if kind == "look":
            out["looks"] = out.get("looks", []) + [patch]
        else:
            out[kind] = _merge(out.get(kind, {}), patch)
    return out


# ---- fonts ------------------------------------------------------------------------------------------------------

_EXTRA_ROLES = {
    "subtitle_narrow": ("Archivo-VF.ttf", {"Weight": 400.0, "Width": 82.0}),
    "typewriter": ("NotoSansMono-Regular.ttf", {}),
    "premise_justified": ("NotoSans-Regular.ttf", {}),
    "premise_typed": ("NotoSansMono-Regular.ttf", {}),
}


def _font(style: TextStyle, px: int) -> ImageFont.FreeTypeFont:
    if style.role in _EXTRA_ROLES:
        file, axes = _EXTRA_ROLES[style.role]
        f = ImageFont.truetype(str(FONTS / file), max(6, px))
        want = dict(axes)
        if style.weight is not None:
            want["Weight"] = style.weight
        if style.width is not None:
            want["Width"] = style.width
        if want:
            try:
                f.set_variation_by_axes([want.get(a["name"].decode() if isinstance(a["name"], bytes) else a["name"],
                                                   a["default"]) for a in f.get_variation_axes()])
            except OSError:
                pass  # a static font in this role slot: axes don't apply
        return f
    return font_for(style.role, max(6, px))


def missing_glyphs(text: str, style: TextStyle) -> list[str]:
    """Characters the role's font has no glyph for (.notdef in its cmap). Spaces and control chars excluded."""
    from fontTools.ttLib import TTFont
    file = _EXTRA_ROLES[style.role][0] if style.role in _EXTRA_ROLES else None
    if file is None:
        from wonhee.edit.text import ROLES
        file = ROLES[style.role].file
    tt = TTFont(str(FONTS / file), lazy=True)
    cmap = tt.getBestCmap()
    return sorted({c for c in text if not c.isspace() and ord(c) not in cmap})


# ---- text layout ------------------------------------------------------------------------------------------------

def _case(text: str, case: str) -> str:
    if case == "upper":
        return text.upper()
    if case == "lower":
        return text.lower()
    if case == "sentence":
        return text[:1].upper() + text[1:].lower() if text else text
    return text


def _wrap(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, text: str, max_px: float,
          tracking_px: float = 0.0) -> list[str]:
    def width(s: str) -> float:
        if not s:
            return 0.0
        return draw.textlength(s, font=font) + tracking_px * (len(s) - 1)

    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and width(trial) > max_px:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines or [""]


def _draw_tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font: ImageFont.FreeTypeFont,
                   fill, tracking_px: float, align_anchor: str, stroke_width: int = 0, stroke_fill=None) -> float:
    """Draws one line with per-glyph letter spacing; returns its total rendered width."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking_px * max(0, len(text) - 1)
    x, y = xy
    if align_anchor == "m":
        x -= total / 2
    elif align_anchor == "r":
        x -= total
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
        x += w + tracking_px
    return total


@dataclass
class _Placed:
    text: str
    px: int
    style: TextStyle
    centre: tuple[float, float]   # pixel centre of the text block
    lines: list[str]
    width_px: float               # widest rendered line
    colours: list[str] | None = None  # per-line colour override (dialogue)


def _anchor_xy(style: TextStyle, W: int, H: int) -> tuple[float, float]:
    if style.at is not None:
        fx, fy = style.at
        return fx * W, fy * H
    if style.position == "upper_bar":
        return W / 2, H * 0.08
    if style.position == "lower_bar":
        return W / 2, H * 0.92
    return W / 2, H * 0.90  # over_photo: bottom-centre, subtitle convention


def _align_x(cx: float, anchor: str, style: TextStyle, W: int) -> float:
    """The x a line draws from, given its horizontal anchor letter ("l"/"m"/"r") and the block's centre `cx`.
    An explicit `at` names the alignment edge itself (left-aligned text at x=0.18 starts there, full stop); the
    default, position-based anchor is the centre of a notional wrap column, so left/right still sit inside it."""
    if style.at is not None:
        return cx
    half = style.max_width_frac * W / 2
    return {"l": cx - half, "m": cx, "r": cx + half}[anchor]


def _render_block(img: Image.Image, text: str, style: TextStyle, W: int, H: int) -> _Placed:
    scale = W / 1080
    px = max(style.size_px * scale, 6)
    draw = ImageDraw.Draw(img)
    font = _font(style, round(px))
    tracking_px = style.letter_spacing_em * px
    text = _case(text, style.case)
    lines = _wrap(draw, font, text, style.max_width_frac * W, tracking_px)
    cx, cy = _anchor_xy(style, W, H)
    line_h = px * style.line_height_em
    block_h = line_h * len(lines)
    y0 = cy - block_h if style.position == "lower_bar" and style.at is None else cy - block_h / 2
    widest = 0.0
    anchor = {"left": "l", "center": "m", "right": "r"}[style.align]
    ax = _align_x(cx, anchor, style, W)
    if style.box:
        box_colour = _rgba(style.box_colour, style.box_opacity)
        pad = px * 0.35
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for i, ln in enumerate(lines):
            w = draw.textlength(ln, font=font) + tracking_px * max(0, len(ln) - 1)
            y = y0 + i * line_h
            bx0, bx1 = (ax - w / 2 - pad, ax + w / 2 + pad) if anchor == "m" else \
                       (ax - pad, ax + w + pad) if anchor == "l" else (ax - w - pad, ax + pad)
            od.rectangle([bx0, y - pad * 0.3, bx1, y + line_h - pad * 0.3], fill=box_colour)
        img.alpha_composite(overlay)
        draw = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        y = y0 + i * line_h
        if style.shadow:
            sdx, sdy = style.shadow_offset
            shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            sd = ImageDraw.Draw(shadow_layer)
            _draw_tracked(sd, (ax + sdx * scale, y + sdy * scale), ln, font,
                          _rgba(style.shadow_colour, style.shadow_opacity), tracking_px, anchor)
            if style.shadow_blur > 0:
                from PIL import ImageFilter
                shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(style.shadow_blur * scale))
            img.alpha_composite(shadow_layer)
            draw = ImageDraw.Draw(img)
        stroke_w = round(style.outline_px * scale)
        w = _draw_tracked(draw, (ax, y), ln, font, style.colour, tracking_px, anchor,
                           stroke_width=stroke_w, stroke_fill=style.outline_colour if stroke_w else None)
        widest = max(widest, w)
    return _Placed(text, round(px), style, (cx, cy), lines, widest)


def _rgba(colour: str, opacity: float) -> tuple[int, int, int, int]:
    rgb = ImageFont.ImageColor.getrgb(colour) if hasattr(ImageFont, "ImageColor") else None
    from PIL import ImageColor
    r, g, b = ImageColor.getrgb(colour)
    return r, g, b, round(opacity * 255)


# ---- line kinds ----------------------------------------------------------------------------------------------

def _draw_narration(img: Image.Image, line: Line, style: TextStyle, W: int, H: int) -> list[_Placed]:
    return [_render_block(img, line.text, style, W, H)]


def _draw_sfx(img: Image.Image, line: Line, style: TextStyle, W: int, H: int) -> list[_Placed]:
    return [_render_block(img, f"[{line.text.strip('[]')}]", style, W, H)]


def _draw_dialogue(img: Image.Image, line: Line, style: TextStyle, W: int, H: int) -> list[_Placed]:
    """Two-speaker exchange: one line per turn, each prefixed with a dash, stacked; each speaker may have its
    own colour (`speaker_colours`), applied per line while sharing one block layout."""
    scale = W / 1080
    px = max(style.size_px * scale, 6)
    draw = ImageDraw.Draw(img)
    font = _font(style, round(px))
    tracking_px = style.letter_spacing_em * px
    raw = [(sp, f"- {_case(t, style.case)}") for sp, t in (line.turns or [])]
    wrapped: list[tuple[str, str]] = []
    for sp, t in raw:
        for ln in _wrap(draw, font, t, style.max_width_frac * W, tracking_px):
            wrapped.append((sp, ln))
    cx, cy = _anchor_xy(style, W, H)
    line_h = px * style.line_height_em
    block_h = line_h * len(wrapped)
    y0 = cy - block_h if style.position == "lower_bar" and style.at is None else cy - block_h / 2
    anchor = {"left": "l", "center": "m", "right": "r"}[style.align]
    ax = _align_x(cx, anchor, style, W)
    widest, colours = 0.0, []
    stroke_w = round(style.outline_px * scale)
    for i, (sp, ln) in enumerate(wrapped):
        y = y0 + i * line_h
        fill = (line.speaker_colours or {}).get(sp, style.colour)
        colours.append(fill)
        if style.shadow:
            sdx, sdy = style.shadow_offset
            shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            sd = ImageDraw.Draw(shadow_layer)
            _draw_tracked(sd, (ax + sdx * scale, y + sdy * scale), ln, font,
                          _rgba(style.shadow_colour, style.shadow_opacity), tracking_px, anchor)
            if style.shadow_blur > 0:
                from PIL import ImageFilter
                shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(style.shadow_blur * scale))
            img.alpha_composite(shadow_layer)
            draw = ImageDraw.Draw(img)
        w = _draw_tracked(draw, (ax, y), ln, font, fill, tracking_px, anchor,
                           stroke_width=stroke_w, stroke_fill=style.outline_colour if stroke_w else None)
        widest = max(widest, w)
    text = " / ".join(t for _, t in raw)
    return [_Placed(text, round(px), style, (cx, cy), [l for _, l in wrapped], widest, colours)]


def _draw_second_lang(img: Image.Image, line: Line, style: TextStyle, W: int, H: int) -> list[_Placed]:
    primary = _render_block(img, line.primary, style, W, H)
    sub_style = line.secondary_style or style.model_copy(update={
        "size_px": style.size_px * 0.74,
        "at": None,
        "position": "upper_bar" if line.secondary_above else style.position,
    })
    if line.secondary_above:
        pass  # already upper_bar
    else:
        # stack just under the primary block
        below_y = primary.centre[1] + (len(primary.lines) * primary.px * style.line_height_em) * 0.5 + \
            (sub_style.size_px * (W / 1080))
        sub_style = sub_style.model_copy(update={"at": (0.5, min(0.97, below_y / H))})
    secondary = _render_block(img, line.secondary, sub_style, W, H)
    return [primary, secondary]


_JUSTIFY_VARIANT_FONT = {"justified": "premise_justified", "tight_centered": "subtitle_narrow",
                          "typed_cursor": "premise_typed"}


def _draw_premise(img: Image.Image, line: Line, style: TextStyle, W: int, H: int) -> list[_Placed]:
    role = style.role if style.role != "subtitle_narrow" else _JUSTIFY_VARIANT_FONT[line.variant]
    st = style.model_copy(update={"role": role})
    scale = W / 1080
    px = max(st.size_px * scale, 6)
    draw = ImageDraw.Draw(img)
    font = _font(st, round(px))
    text = _case(line.text, st.case)
    if line.variant == "typed_cursor":
        text = text + "|"
    tracking_px = st.letter_spacing_em * px
    max_px = st.max_width_frac * W
    lines = _wrap(draw, font, text, max_px, tracking_px)
    cx, cy = _anchor_xy(st, W, H)
    line_h = px * st.line_height_em
    block_h = line_h * len(lines)
    y0 = cy - block_h / 2
    stroke_w = round(st.outline_px * scale)
    widest = 0.0
    for i, ln in enumerate(lines):
        y = y0 + i * line_h
        if line.variant == "justified" and i < len(lines) - 1 and " " in ln.strip():
            words = ln.split()
            word_w = [draw.textlength(w, font=font) for w in words]
            gap_count = len(words) - 1
            total_w = sum(word_w)
            gap = (max_px - total_w) / gap_count if gap_count else 0
            x = cx - max_px / 2
            for w, ww in zip(words, word_w):
                draw.text((x, y), w, font=font, fill=st.colour, stroke_width=stroke_w,
                          stroke_fill=st.outline_colour if stroke_w else None)
                x += ww + gap
            widest = max(widest, max_px)
        else:
            w = _draw_tracked(draw, (cx, y), ln, font, st.colour, tracking_px, "m",
                               stroke_width=stroke_w, stroke_fill=st.outline_colour if stroke_w else None)
            widest = max(widest, w)
    return [_Placed(line.text, round(px), st, (cx, cy), lines, widest)]


_DRAW = {"narration": _draw_narration, "sfx": _draw_sfx, "dialogue": _draw_dialogue,
         "second_lang": _draw_second_lang, "premise": _draw_premise}


# ---- stacking: two lines sharing one position (an sfx cue above a narration line) must not overlap ------------

def _block_lines_n(line: Line, style: TextStyle, W: int) -> int | None:
    """How many wrapped text lines `line` will draw at `style`, without actually drawing it. None for kinds
    that place themselves (premise, second_lang: both manage their own, independent position)."""
    scale = W / 1080
    px = max(style.size_px * scale, 6)
    font = _font(style, round(px))
    dummy = ImageDraw.Draw(Image.new("L", (1, 1)))
    tracking_px = style.letter_spacing_em * px
    max_px = style.max_width_frac * W
    if line.kind == "dialogue":
        n = 0
        for _, t in (line.turns or []):
            n += len(_wrap(dummy, font, f"- {_case(t, style.case)}", max_px, tracking_px))
        return max(n, 1)
    if line.kind in ("narration", "sfx"):
        text = line.text if line.kind == "narration" else f"[{line.text.strip('[]')}]"
        return len(_wrap(dummy, font, _case(text, style.case), max_px, tracking_px))
    return None  # premise, second_lang


def _stack_overrides(lines: list[Line], default_style: TextStyle, W: int, H: int) -> dict[int, tuple[float, float]]:
    """`at` (fx, fy) for every line that shares a position with another line and has no `at` of its own, laid
    out as one merged block per position: list order reads top-to-bottom for lower_bar/over_photo (bottom-anchored,
    so later lines sit lower) and top-to-bottom for upper_bar (top-anchored)."""
    buckets: dict[str, list[int]] = {}
    heights: dict[int, tuple[float, TextStyle]] = {}
    for i, ln in enumerate(lines):
        style = ln.style or default_style
        if style.at is not None:
            continue
        n = _block_lines_n(ln, style, W)
        if n is None:
            continue
        px = max(style.size_px * (W / 1080), 6)
        heights[i] = (n * px * style.line_height_em, style)
        buckets.setdefault(style.position, []).append(i)
    overrides: dict[int, tuple[float, float]] = {}
    gap = H * 0.012
    for position, idxs in buckets.items():
        if len(idxs) < 2:
            continue  # a single line keeps the position's own default anchor
        _, anchor_y = _anchor_xy(TextStyle(position=position), W, H)
        if position == "upper_bar":
            y = anchor_y
            for i in idxs:
                h, _ = heights[i]
                overrides[i] = (0.5, min(0.98, (y + h / 2) / H))
                y += h + gap
        else:  # lower_bar, over_photo: bottom-anchored; reversed so the last line in the spec sits lowest
            y = anchor_y
            for i in reversed(idxs):
                h, _ = heights[i]
                overrides[i] = (0.5, max(0.02, (y - h / 2) / H))
                y -= h + gap
    return overrides


# ---- overlays (Y2K / camcorder OSD) --------------------------------------------------------------------------

def _exif_datetime(src: str):
    from PIL import ExifTags, Image as PILImage
    try:
        im = PILImage.open(src)
        exif = im.getexif()
        for tag, name in ExifTags.TAGS.items():
            if name == "DateTime" and tag in exif:
                return exif[tag]
        ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        for tag, name in ExifTags.TAGS.items():
            if name == "DateTimeOriginal" and tag in ifd:
                return ifd[tag]
    except Exception:
        return None
    return None


def draw_overlay(img: Image.Image, overlay: Overlay, src: str, W: int, H: int, *, seed: int = 0) -> list[str]:
    """Draws the on, requested elements; returns refusal messages (date_stamp with no capture time)."""
    refusals = []
    px = max(round(22 * W / 1080), 10)
    font = ImageFont.truetype(str(FONTS / "NotoSansMono-Regular.ttf"), px)
    draw = ImageDraw.Draw(img)
    pad = round(0.03 * W)
    rng = np.random.default_rng(seed)

    def stamp(text: str, xy: tuple[float, float], anchor: str = "la"):
        draw.text(xy, text, font=font, fill=overlay.colour, stroke_width=max(1, px // 14), stroke_fill="#000000",
                  anchor=anchor)

    if overlay.date_stamp:
        text = overlay.date_stamp_text or _exif_datetime(src)
        if not text:
            refusals.append(f"date_stamp refused: no capture time in {Path(src).name} (give date_stamp_text)")
        else:
            d = text.replace(":", ".", 2) if re.match(r"^\d{4}:\d{2}:\d{2}", text) else text
            stamp(d, (W - pad, H - pad), anchor="rs")
    if overlay.rec_dot:
        r = round(0.012 * W)
        draw.ellipse([pad, pad - r, pad + 2 * r, pad + r], fill="#ff0000")
        stamp("REC", (pad + 2.6 * r, pad - r * 0.9), anchor="ls")
    if overlay.timecode:
        tc = overlay.timecode_text or f"{int(rng.integers(0, 2)):02d}:{int(rng.integers(0, 60)):02d}:{int(rng.integers(0, 60)):02d}"
        stamp(tc, (pad, pad), anchor="la")
    if overlay.battery:
        bw, bh = round(0.05 * W), round(0.022 * W)
        bx, by = W - pad - bw, pad
        draw.rectangle([bx, by, bx + bw, by + bh], outline=overlay.colour, width=max(2, px // 10))
        draw.rectangle([bx + bw, by + bh * 0.3, bx + bw + max(2, bw // 10), by + bh * 0.7], fill=overlay.colour)
        draw.rectangle([bx + 2, by + 2, bx + 2 + (bw - 4) * overlay.battery_pct / 100, by + bh - 2], fill=overlay.colour)
    if overlay.tape_counter:
        n = overlay.tape_counter_n if overlay.tape_counter_n is not None else int(rng.integers(0, 9999))
        stamp(f"{n:04d}", (pad, H - pad), anchor="ls")
    if overlay.frame_corners:
        L = round(0.03 * W)
        w = max(2, px // 10)
        for x, y, dx, dy in ((pad, pad, 1, 1), (W - pad, pad, -1, 1), (pad, H - pad, 1, -1), (W - pad, H - pad, -1, -1)):
            draw.line([(x, y), (x + dx * L, y)], fill=overlay.colour, width=w)
            draw.line([(x, y), (x, y + dy * L)], fill=overlay.colour, width=w)
    return refusals


# ---- photo placement -------------------------------------------------------------------------------------------

def _load_rgb01(src: str) -> np.ndarray:
    im = Image.open(src).convert("RGB")
    return np.asarray(im, np.float32) / 255.0


def _crop_box(w: int, h: int, aspect: float | None, crop: Crop) -> tuple[float, float, float, float]:
    """Fraction box (x0, y0, x1, y1) covering `aspect` (None = the source's own), centred on the focus point
    and shrunk by `zoom`."""
    ar = aspect if aspect is not None else w / h
    if w / h > ar:
        base_w, base_h = h * ar, float(h)
    else:
        base_w, base_h = float(w), w / ar
    cw, ch = base_w / crop.zoom, base_h / crop.zoom
    cx, cy = crop.focus_x * w, crop.focus_y * h
    x0 = min(max(cx - cw / 2, 0), w - cw)
    y0 = min(max(cy - ch / 2, 0), h - ch)
    return x0 / w, y0 / h, (x0 + cw) / w, (y0 + ch) / h


@dataclass
class PlacedPhoto:
    src: str
    crop_box: tuple[float, float, float, float]
    upscale: float  # output px width / cropped source px width; >1.5 fails the check


def _place_photo(photo_rgb: np.ndarray, src: str, shape: str | None, crop: Crop, frame: Frame, cell: tuple[int, int, int, int],
                  canvas: Image.Image) -> PlacedPhoto:
    """Draws into `canvas` inside pixel box `cell` = (x0, y0, x1, y1); returns provenance for the check."""
    cx0, cy0, cx1, cy1 = cell
    cell_w, cell_h = cx1 - cx0, cy1 - cy0
    h, w = photo_rgb.shape[:2]
    shape_ar = _aspect(shape or "full", cell_w / cell_h)
    box = _crop_box(w, h, shape_ar, crop)
    bx0, by0, bx1, by1 = box
    src_w_px = (bx1 - bx0) * w

    draw = ImageDraw.Draw(canvas)
    if frame.kind == "none":
        out = artfeat.fit_cover(photo_rgb, (cell_w, cell_h), crop=box)
        out_w_px = cell_w
        paste_box = (cx0, cy0)
    else:
        ar = shape_ar if shape_ar is not None else cell_w / cell_h
        margin = frame.thickness_px if frame.kind == "border" else 0
        avail_w, avail_h = cell_w - 2 * margin, cell_h - 2 * margin
        if avail_w / avail_h > ar:
            tgt_h = avail_h
            tgt_w = tgt_h * ar
        else:
            tgt_w = avail_w
            tgt_h = tgt_w / ar
        tgt_w, tgt_h = max(2, round(tgt_w)), max(2, round(tgt_h))
        draw.rectangle([cx0, cy0, cx1, cy1], fill=frame.colour)
        y_slot = {"top": cy0 + margin, "center": cy0 + (cell_h - tgt_h) / 2, "bottom": cy1 - margin - tgt_h}[frame.position]
        x_slot = cx0 + (cell_w - tgt_w) / 2
        out = artfeat.fit_cover(photo_rgb, (tgt_w, tgt_h), crop=box)
        out_w_px = tgt_w
        paste_box = (round(x_slot), round(y_slot))
    tile = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")
    canvas.paste(tile, paste_box)
    return PlacedPhoto(src, box, out_w_px / max(1.0, src_w_px))


# ---- looks ------------------------------------------------------------------------------------------------------

def apply_looks(rgb01: np.ndarray, steps: list[LookStep], seed: int = 0) -> np.ndarray:
    """Stacked in order; each step is a named `wonhee.art` grade or raw `wonhee.edit.filters` knobs, scaled by
    `strength` (0 = no change). `render_look`'s own `params["intensity"]` is set from `strength` when `name` is
    given; a raw `filter` step uses `apply`'s own `intensity`."""
    out = rgb01
    H, W = out.shape[:2]
    for i, step in enumerate(steps):
        if step.strength <= 0:
            continue
        if step.name:
            from wonhee.art.grading import render_look
            params = {**step.params, "intensity": step.strength}
            out = render_look(out, step.name, (W, H), seed=seed + i, params=params)
        if step.filter:
            f = Filter(**step.filter)
            bgr = cv2.cvtColor(np.clip(out * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            bgr = apply_filter(bgr, f, intensity=step.strength, seed=seed + i)
            out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return out


# ---- render one slide -------------------------------------------------------------------------------------------

@dataclass
class SlideReport:
    index: int
    sources: list[str]
    issues: list[tuple[str, str, str]]  # (level, code, message)
    placed_photos: list[PlacedPhoto]
    placed_text: list[_Placed]
    facts_present: bool
    person_flag: str | None


def _resolve(default, override):
    return override if override is not None else default


def render_slide(spec: StillsSpec, slide: Slide, index: int, seed: int = 0) -> tuple[Image.Image, SlideReport]:
    canvas_name = _resolve(spec.canvas, slide.canvas)
    W, H = _size(canvas_name)
    frame = _resolve(spec.frame, slide.frame)
    looks = _resolve(spec.looks, slide.looks)
    overlay = _resolve(spec.overlay, slide.overlay)
    default_style = _resolve(spec.text, slide.text)

    n = len(slide.photos)
    cells = [(0, 0, W, H)] if n == 1 else [(0, 0, W, H // 2), (0, H // 2, W, H)]
    placed_photos: list[PlacedPhoto] = []
    base = Image.new("RGB", (W, H), frame.colour)
    photo_arrays = []
    for photo, cell in zip(slide.photos, cells):
        rgb = _load_rgb01(photo.src)
        photo_arrays.append(rgb)
        crop = photo.crop or Crop()
        placed_photos.append(_place_photo(rgb, photo.src, photo.shape, crop, frame, cell, base))

    arr = np.asarray(base, np.float32) / 255.0
    graded = apply_looks(arr, looks, seed=seed)

    # two lines sharing one position (an sfx cue above a narration line) stack instead of overlapping
    stack = _stack_overrides(slide.lines, default_style, W, H)
    lines = [ln.model_copy(update={"style": (ln.style or default_style).model_copy(update={"at": stack[i]})})
             if i in stack else ln for i, ln in enumerate(slide.lines)]

    under_lines = [ln for ln in lines if ln.under_look]
    over_lines = [ln for ln in lines if not ln.under_look]

    def _paint(rgb_arr: np.ndarray, lines: list[Line]) -> tuple[Image.Image, list[_Placed]]:
        img = Image.fromarray(np.clip(rgb_arr * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        placed: list[_Placed] = []
        for ln in lines:
            style = ln.style or default_style
            placed.extend(_DRAW[ln.kind](img, ln, style, W, H))
        return img, placed

    pre_img, pre_placed = _paint(arr, under_lines)   # drawn on the UNgraded photo, then the look runs over it
    graded_rgba = Image.fromarray(np.clip(graded * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    if under_lines:
        under_arr = np.asarray(pre_img.convert("RGB"), np.float32) / 255.0
        graded_with_under = apply_looks(under_arr, looks, seed=seed)
        final = Image.fromarray(np.clip(graded_with_under * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    else:
        final = graded_rgba
    final, over_placed = _paint_in_place(final, over_lines, default_style, W, H)

    refusals = []
    if any(getattr(overlay, f) for f in ("date_stamp", "rec_dot", "timecode", "battery", "tape_counter", "frame_corners")):
        refusals = draw_overlay(final, overlay, slide.photos[0].src, W, H, seed=seed)

    facts = slide.facts or (slide.photos[0].facts if len(slide.photos) == 1 else None)
    person_flag = None
    for f in ([slide.facts] if slide.facts else []) + [p.facts for p in slide.photos if p.facts]:
        if f and f.get("person") == "recognizable":
            person_flag = "recognizable"

    issues = [("warn", "overlay_refused", m) for m in refusals]
    return final.convert("RGB"), SlideReport(index, [p.src for p in slide.photos], issues, placed_photos,
                                              pre_placed + over_placed, facts is not None, person_flag)


def _paint_in_place(img: Image.Image, lines: list[Line], default_style: TextStyle, W: int, H: int) -> tuple[Image.Image, list[_Placed]]:
    placed: list[_Placed] = []
    for ln in lines:
        style = ln.style or default_style
        placed.extend(_DRAW[ln.kind](img, ln, style, W, H))
    return img, placed


# ---- check ------------------------------------------------------------------------------------------------------

def _word_count(text: str) -> int:
    return len(text.split())


def check_slide(img: Image.Image, report: SlideReport, slide: Slide) -> list[tuple[str, str, str]]:
    W, H = img.size
    issues = list(report.issues)
    for placed in report.placed_text:
        cx, cy = placed.centre
        half_w = placed.width_px / 2
        x0, x1 = cx - half_w, cx + half_w
        if x0 < 0.1 * W or x1 > 0.9 * W:
            issues.append(("fail", "text_outside_middle_80", f"'{placed.text[:30]}' spans outside the middle 80% width"))
        if cy < 0 or cy > H:
            issues.append(("fail", "text_outside_canvas", f"'{placed.text[:30]}' centred outside the canvas"))
        if len(placed.lines) > 2:
            issues.append(("warn", "over_two_lines", f"'{placed.text[:30]}' wraps to {len(placed.lines)} lines"))
        if _word_count(placed.text) > 12:
            issues.append(("warn", "over_twelve_words", f"'{placed.text[:30]}' is {_word_count(placed.text)} words"))
        missing = missing_glyphs(placed.text, placed.style)
        if missing:
            issues.append(("fail", "missing_glyphs", f"'{placed.text[:30]}' has no glyph for: {''.join(missing)}"))
    for pp in report.placed_photos:
        if pp.upscale > 1.5:
            issues.append(("fail", "upscaled", f"{Path(pp.src).name} upscaled {pp.upscale:.2f}x (over 1.5x)"))
    if not report.facts_present:
        issues.append(("fail", "no_facts", "slide has no facts entry (true+source, or ask_muk)"))
    if report.person_flag == "recognizable":
        issues.append(("warn", "person_recognizable", "slide is flagged person: recognizable"))
    return issues


def _contrast_rows(graded_img: Image.Image, plain_img: Image.Image, placed: list[_Placed]) -> list[dict]:
    """Reuses wonhee.analyze.legible (already built for exactly this: captioned vs clean render diff). When every
    placed line shares one fill colour, that colour is passed as the hint `measure_frame` documents for exactly
    this case: a still's background behind the text often does not change at all between the two renders (a flat
    bars/box fill, unlike footage), so there is no "surround" pixel for its own two-colour clustering to find."""
    from PIL import ImageColor
    colours = {c for p in placed for c in (p.colours or [p.style.colour])}
    hint = ImageColor.getrgb(next(iter(colours))) if len(colours) == 1 else None
    cap = cv2.cvtColor(np.asarray(graded_img), cv2.COLOR_RGB2BGR)
    clean = cv2.cvtColor(np.asarray(plain_img), cv2.COLOR_RGB2BGR)
    r = legible.measure_frame(cap, clean, color=hint)
    return [legible.asdict(r)] if r else []


# ---- full set render -------------------------------------------------------------------------------------------

def render_set(spec: StillsSpec, out: Path, stem: str = "slide") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report = {"slides": [], "fails": 0, "warns": 0}
    thumbs = []
    for i, slide in enumerate(spec.slides, 1):
        img, slide_report = render_slide(spec, slide, i, seed=i)
        issues = check_slide(img, slide_report, slide)

        # legibility: the same slide with no text lines drawn, to diff against
        plain_slide = slide.model_copy(update={"lines": []})
        plain_img, _ = render_slide(spec, plain_slide, i, seed=i)
        for row in _contrast_rows(img, plain_img, slide_report.placed_text):
            lvl = "fail" if row["status"] == "fail" else "warn" if row["status"] == "warn" else "pass"
            if lvl != "pass":
                issues.append((lvl, "low_contrast", f"caption vs background contrast {row['ratio']:.1f}:1 ({lvl})"))

        png = out / f"{stem}_{i:02d}.png"
        img.save(png)
        fails = sum(1 for lvl, _, _ in issues if lvl == "fail")
        warns = sum(1 for lvl, _, _ in issues if lvl == "warn")
        report["fails"] += fails
        report["warns"] += warns
        report["slides"].append({
            "png": str(png), "sources": slide_report.sources, "issues": [list(x) for x in issues],
            "fails": fails, "warns": warns,
        })
        thumbs.append(img)

    sheet = _contact_sheet(thumbs)
    sheet_path = out / "sheet.jpg"
    sheet.save(sheet_path, quality=90)
    report["sheet"] = str(sheet_path)
    (out / "check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _contact_sheet(imgs: list[Image.Image], cols: int = 4, tile_w: int = 360) -> Image.Image:
    if not imgs:
        return Image.new("RGB", (tile_w, tile_w), "black")
    rows = (len(imgs) + cols - 1) // cols
    tile_h = round(tile_w * imgs[0].height / imgs[0].width)
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "black")
    for i, im in enumerate(imgs):
        t = im.resize((tile_w, tile_h))
        sheet.paste(t, ((i % cols) * tile_w, (i // cols) * tile_h))
    return sheet
