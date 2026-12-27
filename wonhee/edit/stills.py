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

Round 2 (reviewer `b9865eb2`, 2026-12-27): a look grades only the photo tile, never the bars/border, unless a
slide opts in (`Frame.grade_frame`, for tape styles that want the whole frame graded); `over_photo` text anchors
to the placed still's own pixel box, not the canvas; a line's `style` merges onto the slide/set default field by
field (pydantic `model_fields_set`), so setting only `size_px` on a line no longer resets its font role; invented
timecode/tape-counter readings are refused like `date_stamp`, with per-camera `clock_offsets` to correct a known-
wrong camera clock; `--preset` takes several tokens per flag; wrapping never leaves an orphan last word.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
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
    intermediate crop before the final cover-fit).

    `grade_frame`: the look stack always grades the photo tile; by default the bars/border keep their exact
    colour, pixel for pixel. Set this True only for a tape style that wants the whole canvas (including the
    frame) graded together, e.g. so grain/noise visibly sits on the bars too."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["bars", "border", "none"] = "bars"
    colour: str = "#000000"
    thickness_px: int = Field(default=0, ge=0, le=200)  # border only; bars use the cell's leftover space
    position: Literal["top", "center", "bottom"] = "center"  # the still's vertical placement in its cell
    grade_frame: bool = False  # opt-in: grade the whole canvas (bars/border included), not just the photo


class Overlay(BaseModel):
    """Y2K / camcorder on-screen-display elements, each independently on or off. `date_stamp`, `timecode` and
    `tape_counter` each need a real reading (EXIF capture time, or an explicit `*_text`/`*_n` override); refused
    rather than inventing one. `clock_offsets` (EXIF Model substring -> minutes) corrects a camera clock known to be wrong (e.g. "the Sony
    ran one hour behind") before it is used as the date stamp; it does not apply to an explicit override."""
    model_config = ConfigDict(extra="forbid")
    date_stamp: bool = False
    date_stamp_text: str | None = None  # overrides EXIF when given (e.g. an edited slide with no EXIF left)
    date_stamp_at_bottom: bool = False  # AUT-617: the default top-right spot can sit over a busy sky/signage
    # area of a candid photo; set this when the subtitle lives in a bar (not over_photo) so the still's own
    # bottom corner is free, or whenever the top-right of a given photo is where the actual subject is.
    clock_offsets: dict[str, int] = {}  # EXIF Model substring -> minutes; a photo from any other camera gets 0
    rec_dot: bool = False
    timecode: bool = False
    timecode_text: str | None = None  # required to draw; refused (not invented) when absent
    battery: bool = False
    battery_pct: int = Field(default=68, ge=0, le=100)
    tape_counter: bool = False
    tape_counter_n: int | None = None  # required to draw; refused (not invented) when absent
    frame_corners: bool = False
    colour: str = "#ff9d00"  # the classic orange camcorder LCD


Position = Literal["over_photo", "lower_bar", "upper_bar"]


class TextStyle(BaseModel):
    """Everything about how a line is drawn. `role` is a key of `wonhee.edit.text.ROLES`, plus two added here:
    `subtitle_narrow` (Archivo at width ~82, the brief's narrow sans) and `typewriter` (NotoSansMono).

    A line's own `style` (`Line.style`) only ever overrides the fields it explicitly sets; every other field
    is inherited from the slide's, then the set's, default style (see `_merge_style`) -- setting only
    `size_px` on a line does not silently reset its `role` back to this model's own default.

    `scrim`: a soft, blurred dark wash behind the text block, independent of the hard-edged `box`; use it to
    keep a line legible over a bright patch of photo (e.g. a premise slide over stage lights) without a solid
    background panel."""
    model_config = ConfigDict(extra="forbid")
    role: str = "subtitle_narrow"
    size_px: float = 46.0  # at a 1080-wide canvas; scaled by actual width / 1080
    weight: float | None = None   # variable-font Weight axis (role-dependent range); None = the role's default
    width: float | None = None    # variable-font Width axis; None = the role's default
    letter_spacing_em: float = 0.0
    line_height_em: float = 1.25
    colour: str = "#ffffff"
    outline_px: float = 1.6  # thin dark outline: what real subtitles carry
    outline_colour: str = "#000000"
    shadow: bool = True
    shadow_offset: tuple[float, float] = (0.0, 2.0)
    shadow_blur: float = 4.0
    shadow_colour: str = "#000000"
    shadow_opacity: float = Field(default=0.6, ge=0, le=1)
    box: bool = False
    box_colour: str = "#000000"
    box_opacity: float = Field(default=0.55, ge=0, le=1)
    scrim: float = Field(default=0.0, ge=0, le=1)  # soft dim wash behind the block; 0 = off
    align: Literal["left", "center", "right"] = "center"
    position: Position = "over_photo"
    at: tuple[float, float] | None = None  # exact centre, fractions of the canvas; overrides `position`
    max_width_frac: float = 0.8
    case: Literal["none", "upper", "lower", "sentence"] = "none"


def _merge_style(base: TextStyle, override: TextStyle | None) -> TextStyle:
    """A line's style inherits the slide/set default field by field: only the fields the override actually set
    (`model_fields_set`) replace the base's; everything else -- role, colour, shadow, scrim, ... -- is kept from
    the base rather than silently reset to `TextStyle()`'s own defaults."""
    if override is None:
        return base
    patch = {k: getattr(override, k) for k in override.model_fields_set}
    return base.model_copy(update=patch) if patch else base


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
    style: TextStyle | None = None                # overrides the slide/set default for this one line, field by field
    under_look: bool = False                      # draw this line before the look stack (tape styles; see Frame.grade_frame)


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
    """`--preset text/yellow-narrow look/night-film frame/white`: each `kind/name` patches that section of
    the set-level defaults (not a slide), applied in order so later presets win on any field they set. `names`
    may already be several tokens (one `--preset` flag can take more than one, and the flag can repeat)."""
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

OVERLAY_FONT = "PressStart2P-Regular.ttf"  # a blocky, segment-like bundled face: reads as digital/retro OSD text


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
    """Greedy-wraps at the widest column that still fits, then balances: the narrowest column that keeps the
    same line count (so lines read more evenly), and finally a safety net that never leaves a single word alone
    on the last line (pulls the previous line's last word down instead)."""
    def width(s: str) -> float:
        if not s:
            return 0.0
        return draw.textlength(s, font=font) + tracking_px * (len(s) - 1)

    def greedy(limit: float) -> list[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if cur and width(trial) > limit:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines or [""]

    words = text.split()
    if not words:
        return [""]
    base_lines = greedy(max_px)
    target_n = len(base_lines)
    if target_n > 1:
        # binary-search the narrowest width that still wraps to target_n lines: balances line lengths
        lo, hi = max(width(w) for w in words), max_px
        while hi - lo > 1.0:
            mid = (lo + hi) / 2
            if len(greedy(mid)) <= target_n:
                hi = mid
            else:
                lo = mid
        base_lines = greedy(hi)
    if len(base_lines) > 1 and len(base_lines[-1].split()) == 1 and len(base_lines[-2].split()) > 1:
        prev_words = base_lines[-2].split()
        base_lines[-2] = " ".join(prev_words[:-1])
        base_lines[-1] = f"{prev_words[-1]} {base_lines[-1]}"
    return base_lines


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
    x0: float = 0.0                # the block's real left edge (depends on align/anchor, not just centre-width/2)
    x1: float = 0.0                # the block's real right edge
    colours: list[str] | None = None  # per-line colour override (dialogue)
    y0: float = 0.0                # real top/bottom of the drawn block
    y1: float = 0.0


def _bbox(ax: float, anchor: str, widest: float) -> tuple[float, float]:
    """The real rendered left/right edges for a block anchored at `ax` with horizontal anchor letter `anchor`."""
    if anchor == "m":
        return ax - widest / 2, ax + widest / 2
    if anchor == "l":
        return ax, ax + widest
    return ax - widest, ax  # "r"


StillBox = tuple[float, float, float, float] | None


def _anchor_xy(style: TextStyle, W: int, H: int, still_box: StillBox = None) -> tuple[float, float]:
    if style.at is not None:
        fx, fy = style.at
        return fx * W, fy * H
    if style.position == "upper_bar":
        return W / 2, H * 0.08
    if style.position == "lower_bar":
        return W / 2, H * 0.92
    # over_photo: baseline ~88% of the STILL's own height (matches the dimas.siji / shao.raf reference sheets),
    # not the canvas -- a 16:9 still letterboxed inside a 4:5 canvas must not anchor into the bottom bar.
    if still_box is not None:
        x0, y0, x1, y1 = still_box
        return (x0 + x1) / 2, y0 + 0.88 * (y1 - y0)
    return W / 2, H * 0.88  # no still placed yet (shouldn't happen): canvas-relative fallback


def _align_x(cx: float, anchor: str, style: TextStyle, W: int) -> float:
    """The x a line draws from, given its horizontal anchor letter ("l"/"m"/"r") and the block's centre `cx`.
    An explicit `at` names the alignment edge itself (left-aligned text at x=0.18 starts there, full stop); the
    default, position-based anchor is the centre of a notional wrap column, so left/right still sit inside it."""
    if style.at is not None:
        return cx
    half = style.max_width_frac * W / 2
    return {"l": cx - half, "m": cx, "r": cx + half}[anchor]


def _scrim_layer(size: tuple[int, int], ax: float, anchor: str, y0: float, block_h: float, widths: list[float],
                  pad_px: float, opacity: float) -> Image.Image:
    """A soft, blurred dark wash behind a text block -- cheaper legibility insurance than a hard box edge."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w = max(widths) if widths else 0.0
    bx0, bx1 = (ax - w / 2 - pad_px, ax + w / 2 + pad_px) if anchor == "m" else \
               (ax - pad_px, ax + w + pad_px) if anchor == "l" else (ax - w - pad_px, ax + pad_px)
    d.rectangle([bx0, y0 - pad_px, bx1, y0 + block_h + pad_px], fill=(0, 0, 0, round(255 * opacity)))
    return layer.filter(ImageFilter.GaussianBlur(pad_px * 0.7))


def _render_block(img: Image.Image, text: str, style: TextStyle, W: int, H: int, still_box: StillBox = None) -> _Placed:
    scale = W / 1080
    px = max(style.size_px * scale, 6)
    draw = ImageDraw.Draw(img)
    font = _font(style, round(px))
    tracking_px = style.letter_spacing_em * px
    text = _case(text, style.case)
    lines = _wrap(draw, font, text, style.max_width_frac * W, tracking_px)
    cx, cy = _anchor_xy(style, W, H, still_box)
    line_h = px * style.line_height_em
    block_h = line_h * len(lines)
    y0 = cy - block_h if style.position in ("lower_bar", "over_photo") and style.at is None else cy - block_h / 2
    widths = [draw.textlength(ln, font=font) + tracking_px * max(0, len(ln) - 1) for ln in lines]
    widest = max(widths) if widths else 0.0
    anchor = {"left": "l", "center": "m", "right": "r"}[style.align]
    ax = _align_x(cx, anchor, style, W)
    if style.scrim > 0:
        pad = px * 0.5
        img.alpha_composite(_scrim_layer(img.size, ax, anchor, y0, block_h, widths, pad, style.scrim))
        draw = ImageDraw.Draw(img)
    if style.box:
        box_colour = _rgba(style.box_colour, style.box_opacity)
        pad = px * 0.35
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for i, ln in enumerate(lines):
            w = widths[i]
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
                shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(style.shadow_blur * scale))
            img.alpha_composite(shadow_layer)
            draw = ImageDraw.Draw(img)
        stroke_w = round(style.outline_px * scale)
        _draw_tracked(draw, (ax, y), ln, font, style.colour, tracking_px, anchor,
                      stroke_width=stroke_w, stroke_fill=style.outline_colour if stroke_w else None)
    x0, x1 = _bbox(ax, anchor, widest)
    return _Placed(text, round(px), style, (cx, cy), lines, widest, x0, x1, y0=y0, y1=y0 + block_h)


def _rgba(colour: str, opacity: float) -> tuple[int, int, int, int]:
    from PIL import ImageColor
    r, g, b = ImageColor.getrgb(colour)
    return r, g, b, round(opacity * 255)


# ---- line kinds ----------------------------------------------------------------------------------------------

def _draw_narration(img: Image.Image, line: Line, style: TextStyle, W: int, H: int, still_box: StillBox) -> list[_Placed]:
    return [_render_block(img, line.text, style, W, H, still_box)]


def _draw_sfx(img: Image.Image, line: Line, style: TextStyle, W: int, H: int, still_box: StillBox) -> list[_Placed]:
    return [_render_block(img, f"[{line.text.strip('[]')}]", style, W, H, still_box)]


def _draw_dialogue(img: Image.Image, line: Line, style: TextStyle, W: int, H: int, still_box: StillBox) -> list[_Placed]:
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
    cx, cy = _anchor_xy(style, W, H, still_box)
    line_h = px * style.line_height_em
    block_h = line_h * len(wrapped)
    y0 = cy - block_h if style.position in ("lower_bar", "over_photo") and style.at is None else cy - block_h / 2
    anchor = {"left": "l", "center": "m", "right": "r"}[style.align]
    ax = _align_x(cx, anchor, style, W)
    widths = [draw.textlength(ln, font=font) + tracking_px * max(0, len(ln) - 1) for _, ln in wrapped]
    widest = max(widths) if widths else 0.0
    if style.scrim > 0:
        pad = px * 0.5
        img.alpha_composite(_scrim_layer(img.size, ax, anchor, y0, block_h, widths, pad, style.scrim))
        draw = ImageDraw.Draw(img)
    colours = []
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
                shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(style.shadow_blur * scale))
            img.alpha_composite(shadow_layer)
            draw = ImageDraw.Draw(img)
        _draw_tracked(draw, (ax, y), ln, font, fill, tracking_px, anchor,
                      stroke_width=stroke_w, stroke_fill=style.outline_colour if stroke_w else None)
    text = " / ".join(t for _, t in raw)
    x0, x1 = _bbox(ax, anchor, widest)
    return [_Placed(text, round(px), style, (cx, cy), [l for _, l in wrapped], widest, x0, x1, colours, y0=y0, y1=y0 + block_h)]


def _draw_second_lang(img: Image.Image, line: Line, style: TextStyle, W: int, H: int, still_box: StillBox) -> list[_Placed]:
    primary = _render_block(img, line.primary, style, W, H, still_box)
    base_sub = style.model_copy(update={
        "size_px": style.size_px * 0.74,
        "at": None,
        "position": "upper_bar" if line.secondary_above else style.position,
    })
    sub_style = _merge_style(base_sub, line.secondary_style)
    if not line.secondary_above:
        # stack just under the primary block
        below_y = primary.centre[1] + (len(primary.lines) * primary.px * style.line_height_em) * 0.5 + \
            (sub_style.size_px * (W / 1080))
        sub_style = sub_style.model_copy(update={"at": (0.5, min(0.97, below_y / H))})
    secondary = _render_block(img, line.secondary, sub_style, W, H, still_box)
    return [primary, secondary]


_JUSTIFY_VARIANT_FONT = {"justified": "premise_justified", "tight_centered": "subtitle_narrow",
                          "typed_cursor": "premise_typed"}


def _draw_premise(img: Image.Image, line: Line, style: TextStyle, W: int, H: int, still_box: StillBox) -> list[_Placed]:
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
    cx, cy = _anchor_xy(st, W, H, still_box)
    line_h = px * st.line_height_em
    block_h = line_h * len(lines)
    y0 = cy - block_h / 2
    anchor = {"left": "l", "center": "m", "right": "r"}[st.align]
    ax = _align_x(cx, anchor, st, W)
    justified = line.variant == "justified"
    line_widths = [max_px if justified else draw.textlength(ln, font=font) + tracking_px * max(0, len(ln) - 1)
                   for ln in lines]
    if st.scrim > 0:
        pad = px * 0.5
        scrim_anchor = "m" if justified else anchor
        scrim_ax = cx if justified else ax
        img.alpha_composite(_scrim_layer(img.size, scrim_ax, scrim_anchor, y0, block_h, line_widths, pad, st.scrim))
        draw = ImageDraw.Draw(img)
    stroke_w = round(st.outline_px * scale)
    widest = 0.0
    for i, ln in enumerate(lines):
        y = y0 + i * line_h
        if justified and i < len(lines) - 1 and " " in ln.strip():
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
            w = _draw_tracked(draw, (ax, y), ln, font, st.colour, tracking_px, anchor,
                               stroke_width=stroke_w, stroke_fill=st.outline_colour if stroke_w else None)
            widest = max(widest, w)
    if justified:
        x0, x1 = cx - max_px / 2, cx + max_px / 2
    else:
        x0, x1 = _bbox(ax, anchor, widest)
    return [_Placed(line.text, round(px), st, (cx, cy), lines, widest, x0, x1, y0=y0, y1=y0 + block_h)]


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


def _stack_overrides(lines: list[Line], default_style: TextStyle, W: int, H: int,
                      still_box: StillBox = None) -> dict[int, tuple[float, float]]:
    """`at` (fx, fy) for every line that shares a position with another line and has no `at` of its own, laid
    out as one merged block per position: list order reads top-to-bottom for lower_bar/over_photo (bottom-anchored,
    so later lines sit lower) and top-to-bottom for upper_bar (top-anchored)."""
    buckets: dict[str, list[int]] = {}
    heights: dict[int, tuple[float, TextStyle]] = {}
    for i, ln in enumerate(lines):
        style = _merge_style(default_style, ln.style)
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
        _, anchor_y = _anchor_xy(TextStyle(position=position), W, H, still_box)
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


def _exif_model(src: str) -> str:
    try:
        return str(Image.open(src).getexif().get(0x0110) or "")
    except Exception:
        return ""


def _camera_offset(src: str, offsets: dict[str, int]) -> int:
    """Minutes to add for the camera that took `src` (case-insensitive EXIF Model substring match); 0 if none match."""
    model = _exif_model(src).lower()
    return next((m for key, m in offsets.items() if model and key.lower() in model), 0)


def _offset_datetime(text: str, minutes: int) -> str:
    """Corrects a camera clock known to be wrong by a fixed amount (e.g. "ran one hour behind"); a string that
    isn't an EXIF `YYYY:MM:DD HH:MM:SS` timestamp (an explicit override, say) passes through unchanged."""
    if not minutes:
        return text
    try:
        dt = datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return text
    return (dt + timedelta(minutes=minutes)).strftime("%Y:%m:%d %H:%M:%S")


Box4 = tuple[float, float, float, float]


def _hit(a: Box4, b: Box4, gap: float = 0.0) -> bool:
    return a[0] < b[2] + gap and b[0] < a[2] + gap and a[1] < b[3] + gap and b[1] < a[3] + gap


def draw_overlay(img: Image.Image, overlay: Overlay, src: str, W: int, H: int, *, seed: int = 0,
                 box: Box4 | None = None, avoid: list[Box4] | None = None,
                 boxes_out: list[Box4] | None = None) -> list[str]:
    """Draws the on, requested elements inside `box` (the placed still; default the whole canvas); returns refusal
    messages. `date_stamp`, `timecode` and `tape_counter` each need a real reading and are refused (nothing drawn,
    a message returned) rather than inventing one. The OSD sits in the top rows by default; the date stamp and tape
    counter move to the first free corner when their usual spot would touch a rectangle in `avoid` (the text
    blocks). Every drawn element's box is appended to `boxes_out`, so the check can fail any text/OSD overlap.
    Frame corners sit at an inner margin of the box and every other element is inset past the corner arms."""
    refusals = []
    bx0, by0, bx1, by1 = box if box is not None else (0.0, 0.0, float(W), float(H))
    bw_all = bx1 - bx0
    px = max(round(26 * bw_all / 1080), 10)
    font = ImageFont.truetype(str(FONTS / OVERLAY_FONT), px)
    draw = ImageDraw.Draw(img)
    stroke = max(1, px // 14)
    m = round(0.03 * bw_all)              # corner bracket inset from the still's edge
    L = round(0.04 * bw_all)              # bracket arm length
    pad = m + L + stroke + 2              # text/icons start past the arms in both axes
    left, right, top, bottom = bx0 + pad, bx1 - pad, by0 + pad, by1 - pad
    drawn: list[Box4] = []
    avoid = avoid or []

    def stamp(text: str, candidates: list[tuple[tuple[float, float], str]]):
        def bb(c):
            return tuple(draw.textbbox(c[0], text, font=font, anchor=c[1], stroke_width=stroke))
        free = [c for c in candidates if not any(_hit(bb(c), o, 4) for o in avoid + drawn)]
        c = (free or candidates)[0]
        draw.text(c[0], text, font=font, fill=overlay.colour, stroke_width=stroke, stroke_fill="#000000", anchor=c[1])
        drawn.append(bb(c))

    row2 = top + px * 1.9
    if overlay.date_stamp:
        text = overlay.date_stamp_text
        if text is None:
            exif_text = _exif_datetime(src)
            text = _offset_datetime(exif_text, _camera_offset(src, overlay.clock_offsets)) if exif_text else None
        if not text:
            refusals.append(f"date_stamp refused: no capture time in {Path(src).name} (give date_stamp_text)")
        else:
            d = text.replace(":", ".", 2) if re.match(r"^\d{4}:\d{2}:\d{2}", text) else text
            candidates = ([((right, bottom), "rs"), ((right, row2), "ra"), ((left, bottom), "ls")]
                          if overlay.date_stamp_at_bottom else
                          [((right, row2), "ra"), ((right, bottom), "rs"), ((left, bottom), "ls")])
            stamp(d, candidates)
    if overlay.rec_dot:
        r = max(4, round(px * 0.35))
        cy = top + px / 2
        draw.ellipse([left, cy - r, left + 2 * r, cy + r], fill="#ff0000")
        stamp("REC", [((left + 2 * r + px * 0.4, cy), "lm")])
        drawn[-1] = (left, drawn[-1][1], drawn[-1][2], drawn[-1][3])
    if overlay.timecode:
        if not overlay.timecode_text:
            refusals.append("timecode refused: no real reading given (set timecode_text)")
        else:
            stamp(overlay.timecode_text, [(((bx0 + bx1) / 2, top), "ma")])
    if overlay.battery:
        bw, bh = round(px * 1.9), round(px * 0.85)
        x, y = right - bw, top + (px - bh) / 2
        w = max(2, px // 10)
        draw.rectangle([x, y, x + bw, y + bh], outline=overlay.colour, width=w)
        draw.rectangle([x + bw + 1, y + bh * 0.3, x + bw + max(2, bw // 10), y + bh * 0.7], fill=overlay.colour)
        draw.rectangle([x + w + 1, y + w + 1, x + w + 1 + (bw - 2 * w - 2) * overlay.battery_pct / 100, y + bh - w - 1],
                       fill=overlay.colour)
        drawn.append((x, y, x + bw + max(2, bw // 10), y + bh))
    if overlay.tape_counter:
        if overlay.tape_counter_n is None:
            refusals.append("tape_counter refused: no real reading given (set tape_counter_n)")
        else:
            stamp(f"{overlay.tape_counter_n:04d}", [((left, row2), "la"), ((left, bottom), "ls"), ((right, bottom), "rs")])
    if overlay.frame_corners:
        w = max(2, px // 10)
        for x, y, dx, dy in ((bx0 + m, by0 + m, 1, 1), (bx1 - m, by0 + m, -1, 1),
                             (bx0 + m, by1 - m, 1, -1), (bx1 - m, by1 - m, -1, -1)):
            draw.line([(x, y), (x + dx * L, y)], fill=overlay.colour, width=w)
            draw.line([(x, y), (x, y + dy * L)], fill=overlay.colour, width=w)
    if boxes_out is not None:
        boxes_out.extend(drawn)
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
    dest_box: tuple[float, float, float, float]  # the still's own placed pixel box on the canvas (x0,y0,x1,y1)


def _place_photo(photo_rgb: np.ndarray, src: str, shape: str | None, crop: Crop, frame: Frame, cell: tuple[int, int, int, int],
                  canvas: Image.Image, looks: list[LookStep], seed: int) -> PlacedPhoto:
    """Draws into `canvas` inside pixel box `cell` = (x0, y0, x1, y1); returns provenance for the check. The
    look stack grades this photo's own pixels before they are pasted -- unless `frame.grade_frame` is set, in
    which case the whole canvas (including bars/border) is graded afterwards instead, and this is a no-op here."""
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
        dest = (float(cx0), float(cy0), float(cx0 + cell_w), float(cy0 + cell_h))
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
        dest = (float(paste_box[0]), float(paste_box[1]), float(paste_box[0] + tgt_w), float(paste_box[1] + tgt_h))
    if not frame.grade_frame and looks:
        out = apply_looks(out, looks, seed=seed)
    tile = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")
    canvas.paste(tile, paste_box)
    return PlacedPhoto(src, box, out_w_px / max(1.0, src_w_px), dest)


# ---- looks ------------------------------------------------------------------------------------------------------

def _digicam_fx(rgb01: np.ndarray, strength: float, seed: int) -> np.ndarray:
    """What a colour grade alone can't give the Y2K look: a genuinely low native resolution (downsampled then
    upsampled back), real JPEG block artifacts from an actual low-quality re-encode, clipped highlights and a
    cold-flash/green-magenta cast. Layered on top of the "y2k-digicam" named grade, scaled by `strength`.

    AUT-617: this used to pick the downsample ratio from an absolute `target_px` (~1.3 MP), which only ever
    triggered when the array handed in was *larger* than that. In the real render pipeline this function runs
    on the photo tile *after* it has already been resized to its on-canvas size (`_place_photo`'s `fit_cover`
    runs first) -- an Instagram-sized slide's own tile is almost always well under 1.3 MP already, so `k` clamped
    to 1.0 and the whole resolution/blocking half of the Y2K look was a no-op on every real render; only the
    colour-cast half ever showed. The ratio is now relative to whatever resolution is handed in, so it degrades
    visibly at any output size, not just a raw multi-megapixel source."""
    if strength <= 0:
        return rgb01
    H, W = rgb01.shape[:2]
    # relative, not absolute: at strength 1.0 the tile is downsampled to ~35% of its own side length (a real
    # digicam's native sensor relative to how large we display the photo today), at strength 0 left untouched.
    k = max(0.2, 1.0 - 0.65 * strength)
    small_w, small_h = max(8, round(W * k)), max(8, round(H * k))
    bgr = cv2.cvtColor(np.clip(rgb01 * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    small = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    # re-encode small at a harsh quality (visible 8x8 blocking), then back up at an even smaller intermediate
    # size with nearest-neighbour so the blocks survive the final upsample instead of blurring away
    quality = round(50 - 32 * strength)  # strength 1.0 -> 18 (harsh); strength 0.3 -> ~40 (barely blocky)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    mid = cv2.resize(small, (small_w * 2, small_h * 2), interpolation=cv2.INTER_NEAREST)
    up = cv2.resize(mid, (W, H), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(up, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = np.clip(out * 1.2, 0, 1)                        # push highlights into clipping
    out[..., 2] = np.clip(out[..., 2] * 1.1, 0, 1)        # cold flash: cooler blue
    out[..., 1] = np.clip(out[..., 1] * 1.03 - 0.02, 0, 1)   # a touch of green/magenta cast
    return rgb01 * (1 - strength) + out * strength


def apply_looks(rgb01: np.ndarray, steps: list[LookStep], seed: int = 0) -> np.ndarray:
    """Stacked in order; each step is a named `wonhee.art` grade or raw `wonhee.edit.filters` knobs, scaled by
    `strength` (0 = no change). `render_look`'s own `params["intensity"]` is set from `strength` when `name` is
    given; a raw `filter` step uses `apply`'s own `intensity`. The `"y2k-digicam"` name additionally layers real
    resolution/JPEG/highlight/cast degradation (`_digicam_fx`), since a colour grade alone reads as "the same
    photo in another filter", not as Y2K."""
    out = rgb01
    H, W = out.shape[:2]
    for i, step in enumerate(steps):
        if step.strength <= 0:
            continue
        if step.name:
            from wonhee.art.grading import render_look
            params = {**step.params, "intensity": step.strength}
            out = render_look(out, step.name, (W, H), seed=seed + i, params=params)
            if step.name == "y2k-digicam":
                out = _digicam_fx(out, step.strength, seed + i)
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
    overlay_boxes: list = field(default_factory=list)


def _resolve(default, override):
    return override if override is not None else default


def _paint(rgb_arr: np.ndarray, lines: list[Line], default_style: TextStyle, W: int, H: int,
           still_box: StillBox) -> tuple[Image.Image, list[_Placed]]:
    img = Image.fromarray(np.clip(rgb_arr * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    return _paint_in_place(img, lines, default_style, W, H, still_box)


def _paint_in_place(img: Image.Image, lines: list[Line], default_style: TextStyle, W: int, H: int,
                     still_box: StillBox) -> tuple[Image.Image, list[_Placed]]:
    placed: list[_Placed] = []
    for ln in lines:
        style = _merge_style(default_style, ln.style)
        placed.extend(_DRAW[ln.kind](img, ln, style, W, H, still_box))
    return img, placed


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
    for photo, cell in zip(slide.photos, cells):
        rgb = _load_rgb01(photo.src)
        crop = photo.crop or Crop()
        placed_photos.append(_place_photo(rgb, photo.src, photo.shape, crop, frame, cell, base, looks, seed))
    # over_photo anchors to the still's own box; a 2-photo slide anchors to the last (bottom) still placed
    still_box = placed_photos[-1].dest_box if placed_photos else (0.0, 0.0, float(W), float(H))

    # two lines sharing one position (an sfx cue above a narration line) stack instead of overlapping
    stack = _stack_overrides(slide.lines, default_style, W, H, still_box)
    lines = [ln.model_copy(update={"style": _merge_style(default_style, ln.style).model_copy(update={"at": stack[i]})})
             if i in stack else ln for i, ln in enumerate(slide.lines)]

    if frame.grade_frame:
        # opt-in (tape styles): the look grades the WHOLE canvas, bars/border included. under_look lines are
        # drawn on the ungraded canvas first, so the look's grain/artifacts sit on top of them too.
        under_lines = [ln for ln in lines if ln.under_look]
        over_lines = [ln for ln in lines if not ln.under_look]
        arr = np.asarray(base, np.float32) / 255.0
        pre_img, pre_placed = _paint(arr, under_lines, default_style, W, H, still_box)
        under_arr = np.asarray(pre_img.convert("RGB"), np.float32) / 255.0
        graded = apply_looks(under_arr, looks, seed=seed)
        final = Image.fromarray(np.clip(graded * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        final, over_placed = _paint_in_place(final, over_lines, default_style, W, H, still_box)
        placed_text = pre_placed + over_placed
    else:
        # default: each photo tile was already graded in _place_photo; bars/border keep their exact colour.
        final = base.convert("RGBA")
        final, placed_text = _paint_in_place(final, lines, default_style, W, H, still_box)

    refusals, overlay_boxes = [], []
    if any(getattr(overlay, f) for f in ("date_stamp", "rec_dot", "timecode", "battery", "tape_counter", "frame_corners")):
        text_boxes = [(p.x0, p.y0, p.x1, p.y1) for p in placed_text]
        refusals = draw_overlay(final, overlay, slide.photos[0].src, W, H, seed=seed, box=placed_photos[0].dest_box,
                                avoid=text_boxes, boxes_out=overlay_boxes)

    facts = slide.facts or (slide.photos[0].facts if len(slide.photos) == 1 else None)
    person_flag = None
    for f in ([slide.facts] if slide.facts else []) + [p.facts for p in slide.photos if p.facts]:
        if f and f.get("person") == "recognizable":
            person_flag = "recognizable"

    issues = [("fail", "overlay_refused", m) for m in refusals]
    return final.convert("RGB"), SlideReport(index, [p.src for p in slide.photos], issues, placed_photos,
                                              placed_text, facts is not None, person_flag, overlay_boxes)


# ---- check ------------------------------------------------------------------------------------------------------

def _word_count(text: str) -> int:
    return len(text.split())


def check_slide(img: Image.Image, report: SlideReport, slide: Slide) -> list[tuple[str, str, str]]:
    W, H = img.size
    issues = list(report.issues)
    for placed in report.placed_text:
        cy = placed.centre[1]
        if placed.x0 < 0.1 * W or placed.x1 > 0.9 * W:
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
    for placed in report.placed_text:
        tb = (placed.x0, placed.y0, placed.x1, placed.y1)
        if any(_hit(tb, ob) for ob in report.overlay_boxes):
            issues.append(("fail", "text_overlaps_overlay", f"'{placed.text[:30]}' overlaps the camcorder display"))
    for placed in report.placed_text:
        for msg in _crosses_still_edge(placed, report.placed_photos, W, H):
            issues.append(("fail", "text_crosses_edge", msg))
    for pp in report.placed_photos:
        if pp.upscale > 1.5:
            issues.append(("fail", "upscaled", f"{Path(pp.src).name} upscaled {pp.upscale:.2f}x (over 1.5x)"))
    if not report.facts_present:
        issues.append(("fail", "no_facts", "slide has no facts entry (true+source, or ask_muk)"))
    if report.person_flag == "recognizable":
        issues.append(("warn", "person_recognizable", "slide is flagged person: recognizable"))
    return issues


def _crosses_still_edge(placed: _Placed, photos: list[PlacedPhoto], W: int, H: int, tol: float = 2.0) -> list[str]:
    """Text half on the photo and half on the bar (AUT-617 Y2K slide 8). Fully on the photo or fully in the bar
    passes. A still that fills the canvas has no bar edge to cross (the canvas-edge checks cover it)."""
    out = []
    for pp in photos:
        bx0, by0, bx1, by1 = pp.dest_box
        if bx0 <= tol and by0 <= tol and bx1 >= W - tol and by1 >= H - tol:
            continue
        overlaps = placed.x0 < bx1 - tol and placed.x1 > bx0 + tol and placed.y0 < by1 - tol and placed.y1 > by0 + tol
        inside = (placed.x0 >= bx0 - tol and placed.x1 <= bx1 + tol
                  and placed.y0 >= by0 - tol and placed.y1 <= by1 + tol)
        if overlaps and not inside:
            out.append(f"'{placed.text[:30]}' crosses the still's edge: text box "
                       f"{placed.x0:.0f},{placed.y0:.0f}-{placed.x1:.0f},{placed.y1:.0f} vs photo "
                       f"{bx0:.0f},{by0:.0f}-{bx1:.0f},{by1:.0f} (put it fully on the photo or fully in the bar)")
    return out


# ---- approved script --------------------------------------------------------------------------------------------

def _norm(t: str) -> str:
    return " ".join(t.split())


def line_texts(line: Line) -> list[str]:
    """Every string a Line puts on a slide, in reading order."""
    if line.kind == "dialogue":
        return [t for _, t in (line.turns or [])]
    if line.kind == "second_lang":
        return [t for t in (line.primary, line.secondary) if t]
    return [line.text] if line.text else []


def parse_script(text: str) -> tuple[list[str], dict[str, str]]:
    """The approved script: one line of slide text per row (blank rows and `#` comments ignored). A deliberate
    change is a row `approved text => new text :: reason`; the reason is required. Returns (lines, {new: reason})."""
    lines, allowed = [], {}
    for raw in text.splitlines():
        row = raw.strip()
        if not row or row.startswith("#"):
            continue
        if "=>" in row:
            old, rest = row.split("=>", 1)
            new, _, reason = rest.partition("::")
            lines.append(_norm(old))
            allowed[_norm(new)] = _norm(reason)
        else:
            lines.append(_norm(row))
    return lines, allowed


def check_script(slide_texts: list[list[str]], script: tuple[list[str], dict[str, str]]) -> list[list[tuple[str, str, str]]]:
    """Per slide: a fail for each text not in the approved script (printing the closest approved line next to it),
    unless it is listed as a deliberate change with a reason. Compared after collapsing whitespace, case kept."""
    import difflib
    approved, allowed = script
    aset = set(approved)
    out = []
    for texts in slide_texts:
        rows = []
        for t in texts:
            n = _norm(t)
            if n in aset:
                continue
            if n in allowed:
                if not allowed[n]:
                    rows.append(("fail", "script_change_no_reason", f"'{n}' is a listed change but gives no reason (:: why)"))
                continue
            near = difflib.get_close_matches(n, approved, n=1, cutoff=0.0)
            rows.append(("fail", "script_mismatch", f"slide says: {n!r}\n      approved:  {near[0]!r}" if near
                         else f"slide says: {n!r}\n      approved:  (nothing close)"))
        out.append(rows)
    return out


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

def render_set(spec: StillsSpec, out: Path, stem: str = "slide", script: str | None = None) -> dict:
    """`script`: the approved subtitle text (see parse_script); any slide text that differs is a fail."""
    out.mkdir(parents=True, exist_ok=True)
    script_rows = None
    if script is not None:
        script_rows = check_script([[t for ln in sl.lines for t in line_texts(ln)] for sl in spec.slides],
                                   parse_script(script))
    report = {"slides": [], "fails": 0, "warns": 0}
    thumbs = []
    for i, slide in enumerate(spec.slides, 1):
        img, slide_report = render_slide(spec, slide, i, seed=i)
        issues = check_slide(img, slide_report, slide)
        if script_rows is not None:
            issues += script_rows[i - 1]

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

    from wonhee.edit import carousel
    report["edges"] = str(carousel.edge_sheet([Path(x["png"]) for x in report["slides"]], out / "edges.jpg"))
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
