"""The edit file: every slider, what it does, its hard range and the range a restrained edit uses.

Names and units are Lightroom's. `usual` is the 10th to 90th percentile of the values in Muk's own 42 Lightroom edits
where a slider was used at least 10 times (marked `muk`), otherwise a value set by the ladder tests in
docs/production/darkroom.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


@dataclass(frozen=True)
class Slider:
    key: str
    group: str
    lo: float
    hi: float
    usual: tuple[float, float]
    does: str
    crs: str = ""  # Lightroom's XMP name
    src: str = ""  # "muk": usual range measured from his edits
    default: float = 0.0
    step: float = 1.0
    local: bool = False  # also available inside a mask


def _s(key, group, lo, hi, usual, does, crs="", src="", **kw) -> Slider:
    return Slider(key, group, lo, hi, usual, does, crs, src, **kw)


_ALL = [
    _s("temp", "light", -100, 100, (-30, 30), "Warmer (+) or cooler (-) than the camera's white balance. Fix a cast "
       "first, taste second. Mixed night light: leave it, use a mask", local=True),
    _s("tint", "light", -100, 100, (-15, 15), "Magenta (+) or green (-). For the green of street lights and LEDs",
       local=True),
    _s("exposure", "light", -5, 5, (-0.65, 0.5), "Overall brightness in stops. Set it first, by the main subject, not "
       "by the sky or the signs", "Exposure2012", "muk", step=0.05, local=True),
    _s("contrast", "light", -100, 100, (0, 16), "Pushes darks and lights apart around middle grey. Small: whites and "
       "blacks do most of this better", "Contrast2012", "muk", local=True),
    _s("highlights", "light", -100, 100, (-85, 0), "Brings back bright areas (signs, sky, headlights) without touching "
       "the rest. Too far turns lights grey", "Highlights2012", "muk", local=True),
    _s("shadows", "light", -100, 100, (-35, 67), "Opens dark areas. Too far at high ISO shows noise and kills the "
       "night", "Shadows2012", "muk", local=True),
    _s("whites", "light", -100, 100, (0, 50), "Where white starts. Raise until the brightest thing that should be "
       "white just is", "Whites2012", "muk", local=True),
    _s("blacks", "light", -100, 100, (-50, 0), "Where black starts. Lower a little to anchor the photo", "Blacks2012",
       "muk", local=True),
    _s("texture", "presence", -100, 100, (-5, 10), "Fine detail: brick, fabric, hair. Negative smooths skin",
       "Texture", "muk", local=True),
    _s("clarity", "presence", -100, 100, (-2, 23), "Midtone punch. The first slider to look overdone: halos on edges, "
       "dirty skin", "Clarity2012", "muk", local=True),
    _s("dehaze", "presence", -100, 100, (0, 35), "Cuts haze and veiling glare, adds depth. Darkens and saturates, so "
       "recheck exposure after", "Dehaze", "muk", local=True),
    _s("vibrance", "presence", -100, 100, (0, 32), "More colour where there is little, sparing skin. Use before "
       "saturation", "Vibrance", "muk", local=True),
    _s("saturation", "presence", -100, 100, (-5, 16), "More colour everywhere. Neon and red signs clip first",
       "Saturation", "muk", local=True),
    _s("curve_shadows", "curve", -100, 100, (-30, 30), "Curve, darkest quarter", "ParametricShadows"),
    _s("curve_darks", "curve", -100, 100, (-27, 27), "Curve, second quarter", "ParametricDarks"),
    _s("curve_lights", "curve", -100, 100, (-33, 33), "Curve, third quarter", "ParametricLights"),
    _s("curve_highlights", "curve", -100, 100, (-34, 34), "Curve, brightest quarter", "ParametricHighlights"),
    _s("fade", "curve", 0, 100, (0, 25), "Lifts black to grey for a matte print look"),
    _s("nr_luma", "detail", 0, 100, (0, 70), "Grain-like noise. Needed from about ISO 1600. Too much looks like "
       "plastic", "LuminanceSmoothing"),
    _s("nr_color", "detail", 0, 100, (25, 100), "Coloured speckle in the dark. Safe to leave high",
       "ColorNoiseReduction", default=60),
    _s("sharpen", "detail", 0, 150, (0, 70), "Edge crispness. Judge at 1:1", "Sharpness", default=40),
    _s("sharpen_radius", "detail", 0.5, 3, (0.7, 1.4), "Width of the sharpened edge in pixels", "SharpenRadius",
       default=1.0, step=0.1),
    _s("sharpen_mask", "detail", 0, 100, (0, 80), "Keeps sharpening off flat areas such as sky and noise",
       "SharpenEdgeMasking", default=30),
    _s("vignette", "effects", -100, 100, (-30, 0), "Darkens corners to hold the eye in the middle",
       "PostCropVignetteAmount", "muk"),
    _s("vignette_mid", "effects", 0, 100, (30, 70), "How far in the vignette reaches", "PostCropVignetteMidpoint",
       default=50),
    _s("grain", "effects", 0, 100, (0, 35), "Film grain. Hides leftover noise and ties a set together",
       "GrainAmount"),
    _s("grain_size", "effects", 0, 100, (15, 45), "Size of the grain", "GrainSize", default=25),
    _s("grain_rough", "effects", 0, 100, (30, 70), "How uneven the grain is", "GrainFrequency", default=50),
    _s("halation", "effects", 0, 100, (0, 35), "Red-orange glow around bright lights, as on film. For night"),
    _s("bloom", "effects", 0, 100, (0, 35), "Soft glow around bright lights"),
    _s("mist", "effects", 0, 100, (0, 30), "Diffusion filter: the whole photo softens and lights spread"),
    _s("split", "effects", 0, 100, (0, 15), "Red and blue drift apart toward the edges, a cheap-lens or glitch look"),
    _s("leak", "effects", 0, 100, (0, 30), "Warm light leak from the right edge"),
    _s("lut_amount", "effects", 0, 100, (0, 70), "Strength of the filter or .cube file picked under Filter",
       default=100),
    _s("angle", "geometry", -15, 15, (-2, 2), "Straighten, in degrees", step=0.05),
    _s("vertical", "geometry", -100, 100, (-30, 30), "Stops buildings leaning in or out"),
    _s("horizontal", "geometry", -100, 100, (-30, 30), "Squares up a wall shot from the side"),
    _s("balance", "grade", -100, 100, (-40, 40), "Which side of the grade wins, shadows (-) or highlights (+)",
       "SplitToningBalance"),
    _s("hue", "local", -100, 100, (-20, 20), "Turns every colour in the mask around the wheel", local=True),
    _s("blur", "local", 0, 100, (0, 40), "Softens the masked area", local=True),
]
SLIDERS: dict[str, Slider] = {s.key: s for s in _ALL}
GLOBAL = [s.key for s in _ALL if s.group != "local"]
LOCAL = [s.key for s in _ALL if s.local]
DEFAULTS = {k: SLIDERS[k].default for k in SLIDERS}

COLOURS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
Kind = Literal["subject", "thing", "sky", "depth", "luma", "colour", "linear", "radial", "brush", "all"]
Pt = tuple[float, float]


def _in_range(name: str, v: float) -> float:
    s = SLIDERS[name]
    v = float(v)
    if not s.lo <= v <= s.hi:
        raise ValueError(f"{name}={v:g} is outside {s.lo:g}..{s.hi:g}")
    return v


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Mix(Strict):
    """One colour of the mixer, -100..100."""
    hue: float = Field(0, ge=-100, le=100)
    sat: float = Field(0, ge=-100, le=100)
    lum: float = Field(0, ge=-100, le=100)


class Wheel(Strict):
    """One colour-grading wheel."""
    hue: float = Field(0, ge=0, le=360)
    sat: float = Field(0, ge=0, le=100)
    lum: float = Field(0, ge=-100, le=100)


class Stroke(Strict):
    pts: list[Pt]  # 0..1 of the frame
    r: float = Field(0.03, gt=0, le=0.5)  # radius, share of the long side
    erase: bool = False


class Mask(Strict):
    name: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9 _-]+$")
    kind: Kind
    what: str = ""  # thing: "tram, car"
    a: Pt = (0.5, 0.0)  # linear: full effect here; radial: centre
    b: Pt = (0.5, 0.5)  # linear: no effect from here on; radial: half width and half height
    range: Pt = (0.0, 1.0)  # luma: brightness 0..1; depth: 0 far .. 1 near; colour: hue degrees
    strokes: list[Stroke] = []
    feather: float = Field(30, ge=0, le=100)
    invert: bool = False
    within: str = ""  # only where this other mask also applies
    amount: float = Field(100, ge=0, le=200)  # scales every slider in adj
    on: bool = True
    adj: dict[str, float] = {}

    @field_validator("adj")
    @classmethod
    def _adj(cls, d):
        for k, v in d.items():
            if k not in LOCAL:
                raise ValueError(f"{k!r} does not work in a mask; these do: {', '.join(LOCAL)}")
            _in_range(k, v)
        return d


class Recipe(Strict):
    version: Literal[1] = 1
    source: str = ""
    sliders: dict[str, float] = {}  # only what differs from the default
    curve: list[Pt] = []  # point curve, 0..1
    curve_r: list[Pt] = []
    curve_g: list[Pt] = []
    curve_b: list[Pt] = []
    mixer: dict[str, Mix] = {}
    grade: dict[Literal["shadows", "midtones", "highlights", "global"], Wheel] = {}
    mono: bool = False
    filter: str = ""  # a name from `wonhee filter list` or a .cube path
    lens: bool = True  # lens corrections
    masks: list[Mask] = []
    locked: list[str] = []  # what a person set by hand; agents and auto leave these alone
    note: str = ""

    @field_validator("sliders")
    @classmethod
    def _sliders(cls, d):
        for k, v in d.items():
            if k not in GLOBAL:
                raise ValueError(f"no slider called {k!r}; `wonhee darkroom sliders` lists them")
            _in_range(k, v)
        # sharpen and nr_color start at 0 on a phone JPEG, so a chosen value is kept even when it is the raw default
        return {k: float(v) for k, v in d.items() if v != DEFAULTS[k] or k in ("sharpen", "nr_color")}

    @field_validator("curve", "curve_r", "curve_g", "curve_b")
    @classmethod
    def _curve(cls, pts):
        if not pts:
            return pts
        xs = [p[0] for p in pts]
        if len(pts) < 2 or any(b - a < 1e-3 for a, b in zip(xs, xs[1:])) or any(not 0 <= v <= 1 for p in pts for v in p):
            raise ValueError("a curve needs 2+ points, 0..1, left to right")
        return pts

    @field_validator("mixer")
    @classmethod
    def _mixer(cls, d):
        if bad := set(d) - set(COLOURS):
            raise ValueError(f"no mixer colour {sorted(bad)}; use {', '.join(COLOURS)}")
        return d

    @field_validator("masks")
    @classmethod
    def _names(cls, ms):
        names = [m.name for m in ms]
        if len(set(names)) != len(names):
            raise ValueError("two masks share a name")
        for m in ms:
            if m.within and (m.within not in names or m.within == m.name):
                raise ValueError(f"mask {m.name!r} is limited to {m.within!r}, which is not another mask")
        by = {m.name: m.within for m in ms}
        for n in names:  # a loop of `within` would never resolve
            seen, cur = set(), n
            while cur:
                if cur in seen:
                    raise ValueError("masks limit each other in a circle")
                seen.add(cur)
                cur = by[cur]
        return ms

    def get(self, key: str) -> float:
        return self.sliders.get(key, DEFAULTS[key])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.model_dump(exclude_defaults=True) | {"version": 1}, indent=1) + "\n",
                       encoding="utf-8")
        tmp.replace(path)


def load(path: Path) -> Recipe:
    return Recipe(**json.loads(path.read_text(encoding="utf-8")))


def _points(v: Any) -> list[Pt]:
    if isinstance(v, str):
        return [tuple(float(x) for x in p.split(",")) for p in v.split(";") if p.strip()]
    return v


def put(r: Recipe, changes: dict[str, Any], by: Literal["agent", "person"] = "agent", force: bool = False) -> Recipe:
    """A new recipe with `changes` applied. Keys: `exposure`, `mixer.orange.sat`, `grade.shadows.hue`, `curve`
    ("0,0;0.3,0.2;1,1"), `mask.sky.exposure`, `mask.sky.invert`, `mono`, `filter`, `lens`, `note`. A value like "+=5"
    or "-=5" moves from where it is. What a person sets is locked; an agent may not change a locked key without `force`."""
    d = r.model_dump()
    locked = set(d["locked"])
    refused = [k for k in changes if k in locked and by == "agent" and not force]
    if refused:
        raise PermissionError(f"set by hand and locked: {', '.join(refused)} (force to change)")
    for key, v in changes.items():
        parts = key.split(".")
        if parts[0] == "mask" and len(parts) == 3:
            m = next((m for m in d["masks"] if m["name"] == parts[1]), None)
            if m is None:
                raise ValueError(f"no mask called {parts[1]!r}; have {[m['name'] for m in d['masks']]}")
            box, k, zero = (m["adj"], parts[2], 0.0) if parts[2] in SLIDERS else (m, parts[2], 0.0)
        elif parts[0] == "mixer" and len(parts) == 3:
            box, k, zero = d["mixer"].setdefault(parts[1], Mix().model_dump()), parts[2], 0.0
        elif parts[0] == "grade" and len(parts) == 3:
            box, k, zero = d["grade"].setdefault(parts[1], Wheel().model_dump()), parts[2], 0.0
        elif key in GLOBAL:
            box, k, zero = d["sliders"], key, DEFAULTS[key]
        elif key in ("curve", "curve_r", "curve_g", "curve_b"):
            box, k, zero, v = d, key, 0.0, _points(v)
        elif key in ("mono", "filter", "lens", "note"):
            box, k, zero = d, key, 0.0
        else:
            raise ValueError(f"no setting called {key!r}")
        if isinstance(v, str) and v[:2] in ("+=", "-="):
            v = float(box.get(k, zero)) + float(v[2:]) * (1 if v[0] == "+" else -1)
        elif k in ("mono", "lens", "invert", "on") and isinstance(v, str):
            v = v.lower() in ("1", "true", "yes", "on")
        elif k in ("a", "b", "range") and isinstance(v, str):
            v = tuple(float(x) for x in v.split(","))
        elif isinstance(v, str) and k not in ("filter", "note", "what", "within", "kind", "name"):
            v = float(v)
        box[k] = v
        if by == "person" and key != "note":
            locked.add(key)
    d["locked"] = sorted(locked)
    return Recipe(**d)


def scaled(r: Recipe, k: float) -> Recipe:
    """The same edit at `k` strength (1 = as is, 0 = untouched). Framing, detail and locked settings stay as they are."""
    d = r.model_dump()
    locked = set(r.locked)
    for key, v in d["sliders"].items():
        s = SLIDERS[key]
        if key not in locked and s.group in ("light", "presence", "curve", "effects") and s.default == 0:
            d["sliders"][key] = min(max(v * k, s.lo), s.hi)
    for name, m in d["mixer"].items():
        for f in m:
            if f"mixer.{name}.{f}" not in locked:
                m[f] = min(max(m[f] * k, -100), 100)
    for name, w in d["grade"].items():
        for f in ("sat", "lum"):
            if f"grade.{name}.{f}" not in locked:
                w[f] = min(max(w[f] * k, 0 if f == "sat" else -100), 100)
    for m in d["masks"]:
        if f"mask.{m['name']}.amount" not in locked:
            m["amount"] = min(m["amount"] * k, 200)
    for c in ("curve", "curve_r", "curve_g", "curve_b"):
        if c not in locked:
            d[c] = [(x, min(max(x + (y - x) * k, 0), 1)) for x, y in d[c]]
    return Recipe(**d)
