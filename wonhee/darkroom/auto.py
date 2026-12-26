"""Starting points. Each is a named, ordinary edit: open it, change any slider, or throw it away.

`natural` is worked out from the photo: exposure only when the frame is clearly outside the brightness Muk's finished
photos sit in, then highlights, shadows, whites and blacks by how much of the frame needs them, around the middle of his
own edits. The others are that plus one clear idea. Nothing here looks for a subject or adds a mask: a frame that is
all sky or all street is as good a photo as one with somebody in it.
"""
from __future__ import annotations

import numpy as np

from wonhee.darkroom import check as C
from wonhee.darkroom import engine as E
from wonhee.darkroom import raw
from wonhee.darkroom.recipe import SLIDERS, Recipe, put

STYLES: dict[str, tuple[str, dict]] = {
    "natural": ("Muk's usual moves, sized to this photo", {}),
    "vivid": ("natural with more colour and depth: skies, water, signs",
              {"vibrance": "+=16", "dehaze": "+=10", "contrast": "+=6", "saturation": "+=4"}),
    "soft": ("natural, gentler: lifted blacks, less contrast, a touch of mist",
             {"fade": 16, "contrast": "-=6", "clarity": "-=4", "mist": 14, "highlights": "-=10"}),
    "film": ("natural with a print curve, warm lights over cool shadows, and grain",
             {"curve": "0,0.03;0.25,0.225;0.5,0.5;0.75,0.775;1,0.985", "grade.shadows.hue": 215, "grade.shadows.sat": 14,
              "grade.highlights.hue": 42, "grade.highlights.sat": 12, "grain": 24, "halation": 14}),
    "night": ("natural for city lights: glow on the lights, deep blacks, cooler dark",
              {"halation": 26, "bloom": 14, "blacks": "-=10", "grade.shadows.hue": 225, "grade.shadows.sat": 16, "vibrance": "+=8"}),
    "bleak": ("natural with colour drained and cooler: concrete, fog, winter",
              {"saturation": "-=30", "temp": "-=10", "clarity": "+=8", "contrast": "+=6"}),
    "mono": ("black and white, with more shape", {"mono": True, "contrast": "+=12", "clarity": "+=8", "grain": 20}),
}


def stats(session: E.Session) -> dict[str, float]:
    """The unedited frame in numbers: display brightness (0..100) at a few points, and how much is very light or dark."""
    s = session.render(Recipe(), 700)
    L = C._lab(s)[..., 0]
    p = np.percentile(L, [1, 10, 25, 50, 75, 90, 99])
    return {"mean": float(L.mean()), **{f"p{q}": float(v) for q, v in zip((1, 10, 25, 50, 75, 90, 99), p)},
            "light": 100 * float((L > 88).mean()), "dark": 100 * float((L < 14).mean()), "iso": session.photo.iso}


def _lerp(v, a, b, x, y):
    return x + (y - x) * float(np.clip((v - a) / (b - a), 0, 1))


def natural(session: E.Session, st: dict | None = None) -> Recipe:
    st = st or stats(session)
    m = st["mean"]
    night = st["p50"] < 22 and st["dark"] > 25
    s: dict[str, float] = {}
    lo, hi = (8, 24) if night else (36, 63)  # measured on 12 of his exports: night 8 to 21, day 37 to 62
    if m < lo:
        s["exposure"] = min(0.5, 0.05 * (lo - m))
    elif m > hi:
        s["exposure"] = max(-0.65, -0.05 * (m - hi))
    s["highlights"] = -_lerp(st["light"], 0, 18, 25, 80)
    s["shadows"] = _lerp(st["dark"], 2, 30, 15, 45) if not night else _lerp(st["dark"], 25, 80, 25, 8)
    s["whites"] = _lerp(st["p99"], 80, 99, 33, 8)  # room left under white: use it
    s["blacks"] = -_lerp(st["p1"], 0, 14, 10, 40)  # nothing is black yet: anchor it
    s["contrast"] = 5
    s["vibrance"] = 13
    s["dehaze"] = _lerp(st["p1"], 4, 18, 4, 18) if not night else 4
    if session.photo.scene:
        iso = max(session.photo.iso, 100)
        s["nr_luma"] = float(np.interp(np.log2(iso / 100), [0, 2, 4, 6, 8], [0, 12, 35, 55, 70]))
        s["nr_color"] = 60 if iso < 1600 else 80
        s["sharpen_mask"] = float(np.interp(np.log2(iso / 100), [0, 4, 6], [20, 45, 70]))
    else:  # a phone has already denoised, sharpened and lifted: do much less
        s = {k: v * 0.45 for k, v in s.items()} | {"sharpen": 0, "nr_color": 0}
    return Recipe(sliders={k: round(v, 2) if k == "exposure" else round(v) for k, v in s.items()})


def keep_locked(new: Recipe, old: Recipe | None) -> Recipe:
    """What a person set stays: their sliders, curves, mixer, grade, masks, framing."""
    if old is None:
        return new
    d, o = new.model_dump(), old.model_dump()
    for k in ("masks", "lens", "locked", "note", "source"):
        d[k] = o[k]
    for k in ("angle", "vertical", "horizontal"):  # framing is never automatic
        if k in o["sliders"]:
            d["sliders"][k] = o["sliders"][k]
    for key in old.locked:
        p = key.split(".")
        if p[0] in SLIDERS:
            d["sliders"][p[0]] = old.get(p[0])
        elif p[0] in ("mixer", "grade") and len(p) == 3 and p[1] in o[p[0]]:
            d[p[0]].setdefault(p[1], dict(o[p[0]][p[1]]))[p[2]] = o[p[0]][p[1]][p[2]]
        elif p[0] in d and p[0] != "mask":
            d[p[0]] = o[p[0]]
    return Recipe(**d)


def ease(session: E.Session, r: Recipe, rounds: int = 5) -> tuple[Recipe, list[str]]:
    """Pull back whatever causes damage until `check` is clean. Says what it did. Locked settings are not touched."""
    said = []
    for _ in range(rounds):
        found, _m = C.check(session, r)
        todo = [f for f in found if f.pull and f.pull not in r.locked]
        if not todo:
            said += [f"left as is: {f.line()}" for f in found]
            break
        for key in dict.fromkeys(f.pull for f in todo):
            if key in SLIDERS:
                v = r.get(key) * 0.6
                step = 2 if key == "exposure" else 0
                v = round(v, step) if abs(v) > (0.04 if key == "exposure" else 2) else 0
                said.append(f"{key} {r.get(key):g} to {v:g}, because of {', '.join(f.what for f in todo if f.pull == key)}")
                r = put(r, {key: v}, force=True)
            else:
                d = r.model_dump()
                d[key] = {k: {**w, "sat": w["sat"] * 0.6} for k, w in d[key].items()} if key in ("mixer", "grade") else []
                r = Recipe(**d)
                said.append(f"{key} eased")
    return r, said


def make(session: E.Session, style: str = "natural", old: Recipe | None = None, safe: bool = True) -> tuple[Recipe, list[str]]:
    if style not in STYLES:
        raise ValueError(f"no starting point called {style!r}; have {', '.join(STYLES)}")
    r = put(natural(session), dict(STYLES[style][1]))
    r = keep_locked(r, old)
    return ease(session, r) if safe else (r, [])
