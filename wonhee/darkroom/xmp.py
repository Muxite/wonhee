"""Lightroom's settings in and out, so an edit can start in either program and finish in the other.

Reads a sidecar (`DSC1.xmp`), or the settings Lightroom writes inside an exported PNG, JPEG, TIFF or DNG. What has no
twin here is listed, never dropped silently. White balance: Lightroom stores a temperature in kelvin, this stores a
move from the camera's own balance, so a custom one needs the photo (`as_shot`).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from wonhee.darkroom.recipe import COLOURS, SLIDERS, Mask, Mix, Recipe, Stroke, Wheel

CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
MIRED_AT_100, TINT_AT_100 = 90.0, 100.0  # our temp 100 = 90 mired; Lightroom's tint uses the same scale as ours
# the sliders inside a mask: Lightroom's name, ours, and what 1.0 means there
LOCAL = {"LocalExposure2012": ("exposure", 4), "LocalContrast2012": ("contrast", 100),
         "LocalHighlights2012": ("highlights", 100), "LocalShadows2012": ("shadows", 100),
         "LocalWhites2012": ("whites", 100), "LocalBlacks2012": ("blacks", 100), "LocalClarity2012": ("clarity", 100),
         "LocalDehaze": ("dehaze", 100), "LocalTexture": ("texture", 100), "LocalSaturation": ("saturation", 100),
         "LocalTemperature": ("temp", 100), "LocalTint": ("tint", 100), "LocalHue": ("hue", 100)}
_NEUTRAL_POINTS = [(0.0, 0.0), (1.0, 1.0)]


def packet(path: Path) -> str:
    """The XMP text of a sidecar, or the one embedded in a picture ('' when there is none)."""
    if path.suffix.lower() == ".xmp":
        return path.read_text(encoding="utf-8", errors="replace")
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":  # may be compressed, so ask Pillow
        from PIL import Image
        with Image.open(path) as im:
            return str(im.info.get("XML:com.adobe.xmp", ""))
    a = data.find(b"<x:xmpmeta")
    b = data.find(b"</x:xmpmeta>", a)
    return data[a:b + 12].decode("utf-8", "replace") if 0 <= a < b else ""


def sidecar(photo: Path) -> Path | None:
    return next((p for p in (photo.with_suffix(".xmp"), photo.with_suffix(".XMP"), Path(f"{photo}.xmp")) if p.is_file()), None)


def _values(text: str) -> tuple[dict[str, str], ET.Element]:
    root = ET.fromstring(text[text.index("<x:xmpmeta"):])
    out: dict[str, str] = {}
    el = None
    for d in root.iter(f"{RDF}Description"):
        have = {k[len(CRS):]: v for k, v in d.attrib.items() if k.startswith(CRS)}
        have |= {c.tag[len(CRS):]: c.text.strip() for c in d if c.tag.startswith(CRS) and c.text and c.text.strip()}
        if "Exposure2012" in have or "ProcessVersion" in have or "HasSettings" in have:
            out, el = have, d
            break  # the first one is the photo; later ones are presets and looks inside it
    if el is None:
        raise ValueError("no Lightroom develop settings in this file")
    return out, el


def _num(v: str | None) -> float:
    try:
        return float(v) if v is not None else 0.0
    except ValueError:
        return 0.0


def _curve(el: ET.Element, name: str) -> list[tuple[float, float]]:
    node = el.find(f"{CRS}{name}")
    if node is None:
        return []
    pts = [tuple(float(x) / 255 for x in (li.text or "").split(",")) for li in node.iter(f"{RDF}li")]
    pts = [p for p in pts if len(p) == 2]
    return [] if len(pts) < 2 or pts == _NEUTRAL_POINTS else pts


def _mask(c: ET.Element, taken: set[str], missed: list[str]) -> list[Mask]:
    at = {k[len(CRS):]: v for k, v in c.attrib.items() if k.startswith(CRS)}
    name = re.sub(r"[^A-Za-z0-9 _-]", "", at.get("CorrectionName", "")).strip()[:32] or "mask"
    while name in taken:
        name += " b"
    adj = {}
    for k, (ours, full) in LOCAL.items():
        v = _num(at.get(k)) * full
        if v:
            s = SLIDERS[ours]
            adj[ours] = round(min(max(v, s.lo), s.hi), 3)
    parts = [{k[len(CRS):]: v for k, v in li.attrib.items() if k.startswith(CRS)} | {"_el": li}
             for li in c.iter(f"{RDF}li") if li.get(f"{CRS}What", "").startswith("Mask/")]
    if not adj or not parts:
        return []
    if len(parts) > 1 and {p["What"] for p in parts} != {"Mask/Paint"}:
        missed.append(f"mask {name!r}: {len(parts)} combined shapes, only the first is kept")
    p = parts[0]
    kw: dict[str, Any] = {"name": name, "adj": adj, "on": at.get("CorrectionActive", "true").lower() == "true",
                          "invert": p.get("MaskInverted", "false").lower() == "true",
                          "amount": min(200.0, 100 * _num(at.get("CorrectionAmount", "1")))}
    what = p["What"]
    if what == "Mask/Image":
        kind = {"0": "subject", "1": "subject", "2": "sky"}.get(p.get("MaskSubType", ""))
        if not kind:
            missed.append(f"mask {name!r}: a kind of AI mask this does not know")
            return []
        kw["kind"] = kind
    elif what == "Mask/Gradient":
        kw |= {"kind": "linear", "a": (_num(p.get("FullX")), _num(p.get("FullY"))),
               "b": (_num(p.get("ZeroX")), _num(p.get("ZeroY")))}
    elif what in ("Mask/CircularGradient", "Mask/Ellipse") and "Left" in p:
        x0, x1, y0, y1 = (_num(p.get(k)) for k in ("Left", "Right", "Top", "Bottom"))
        kw |= {"kind": "radial", "a": ((x0 + x1) / 2, (y0 + y1) / 2), "b": (abs(x1 - x0) / 2, abs(y1 - y0) / 2),
               "feather": min(100.0, max(0.0, _num(p.get("Feather", "50"))))}
        if _num(p.get("Angle")):
            missed.append(f"mask {name!r}: its oval is turned, here it is upright")
    elif what == "Mask/Paint":
        strokes = []
        for q in parts:
            pts = [tuple(float(v) for v in m[1:].split()) for li in q["_el"].iter(f"{RDF}li")
                   for m in [(li.text or "").strip()] if m.startswith("d ")]
            r = _num(q.get("Radius")) or 0.03
            if pts:
                strokes.append(Stroke(pts=pts, r=min(max(r, 0.001), 0.5), erase=_num(q.get("MaskValue", "1")) == 0))
        if not strokes:
            missed.append(f"mask {name!r}: an empty brush")
            return []
        kw |= {"kind": "brush", "strokes": strokes}
    else:
        missed.append(f"mask {name!r}: {what.removeprefix('Mask/')} masks do not carry over")
        return []
    taken.add(name)
    return [Mask(**kw)]


def read(path: Path, as_shot: tuple[float, float] | None = None) -> tuple[Recipe, dict | None, list[str]]:
    """(edit, crop, what did not carry over). crop: {box: (left, top, right, bottom) 0..1, angle} or None."""
    text = packet(Path(path))
    if not text:
        raise ValueError(f"{Path(path).name} holds no Lightroom settings")
    v, el = _values(text)
    missed: list[str] = []
    s = {k: min(max(_num(v[sl.crs]), sl.lo), sl.hi) for k, sl in SLIDERS.items() if sl.crs and sl.crs in v}
    if v.get("WhiteBalance", "As Shot") != "As Shot" and "Temperature" in v:
        if as_shot:
            s["temp"] = min(max(100 * (1e6 / as_shot[0] - 1e6 / _num(v["Temperature"])) / MIRED_AT_100, -100), 100)
            s["tint"] = min(max(100 * (_num(v.get("Tint")) - as_shot[1]) / TINT_AT_100, -100), 100)
        else:
            missed.append(f"white balance {v['Temperature']} K: the camera's own balance is not known")
    mixer = {}
    for c in COLOURS:
        m = Mix(**{k: _num(v.get(f"{n}Adjustment{c.title()}"))
                   for k, n in (("hue", "Hue"), ("sat", "Saturation"), ("lum", "Luminance"))})
        if m != Mix():
            mixer[c] = m
    wheels = {"shadows": ("SplitToningShadowHue", "SplitToningShadowSaturation", "ColorGradeShadowLum"),
              "midtones": ("ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum"),
              "highlights": ("SplitToningHighlightHue", "SplitToningHighlightSaturation", "ColorGradeHighlightLum"),
              "global": ("ColorGradeGlobalHue", "ColorGradeGlobalSat", "ColorGradeGlobalLum")}
    grade = {z: Wheel(hue=_num(v.get(h)), sat=_num(v.get(sa)), lum=_num(v.get(lu))) for z, (h, sa, lu) in wheels.items()
             if _num(v.get(sa)) or _num(v.get(lu))}
    masks: list[Mask] = []
    seq = el.find(f"{CRS}MaskGroupBasedCorrections")
    if seq is not None:
        for c in seq.iter(f"{RDF}Description"):
            if c.get(f"{CRS}What") == "Correction":
                masks += _mask(c, {m.name for m in masks}, missed)
    look = el.find(f"{CRS}Look/{RDF}Description")
    look_name = look.get(f"{CRS}Name") if look is not None else ""
    if look_name and look_name not in ("Adobe Color", "Adobe Standard"):
        missed.append(f"profile {look_name!r}")
    if "Name=\"Enhance\"" in text:
        missed.append("Lightroom's AI Denoise: noise sliders are left as they were, raise nr_luma if needed")
    r = Recipe(sliders=s, mixer=mixer, grade=grade, masks=masks, mono=v.get("ConvertToGrayscale") == "True",
               lens=v.get("LensProfileEnable") == "1", curve=_curve(el, "ToneCurvePV2012"),
               curve_r=_curve(el, "ToneCurvePV2012Red"), curve_g=_curve(el, "ToneCurvePV2012Green"),
               curve_b=_curve(el, "ToneCurvePV2012Blue"))
    crop = None
    if v.get("HasCrop") == "True":
        box = tuple(_num(v.get(f"Crop{k}", d)) for k, d in (("Left", "0"), ("Top", "0"), ("Right", "1"), ("Bottom", "1")))
        if box != (0, 0, 1, 1) or _num(v.get("CropAngle")):
            crop = {"box": box, "angle": _num(v.get("CropAngle"))}
    return r, crop, missed


def write(r: Recipe, as_shot: tuple[float, float] | None = None) -> tuple[str, list[str]]:
    """(sidecar text, what could not be written). Save it as `<photo>.xmp` beside a COPY of the photo."""
    from xml.sax.saxutils import quoteattr
    missed: list[str] = []
    at: dict[str, str] = {"Version": "15.4", "ProcessVersion": "15.4", "HasSettings": "True"}
    for k, s in SLIDERS.items():
        v = r.get(k)
        if s.crs:
            at[s.crs] = f"{v:+.2f}" if k in ("exposure", "sharpen_radius") else f"{round(v):+d}" if v and s.lo < 0 else f"{round(v)}"
        elif v != s.default and k not in ("temp", "tint"):
            missed.append(k)
    if r.get("temp") or r.get("tint"):
        if as_shot:
            k = 1e6 / (1e6 / as_shot[0] - r.get("temp") * MIRED_AT_100 / 100)
            at |= {"WhiteBalance": "Custom", "Temperature": f"{round(min(max(k, 2000), 50000))}",
                   "Tint": f"{round(as_shot[1] + r.get('tint') * TINT_AT_100 / 100):+d}"}
        else:
            missed.append("temp and tint (the camera's own balance is not known)")
    else:
        at["WhiteBalance"] = "As Shot"
    for c, m in r.mixer.items():
        for n, v in (("Hue", m.hue), ("Saturation", m.sat), ("Luminance", m.lum)):
            at[f"{n}Adjustment{c.title()}"] = f"{round(v):+d}" if v else "0"
    names = {"shadows": ("SplitToningShadowHue", "SplitToningShadowSaturation", "ColorGradeShadowLum"),
             "midtones": ("ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum"),
             "highlights": ("SplitToningHighlightHue", "SplitToningHighlightSaturation", "ColorGradeHighlightLum"),
             "global": ("ColorGradeGlobalHue", "ColorGradeGlobalSat", "ColorGradeGlobalLum")}
    for z, w in r.grade.items():
        at |= {n: f"{round(v)}" for n, v in zip(names[z], (w.hue, w.sat, w.lum))}
    at["LensProfileEnable"] = "1" if r.lens else "0"
    if r.mono:
        at["ConvertToGrayscale"] = "True"
    if r.filter:
        missed.append(f"filter {r.filter}")
    missed += [f"mask {m.name!r}" for m in r.masks if m.on and m.adj]  # Lightroom must find its own sky or subject
    curves = ""
    for n, pts in (("", r.curve), ("Red", r.curve_r), ("Green", r.curve_g), ("Blue", r.curve_b)):
        if pts:
            if not n:
                at["ToneCurveName2012"] = "Custom"
            li = "".join(f"<rdf:li>{round(x * 255)}, {round(y * 255)}</rdf:li>" for x, y in pts)
            curves += f"   <crs:ToneCurvePV2012{n}><rdf:Seq>{li}</rdf:Seq></crs:ToneCurvePV2012{n}>\n"
    attrs = "\n".join(f"    crs:{k}={quoteattr(v)}" for k, v in at.items())
    return (f'<x:xmpmeta xmlns:x="adobe:ns:meta/">\n <rdf:RDF xmlns:rdf="{RDF[1:-1]}">\n  <rdf:Description rdf:about=""\n'
            f'    xmlns:crs="{CRS[1:-1]}"\n{attrs}>\n{curves}  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n'), missed
