"""Instagram-style caption previews and the caption slot: where native text goes, in which style and mode.

Why this exists: captions that did not look like Instagram cost about 9 correction rounds in Nov 2026, and the owner
types captions in the Instagram app anyway (real font, real label). So the default output is a *slot* (the words, the
style, the label mode chosen for the background, and a box kept clear in the frame) plus a close-enough preview so a
draft reads like the post. Burn-in through the same renderer is for text native captions cannot do cheaply (text that
changes every beat). Design: docs/specs/2026-11-29-reel-engine-redesign.md › 3.4.

Measured 2026-11-29 from the owner's Reels-editor screenshots (Samsung, default size, 1080-wide video): Classic cap
53 px, pitch 90; Modern cap 36 px, pitch 55; label side padding ~26 px, top ~30 px, corner radius ~17 px for both.
The label is ONE merged outline: per-line rounded rectangles that touch, with concave fillets where widths step.
Fonts are open lookalikes (Classic: Inter 800, ~4% off on 9 row widths; Modern: Oswald 400, ~6% off).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
Mode = Literal["plain_white", "plain_black", "label_white", "label_black", "outline"]
MODES: tuple[str, ...] = ("plain_white", "plain_black", "label_white", "label_black", "outline")


@dataclass(frozen=True)
class IGStyle:
    name: str
    font: str
    weight: float
    cap: int  # cap height in px on a 1080-wide frame at Instagram's default size
    pitch: int  # baseline-to-baseline
    pad_x: int = 26
    pad_top: int = 30
    radius: int = 17
    max_width: float = 0.80  # wrap width as a fraction of the frame width (measured on the P2 sample, approximate)


STYLES: dict[str, IGStyle] = {
    "classic": IGStyle("classic", "Inter-VF.ttf", 800, cap=53, pitch=90),
    "modern": IGStyle("modern", "Oswald-VF.ttf", 400, cap=36, pitch=55, pad_top=32, max_width=0.74),
}


def _weighted(path: Path, px: int, weight: float) -> ImageFont.FreeTypeFont:
    """Load a variable font at `weight` on its Weight axis, leaving other axes (Inter's optical size) at default."""
    f = ImageFont.truetype(str(path), px)
    axes = f.get_variation_axes()
    f.set_variation_by_axes([weight if a["name"] in (b"Weight", "Weight") else a["default"] for a in axes])
    return f


@lru_cache(maxsize=32)
def _font(style: str, scale: float = 1.0) -> ImageFont.FreeTypeFont:
    st = STYLES[style]
    top = -_weighted(FONTS / st.font, 200, st.weight).getbbox("H", anchor="ls")[1]
    return _weighted(FONTS / st.font, max(4, round(200 * st.cap * scale / top)), st.weight)


def wrap(text: str, style: str, width: int = 1080, scale: float = 1.0, limit_px: float | None = None) -> list[str]:
    """Greedy word wrap at the style's width (or `limit_px` of text), keeping explicit line breaks (how Instagram wraps
    a text box)."""
    f = _font(style, width / 1080 * scale)
    limit = limit_px or STYLES[style].max_width * width
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            trial = f"{cur} {w}".strip()
            if cur and f.getlength(trial) > limit:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        lines.append(cur)
    return lines


def _label_mask(boxes: list[tuple[int, int, int, int]], size: tuple[int, int], r: int) -> np.ndarray:
    """One merged label: union of touching line boxes; closing rounds the inner steps (concave fillets), opening the
    outer corners. Drawn at 2x and reduced for a smooth edge."""
    import cv2

    k = 2
    W, H = size[0] * k, size[1] * k
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0 * k:y1 * k, x0 * k:x1 * k] = 255
    if r > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r * k + 1, 2 * r * k + 1))
        pad = 2 * r * k + 2
        m = np.pad(m, pad)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        m = m[pad:-pad, pad:-pad]
    return np.asarray(Image.fromarray(m).resize(size, Image.LANCZOS))


@dataclass
class Block:
    image: Image.Image  # RGBA, tight around the label (or text + outline)
    lines: list[str]
    style: str
    mode: str


def render(text: str, style: str = "classic", mode: str = "label_white", width: int = 1080,
           scale: float = 1.0, align: str = "center", limit_px: float | None = None) -> Block:
    """The caption block as an RGBA image, sized for a frame `width` px wide (scale 1 = Instagram's default size)."""
    st = STYLES[style]
    s = width / 1080 * scale
    f = _font(style, width / 1080 * scale)
    lines = wrap(text, style, width, scale, limit_px)
    pitch, pad_x, pad_top, r = round(st.pitch * s), round(st.pad_x * s), round(st.pad_top * s), round(st.radius * s)
    asc = -f.getbbox("H", anchor="ls")[1]  # baseline to cap top, positive
    widths = [f.getlength(ln) if ln else 0 for ln in lines]
    bw = int(max(widths + [1]) + 2 * pad_x + 4)
    desc = round(0.28 * st.cap * s)
    bh = int(pad_top + asc + (len(lines) - 1) * pitch + desc + pad_top * 0.7)
    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    base0 = pad_top + asc
    xs = [(bw - w) / 2 if align == "center" else pad_x for w in widths]
    if mode.startswith("label"):
        # Line boxes touch at the midpoint between neighbouring lines' ink centres; the measured padding applies only
        # at the block's top and bottom (Modern's pitch is smaller than cap + padding, so per-line padding would overlap).
        boxes = []
        n = len(lines)
        for i, (x, w) in enumerate(zip(xs, widths)):
            if not w:
                continue
            base = base0 + i * pitch
            top = 0 if i == 0 else round(base - pitch / 2 - (asc - desc) / 2)
            bot = bh if i == n - 1 else round(base + pitch / 2 - (asc - desc) / 2)
            boxes.append((int(x - pad_x), top, int(x + w + pad_x), bot))
        alpha = _label_mask(boxes, (bw, bh), r)
        fill = (255, 255, 255) if mode == "label_white" else (0, 0, 0)
        canvas.paste(Image.new("RGBA", (bw, bh), fill + (255,)), (0, 0), Image.fromarray(alpha))
    ink = {"label_white": (0, 0, 0), "label_black": (255, 255, 255), "plain_black": (0, 0, 0)}.get(mode, (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    stroke = max(2, round(0.09 * st.cap * s)) if mode == "outline" else 0
    for i, (x, ln) in enumerate(zip(xs, lines)):
        d.text((x, base0 + i * pitch), ln, font=f, fill=ink + (255,), anchor="ls",
               stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    return Block(canvas, lines, style, mode)


def choose_mode(region: np.ndarray) -> tuple[str, dict]:
    """Pick the label mode for the background behind the slot (RGB array), from its brightness and busyness.

    Plain text reads on a calm background; a busy one needs a label. Thresholds are first guesses, named so they can
    be tuned against posts that read well.
    """
    g = region.astype(np.float32).mean(axis=2) if region.ndim == 3 else region.astype(np.float32)
    mean = float(g.mean())
    busy = edge_density(g)
    facts = {"luma": round(mean, 1), "busy": round(busy, 3)}
    if busy > BUSY:
        return ("label_white" if mean < 200 else "label_black"), facts
    if mean >= 150:
        return "plain_black", facts
    if mean <= 105:
        return "plain_white", facts
    return "label_white", facts


BUSY = 0.06  # share of edge pixels above which plain text stops reading. First guess, 2026-11-29: a chain-link fence
# behind a hoodie (the lcs-snap clip) must count as busy; a plain wall (wakeup) must not.


def edge_density(gray: np.ndarray, thr: float = 24.0) -> float:
    """Share of pixels on a strong edge: a better 'busy' than mean gradient, which a few hard edges dominate."""
    gy, gx = np.gradient(gray.astype(np.float32))
    return float((np.hypot(gx, gy) > thr).mean())


def choose_style(text: str) -> str:
    """Classic for a short punchy line, Modern for a long jargon wall (more words fit per line in the condensed cut)."""
    return "classic" if len(text) <= 60 and text.count("\n") <= 2 else "modern"


@dataclass
class Slot:
    text: str
    style: str
    mode: str
    lines: list[str]
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame px
    box_frac: tuple[float, float, float, float]
    frame: tuple[int, int]
    start: float
    end: float | None
    background: dict
    why: str
    scale: float = 1.0   # Instagram pinch size: 1 = as typed; under 1 = pinch the text smaller to this size

    def to_dict(self) -> dict:
        return asdict(self)


# Vertical places a native caption usually sits (fraction of frame height for the block's top). Inside the measured
# safe zone: header ends ~0.12, the caption/buttons start ~0.76 (DESIGN D17).
PLACES = {"top": 0.14, "upper": 0.24, "middle": 0.40, "lower": 0.56}


CROWDED = 0.3  # share of the slot over the subject above which no in-frame place is acceptable

# Small preference for where native captions usually sit, so near-ties go to the conventional spot.
BIAS = {"top": 0.0, "upper": 0.0, "middle": 0.05, "lower": 0.10}


def find_band(frames: list[np.ndarray], min_frac: float = 0.06) -> tuple[int, int] | None:
    """The tallest flat, still horizontal strip (a caption band a layout left empty), as (y0, y1) rows, or None.

    A row is flat when it barely varies across the width in every frame and does not change between frames; stacked
    layouts (screen, band, face) and meme frames have one, real footage almost never does."""
    h = frames[0].shape[0]
    g = np.stack([f.astype(np.float32).mean(axis=2) for f in frames])          # (n, h, w)
    flat = (g.std(axis=2).max(axis=0) < 6) & (np.ptp(g.mean(axis=2), axis=0) < 4)
    best, run0 = None, None
    for y in range(int(0.10 * h), int(0.76 * h) + 1):
        if y < int(0.76 * h) and flat[y]:
            run0 = y if run0 is None else run0
            continue
        if run0 is not None and (best is None or y - run0 > best[1] - best[0]):
            best = (run0, y)
        run0 = None
    # a plain background is not a band: it needs footage on both sides and to be at most a third of the frame
    return best if best and min_frac * h <= best[1] - best[0] <= 0.35 * h else None


def plan_slot(frames: list[np.ndarray], text: str, style: str | None = None, mode: str | None = None,
              at: str = "auto", start: float = 0.0, end: float | None = None,
              subject: list[np.ndarray] | None = None,
              faces: list[tuple[int, int, int, int]] | None = None) -> Slot:
    """Choose where the caption goes over these sample frames (RGB arrays, same size) and how it should look.

    Score per place (lower is better) = 3 x share of the block over the subject (person masks, 0..1, one per frame,
    optional) + edge density + 2 x motion under the block + a small bias toward the usual places. A caption over the
    subject's face is the first thing a viewer notices, so covering the subject costs the most.
    faces: face boxes (x0, y0, x1, y1, frame px) sampled across the caption's whole span; the worst moment counts
    (6 x the largest share of the block any face covers), so a face that passes through the slot for a second rules it
    out even if the stills missed it.
    """
    h, w = frames[0].shape[:2]
    style = style or choose_style(text)
    sizes = {}   # place -> (scale, block w, block h); only a band shrinks the text (a pinch) to fit inside it
    blk = render(text, style, "label_white", width=w)
    tops = {name: int(top * h) for name, top in PLACES.items()}
    for name in tops:
        sizes[name] = (1.0, *blk.image.size)
    band = find_band(frames)
    if band:   # an empty band the layout made for a caption: centre the block on it, pinch to fit, and prefer it
        room, sc = band[1] - band[0] - 8, 1.0
        bb = blk.image.size
        while bb[1] > room and sc > 0.6:
            sc = round(sc - 0.02, 2)
            bb = render(text, style, "label_white", width=w, scale=sc).image.size
        sizes["band"] = (sc, *bb)
        tops["band"] = max(0, (band[0] + band[1]) // 2 - bb[1] // 2)
    scores, parts = {}, {}
    for name, y0 in tops.items():
        _, bw, bh = sizes[name]
        x0 = max(0, (w - bw) // 2)
        if y0 + bh > 0.76 * h:
            continue
        g = [f[y0:y0 + bh, x0:x0 + bw].astype(np.float32).mean(axis=2) for f in frames]
        busy = float(np.mean([edge_density(x) for x in g]))
        motion = float(np.mean([np.abs(a - b).mean() for a, b in zip(g, g[1:])])) / 255 if len(g) > 1 else 0.0
        # a band is flat pixels, so nothing is under it; saliency masks bleed into empty bands next to a face
        cover = float(np.mean([m[y0:y0 + bh, x0:x0 + bw].mean() for m in subject])) if subject and name != "band" \
            else 0.0
        face = max((max(0, min(x0 + bw, fx1) - max(x0, fx0)) * max(0, min(y0 + bh, fy1) - max(y0, fy0)) / (bw * bh)
                    for fx0, fy0, fx1, fy1 in faces), default=0.0) if faces else 0.0
        parts[name] = {"subject": round(cover, 3), "face": round(face, 3), "busy": round(busy, 3),
                       "motion": round(motion, 3)}
        scores[name] = 3 * cover + 6 * face + busy + 2 * motion + BIAS.get(name, -0.1)
    if not scores:
        scores, parts = {"top": 0.0}, {"top": {}}
    place = at if at != "auto" and at in tops else min(scores, key=scores.get)
    y0 = tops[place]
    scale, bw, bh = sizes[place]
    x0 = max(0, (w - bw) // 2)
    region = np.concatenate([f[y0:y0 + bh, x0:x0 + bw] for f in frames], axis=0)
    chosen, facts = choose_mode(region)
    mode = mode or chosen
    facts.update(parts.get(place, {}))
    lines = render(text, style, mode, width=w, scale=scale).lines
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    crowded = (bool(subject) and parts.get(place, {}).get("subject", 0) > CROWDED) or parts.get(place, {}).get("face", 0) > 0.02
    why = (f"{place}: best of {', '.join(f'{k} {v:.2f}' for k, v in ranked)}"
           + ("" if subject else " (no subject mask: faces not avoided)") if at == "auto" else f"{place}: asked for")
    if scale < 1:
        why += f"; pinch the text to about {scale:.0%} of its typed size so it fits the band"
    if crowded:
        why += (f"; WARNING: no place is clear of the person (slot covers subject {parts[place]['subject']:.0%}, face "
                f"{parts[place].get('face', 0):.0%} at worst): shorten the caption's span, reframe the shot, or use a layout "
                "with a caption band (switch_cut / meme frame)")
    return Slot(text=text, style=style, mode=mode, lines=lines, box=(x0, y0, x0 + bw, y0 + bh),
                box_frac=(round(x0 / w, 4), round(y0 / h, 4), round((x0 + bw) / w, 4), round((y0 + bh) / h, 4)),
                frame=(w, h), start=start, end=end, background=facts, why=why, scale=scale)


def slot_picture(frame: np.ndarray, slot: Slot) -> Image.Image:
    """The frame with the preview drawn in the slot and a dashed box around it: what to recreate in the app."""
    im = Image.fromarray(frame).convert("RGBA")
    blk = render(slot.text, slot.style, slot.mode, width=slot.frame[0], scale=slot.scale)
    im.alpha_composite(blk.image, (slot.box[0], slot.box[1]))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = slot.box
    for x in range(x0 - 8, x1 + 8, 24):
        d.line([x, y0 - 8, min(x + 12, x1 + 8), y0 - 8], fill=(255, 60, 160, 255), width=3)
        d.line([x, y1 + 8, min(x + 12, x1 + 8), y1 + 8], fill=(255, 60, 160, 255), width=3)
    lab = ImageFont.truetype(str(FONTS / "Inter-VF.ttf"), max(14, slot.frame[0] // 45))
    d.text((x0, y1 + 16), f"{slot.style} · {slot.mode} · {slot.why.split(':')[0]}", font=lab,
           fill=(255, 60, 160, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return im.convert("RGB")
