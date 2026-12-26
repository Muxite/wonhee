"""Dotted title that fills its box (AUT-498): a line of text drawn as dots whose ink touches the box on the side
that limits it (height or width), with identical dots across the word.

Why it exists: the first dot-matrix title picked an integer dot size (`box // rows`), so it stopped up to a whole
dot short of the box (about 17 % on the hackathon posters). Here the lit dots are laid out on a grid of float
pitch `p` and integer dot diameter `d`; `p` is solved from the box so the first and last dot centres land exactly
at the box edge. Dot centres are then rounded to whole pixels, so every dot is the same stamp and neighbour
spacing differs by at most 1 px. Engine only: no DB, no files except an optional font-free 5x7 bitmap (dotkit)."""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageColor

from wonhee.art import dotkit as DK

# accent marks sit on two extra rows above the 7-row glyph (one mark row, one blank row)
_MARKS = {
    "\u0301": "..#..|.#...",  # acute
    "\u0300": "..#..|...#.",  # grave
    "\u0302": "..#..|.#.#.",  # circumflex
    "\u0308": ".#.#.|.....",  # diaeresis
    "\u0303": ".#.#.|#.#..",  # tilde
    "\u030a": "..#..|.#.#.",  # ring
    "\u030c": ".#.#.|..#..",  # caron
}
_MARK_ROWS = 2


def _mark_bits(spec: str) -> np.ndarray:
    top, nxt = spec.split("|")
    return np.array([[c == "#" for c in top], [c == "#" for c in nxt]], bool)


def _glyph(ch: str) -> np.ndarray:
    """One character as a (7 or 9) x 5 bool matrix; accents (NFD marks) stack above the base letter."""
    base = unicodedata.normalize("NFD", ch)
    letter, marks = base[0], [m for m in base[1:] if m in _MARKS]
    g = DK.FONT_5X7.get(letter) if letter in DK.FONT_5X7 else DK.FONT_5X7.get(letter.upper(), DK.FONT_5X7[" "])
    if not marks:
        return g
    # the marks use the 2 rows above; they replace the glyph's own top row when that row is empty (lower dots)
    m = _mark_bits(_MARKS[marks[0]])
    return np.concatenate([m, np.zeros((1, 5), bool), g], 0)[:, :]


def dot_matrix(text: str, *, letter_spacing: int = 1, word_gap: int = 3) -> np.ndarray:
    """The text as a bool matrix cropped to its lit dots. `letter_spacing` = blank columns between letters,
    `word_gap` = blank columns for a space. Accented letters add rows above the whole line."""
    if letter_spacing < 0 or word_gap < 0:
        raise ValueError("letter_spacing and word_gap must be >= 0")
    glyphs = [_glyph(c) if c != " " else None for c in " ".join(text.split()) if c != "\n"]
    rows = max([g.shape[0] for g in glyphs if g is not None] or [7])
    cols: list[np.ndarray] = []
    prev_gap = False
    for g in glyphs:
        if g is None:
            cols.append(np.zeros((rows, word_gap), bool))
            prev_gap = True
            continue
        if cols and not prev_gap:
            cols.append(np.zeros((rows, letter_spacing), bool))
        pad = rows - g.shape[0]
        cols.append(np.concatenate([np.zeros((pad, g.shape[1]), bool), g], 0))
        prev_gap = False
    if not cols:
        return np.zeros((0, 0), bool)
    m = np.concatenate(cols, 1)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros((0, 0), bool)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


@dataclass(frozen=True)
class DotTitle:
    image: Image.Image  # RGBA, exactly the box size
    ink: tuple[int, int, int, int]  # x0, y0, x1, y1 of the lit dots inside the box
    diameter: int  # px, the same for every dot
    pitch: float  # px between dot centres (float; centres are rounded to whole px)
    rows: int
    cols: int
    limit: str  # "height" | "width": the side that touched the box

    @property
    def ink_size(self) -> tuple[int, int]:
        return self.ink[2] - self.ink[0], self.ink[3] - self.ink[1]


def _stamp(d: int, shape: str) -> np.ndarray:
    """Dot alpha 0..1, d x d, antialiased with 8x supersampling; the same array is pasted for every dot."""
    if shape == "square":
        return np.ones((d, d), np.float32)
    S = 8
    n = d * S
    yy, xx = np.mgrid[0:n, 0:n]
    r = n / 2
    inside = ((xx + 0.5 - r) ** 2 + (yy + 0.5 - r) ** 2) <= r * r
    return inside.reshape(d, S, d, S).mean((1, 3)).astype(np.float32)


def solve(rows: int, cols: int, box_w: int, box_h: int, dot: float) -> tuple[float, int, str]:
    """Pitch, integer dot diameter and the limiting side. Ink extent is (n - 1) * pitch + diameter on each axis."""
    if rows == 1 and cols == 1:
        d = max(1, min(box_w, box_h))
        return float(d), d, "height" if box_h <= box_w else "width"
    p = min(box_h / (max(rows - 1, 0) + dot) if rows > 1 else math.inf,
            box_w / (max(cols - 1, 0) + dot) if cols > 1 else math.inf)
    if not math.isfinite(p):  # one row or one column: the other axis sets it
        p = min(box_h, box_w) / dot if rows == 1 else min(box_w, box_h) / dot
    d = max(1, round(dot * p))
    while True:
        ph = (box_h - d) / (rows - 1) if rows > 1 else math.inf
        pw = (box_w - d) / (cols - 1) if cols > 1 else math.inf
        # rounded centres step by floor(pitch) or ceil(pitch): keep a 1 px gap at the short step so dots never merge
        if dot >= 1 or d == 1 or min(ph, pw) >= d + 1 or not math.isfinite(min(ph, pw)):
            break
        d -= 1
    if rows == 1:  # a single row of dots: height limits only through the dot itself
        d = min(d, box_h)
        pw = (box_w - d) / (cols - 1) if cols > 1 else math.inf
    if cols == 1:
        d = min(d, box_w)
        ph = (box_h - d) / (rows - 1) if rows > 1 else math.inf
    pitch = min(ph, pw)
    if not math.isfinite(pitch):
        pitch = float(d)
    return pitch, d, "height" if ph <= pw else "width"


def render_dot_title(text: str, box: tuple[int, int], *, colour: str | tuple = "#ffffff", dot: float = 0.8,
                     letter_spacing: int = 1, word_gap: int = 3, align: str = "center", shape: str = "round"
                     ) -> DotTitle:
    """Draw `text` as dots filling `box` = (w, h) px. `dot` = diameter / pitch (0.2..1), `shape` round | square.
    The ink touches the box on its limiting side (exact to the pixel) and sits inside it on the other, placed by
    `align` (left | center | right). Empty text gives a blank image."""
    bw, bh = int(box[0]), int(box[1])
    if bw < 1 or bh < 1:
        raise ValueError("box must be at least 1x1 px")
    if not 0.2 <= dot <= 1.0:
        raise ValueError("dot must be between 0.2 and 1.0 (diameter as a fraction of the pitch)")
    if shape not in ("round", "square"):
        raise ValueError("shape must be round or square")
    bits = dot_matrix(text, letter_spacing=letter_spacing, word_gap=word_gap)
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    if bits.size == 0:
        return DotTitle(img, (0, 0, 0, 0), 0, 0.0, 0, 0, "height")
    rows, cols = bits.shape
    pitch, d, limit = solve(rows, cols, bw, bh, dot)
    ink_w = int(round((cols - 1) * pitch)) + d
    ink_h = int(round((rows - 1) * pitch)) + d
    ox = {"left": 0, "center": (bw - ink_w) // 2, "right": bw - ink_w}[align]
    oy = (bh - ink_h) // 2
    rgb = tuple(colour[:3]) if isinstance(colour, (tuple, list)) else ImageColor.getrgb(colour)[:3]
    alpha = np.zeros((bh, bw), np.float32)
    stamp = _stamp(d, shape)
    for r, c in zip(*np.nonzero(bits)):
        x = ox + int(math.floor(c * pitch + 0.5 + 1e-9))
        y = oy + int(math.floor(r * pitch + 0.5 + 1e-9))
        x, y = min(x, ox + ink_w - d), min(y, oy + ink_h - d)
        alpha[y:y + d, x:x + d] = np.maximum(alpha[y:y + d, x:x + d], stamp)
    out = np.zeros((bh, bw, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = np.round(alpha * 255).astype(np.uint8)
    img = Image.fromarray(out, "RGBA")
    ys, xs = np.nonzero(out[..., 3] > 0)
    ink = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return DotTitle(img, ink, d, pitch, rows, cols, limit)
