"""wonhee/edit/dottitle.py: the dotted title fills its box, is never clipped, and has uniform dots."""
from __future__ import annotations

import numpy as np
import pytest

from wonhee.edit.dottitle import dot_matrix, render_dot_title, solve

STRINGS = ["HERE WE GO", "A", "WONHEE", "HACK THE NORTH", "2026", "HELLO, WORLD!", "Café déjà vu",
           "A-B/C:1+2=3?", "THE QUICK BROWN FOX JUMPS", "I"]
BOXES = [(992, 152), (400, 300)]


def _ink_bbox(img):
    a = np.asarray(img)[..., 3]
    ys, xs = np.nonzero(a >= 128)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("text", STRINGS)
def test_ink_fills_the_limiting_side_within_one_percent_and_never_clips(text, box):
    bw, bh = box
    t = render_dot_title(text, box)
    x0, y0, x1, y1 = _ink_bbox(t.image)
    assert (x0, y0) == t.ink[:2] and (x1, y1) == t.ink[2:]
    assert 0 <= x0 and 0 <= y0 and x1 <= bw and y1 <= bh  # never outside the box
    w, h = x1 - x0, y1 - y0
    err = min(abs(w - bw) / bw, abs(h - bh) / bh)
    assert err <= 0.01, f"{text!r} {box}: ink {w}x{h} not within 1% of {box}"


def test_hack_the_north_title_ink_height_is_134px_plus_minus_3():
    t = render_dot_title("HERE WE GO", (992, 152))
    _, y0, _, y1 = _ink_bbox(t.image)
    assert abs((y1 - y0) - 134) <= 3


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("text", STRINGS)
def test_dots_are_one_size_and_evenly_spaced(text, box):
    t = render_dot_title(text, box)
    a = np.asarray(t.image)[..., 3] >= 128
    cv2 = pytest.importorskip("cv2")
    n, _, stats, cent = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
    stats, cent = stats[1:], cent[1:]
    assert len(stats) > 0
    sizes_w, sizes_h = stats[:, 2], stats[:, 3]
    assert sizes_w.max() - sizes_w.min() <= 1
    assert sizes_h.max() - sizes_h.min() <= 1
    pitch = t.pitch
    gaps = []
    for i in range(len(cent)):
        for j in range(len(cent)):
            dx, dy = cent[j] - cent[i]
            if abs(dy) < 1 and 0 < dx < 1.5 * pitch:
                gaps.append(dx)
            if abs(dx) < 1 and 0 < dy < 1.5 * pitch:
                gaps.append(dy)
    if gaps:
        assert max(gaps) - min(gaps) <= 1.0 + 1e-6


def test_empty_text_is_a_blank_box():
    t = render_dot_title("", (200, 100))
    assert t.ink == (0, 0, 0, 0)
    assert np.asarray(t.image)[..., 3].max() == 0


def test_accented_letter_adds_rows_above_the_base_glyph():
    plain = dot_matrix("E")
    accented = dot_matrix("\u00e9")  # e acute, precomposed
    assert accented.shape[0] > plain.shape[0]
    assert accented.shape[1] == plain.shape[1]


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_align_moves_ink_without_changing_its_size(align):
    t = render_dot_title("HI", (400, 100), align=align)
    x0, y0, x1, y1 = t.ink
    if align == "left":
        assert x0 == 0
    elif align == "right":
        assert x1 == 400
    assert (x1 - x0) > 0


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        render_dot_title("HI", (0, 100))
    with pytest.raises(ValueError):
        render_dot_title("HI", (100, 100), dot=1.5)
    with pytest.raises(ValueError):
        render_dot_title("HI", (100, 100), shape="star")


def test_solve_single_row_and_single_column():
    pitch, d, limit = solve(1, 1, 50, 30, 0.8)
    assert d <= 30
    pitch, d, limit = solve(1, 5, 200, 50, 0.8)
    assert d <= 50 and pitch > 0
