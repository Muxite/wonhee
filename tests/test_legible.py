"""Caption contrast on rendered pixels (wonhee/analyze/legible.py)."""
import cv2
import numpy as np
import pytest

from wonhee.analyze import legible as L


def _cap(bg, color, stroke=None, box=None):
    img = bg.copy()
    if box is not None:
        cv2.rectangle(img, (60, 150), (600, 260), box, -1)
    if stroke is not None:
        # putText clamps thickness, so grow the glyph mask by hand for a real 4-5 px outline
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.putText(m, "HELLO WORLD", (80, 230), cv2.FONT_HERSHEY_DUPLEX, 2.4, 255, 5, cv2.LINE_AA)
        img[cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0] = stroke
    cv2.putText(img, "HELLO WORLD", (80, 230), cv2.FONT_HERSHEY_DUPLEX, 2.4, color, 5, cv2.LINE_AA)
    return img


def plain(v):
    return np.full((400, 700, 3), v, np.uint8)


def test_ratio_known_values():
    assert L.ratio(L.rel_luminance(np.array([255, 255, 255])), L.rel_luminance(np.array([0, 0, 0]))) == \
        pytest.approx(21.0, abs=0.01)


@pytest.mark.parametrize("bg,color,stroke,box,want", [
    (plain(235), (255, 255, 255), None, None, "fail"),          # white on a white plate
    (plain(40), (255, 255, 255), None, None, "pass"),           # white on dark footage
    (plain(235), (255, 255, 255), (0, 0, 0), None, "pass"),     # white with a black stroke on white
    (plain(235), (255, 255, 255), None, (20, 20, 20), "pass"),  # white on a dark backing box
    (plain(200), (0, 230, 255), None, None, "fail"),            # yellow on light grey
])
def test_cases(bg, color, stroke, box, want):
    r = L.measure_frame(_cap(bg, color, stroke, box), bg)
    assert r is not None and r.status == want, r


def test_half_on_a_bright_patch_fails():
    bg = plain(30)
    bg[:, 350:] = 240          # right half of the caption sits on a white plate
    r = L.measure_frame(_cap(bg, (255, 255, 255)), bg)
    assert r.status == "fail" and r.median_ratio > r.ratio


def test_no_caption():
    assert L.measure_frame(plain(100), plain(100)) is None


def test_fix_names_the_opposite_colour():
    r = L.measure_frame(_cap(plain(235), (255, 255, 255)), plain(235))
    assert "black" in L.fix_for(r)


def test_named_colour_finds_letters_that_match_the_footage():
    bg = plain(255)                                    # a dip to white
    stroked = _cap(bg, (255, 255, 255), (0, 0, 0))     # white letters, black outline: readable
    assert L.measure_frame(stroked, bg, color=(255, 255, 255)).status == "pass"
    faint = _cap(bg, (255, 255, 255), (140, 140, 140))  # drawtext's 45 % black border over white: 3.4:1, marginal
    r = L.measure_frame(faint, bg, color=(255, 255, 255))
    assert r.status == "warn" and "black" in L.fix_for(r)
    gone = _cap(bg, (255, 255, 255), (225, 225, 225))   # a faint border: the letters are as good as gone
    assert L.measure_frame(gone, bg, color=(255, 255, 255)).status == "fail"


def test_parse_color():
    assert L.parse_color("white") == (255, 255, 255)
    assert L.parse_color("0xffcc00@0.9") == (255, 204, 0)
    assert L.parse_color("nonsense") is None
