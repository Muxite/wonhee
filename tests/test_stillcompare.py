"""Measured compare for stills (wonhee/analyze/stillcompare.py): planted faults on a synthetic poster must be
caught and named; a re-saved or resized copy must pass. Fixtures are drawn here, no photos."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from wonhee.analyze import stillcompare as sc

W, H = 1080, 1350


def poster(dots=0.45, person=(300, 300, 500, 700), jacket=(200, 40, 40), logo=(80, 80, 400, 200),
           title=True, date=True, caption="Sat 12 Jan  Toronto"):
    """A page with a dot texture, a person (body + jacket), a logo box and a cobalt band with a title and a line
    of small text. Colours are RGB."""
    yy = np.linspace(0, 1, H)[:, None, None]
    im = np.array([207, 226, 251]) * (1 - yy) + np.array([243, 248, 254]) * yy
    im = np.broadcast_to(im, (H, W, 3)).copy()
    if dots > 0:                                  # anti-aliased dots on an 8 px grid; coverage = pi r^2 / 64
        r = np.sqrt(dots * 64 / np.pi)
        ax = np.arange(8) - 3.5
        d = np.hypot(ax[:, None], ax[None, :])
        a = np.clip(r - d + 0.5, 0, 1)
        alpha = np.tile(a, (H // 8 + 1, W // 8 + 1))[:H, :W, None]
        alpha[1100:] = 0
        im = im * (1 - alpha) + np.array([96, 142, 236]) * alpha
    im = im.astype(np.uint8)
    cv2.rectangle(im, (0, 1100), (W, H), (28, 64, 224), -1)
    if person:
        x0, y0, x1, y1 = person
        cv2.rectangle(im, (x0, y0), (x1, y1), (40, 40, 40), -1)
        cv2.rectangle(im, (x0 + 60, y0 + 150), (x1 - 60, y1), jacket, -1)
    if logo:
        cv2.rectangle(im, logo[:2], logo[2:], (28, 64, 224), -1)
    if title:
        cv2.putText(im, "HERE WE GO", (60, 1230), cv2.FONT_HERSHEY_DUPLEX, 3.4, (255, 255, 255), 14, cv2.LINE_AA)
    if date:
        cv2.putText(im, caption, (60, 1310), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def save(im, path):
    cv2.imwrite(str(path), im[..., ::-1])
    return str(path)


def failing(rows):
    return [r for r in rows if not r.ok]


def cmp(golden, new, tmp_path):
    ok, md = sc.run(save(new, tmp_path / "n.png"), save(golden, tmp_path / "g.png"), str(tmp_path / "out.md"))
    return ok, md


@pytest.mark.parametrize("name,kw,needle", [
    ("moved 20 px", dict(person=(320, 300, 520, 700)), "position"),
    ("scaled 10 %", dict(logo=(80, 80, 432, 212)), "width"),
    ("missing element", dict(person=None), "MISSING"),
    ("recoloured", dict(jacket=(40, 160, 60)), "colour"),
    ("text missing", dict(date=False), "MISSING"),
    ("dot density +15 points", dict(dots=0.60), "texture density"),
])
def test_planted_fault_is_caught_and_named(tmp_path, name, kw, needle):
    ok, md = cmp(poster(), poster(**kw), tmp_path)
    assert not ok, name
    bad = [ln for ln in md.splitlines() if "**FAIL**" in ln]
    assert any(needle in ln for ln in bad), (name, bad)
    assert (tmp_path / "out.png").exists()


def test_identical_picture_passes(tmp_path):
    ok, md = cmp(poster(), poster(), tmp_path)
    assert ok, md


def test_jpeg_q90_resave_passes(tmp_path):
    g = poster()
    cv2.imwrite(str(tmp_path / "n.jpg"), g[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    ok, md = sc.run(str(tmp_path / "n.jpg"), save(g, tmp_path / "g.png"), str(tmp_path / "o.md"))
    assert ok, md


def test_half_size_and_back_passes(tmp_path):
    g = poster()
    small = cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    ok, md = cmp(g, back, tmp_path)
    assert ok, md


def test_half_size_file_passes(tmp_path):
    g = poster()
    half = cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    ok, md = cmp(g, half, tmp_path)
    assert ok, md


def test_changed_caption_is_found_as_text_change(tmp_path):
    ok, md = cmp(poster(), poster(caption="Sun 13 Jan  Ottawa, Ontario"), tmp_path)
    assert not ok and "width" in "\n".join(ln for ln in md.splitlines() if "**FAIL**" in ln)


def test_a_picture_without_golden_is_refused(tmp_path):
    from wonhee import service
    ok, text = service.breakdown(save(poster(), tmp_path / "a.png"))
    assert not ok and "--golden" in text


# AUT-497 round 2: a real board-deck review found two faults no synthetic fixture above exercised — a colour
# shared between a big solid panel and several small, far-apart captions got excluded wholesale as a texture
# before its captions were ever read, and a grain/paper-noise background (plus tightly kerned bold letters) split
# the caption's own background into several near-identical ids, reading the caption as "fringe" and dropping it.
# These fixtures reproduce both: a big near-black panel sharing one colour id with two distant small captions, on
# a page with per-pixel grain noise.

def grainy_deck(seed=0, caption_a="soup, one of many", caption_b="the tiramisu hero", noise=6):
    H, W = 600, 900
    im = np.full((H, W, 3), (238, 232, 222), np.uint8)              # beige page
    rng = np.random.default_rng(seed)
    im = np.clip(im.astype(int) + rng.integers(-noise, noise + 1, (H, W, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(im, (40, 40), (260, 320), (20, 20, 20), -1)        # a big solid near-black panel elsewhere
    for x, y, text in ((420, 90, caption_a), (420, 400, caption_b)):
        cv2.rectangle(im, (x, y), (x + 340, y + 70), (255, 254, 249), -1)       # a white card
        cv2.putText(im, text, (x + 12, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2, cv2.LINE_AA)
    return im


def test_grainy_text_sharing_a_colour_with_a_panel_is_detected(tmp_path):
    g = grainy_deck()
    gs = sc.scan(g)
    hits = [e for e in gs.elements if e.box[0] > 400 and e.box[1] < 160]   # caption_a's card region
    assert hits, "caption_a's text was never read as an element"
    assert any(e.kind == "text" for e in hits)


def test_grainy_deck_identical_passes(tmp_path):
    ok, md = cmp(grainy_deck(), grainy_deck(), tmp_path)
    assert ok, md


def test_distant_caption_edit_does_not_disturb_other_elements(tmp_path):
    g = grainy_deck()
    n = grainy_deck(caption_a="a bowl, day 4")
    ok, md = cmp(g, n, tmp_path)
    assert not ok
    fails = [ln for ln in md.splitlines() if "**FAIL**" in ln]
    oks = [ln for ln in md.splitlines() if ln.startswith("|") and "| pass |" in ln]
    assert any("width" in ln or "position" in ln for ln in fails), fails   # the edited caption itself is named
    # nothing about the untouched panel or the untouched second caption may fail
    assert not any("panel" in ln.lower() for ln in fails)
    assert len(fails) <= 4, fails                                         # only the one edited element's own rows
    assert len(oks) >= 10, md                                             # everything else still compared, and passed


# AUT-497 round 3: a caption edit that keeps the same ink colour, box and card can leave the new picture with
# literally no element there at all (absorbed into backdrop) — `_faint()` was the only thing standing between that
# and a silent false PASS, and it judged "still there, just soft" by colour alone: pixels at the *golden's* old
# letter shape, read from the new picture, close in colour to the *golden's* old ink. New letters of the same
# colour, in roughly the same box, pass that check too, however different the actual text. `_faint` now compares
# structure (a mean-centred correlation of the golden crop against the new crop), which a blur, a JPEG pass or a
# resize barely moves, but different letters collapse.

def _one_box_picture(text, size=(300, 80), font_scale=1.4, thickness=3):
    h, w = size
    im = np.full((h, w, 3), 250, np.uint8)
    cv2.putText(im, text, (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), thickness, cv2.LINE_AA)
    return im


def test_faint_tells_softened_text_from_different_text():
    g = _one_box_picture("ABC")
    gs, _ = sc._scan_pair(g, g)
    a = gs.elements[0]
    blurred = cv2.GaussianBlur(g, (5, 5), 1.2)                 # same letters, softened: still "present"
    different = _one_box_picture("XYZ")                        # different letters, same colour/box/background
    assert sc._faint(a, gs, blurred)
    assert not sc._faint(a, gs, different)


def test_same_colour_different_text_in_same_box_is_not_a_silent_pass(tmp_path):
    """The round-3 repro: a caption repainted with its own sampled background colour and different text, same
    box, same ink colour, same card — must not compare clean (0 fails) just because the old colour is gone from
    the new scan's own element list."""
    g = _one_box_picture("soup, one of many", size=(340, 90))
    n = _one_box_picture("many soups, repeat", size=(340, 90))
    ok, md = cmp(g, n, tmp_path)
    assert not ok, "a changed caption compared clean"
    assert "MISSING" in md or "**FAIL**" in md
