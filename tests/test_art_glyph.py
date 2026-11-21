"""glyphkit / dots-glyph: the glyph grid, its smear direction and its video runner."""
import numpy as np
import pytest

from wonhee.art import compose, glyphkit as gk, palette as pal

P = pal.make(18, harmony="analogous", name="t")


def _blob(W=240, H=140, x=60, y=70):
    img = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    img[..., 0] = np.exp(-(((xx - x) / 18) ** 2 + ((yy - y) / 14) ** 2))
    return img


def test_tiles_cover_every_glyph_and_blocks_are_solid():
    idx, tl = gk.tiles(10)
    assert tl.shape == (len(idx), 10, 10) and tl[0].max() == 0
    assert tl[idx[gk.BLOCK]].mean() > 0.3 and tl[idx["+"]].max() > 0


def test_empty_picture_is_blank_and_subject_gets_glyphs():
    flat = gk.render(np.zeros((140, 240, 3), np.float32), (240, 140), P, trail_amount=0, glow=0)
    assert np.allclose(flat, flat[0, 0])
    out = gk.render(_blob(), (240, 140), P, trail_amount=0, glow=0)
    assert out.std() > 0.02


def test_same_seed_same_frame_and_glyphs_stable_across_frames():
    a = gk.render(_blob(), (240, 140), P, seed=3)
    assert np.array_equal(a, gk.render(_blob(), (240, 140), P, seed=3))
    assert not np.array_equal(a, gk.render(_blob(), (240, 140), P, seed=4))


@pytest.mark.parametrize("angle,axis,sign", [(0, 0, +1), (180, 0, -1), (90, 1, +1)])
def test_trail_lands_behind_the_subject(angle, axis, sign):
    """angle 0 = smear to the right of the subject, 180 = left, 90 = below."""
    img = _blob(x=120, y=70)
    base = gk.render(img, (240, 140), P, trail_amount=0, glow=0, floor=0.99)      # floor 0.99: no glyphs, smear only
    sm = gk.render(img, (240, 140), P, trail_amount=1, glow=0, floor=0.99, trail_len=0.3, trail_angle=angle)
    diff = (sm - base).sum(-1)
    ys, xs = np.nonzero(diff > 0.02)
    centre = (xs.mean(), ys.mean())[axis]
    assert (centre - (120, 70)[axis]) * sign > 5


def test_effect_registered_with_source_and_default():
    from wonhee import art
    assert "dots-glyph" in art.names()
    src = _blob()
    out = compose.render_effect("dots-glyph", size=(240, 140), source=src)
    assert out.shape == (140, 240, 3) and 0 <= out.min() and out.max() <= 1


def test_video_runner_roundtrip(tmp_path):
    import cv2, shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    src = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    for i in range(6):
        w.write((_blob(160, 90, 30 + i * 10, 45)[..., ::-1] * 255).astype(np.uint8))
    w.release()
    from wonhee.art import glyphvideo
    n = glyphvideo.run(str(src), str(tmp_path / "out.mp4"), width=160)
    assert n == 6 and (tmp_path / "out.mp4").stat().st_size > 0
