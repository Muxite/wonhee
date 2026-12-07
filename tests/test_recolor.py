"""Palette recolor (wonhee/edit/recolor.py): palette extraction, the grade, video regrade and the palette-pull reel."""
import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from wonhee import service
from wonhee.edit import recolor as rc


def _stripes(path, cols):
    """A picture of equal vertical stripes in the given RGB colours."""
    img = np.zeros((120, 60 * len(cols), 3), np.uint8)
    for i, c in enumerate(cols):
        img[:, i * 60:(i + 1) * 60] = c
    Image.fromarray(img).save(path)
    return path


def test_extract_finds_the_stripe_colours_dark_to_light(tmp_path):
    cols = [(240, 220, 200), (20, 30, 90), (200, 60, 50)]
    pal = rc.extract(rc.load_rgb(_stripes(tmp_path / "s.png", cols)), k=3)
    got = np.round(pal.colors * 255).astype(int)
    want = sorted(cols, key=lambda c: rc.to_oklab(np.array([[c]], np.float32) / 255)[0, 0, 0])
    assert np.abs(got - np.array(want)).max() <= 3                 # exact colours, sorted by lightness
    assert all(abs(w - 1 / 3) < 0.02 for w in pal.weights)
    for (x, y), c in zip(pal.points, want):                        # each ring point sits on its own stripe
        assert cols.index(c) == int(x * 3)


def test_extract_is_deterministic(tmp_path):
    img = np.random.default_rng(1).random((90, 140, 3)).astype(np.float32)
    a, b = rc.extract(img, 5, seed=3), rc.extract(img, 5, seed=3)
    assert a.hex() == b.hex() and a.points == b.points


def test_grade_maps_lightness_onto_the_palette_ramp():
    pal = rc.from_hex(["#000080", "#ff8000"])
    g = rc.Grade(strength=1, keep_luma=0, keep_chroma=0, lo=0.0, hi=1.0)
    out = rc.grade_fn(pal, g)(np.array([[0, 0, 0], [1, 1, 1]], np.float32))
    assert np.abs(out[0] - pal.colors[0]).max() < 0.02             # black -> darkest swatch
    assert np.abs(out[1] - pal.colors[1]).max() < 0.02             # white -> lightest swatch


def test_strength_zero_is_identity():
    pal = rc.from_hex(["#102030", "#a0c0e0", "#ff00ff"])
    table = rc.lut(pal, rc.Grade(strength=0.0), n=17)
    grid = np.linspace(0, 1, 17)
    assert np.abs(table[..., 0] - grid[None, None, :]).max() < 1e-4   # [b, g, r] layout, r unchanged
    assert np.abs(table[3, 5, 7] - [grid[7], grid[5], grid[3]]).max() < 1e-4


def test_apply_u8_matches_the_float_grade():
    pal = rc.from_hex(["#1b1030", "#e0457b", "#fff3e0"])
    g = rc.Grade()
    frame = (np.random.default_rng(0).random((40, 40, 3)) * 255).astype(np.uint8)
    fast = rc.apply_u8(frame, rc.lut_u8(rc.lut(pal, g))).astype(int)
    exact = np.round(rc.grade_fn(pal, g)(frame.reshape(-1, 3) / 255.0) * 255).reshape(40, 40, 3)
    assert np.abs(fast - exact).mean() < 3


def test_recolor_video_regrades_and_keeps_audio(tmp_path, tiny_video):
    out = tmp_path / "g.mp4"
    ok, text = service.recolor("video", str(tiny_video), str(out), colors=["#002010", "#40ff80"])
    assert ok, text
    meta = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                                      "-of", "json", str(out)], capture_output=True, text=True).stdout)
    assert {s["codec_type"] for s in meta["streams"]} == {"video", "audio"}
    fr = rc.sample_frames(out, n=1, size=64)[0]
    assert fr[..., 1].mean() > fr[..., 0].mean()                    # red source now reads green


def test_reel_renders_stills_and_video(tmp_path, tiny_video):
    ref = _stripes(tmp_path / "ref.png", [(250, 200, 120), (30, 10, 60), (200, 40, 90)])
    spec = {"clips": [str(tiny_video)], "palettes": [{"ref": "ref.png", "name": "Test", "k": 3},
                                                     {"colors": ["#001020", "#20e0a0"]}],
            "beat": 1.6, "pull": 0.6, "fps": 12}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    ok, text = service.recolor("reel", str(sp), str(tmp_path / "st"), at=[0.0, 1.0])
    assert ok, text
    stills = json.loads(text)["stills"]
    assert len(stills) == 2 and Image.open(stills[0]).size == (1080, 1920)
    ok, text = service.recolor("reel", str(sp), str(tmp_path / "r.mp4"))
    assert ok, text
    rep = json.loads(text)
    assert rep["seconds"] == pytest.approx(3.2) and len(rep["palettes"]) == 2
    assert rc.probe(tmp_path / "r.mp4")["w"] == 1080


def test_reel_rejects_a_bad_spec(tmp_path):
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"clips": [], "palettes": [], "nope": 1}))
    ok, text = service.recolor("reel", str(sp))
    assert not ok and "bad spec" in text
