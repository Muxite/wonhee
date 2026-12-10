"""photobash: layered photos + art effects (DESIGN.md, Photobash). Fake images, CPU only."""
import json

import numpy as np
import pytest
from PIL import Image

from wonhee.art import compose, features as F, photobash as pb
from wonhee import service

SIZE = (96, 120)


def _imgs(n=3):
    return [F.synthetic_source((80 + 10 * i, 60), i) for i in range(n)]


def _spec(**kw):
    s = {"size": list(SIZE), "seed": 1, "base": {"image": 0, "fx": [{"effect": "grade-kodachrome"}]},
         "layers": [{"image": 1, "mask": "ellipse", "at": [0.6, 0.4], "scale": 0.6, "rotate": 10, "blend": "screen"}],
         "finish": [{"effect": "grade-noir-bw", "opacity": 0.5}], "post": [{"op": "grain", "amount": 0.3}]}
    s.update(kw)
    return s


def test_render_deterministic_shape_range():
    a, b = pb.render(_imgs(), _spec()), pb.render(_imgs(), _spec())
    assert a.shape == (120, 96, 3) and a.dtype == np.float32 and 0 <= a.min() and a.max() <= 1
    assert np.array_equal(a, b)


def test_layer_changes_picture_and_stays_local():
    with_layer = pb.render(_imgs(), _spec())
    without = pb.render(_imgs(), _spec(layers=[]))
    d = np.abs(with_layer - without).sum(-1)
    assert d.max() > 0.05
    assert d[:6, :6].max() < 1e-6          # an ellipse at (0.6, 0.4) never reaches the corner


def test_each_mask_and_blend_works():
    for m in pb.MASKS:
        pb.render(_imgs(), _spec(layers=[{"image": 1, "mask": m}]))
    for bl in pb.BLENDS:
        pb.render(_imgs(), _spec(layers=[{"image": 1, "mask": "rect", "blend": bl}]))


def test_opacity_zero_layer_is_invisible():
    a = pb.render(_imgs(), _spec(layers=[{"image": 1, "opacity": 0.0}]))
    assert np.array_equal(a, pb.render(_imgs(), _spec(layers=[])))


def test_validation_names_the_problem():
    for bad, word in [({"layers": [{"image": 5}]}, "image 5"), ({"layers": [{"image": 1, "mask": "star"}]}, "mask"),
                      ({"finish": [{"effect": "nope"}]}, "unknown effect"),
                      ({"layers": [{"image": 1, "blend": "x"}]}, "blend")]:
        with pytest.raises(ValueError, match=word):
            pb.render(_imgs(), _spec(**bad))
    with pytest.raises(ValueError):
        pb.render([], _spec())


@pytest.mark.parametrize("style", list(pb.STYLES))
def test_plan_per_style_valid_and_seeded(style):
    p = pb.plan(3, style, 5, SIZE)
    assert p == pb.plan(3, style, 5, SIZE) and p != pb.plan(3, style, 6, SIZE)
    pb.validate(p, 3)          # every effect and mask it names exists
    assert len(p["layers"]) == 2


def test_style_renders_end_to_end():
    out = pb.render(_imgs(), pb.plan(3, "film", 2, SIZE))
    assert out.shape == (120, 96, 3)


def test_service_writes_picture_and_spec(tmp_path):
    files = []
    for i, a in enumerate(_imgs()):
        f = tmp_path / f"p{i}.png"
        compose.save(a, str(f))
        files.append(str(f))
    out = tmp_path / "o" / "x.png"
    ok, text = service.photobash(files, str(out), style="noir", seed=1, size="96x120")
    assert ok, text
    assert Image.open(out).size == (96, 120)
    saved = json.loads((tmp_path / "o" / "x.png.json").read_text())
    assert saved["layers"] and saved["images"] == files
    ok2, _ = service.photobash(files, str(tmp_path / "y.png"), spec=str(tmp_path / "o" / "x.png.json"))
    assert ok2 and np.array_equal(np.asarray(Image.open(out)), np.asarray(Image.open(tmp_path / "y.png")))


def test_service_reports_missing_file_and_bad_style(tmp_path):
    ok, text = service.photobash([str(tmp_path / "nope.jpg")], str(tmp_path / "o.png"))
    assert not ok and "not found" in text
    f = tmp_path / "a.png"
    compose.save(_imgs(1)[0], str(f))
    ok, text = service.photobash([str(f)], str(tmp_path / "o.png"), style="zzz")
    assert not ok and "style" in text


def test_kmeans_seeding_survives_near_flat_input():
    # near-identical points make the k-means++ distances tiny; the old `+ 1e-12` made p not sum to 1
    x = np.full((200, 3), 0.5) + np.random.default_rng(0).normal(0, 1e-9, (200, 3))
    cent, lab = F._kmeans(x, 5, np.random.default_rng(1))
    assert cent.shape == (5, 3) and lab.shape == (200,)
