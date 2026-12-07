"""cyberpsycho: the still-image overload effect (DESIGN.md, Art library > Cyberpsycho)."""
import numpy as np

from wonhee.art import compose, features as F, metrics

SIZE = (360, 240)


def _r(**params):
    return compose.render_effect("cyberpsycho", size=SIZE, seed=1, palette="ember", params=params,
                                 source=F.synthetic_source(SIZE, 3))


def test_registered_in_feature_family():
    from wonhee.art import names
    assert "cyberpsycho" in names(family="feature")


def test_deterministic_and_in_range():
    a, b = _r(), _r()
    assert a.shape == (240, 360, 3) and a.dtype == np.float32
    assert np.array_equal(a, b) and a.min() >= 0 and a.max() <= 1


def test_each_part_changes_the_picture():
    base = _r()
    for off in ("aberration", "tear", "bloom", "colour", "hud", "warp", "sharp"):
        assert not np.array_equal(base, _r(**{off: 0})), off


def test_tunnel_is_off_by_default_and_darkens_the_edge_when_on():
    on = _r(tunnel=1.0)
    off = _r()
    ring = np.ones(on.shape[:2], bool)
    ring[30:-30, 45:-45] = False
    assert on[ring].mean() < off[ring].mean() - 0.05


def test_palette_changes_the_picture():
    a = compose.render_effect("cyberpsycho", size=SIZE, seed=1, palette="ember")
    b = compose.render_effect("cyberpsycho", size=SIZE, seed=1, palette="ultramarine")
    assert not np.array_equal(a, b)


def test_no_focal_point_at_default():
    big = compose.render_effect("cyberpsycho", size=(750, 500), seed=2, palette="ember")
    rep = metrics.analyze(big)
    assert rep.ok, rep.reasons
