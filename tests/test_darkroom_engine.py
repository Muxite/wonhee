"""Darkroom: the speed-ups must not change a single pixel.

design: docs/specs/2026-12-26-darkroom-design.md (Same edit, same pixels)
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.darkroom_kit import developed, jpeg, raw_stub
from wonhee.darkroom import engine, raw
from wonhee.darkroom.recipe import Mask, Recipe, put


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed(240, 160))


def session(tmp_path, kind="arw"):
    p = raw_stub(tmp_path / "a.ARW") if kind == "arw" else jpeg(tmp_path / "a.jpg")
    return engine.Session(raw.open_photo(p))


BASE = {"exposure": 0.3, "contrast": 12, "highlights": -30, "clarity": 10, "vibrance": 10, "temp": 8}


@pytest.mark.parametrize("change", [{"contrast": 30}, {"saturation": 20}, {"sharpen": 40}, {"whites": 25}, {"shadows": 30},
                                    {"exposure": 0.8}, {"temp": -20}, {"clarity": 0}, {"dehaze": 20}, {"halation": 30}, {"nr_luma": 40}])
def test_cached_guides_give_the_same_pixels_as_fresh_ones(tmp_path, change):
    s = session(tmp_path)
    a = put(Recipe(), BASE)
    b = put(a, change)
    s.render(a, 120)  # warms the cache with a
    fast = s.render(b, 120)
    fresh = engine.Session(s.photo).render(b, 120)
    assert np.array_equal(fast, fresh)


def test_sliders_that_do_not_feed_the_guides_reuse_them(tmp_path):
    s = session(tmp_path)
    a = put(Recipe(), BASE)
    g = s.guides(a)
    for ch in ({"contrast": 40}, {"saturation": -10}, {"sharpen": 10}, {"highlights": 10}, {"whites": 5}, {"vibrance": 40},
               {"dehaze": 10}, {"clarity": 0}, {"texture": 20}, {"halation": 5}, {"mist": 30}):
        assert s.guides(put(a, ch)) is g, ch  # clarity, haze and glow maps are made inside the guides, on first use
    for ch in ({"exposure": 1.0}, {"temp": 0}, {"angle": 1}, {"nr_luma": 20}):
        assert s.guides(put(a, ch)) is not g, ch


def test_a_mask_change_makes_new_guides(tmp_path):
    s = session(tmp_path)
    m = Mask(name="left", kind="linear", adj={"exposure": 0.5})
    a = Recipe(masks=[m])
    g = s.guides(a)
    assert s.guides(Recipe(masks=[m.model_copy(update={"feather": 10})])) is not g


def test_few_guides_are_kept(tmp_path):
    s = session(tmp_path)
    for i in range(8):
        s.guides(put(Recipe(), {"exposure": i * 0.1}))
    assert len(s._guides) == engine.Session.GUIDE_KEPT


def test_a_phone_jpeg_and_a_raw_cache_apart(tmp_path):
    a = session(tmp_path, "jpg")
    b = session(tmp_path, "arw")
    r = put(Recipe(), {"exposure": 0.3})
    assert a.guides(r) is not b.guides(r)
