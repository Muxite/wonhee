"""Darkroom: a slider answers fast because the drag copy has guides of its own, made before the slider moves.

design: docs/specs/2026-12-26-darkroom-design.md (Drag speed)
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from tests.darkroom_kit import developed, jpeg, raw_stub
from wonhee.darkroom import engine, raw, server
from wonhee.darkroom.recipe import Recipe, put


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed(1200, 800))


def session(tmp_path):
    return engine.Session(raw.open_photo(raw_stub(tmp_path / "a.ARW")))


def test_a_drag_copy_gets_guides_of_its_own_size(tmp_path):
    s = session(tmp_path)
    r = put(Recipe(), {"exposure": 0.2})
    assert [s.guide_side(n) for n in (300, 512, 513, 768, 900, 1400, None)] == [512, 512, 768, 768, 1024, 1024, 1024]
    s.render(r, 512)
    s.render(r, 1000)
    sides = sorted(max(g.lin.shape[:2]) for g in s._guides.values())
    assert sides == [512, 1024]


def test_warm_makes_every_map_a_slider_could_ask_for(tmp_path):
    s = session(tmp_path)
    s.warm(Recipe())
    kept = dict(s._guides)
    assert len(kept) == len(s.SIDES) and all({"mid", "fine", "haze"} <= set(g._more) for g in kept.values())
    for ch in ({"clarity": 30}, {"texture": 30}, {"dehaze": 30}, {"halation": 30}, {"bloom": 10, "mist": 20}, {"contrast": 20}):
        for long in (512, 768, 1000):
            s.render(put(Recipe(), ch), long)
    assert dict(s._guides) == kept  # nothing was made again: the same guide sets, still


@pytest.mark.parametrize("long", [512, 768])
def test_a_drag_copy_is_close_to_the_sharp_picture(tmp_path, long):
    import cv2
    s = session(tmp_path)
    r = put(Recipe(), {"exposure": 0.3, "clarity": 30, "texture": 20, "dehaze": 20, "vibrance": 15, "halation": 20})
    small, sharp = s.render(r, long), s.render(r, 1000)
    ref = cv2.resize(sharp, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    lab = lambda a: cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    assert np.linalg.norm(lab(small) - lab(ref), axis=2).mean() < 2.3  # the least a person can see


def test_a_render_that_a_newer_one_has_replaced_is_dropped(tmp_path):
    p = jpeg(tmp_path / "a.jpg", 600, 400)
    d = server.Desk(tmp_path)
    q = {"photo": p.name, "recipe": {}, "long": 300, "tab": "t"}
    assert d.render({**q, "seq": 5})[:2] == b"\xff\xd8"
    with pytest.raises(server.Stale):
        d.render({**q, "seq": 3})
    assert d.render({**q, "seq": 6})[:2] == b"\xff\xd8"
    assert d.render({**q, "long": 300, "tab": "other", "seq": 1})[:2] == b"\xff\xd8"  # another page is its own count


def test_a_waiting_render_beats_background_work_and_breaks_into_it(tmp_path):
    d = server.Desk(tmp_path)
    order = []
    with d._low():  # background work holds the lock
        t = threading.Thread(target=lambda: [order.append("render") for _ in [d._urgent().__enter__()]], daemon=True)
        late = threading.Thread(target=lambda: (d._low().__enter__(), order.append("late")), daemon=True)
        t.start()
        while not d._hot:
            time.sleep(0.005)
        late.start()
        time.sleep(0.05)
        assert order == []
    t.join(2)
    assert order[:1] == ["render"]  # the render got the lock first; the background job is still waiting its turn


def test_background_work_gives_the_lock_back_between_its_own_renders(tmp_path):
    p = jpeg(tmp_path / "a.jpg", 600, 400)
    d = server.Desk(tmp_path)
    s = d.session(d.photo(p.name), True)
    order = []
    ran = threading.Event()

    def background():
        with d._low(s):
            s.render(Recipe(), 100)
            order.append("first")
            ran.set()
            time.sleep(0.15)  # a render arrives now
            s.render(Recipe(), 100)  # so this one waits for it
            order.append("second")
    b = threading.Thread(target=background, daemon=True)
    b.start()
    ran.wait(2)

    def urgent():
        with d._urgent():
            order.append("render")
    u = threading.Thread(target=urgent, daemon=True)
    u.start()
    b.join(3), u.join(3)
    assert order == ["first", "render", "second"]
