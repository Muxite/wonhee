"""The review page in a real browser: picks survive, and one made before the online store answers still gets there."""
import functools
import http.server
import json
import sys
import threading

import cv2
import numpy as np
import pytest

from wonhee import photo_cull as pc

sync = pytest.importorskip("playwright.sync_api")

STORE = r"""window.store=JSON.parse(sessionStorage.store||'{}');window.claude={use:async()=>{
  await new Promise(r=>setTimeout(r,700));return {
  doc:p=>({set:async v=>{if(!/^[\w.~:@+-]+(\/[\w.~:@+-]+)*$/.test(p))throw Error('bad path '+p);store[p]=JSON.parse(JSON.stringify(v));sessionStorage.store=JSON.stringify(store)}}),
  collection:c=>({limit:()=>({get:async()=>({docs:Object.keys(store).filter(k=>k.startsWith(c+'/'))
    .map(k=>({id:k.split('/')[1],data:()=>Object.freeze(store[k])}))})})})}}}"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    many = [f"P{n:02d}" for n in range(16)]
    names = [*many, "A", "B", "LONE (1)"]
    r = np.random.default_rng(0)
    for s in names:
        cv2.imwrite(str(work / f"{s}.jpg"), r.integers(0, 255, (400, 600, 3), np.uint8))
    fr = {s: {"file": f"{s}.ARW", "width": 6000, "height": 4000, "sharp": 1.0, "raw": True, "device": "cam"} for s in names}

    def scene(i, st):
        return {"id": i, "time": 0, "sets": [{"id": i + "-1", "frames": st, "ref": st[0], "move": {s: [1, 0, 0, 0] for s in st[1:]}}]}
    (work / "groups.json").write_text(json.dumps(
        {"day": "test day", "frames": fr, "scenes": [scene("s01", ["A", "B"]), scene("s02", many), scene("s03", ["LONE (1)"])]}))
    root = pc.page(work, {s: {"tier": "cut", "why": "w"} for s in names}).parent
    sv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
    threading.Thread(target=sv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{sv.server_address[1]}/"
    sv.shutdown()


@pytest.fixture
def open_page(url):
    with sync.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome" if sys.platform == "win32" else None)
        except sync.Error as e:
            pytest.skip(f"no browser: {str(e)[:80]}")
        errors = []

        def go(store=False, **kw):
            c = b.new_context(**{"viewport": {"width": 1400, "height": 900}, **kw})
            if store:
                c.add_init_script(STORE)
            g = c.new_page()
            g.on("pageerror", lambda e: errors.append(str(e)))
            g.goto(url)
            g.wait_for_selector(".card")
            return g
        yield go
        b.close()
        assert errors == []


def tier(g, s):
    return g.get_attribute(f'[data-s="{s}"]', "class").split()[-1]


def test_picks_notes_and_progress_survive_a_reload(open_page):
    g = open_page()
    g.click('[data-s="A"] [data-t=gem]')
    g.fill('[data-s="A"] textarea', "like <the> car")
    g.click("#ok")
    g.reload()
    assert g.inner_text("h2").startswith("Scene 2")   # carries on at the first unchecked group
    g.click('#nav button[data-i="0"]')
    assert tier(g, "A") == "gem" and tier(g, "B") == "cut" and g.input_value('[data-s="A"] textarea') == "like <the> car"


def test_an_early_pick_reaches_the_store_and_a_newer_online_pick_wins(open_page):
    g = open_page(store=True)
    g.click('[data-s="A"] [data-t=top]')
    assert g.evaluate("Object.keys(store).length") == 0
    g.wait_for_function("store['picks/A']?.tier=='top'")
    for t in ("gem", "cut", "keep"):
        g.click(f'[data-s="B"] [data-t={t}]')
    g.wait_for_function("store['picks/B']?.tier=='keep'")
    g.evaluate("store['picks/A']={tier:'gem',note:'',at:'2099'};sessionStorage.store=JSON.stringify(store)")
    g.reload()
    g.wait_for_selector('.gem[data-s="A"]')
    assert g.evaluate("store['picks/A'].tier") == "gem"


def test_compare_flips_cuts_and_closes_and_a_lone_photo_has_no_rival_buttons(open_page):
    g = open_page()
    g.click('[data-z="A"]')
    assert g.locator(".pane").count() == 2
    g.keyboard.press("Space")
    assert g.locator(".pane").count() == 1
    g.click("#cutB")
    g.keyboard.press("Escape")
    assert not g.is_visible("#cmp") and tier(g, "A") == "keep"
    g.click('#nav button[data-i="2"]')
    g.click('[data-z="LONE (1)"]')
    assert not g.is_visible("#flip") and not g.is_visible("#cutA") and g.is_visible("#cutB")
    g.keyboard.press("Space")
    assert g.locator(".pane").count() == 1


def test_pictures_load_as_they_are_reached_and_a_phone_does_not_scroll_sideways(open_page):
    g = open_page(viewport={"width": 390, "height": 844}, has_touch=True)
    seen = []
    g.on("request", lambda r: seen.append(r.url))
    g.click('#nav button[data-i="1"]')
    g.wait_for_timeout(500)
    assert 0 < len(seen) < 16
    assert g.evaluate("document.documentElement.scrollWidth") <= 390


def test_a_copy_named_with_brackets_saves_and_comes_back_from_the_store(open_page):
    g = open_page(store=True)
    g.click('#nav button[data-i="2"]')
    g.click('[data-s="LONE (1)"] [data-t=gem]')
    g.wait_for_function("store['picks/LONE~20~~28~1~29~']?.tier=='gem'")
    g.evaluate("localStorage.clear()")   # as on another device
    g.reload()
    g.click('#nav button[data-i="2"]')   # before the store answers: the page must not jump back
    g.wait_for_selector('.gem[data-s="LONE (1)"]')
    assert tier(g, "LONE (1)") == "gem"
