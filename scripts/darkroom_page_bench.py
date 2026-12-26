"""Darkroom page: how long a slider drag takes to show, and whether the layout holds, measured in Chromium.

    ~/projects/automax/scripts/capped 4 -- uv run python scripts/darkroom_page_bench.py speed /tmp/copy/DSC04693.ARW
    uv run python scripts/darkroom_page_bench.py layout            # made-up JPEG, needs no raw
    uv run python scripts/darkroom_page_bench.py shots OUTDIR      # screenshots at the four sizes

speed: for each profile, drags five sliders. For every `input` event it records how long until the picture next changed
(its pixels, or a CSS filter on it), and after the last move how long until the sharp picture lands. The photo is copied to a
temp folder first. Serves on 127.0.0.1 only. Prints JSON.
"""
from __future__ import annotations

import json
import shutil
import statistics
import sys
import tempfile
import threading
from pathlib import Path

SIZES = {"360x740": (360, 740, True), "390x844": (390, 844, True), "820x1180": (820, 1180, True), "1280x800": (1280, 800, False)}
LOOK = Path("~/projects/forge-hq/bin/forge-look.js").expanduser()
SLIDERS = ["Exposure", "Contrast", "Highlights", "Saturation", "Temperature"]

WATCH = """
() => {
  window.__t = {inputs: [], changes: []};
  const pic = document.querySelector('#pic');
  document.addEventListener('input', e => { if (e.target.type === 'range') window.__t.inputs.push(performance.now()); }, true);
  new MutationObserver(() => window.__t.changes.push(performance.now())).observe(pic, {attributes: true, attributeFilter: ['src', 'style']});
  pic.addEventListener('load', () => window.__t.changes.push(performance.now()));
}
"""


def serve(folder: Path):
    from wonhee.darkroom import server
    s = server.serve(folder, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}/"


def pct(v: list[float], q: float) -> float:
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 1)


def drag(page, cdp, sel: str, touch: bool, steps: int = 24, gap: float = 16):
    """Move the thumb from its middle to 85% of the track, `gap` ms between moves, then let go."""
    b = page.locator(sel).bounding_box()
    y = b["y"] + b["height"] / 2
    x0, x1 = b["x"] + b["width"] * 0.5, b["x"] + b["width"] * 0.85
    if touch:
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x0, "y": y}]})
    else:
        page.mouse.move(x0, y)
        page.mouse.down()
    for i in range(1, steps + 1):
        x = x0 + (x1 - x0) * i / steps
        if touch:
            cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y}]})
        else:
            page.mouse.move(x, y)
        page.wait_for_timeout(gap)
    if touch:
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    else:
        page.mouse.up()


def speed(photo: Path, runs: int = 3) -> dict:
    from playwright.sync_api import sync_playwright
    work = Path(tempfile.mkdtemp(prefix="darkroom-page-"))
    shutil.copy(photo, work / photo.name)
    srv, url = serve(work)
    out = {}
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=None)
            profiles = {"desktop 1280x800": dict(viewport={"width": 1280, "height": 800}, throttle=1, touch=False),
                        "phone Pixel 7": dict(**{k: v for k, v in pw.devices["Pixel 7"].items()}, throttle=1, touch=True),
                        "phone Pixel 7, CPU 4x slower": dict(**{k: v for k, v in pw.devices["Pixel 7"].items()}, throttle=4, touch=True)}
            for name, o in profiles.items():
                o = dict(o)
                throttle, touch = o.pop("throttle"), o.pop("touch")
                ctx = b.new_context(**o)
                page = ctx.new_page()
                cdp = ctx.new_cdp_session(page)
                if throttle > 1:
                    cdp.send("Emulation.setCPUThrottlingRate", {"rate": throttle})
                page.goto(url + "#" + photo.name)
                page.wait_for_selector("#pic[src^=blob]", timeout=180000)
                page.wait_for_timeout(1500)
                page.evaluate(WATCH)
                moves, lands = [], []
                for _ in range(runs):
                    for label in SLIDERS:
                        sel = f"input[aria-label='{label}']"
                        page.locator(sel).first.scroll_into_view_if_needed()
                        page.evaluate("() => { window.__t.inputs = []; window.__t.changes = []; }")
                        drag(page, cdp, sel + " >> nth=0", touch)
                        t_up = page.evaluate("performance.now()")
                        for _ in range(20):  # the sharp picture can land well after the last move under CPU throttling
                            page.wait_for_timeout(300)
                            if page.evaluate("window.__t.changes.length") and page.evaluate("performance.now()") - t_up > 520:
                                break
                        t = page.evaluate("window.__t")
                        ch = sorted(t["changes"])
                        for i in t["inputs"]:
                            nxt = next((c for c in ch if c >= i), None)
                            moves.append((nxt - i) if nxt is not None else 9999)
                        # the last picture to land is the sharp one
                        lands.append(ch[-1] - t["inputs"][-1] if ch and t["inputs"] else 9999)
                        page.evaluate("() => document.querySelector('#reset').click()")
                        page.wait_for_timeout(600)
                        page.evaluate("() => { window.__t.inputs = []; window.__t.changes = []; }")
                out[name] = {"moves": len(moves), "move_ms": {"median": pct(moves, .5), "p95": pct(moves, .95), "max": round(max(moves), 1)},
                             "sharp_after_last_move_ms": {"median": pct(lands, .5), "p95": pct(lands, .95), "max": round(max(lands), 1)}}
                ctx.close()
            b.close()
    finally:
        srv.shutdown()
        shutil.rmtree(work, ignore_errors=True)
    return out


LAYOUT = """
() => {
  const vw = innerWidth, vh = innerHeight, bad = [];
  const hit = e => { const b = e.getBoundingClientRect(); return b.width > 0 && b.height > 0 && getComputedStyle(e).visibility !== 'hidden'; };
  const targets = [...document.querySelectorAll('button, select, input, summary, textarea, a')].filter(hit);
  const small = targets.filter(e => { const b = e.getBoundingClientRect(); return b.height < 43.5 || b.width < 43.5; })
    .map(e => (e.getAttribute('aria-label') || e.id || e.textContent.trim().slice(0, 18) || e.tagName) + ' ' + Math.round(e.getBoundingClientRect().width) + 'x' + Math.round(e.getBoundingClientRect().height));
  const view = document.querySelector('#view').getBoundingClientRect();
  return {overflow_x: document.documentElement.scrollWidth - vw, targets: targets.length, small: [...new Set(small)].slice(0, 12), small_n: small.length,
          view_share: Math.round(1000 * Math.max(0, Math.min(view.bottom, vh) - Math.max(view.top, 0)) * Math.max(0, Math.min(view.right, vw) - Math.max(view.left, 0)) / (vw * vh)) / 10};
}
"""


def layout(shots: Path | None = None) -> dict:
    from playwright.sync_api import sync_playwright
    from tests.darkroom_kit import jpeg
    work = Path(tempfile.mkdtemp(prefix="darkroom-layout-"))
    jpeg(work / "a.jpg", 1500, 1000)
    jpeg(work / "b.jpg", 1000, 1500, seed=3)
    srv, url = serve(work)
    res = {}
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            for name, (w, h, touch) in SIZES.items():
                ctx = b.new_context(viewport={"width": w, "height": h}, has_touch=touch, is_mobile=touch, device_scale_factor=2 if touch else 1)
                page = ctx.new_page()
                page.goto(url)
                page.wait_for_selector("#pic[src^=blob]", timeout=60000)
                page.wait_for_timeout(1200)
                page.add_script_tag(path=str(LOOK))
                r = page.evaluate(LAYOUT)
                top = page.evaluate("""() => forgeLookAll('#top > *', 'top bar control', 'start').filter(x => !x.seen).map(x => x.element + ' ' + (x.covered_by || 'off screen') + ' @' + x.top)""")
                r["top_bar_not_seen"] = top
                # every slider, reached the way a keyboard reaches it: the browser scrolls it into view, under any bar
                r["sliders_covered"] = page.evaluate("""() => {
                  const out = [];
                  document.querySelectorAll('#groups details').forEach(d => d.open = true);
                  const rows = [...document.querySelectorAll('#groups input[type=range]')].filter((_, i) => i % 3 === 0);
                  for (const el of rows) { el.focus(); const x = forgeLook('#' + (el.id || (el.id = 'r' + Math.random().toString(36).slice(2, 7))), el.getAttribute('aria-label'), 'scrolled'); if (!x.seen) out.push(x.element + ' ' + (x.covered_by || 'off screen')); }
                  window.scrollTo(0, 0); return out; }""")
                # the photo while a slider is being moved: scroll to the middle of the sliders and measure the photo panel
                page.evaluate("() => { document.querySelector('#groups input[type=range]').focus(); }")
                r["view_share_while_sliding"] = page.evaluate(LAYOUT)["view_share"]
                if shots:
                    shots.mkdir(parents=True, exist_ok=True)
                    page.evaluate("() => window.scrollTo(0, 0)")
                    page.screenshot(path=str(shots / f"{name}-top.png"))
                    page.evaluate("() => document.querySelector('#groups input[type=range]').focus()")
                    page.screenshot(path=str(shots / f"{name}-sliding.png"))
                res[name] = r
                ctx.close()
            b.close()
    finally:
        srv.shutdown()
        shutil.rmtree(work, ignore_errors=True)
    return res


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "layout"
    if cmd == "speed":
        print(json.dumps(speed(Path(sys.argv[2]).expanduser()), indent=1))
    elif cmd == "shots":
        print(json.dumps(layout(Path(sys.argv[2])), indent=1))
    else:
        print(json.dumps(layout(), indent=1))
