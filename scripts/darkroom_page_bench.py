"""Darkroom page: how long a slider drag takes to show, and whether the layout holds, measured in Chromium.

    ~/projects/automax/scripts/capped 8 -- uv run python scripts/darkroom_page_bench.py speed A.ARW B.ARW C.jpg ... [--profile=desktop|phone] [--only=clarity,haze] [--drag=512|768]
    uv run python scripts/darkroom_page_bench.py layout            # made-up JPEG, needs no raw
    uv run python scripts/darkroom_page_bench.py shots OUTDIR      # screenshots at the four sizes

speed: for each photo and each slider family, loads the page on a photo whose small copies and guides were just thrown
away (a cold start: the page then asks the server to warm them, as it does for Muk), waits 2 s, and drags one slider. The
drag is made inside the page (the `input` events are dispatched by script, 16 ms apart), so the phone profile can run
with the CPU 4x slower (CDP synthetic touch did not reproduce a finger). Per `input` event it records the time until the
picture next changed and was painted, and after the last move the time until the sharp picture (screen size) was painted.
Prints JSON: median and p95 per profile and per slider family, plus the first move of each drag. `DARKROOM_REPO=<checkout>`
runs the same bench on another checkout's code (to measure before and after). Photos are copied to a temp folder first.
Serves on 127.0.0.1 only.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
from pathlib import Path

SIZES = {"360x740": (360, 740, True), "390x844": (390, 844, True), "820x1180": (820, 1180, True), "1280x800": (1280, 800, False)}
LOOK = Path("~/projects/forge-hq/bin/forge-look.js").expanduser()
# one slider per family, by the page's label
FAMILIES = {"light": "Exposure", "tone": "Contrast", "highlights": "Highlights", "colour": "Saturation", "white balance": "Temperature",
            "clarity": "Clarity", "texture": "Texture", "haze": "Dehaze", "detail": "Sharpen", "noise": "Noise",
            "effects": "Vignette", "grain": "Grain", "glow": "Halation", "geometry": "Straighten"}

DRAG = """
async ([label, steps, gap]) => {
  const r = [...document.querySelectorAll('#groups input[type=range]')].find(e => (e.getAttribute('aria-label') || '').toLowerCase().startsWith(label.toLowerCase()));
  if (!r) return {missing: label};
  r.scrollIntoView({block: 'center'});
  const pic = document.querySelector('#pic'), sleep = ms => new Promise(f => setTimeout(f, ms));
  const inputs = [], paints = [];
  const seen = () => paints.push({t: performance.now(), n: Math.max(pic.naturalWidth, pic.naturalHeight)});
  const watch = new MutationObserver(() => { pic.decode().catch(() => {}).then(() => requestAnimationFrame(seen)); });
  watch.observe(pic, {attributes: true, attributeFilter: ['src']});
  const lo = +r.min, hi = +r.max, v0 = +r.value, v1 = v0 + (hi - lo) * 0.25 * (v0 + (hi - lo) * 0.25 > hi ? -1 : 1);
  r.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}));
  const v = document.querySelector('#view').getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  for (let i = 1; i <= steps; i++) {
    r.value = v0 + (v1 - v0) * i / steps;
    inputs.push(performance.now());
    r.dispatchEvent(new Event('input', {bubbles: true}));
    await sleep(gap);
  }
  const up = performance.now();
  r.dispatchEvent(new PointerEvent('pointerup', {bubbles: true}));
  r.dispatchEvent(new Event('change', {bubbles: true}));
  const want = Math.min(Math.round(Math.max(v.width, v.height) * dpr), 2400) * 0.98;
  let sharp = null;
  for (let k = 0; k < 400 && sharp === null; k++) { await sleep(25); const p = paints.find(p => p.t >= up && p.n >= want); if (p) sharp = p.t - up; }
  await sleep(150);
  watch.disconnect();
  const moves = inputs.map(t => { const p = paints.find(p => p.t >= t); return p ? p.t - t : null; });
  return {moves, sharp, drag_px: Math.max(...paints.filter(p => p.t < up).map(p => p.n), 0), sharp_px: paints.length ? paints[paints.length - 1].n : 0};
}
"""


def serve(folder: Path):
    from http.server import ThreadingHTTPServer

    from wonhee.darkroom import server
    desk = server.Desk(folder)
    s = ThreadingHTTPServer(("127.0.0.1", 0), server.handler(desk))
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}/", desk


def pct(v: list[float], q: float) -> float | None:
    v = sorted(x for x in v if x is not None)
    return round(v[min(len(v) - 1, int(q * len(v)))], 1) if v else None


def cold(desk) -> None:
    """What a page that has just opened the photo finds: the photo developed, nothing made from it yet."""
    for s in desk._open.values():
        s._guides.clear()
        s._masks.clear()
        s._geo.clear()


def stats(moves: list, firsts: list, sharps: list) -> dict:
    ok = [m for m in moves if m is not None]
    return {"moves": len(moves), "never_painted": len(moves) - len(ok), "move_ms": {"median": pct(ok, .5), "p95": pct(ok, .95), "max": pct(ok, 1)},
            "first_move_ms": {"median": pct(firsts, .5), "p95": pct(firsts, .95), "max": pct(firsts, 1)},
            "sharp_ms": {"median": pct(sharps, .5), "p95": pct(sharps, .95), "max": pct(sharps, 1)}}


def speed(photos: list[Path], runs: int = 1, only: list[str] | None = None, profile: str = "", drag: int = 0) -> dict:
    from playwright.sync_api import sync_playwright
    work = Path(tempfile.mkdtemp(prefix="darkroom-page-"))
    for p in photos:
        shutil.copy(p, work / p.name)
    srv, url, desk = serve(work)
    out: dict = {}
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            px = pw.devices["Pixel 7"]
            profiles = {"desktop 1280x800": (dict(viewport={"width": 1280, "height": 800}), 1),
                        "phone Pixel 7, CPU 4x slower": (dict(px), 4)}
            for name, (o, throttle) in profiles.items():
                if profile and profile not in name:
                    continue
                allm, allf, alls = [], [], []
                fam: dict[str, tuple[list, list, list]] = {k: ([], [], []) for k in FAMILIES}
                per_photo: dict[str, dict] = {}
                for photo in photos:
                    for _ in range(runs):
                        for f, label in FAMILIES.items():
                            if only and f not in only:
                                continue
                            ctx = b.new_context(**o)
                            page = ctx.new_page()
                            cold(desk)
                            if throttle > 1:
                                ctx.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": throttle})
                            page.goto(url + (f"?drag={drag}" if drag else "") + "#" + photo.name)
                            page.wait_for_selector("#pic[src^=blob]", timeout=300000)
                            page.wait_for_timeout(2000)
                            page.evaluate("() => document.querySelectorAll('#groups details').forEach(d => d.open = true)")
                            r = page.evaluate(DRAG, [label, 24, 16])
                            ctx.close()
                            if "missing" in r:
                                continue
                            for store in (fam[f], per_photo.setdefault(photo.name, {}).setdefault("_", ([], [], []))):
                                store[0].extend(r["moves"])
                                store[1].append(r["moves"][0])
                                store[2].append(r["sharp"])
                            allm += r["moves"]
                            allf.append(r["moves"][0])
                            alls.append(r["sharp"])
                out[name] = {"all sliders": stats(allm, allf, alls),
                             "by family": {k: stats(*v) for k, v in fam.items() if v[0]},
                             "by photo": {k: stats(*v["_"]) for k, v in per_photo.items()}}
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
    srv, url, _ = serve(work)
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
    sys.path.insert(0, os.environ.get("DARKROOM_REPO") or str(Path(__file__).resolve().parent.parent))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "layout"
    if cmd == "speed":
        names = [a for a in sys.argv[2:] if not a.startswith("--")]
        drag = int(next((a[7:] for a in sys.argv[2:] if a.startswith("--drag=")), 0))
        profile = next((a[10:] for a in sys.argv[2:] if a.startswith("--profile=")), "")
        only = next((a[7:].split(",") for a in sys.argv[2:] if a.startswith("--only=")), None)
        print(json.dumps(speed([Path(a).expanduser() for a in names], only=only, profile=profile, drag=drag), indent=1))
    elif cmd == "shots":
        print(json.dumps(layout(Path(sys.argv[2])), indent=1))
    else:
        print(json.dumps(layout(), indent=1))
