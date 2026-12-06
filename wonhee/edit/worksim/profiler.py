"""Worksim scene "profiler": a person hunting a memory leak in a DevTools-style Memory panel, for captions about leaks,
heap budgets and resource footprints (first use: "implementing a memory leak budget to preserve our enterprise-grade
resource footprint", AUT-76).

Muk, 2026-12-06: "the top video has to be the tool a real person would use for this caption's subject". Here that is
a browser memory profiler: a live JS-heap timeline already climbing at 0.0 s, a snapshot list the person adds to
("Take snapshot", the spinner, the size), a snapshot's constructor table they sort, filter, expand and select, a
retainers pane that traces the leak to its owner, a Comparison view between two snapshots, the garbage-collect button,
and a config file where they finally type `leakBudgetMB: 512` and save. The closing zoom-out shows the heap as a
perfect staircase under the budget line and a green "98% of leak budget used - on track" panel. Same time warp,
cursor and keystroke-audio contract as `drawio` / `agents` (keys.py reads press / keys / types). Spec:
examples/profiler_leak.json.
"""
from __future__ import annotations

import math
import random
import subprocess

from PIL import Image, ImageDraw, ImageFont

from wonhee.edit.worksim.drawio import ease

FPS = 30
WD, HD = 2160, 2000            # world pixels; the viewport (1080 x height) shows a zoomed crop of it
FONT = "/usr/share/fonts/truetype/liberation/Liberation"
_fc: dict = {}


def F(sz, mono=False, b=False):
    k = (round(sz), mono, b)
    if k not in _fc:
        fam = "Mono" if mono else "Sans"
        _fc[k] = ImageFont.truetype(f"{FONT}{fam}-{'Bold' if b else 'Regular'}.ttf", k[0])
    return _fc[k]


BG, PANEL, PANEL2, LINE = (30, 31, 34), (40, 41, 45), (50, 52, 57), (66, 69, 74)
TXT, DIM, BLUE, BLUE_F = (232, 234, 237), (150, 156, 164), (138, 180, 248), (44, 70, 112)
OK, WARN, ERR, PURPLE = (129, 201, 149), (253, 214, 99), (242, 139, 130), (197, 138, 249)

TOP = (0, 0, WD, 90)
SIDE = (0, 90, 430, HD)
TL = (430, 90, 1620, 720)               # heap timeline
DET = (430, 720, 1620, HD)              # snapshot detail
TBAR = (430, 720, 1620, 810)            # detail toolbar (view, filter)
TABLE_Y, ROW_H = 860, 54
RET = (430, 1560, 1620, HD)             # retainers pane
CFG = (1620, 90, WD, 900)               # config editor
BUD = (1620, 900, WD, 1420)             # budget panel
LOGP = (1620, 1420, WD, HD)             # findings
PRE = 50.0                              # seconds of recording that already exist at t = 0
A_HEAP, B_HEAP, STEPS = 128.0, 501.0, 14
COLS = {"summary": (("Constructor", 0), ("Distance", 600), ("Shallow Size", 730), ("Retained Size", 920)),
        "compare": (("Constructor", 0), ("# New", 500), ("# Deleted", 610), ("# Delta", 740), ("Alloc. Size", 850),
                    ("Size Delta", 980))}


def fmt(n):
    return f"{int(n):,}"


class Tl:
    """The scripted session. State is a function of sim time t: events are appended in order while building."""

    def __init__(s, spec: dict, total_hint: float = 300.0):
        s.spec, s.rng, s.t = spec, random.Random(spec.get("seed", 5)), 1.0
        s.T = total_hint
        s.vw, s.vh = 1080, int(spec.get("height", 1000))
        s.cams = [(0.0, 0.0, (1.55, 1025, 405), (1.55, 1025, 405))]
        s.pos = (s.vw * 0.55, s.vh * 0.35)
        s.curs = [(0.0, 0.0, s.pos, s.pos, 0)]
        s.press, s.keys, s.types = [], [], []
        s.ev: list[tuple] = [(-1.0, "select_snap", 2)]   # view events: (t, kind, arg)
        s.snaps = [{"t": t0, "done": t0 + 2.0} for t0 in spec.get("pre_snaps", [-38.0, -22.0, -9.0])]
        s.gc_t = s.cfg_t = s.cfg_saved = None
        s.notes: list[tuple] = []
        s.cfg_typing = None
        s.mouse_chart = True

    # ---- heap model (the whole joke is its shape) ----
    def floor(s, t):
        u = min(1.0, max(0.0, (t + PRE) / (s.T - TAIL_S + PRE)))
        x = u * STEPS
        k = int(x)
        val = 1.0 if k >= STEPS else (k + ease(min(1.0, (x - k) * 3.5))) / STEPS
        return A_HEAP + (B_HEAP - A_HEAP) * val

    def amp(s, t):
        if s.gc_t is None or t < s.gc_t:
            return 36.0
        return 2.5 + 33.5 * (1 - ease((t - s.gc_t) / 3.0))

    def heap(s, t):
        return s.floor(t) + s.amp(t) * ((t * 0.31) % 1.0) ** 1.6

    def used(s, t):
        return s.floor(t) + 1.0

    def snap_mb(s, i):
        return s.heap(s.snaps[i]["t"]) if s.snaps[i]["t"] < s.T else 0

    # ---- camera / cursor (same feel as drawio / agents) ----
    def cam_at(s, t):
        for (t0, t1, a, b) in reversed(s.cams):
            if t >= t0:
                u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                return (math.exp(math.log(a[0]) + (math.log(b[0]) - math.log(a[0])) * u),
                        a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
        return s.cams[0][2]

    def focus(s, box, z, dur=0.9):
        x0, y0, x1, y1 = box
        s.cams.append((s.t, s.t + dur, s.cam_at(s.t), (z, (x0 + x1) / 2, (y0 + y1) / 2)))

    def cam_end(s):
        return s.cams[-1][1]

    def to_screen(s, w, t):
        z, cx, cy = s.cam_at(t)
        k = z * s.vw / WD
        return (s.vw / 2 + (w[0] - cx) * k, s.vh / 2 + (w[1] - cy) * k)

    def move_w(s, w, dur=None):
        dur = max(dur or (0.3 + s.rng.uniform(0.1, 0.35)), s.cam_end() - s.t + 0.05)
        p = s.to_screen(w, s.t + dur)
        d = math.dist(s.pos, p)
        ang = math.atan2(p[1] - s.pos[1], p[0] - s.pos[0])
        o = s.rng.uniform(3, 9) if d > 120 else 0
        q = (p[0] + o * math.cos(ang), p[1] + o * math.sin(ang))
        s.curs.append((s.t, s.t + dur, s.pos, q, s.rng.randint(0, 9999))); s.t += dur
        if o:
            s.curs.append((s.t, s.t + 0.1, q, p, 1)); s.t += 0.1
        s.pos = p

    def click(s):
        s.press.append((s.t, s.t + 0.09)); s.t += 0.2

    def key(s, label, d=0.7):
        s.keys.append((s.t, s.t + d, label)); s.t += 0.2

    def type(s, tgt, text, per=0.07):
        d = max(0.5, len(text) * per * s.rng.uniform(0.85, 1.2))
        s.types.append((s.t, s.t + d, (tgt,), text)); s.t += d
        return d

    def wait(s, d):
        s.t += d * s.rng.uniform(0.8, 1.25)

    def hover(s, box, n=2):
        for _ in range(n):
            s.move_w((s.rng.uniform(box[0] + 100, box[2] - 100), s.rng.uniform(box[1] + 60, box[3] - 60)))
            s.wait(0.5)

    # ---- the table: rows for a snapshot at a time ----
    def view(s, t):
        v = {"snap": 0, "sort": "dist", "filt": "", "open": set(), "sel": None, "mode": "summary", "base": None}
        for e in s.ev:
            if e[0] > t:
                break
            _, kind, arg = e
            if kind == "select_snap":
                v.update(snap=arg, sort="dist", filt="", open=set(), sel=None, mode="summary", base=None)
            elif kind == "sort":
                v["sort"] = arg
            elif kind == "filt":
                v["filt"] = arg
            elif kind == "typef":       # a filter being typed shows as it is typed
                t0, t1, text = arg
                v["filt"] = text[: int(len(text) * min(1.0, (t - t0) / max(1e-3, t1 - t0)) + 0.5)]
            elif kind == "open":
                v["open"] = v["open"] | {arg}
            elif kind == "sel":
                v["sel"] = arg
            elif kind == "mode":
                v.update(mode=arg[0], base=arg[1], open=set(), sel=None, sort="delta")
        return v

    def rows(s, t):
        """The table as drawn at time t: [(y, kind, row_dict)], kind 'row' | 'child'."""
        v = s.view(t)
        sp = s.spec
        f = max(0.3, s.snap_mb(v["snap"]) / 300.0) if s.snaps[v["snap"]]["t"] < s.T else 1.0
        base_f = None
        if v["mode"] == "compare":
            base_f = max(0.3, s.snap_mb(v["base"]) / 300.0)
        out = []
        for c in sp["constructors"]:
            k = f if c.get("leak") else 1.0
            r = dict(c, count_i=int(c["count"] * k), shallow_i=int(c["shallow"] * 1e6 * k), ret_i=int(c["ret"] * 1e6 * k))
            if base_f is not None:
                kb = base_f if c.get("leak") else 1.0
                new = max(0, r["count_i"] - int(c["count"] * kb)) + (0 if c.get("leak") else 3 * (c["count"] % 7))
                dele = 0 if c.get("leak") else (c["count"] % 5) * 2
                r.update(new=new, dele=dele, delta=new - dele,
                         alloc=int(new * c["shallow"] * 1e6 / max(1, c["count"])), sdelta=int((new - dele) * c["shallow"] * 1e6 / max(1, c["count"])))
            out.append(r)
        if v["filt"]:
            out = [r for r in out if v["filt"].lower() in r["name"].lower()]
        key = {"dist": lambda r: (r["dist"], r["name"]), "shallow": lambda r: -r["shallow_i"],
               "retained": lambda r: -r["ret_i"], "name": lambda r: r["name"],
               "delta": lambda r: -r.get("delta", 0)}[v["sort"]]
        out.sort(key=key)
        res, y = [], TABLE_Y
        for r in out:
            res.append((y, "row", r)); y += ROW_H
            if r["name"] in v["open"]:
                for ch in sp.get("children", {}).get(r["name"], []):
                    cf = dict(ch, ret_i=int(ch["ret"] * 1e6 * f), shallow_i=int(ch["shallow"] * 1e6))
                    res.append((y, "child", cf)); y += ROW_H
        return res, v

    def row_y(s, name):
        for (y, _k, r) in s.rows(s.t + 0.01)[0]:
            if r["name"] == name:
                return y
        raise KeyError(f"row {name!r} not in the table at t={s.t:.1f}")

    # ---- actions ----
    def take_snapshot(s):
        s.focus((0, 330, SIDE[2], 1130), 1.9, 0.8)
        s.move_w((120, 430)); s.click()
        i = len(s.snaps)
        s.snaps.append({"t": s.t, "done": s.t + s.rng.uniform(1.6, 2.4)})
        s.t = s.snaps[-1]["done"] + 0.4
        s.move_w((110, 540 + 74 * min(i, 8) + 33), 0.5)
        s.click()
        s.ev.append((s.t, "select_snap", i)); s.t += 0.5
        s.focus((TBAR[0], TBAR[1], TBAR[2], TABLE_Y + 8 * ROW_H), 1.55, 0.9)
        s.notes.append((s.t, f"snapshot {i + 1}: {s.snap_mb(i):.0f} MB"))
        s.wait(1.2)

    def sort_by(s, key):
        xs = {"retained": 920, "shallow": 730, "dist": 600, "name": 0}
        s.focus((TBAR[0], TABLE_Y - 60, TBAR[2], TABLE_Y + 6 * ROW_H), 1.6, 0.7)
        s.move_w((DET[0] + 60 + xs[key] + 60, TABLE_Y - 25)); s.click()
        s.ev.append((s.t, "sort", key)); s.wait(0.9)

    def filter_by(s, text):
        s.focus((TBAR[0], TBAR[1], TBAR[2], TABLE_Y + 5 * ROW_H), 1.6, 0.7)
        s.move_w((TBAR[0] + 760, TBAR[1] + 46)); s.click()
        t0 = s.t
        d = s.type("f", text)
        s.ev.append((t0, "typef", (t0, t0 + d, text)))
        s.key("Enter"); s.ev.append((s.t, "filt", text)); s.wait(0.8)

    def clear_filter(s):
        s.move_w((TBAR[0] + 1120, TBAR[1] + 46)); s.click()
        s.ev.append((s.t, "filt", "")); s.wait(0.5)

    def expand(s, name):
        y = s.row_y(name)
        s.focus((TBAR[0], y - 100, TBAR[2], y + 6 * ROW_H), 1.6, 0.7)
        s.move_w((DET[0] + 30, y + ROW_H / 2)); s.click()
        s.ev.append((s.t, "open", name)); s.wait(0.9)

    def select(s, name):
        y = s.row_y(name)
        s.move_w((DET[0] + 330, y + ROW_H / 2)); s.click()
        s.ev.append((s.t, "sel", name))
        s.focus((RET[0], RET[1] - 520, RET[2], RET[3]), 1.5, 0.9)
        s.wait(2.4)
        s.hover((RET[0], RET[1], RET[2], RET[3]), 2)

    def compare(s, base):
        s.focus(TBAR, 2.0, 0.7)
        s.move_w((TBAR[0] + 140, TBAR[1] + 46)); s.click(); s.wait(0.4)
        s.move_w((TBAR[0] + 140, TBAR[1] + 130)); s.click()
        s.ev.append((s.t, "mode", ("compare", base))); s.wait(0.6)
        s.focus((TBAR[0], TBAR[1], TBAR[2], TABLE_Y + 7 * ROW_H), 1.55, 0.8)
        s.move_w((TBAR[0] + 760, TBAR[1] + 46)); s.click(); s.wait(0.4)
        s.move_w((TBAR[0] + 760, TBAR[1] + 130)); s.click(); s.wait(1.5)
        c0 = s.spec["constructors"][0]
        d_new = int(c0["count"] * (s.snap_mb(len(s.snaps) - 1) - s.snap_mb(base)) / 300.0)
        s.notes.append((s.t, f"diff {base + 1} to {len(s.snaps)}: +{fmt(d_new)} detached"))

    def collect_garbage(s):
        s.focus((0, 330, SIDE[2], 1130), 1.9, 0.8)
        s.move_w((310, 430)); s.click()
        s.gc_t = s.t; s.t += 0.4
        s.notes.append((s.t, "forced GC: footprint unchanged"))
        s.wait(1.0)

    def watch(s, secs):
        s.focus((TL[0], TL[1], TL[2], TL[3]), 1.5, 0.9)
        n = max(2, int(secs / 2.2))
        xs = sorted(s.rng.uniform(900, 1450) for _ in range(n))
        for x in xs:
            s.move_w((x, 330 + s.rng.randint(-50, 60)), 0.9); s.wait(secs / n - 0.9)

    def config(s, text):
        s.focus((CFG[0], CFG[1] + 60, CFG[2], CFG[1] + 520), 1.8, 0.9)
        s.move_w((CFG[0] + 420, CFG[1] + 300)); s.click(); s.wait(0.3)
        s.cfg_typing = (s.t, s.t + len(text) * 0.07)
        s.type("c", text, per=0.075); s.wait(0.4)
        s.key("Ctrl+S"); s.cfg_saved = s.t; s.cfg_t = s.t
        s.notes.append((s.t, "set " + text.strip().rstrip(",")))
        s.wait(1.4)
        s.focus((TL[0], TL[1], TL[2], TL[3]), 1.35, 1.0)
        s.move_w((1250, 300)); s.wait(2.0)

    def build(s):
        for step in s.spec["script"]:
            k = step[0]
            if k == "watch":
                s.watch(step[1])
            elif k == "snapshot":
                s.take_snapshot()
            elif k == "sort":
                s.sort_by(step[1])
            elif k == "filter":
                s.filter_by(step[1])
            elif k == "clearfilter":
                s.clear_filter()
            elif k == "expand":
                s.expand(step[1])
            elif k == "select":
                s.select(step[1])
            elif k == "compare":
                s.compare(step[1])
            elif k == "gc":
                s.collect_garbage()
            elif k == "config":
                s.config(step[1])
            elif k == "wait":
                s.t += step[1]
        s.focus((0, 0, WD, HD), 1.0, 2.0)          # the whole wall
        s.t += TAIL_S
        s.total = s.t
        return s


TAIL_S = 7.0


def cursor_at(tl, t):
    for (t0, t1, p0, p1, sd) in reversed(tl.curs):
        if t >= t0:
            u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            tr = (1 - abs(2 * u - 1)) * 1.6 if t1 > t0 else 0.5
            ph = sd * 12.9898 + t * 9
            return p0[0] + (p1[0] - p0[0]) * u + math.sin(ph) * tr, p0[1] + (p1[1] - p0[1]) * u + math.cos(ph * 1.3) * tr
    return tl.curs[0][2]


def typed(tl, t, tgt):
    out = ""
    for (a, b, g, text) in tl.types:
        if g == (tgt,) and a <= t:
            out = text[: int(len(text) * min(1.0, (t - a) / max(1e-3, b - a)) + 0.5)]
    return out


def _txt(d, xy, s, font, fill, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def _btn(d, box, label, fill, fg=TXT, font=None):
    d.rounded_rectangle(box, 8, fill=fill)
    _txt(d, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, font or F(26, b=True), fg, "mm")


def chart(d, tl, t):
    """Heap timeline: area + line of the JS heap, a DOM-nodes track, axes, budget line, snapshot markers."""
    x0, y0, x1, y1 = TL
    d.rectangle(TL, fill=BG)
    _txt(d, (x0 + 28, y0 + 22), "Memory", F(30, b=True), TXT)
    _txt(d, (x0 + 175, y0 + 28), "Allocation instrumentation on timeline", F(24), DIM)
    rec = int(t * 2) % 2 == 0
    d.ellipse([x1 - 330, y0 + 30, x1 - 308, y0 + 52], fill=ERR if rec else (120, 60, 56))
    _txt(d, (x1 - 296, y0 + 24), f"Recording  {int(t + PRE) // 60:02d}:{int(t + PRE) % 60:02d}", F(26, mono=True), TXT)
    px0, px1, py0, py1 = x0 + 150, x1 - 40, y0 + 110, y0 + 480            # plot area of the heap track
    tmax = max(t, 20.0)
    ymax = 600.0
    X = lambda tt: px0 + (tt + PRE) / (tmax + PRE) * (px1 - px0)  # noqa: E731
    Y = lambda v: py1 - v / ymax * (py1 - py0)  # noqa: E731
    for g in range(0, 601, 100):
        d.line([px0, Y(g), px1, Y(g)], fill=(52, 54, 58), width=2)
        _txt(d, (px0 - 16, Y(g)), f"{g} MB", F(22), DIM, "rm")
    n = 360
    pts = [(X(-PRE + (tmax + PRE) * i / n), Y(tl.heap(-PRE + (tmax + PRE) * i / n))) for i in range(n + 1)
           if -PRE + (tmax + PRE) * i / n <= t + 1e-6]
    if len(pts) > 1:
        d.polygon(pts + [(pts[-1][0], py1), (pts[0][0], py1)], fill=BLUE_F)
        d.line(pts, fill=BLUE, width=4)
        d.ellipse([pts[-1][0] - 9, pts[-1][1] - 9, pts[-1][0] + 9, pts[-1][1] + 9], fill=TXT)
    bud = tl.spec.get("budget_mb", 512)
    if tl.cfg_saved is not None and t >= tl.cfg_saved:           # the budget line appears when the config is saved
        _lx = min(1.0, (t - tl.cfg_saved) / 0.6)
        xe = px0 + (px1 - px0) * _lx
        for xx in range(int(px0), int(xe), 28):
            d.line([xx, Y(bud), min(xx + 16, xe), Y(bud)], fill=ERR, width=3)
        _txt(d, (px0 + 12, Y(bud) - 34), f"leak budget {bud} MB", F(24, b=True), ERR)
    for i, sn in enumerate(tl.snaps):                              # camera-flash markers where snapshots were taken
        if sn["t"] <= t:
            xs = X(sn["t"])
            d.line([xs, py0, xs, py1], fill=(100, 106, 120), width=2)
            d.rounded_rectangle([xs - 18, py0 - 36, xs + 18, py0 - 8], 6, fill=PANEL2)
            _txt(d, (xs, py0 - 22), str(i + 1), F(20, b=True), TXT, "mm")
    # nodes track
    ny0, ny1 = y0 + 520, y0 + 600
    _txt(d, (x0 + 28, ny0 + 8), "DOM Nodes", F(22), DIM)
    npts = []
    for i in range(0, n + 1, 2):
        tt = -PRE + (tmax + PRE) * i / n
        if tt <= t + 1e-6:
            v = (tl.floor(tt) - A_HEAP) / (B_HEAP - A_HEAP)
            npts.append((X(tt), ny1 - 6 - (ny1 - ny0 - 14) * (0.12 + 0.88 * v)))
    if len(npts) > 1:
        d.line(npts, fill=PURPLE, width=3)
    _txt(d, (x1 - 40, ny0 + 8), f"{int(9000 + 61000 * (tl.floor(t) - A_HEAP) / (B_HEAP - A_HEAP)):,} nodes", F(22, mono=True), PURPLE, "ra")
    for k in range(0, int(tmax + PRE) + 1, 50 if tmax + PRE > 120 else 10):
        _txt(d, (X(k - PRE), py1 + 14), f"{k}s", F(20), DIM, "ma")
    _txt(d, (x0 + 28, y0 + 70), "JS Heap", F(24, b=True), BLUE)
    _txt(d, (x0 + 150, y0 + 70), f"{tl.heap(t):6.1f} MB", F(26, mono=True, b=True), TXT)
    return X, Y, (px0, px1, py0, py1)


def world(tl: Tl, t: float, cur_w=None) -> Image.Image:
    im = Image.new("RGB", (WD, HD), BG); d = ImageDraw.Draw(im)
    sp = tl.spec
    # top bar: browser devtools tabs
    d.rectangle(TOP, fill=PANEL); d.line([0, 90, WD, 90], fill=LINE, width=2)
    x = 28
    for tab in ("Elements", "Console", "Sources", "Network", "Performance", "Memory", "Application"):
        on = tab == "Memory"
        w = d.textlength(tab, font=F(30, b=on))
        _txt(d, (x, 28), tab, F(30, b=on), BLUE if on else DIM)
        if on:
            d.line([x, 86, x + w, 86], fill=BLUE, width=5)
        x += w + 52
    _txt(d, (WD - 28, 30), sp.get("page", "checkout-web · prod-eu-2"), F(26), DIM, "ra")
    # sidebar: profiles
    d.rectangle(SIDE, fill=PANEL); d.line([SIDE[2], SIDE[1], SIDE[2], SIDE[3]], fill=LINE, width=2)
    _txt(d, (28, 118), "Select profiling type", F(24, b=True), DIM)
    for i, lab in enumerate(("Heap snapshot", "Allocation instrumentation on timeline", "Allocation sampling")):
        on = i == 1
        yy = 166 + i * 52
        d.ellipse([28, yy + 6, 50, yy + 28], outline=BLUE if on else DIM, width=3)
        if on:
            d.ellipse([34, yy + 12, 44, yy + 22], fill=BLUE)
        _txt(d, (64, yy + 2), lab if len(lab) < 30 else "Allocation instrumentation…", F(24), TXT if on else DIM)
    _btn(d, [28, 380, 220, 460], "Take snapshot", (26, 115, 232))
    d.rounded_rectangle([250, 380, 390, 460], 8, fill=PANEL2)
    _txt(d, (320, 420), "Collect GC", F(22, b=True), TXT, "mm")
    _txt(d, (28, 490), "HEAP SNAPSHOTS", F(22, b=True), DIM)
    v = tl.view(t)
    for i, sn in enumerate(tl.snaps[:9] if len(tl.snaps) <= 9 else tl.snaps[-9:]):
        idx = i if len(tl.snaps) <= 9 else len(tl.snaps) - 9 + i
        if sn["t"] > t:
            continue
        yy = 540 + 74 * i
        sel = idx == v["snap"]
        d.rectangle([0, yy, SIDE[2] - 2, yy + 66], fill=(52, 74, 112) if sel else PANEL)
        _txt(d, (28, yy + 8), f"Snapshot {idx + 1}", F(26, b=True), TXT)
        if t < sn["done"]:
            a0 = (t * 420) % 360
            d.arc([SIDE[2] - 62, yy + 20, SIDE[2] - 34, yy + 48], a0, a0 + 270, fill=BLUE, width=4)
            _txt(d, (28, yy + 38), "Taking snapshot…", F(20), DIM)
        else:
            mb = tl.snap_mb(idx)
            _txt(d, (28, yy + 38), f"{mb:.1f} MB", F(22, mono=True), DIM)
            _txt(d, (SIDE[2] - 28, yy + 38), f"{sn['t'] + PRE:.0f}s", F(20), DIM, "ra")
    # timeline
    X, Y, plot = chart(d, tl, t)
    d.line([TL[0], TL[3], TL[2], TL[3]], fill=LINE, width=2)
    # snapshot detail
    d.rectangle(DET, fill=BG)
    d.rectangle(TBAR, fill=PANEL); d.line([TBAR[0], TBAR[3], TBAR[2], TBAR[3]], fill=LINE, width=2)
    mode = "Comparison" if v["mode"] == "compare" else "Summary"
    d.rounded_rectangle([TBAR[0] + 20, TBAR[1] + 18, TBAR[0] + 260, TBAR[1] + 74], 8, fill=PANEL2)
    _txt(d, (TBAR[0] + 40, TBAR[1] + 46), mode + "  ▼", F(26, b=True), TXT, "lm")
    if v["mode"] == "compare":
        _txt(d, (TBAR[0] + 290, TBAR[1] + 46), f"vs  Snapshot {v['base'] + 1}  ▼", F(26), BLUE, "lm")
    d.rounded_rectangle([TBAR[0] + 640, TBAR[1] + 18, TBAR[0] + 1130, TBAR[1] + 74], 8, outline=LINE, fill=(24, 25, 28), width=2)
    ft = v["filt"]
    cur = "▌" if int(t * 2.4) % 2 == 0 and any(a <= t < b + 0.3 for (a, b, g, _x) in tl.types if g == ("f",)) else ""
    _txt(d, (TBAR[0] + 660, TBAR[1] + 46), (ft + cur) if (ft or cur) else "Class filter", F(26, mono=bool(ft)), TXT if ft else DIM, "lm")
    cx_, cy_ = TBAR[0] + 1160, TBAR[1] + 46
    d.line([cx_ - 9, cy_ - 9, cx_ + 9, cy_ + 9], fill=DIM, width=3); d.line([cx_ - 9, cy_ + 9, cx_ + 9, cy_ - 9], fill=DIM, width=3)
    cols = COLS[v["mode"]]
    d.rectangle([DET[0], TABLE_Y - 52, DET[2], TABLE_Y - 2], fill=PANEL2)
    for lab, off in cols:
        on = (lab.startswith("Retained") and v["sort"] == "retained") or (lab.startswith("Shallow") and v["sort"] == "shallow") \
            or (lab == "# Delta" and v["sort"] == "delta")
        _txt(d, (DET[0] + 60 + off, TABLE_Y - 27), lab + (" ▼" if on else ""), F(24, b=True), BLUE if on else DIM, "lm")
    rows, _v = tl.rows(t)
    heap_now = max(1.0, tl.snap_mb(v["snap"]) * 1e6)
    for (y, kind, r) in rows:
        if y > TBAR[3] + 700 + 8 * 4 or y + ROW_H > RET[1] - 6:
            continue
        issel = v["sel"] == r["name"]
        if issel:
            d.rectangle([DET[0], y, DET[2], y + ROW_H - 2], fill=(52, 74, 112))
        ind = 56 if kind == "child" else 0
        if kind == "row" and sp.get("children", {}).get(r["name"]):
            _txt(d, (DET[0] + 24, y + ROW_H / 2), "▼" if r["name"] in v["open"] else "►", F(26), DIM, "lm")
        name = r["name"] + (f"  ×{fmt(r['count_i'])}" if kind == "row" else "")
        _txt(d, (DET[0] + 60 + ind, y + ROW_H / 2), name[:39 - (4 if ind else 0)], F(23, mono=True),
             (BLUE if r.get("leak") and kind == "row" else TXT), "lm")
        if v["mode"] == "compare" and kind == "row":
            vals = [(500, f"+{fmt(r['new'])}", OK if r["new"] else DIM), (610, fmt(r["dele"]), DIM),
                    (740, f"{r['delta']:+,}", ERR if r["delta"] > 1000 else DIM), (850, fmt(r["alloc"]), TXT),
                    (980, f"{r['sdelta']:+,}", ERR if r["sdelta"] > 1e6 else DIM)]
            for off, tx, col in vals:
                _txt(d, (DET[0] + 60 + off, y + ROW_H / 2), tx, F(22, mono=True), col, "lm")
        elif v["mode"] == "summary":
            _txt(d, (DET[0] + 60 + 600, y + ROW_H / 2), str(r["dist"]), F(22, mono=True), DIM, "lm")
            _txt(d, (DET[0] + 60 + 730, y + ROW_H / 2), fmt(r["shallow_i"]), F(22, mono=True), TXT, "lm")
            pct = 100 * r["ret_i"] / heap_now
            _txt(d, (DET[0] + 60 + 920, y + ROW_H / 2), f"{fmt(r['ret_i'])}  {pct:.0f}%", F(22, mono=True), TXT, "lm")
        d.line([DET[0], y + ROW_H - 1, DET[2], y + ROW_H - 1], fill=(44, 46, 50), width=1)
    # retainers
    d.rectangle(RET, fill=PANEL); d.line([RET[0], RET[1], RET[2], RET[1]], fill=LINE, width=2)
    _txt(d, (RET[0] + 28, RET[1] + 20), "Retainers", F(26, b=True), DIM)
    if v["sel"]:
        parent = next((p_ for p_, ch in sp.get("children", {}).items() if any(c["name"] == v["sel"] for c in ch)), None)
        chain = sp.get("retainers", {}).get(parent, [])
        sel_t = max([e[0] for e in tl.ev if e[1] == "sel" and e[0] <= t] + [t])
        for i, (rel, holder, dist) in enumerate(chain):
            if t < sel_t + 0.2 + 0.28 * i:
                break
            yy = RET[1] + 76 + i * 54
            _txt(d, (RET[0] + 40 + 28 * i, yy), "►", F(24), DIM, "lm")
            _txt(d, (RET[0] + 76 + 28 * i, yy), f"{rel} in ", F(24, mono=True), DIM, "lm")
            wid = d.textlength(f"{rel} in ", font=F(24, mono=True))
            _txt(d, (RET[0] + 76 + 28 * i + wid, yy), holder, F(24, mono=True), WARN if i == len(chain) - 1 else TXT, "lm")
            _txt(d, (RET[2] - 40, yy), f"d {dist}", F(22, mono=True), DIM, "rm")
    else:
        _txt(d, (RET[0] + 28, RET[1] + 80), "Select an object to see what keeps it alive", F(24), DIM)
    # config editor
    d.rectangle(CFG, fill=BG); d.line([CFG[0], CFG[1], CFG[0], CFG[3]], fill=LINE, width=2)
    d.rectangle([CFG[0], CFG[1], CFG[2], CFG[1] + 56], fill=PANEL)
    saved = tl.cfg_saved is not None and t >= tl.cfg_saved
    ctext = typed(tl, t, "c")
    dirty = bool(ctext) and not saved
    _txt(d, (CFG[0] + 24, CFG[1] + 28), "leak-budget.config.ts" + ("  ●" if dirty else ""), F(25, b=True), TXT, "lm")
    if saved:
        _txt(d, (CFG[2] - 24, CFG[1] + 28), "All changes saved", F(22, b=True), OK, "rm")
    lines = sp.get("config_lines", [])
    yy = CFG[1] + 96
    for i, ln in enumerate(lines):
        _txt(d, (CFG[0] + 24, yy), f"{i + 1:>2}", F(22, mono=True), (90, 96, 106), "lm")
        if ln == "@budget":
            shown = ctext
            caret = "▌" if int(t * 2.4) % 2 == 0 and tl.cfg_typing and tl.cfg_typing[0] - 0.8 <= t < tl.cfg_typing[1] + 1.2 else ""
            _txt(d, (CFG[0] + 90, yy), "  " + shown + caret, F(26, mono=True), TXT if shown else DIM, "lm")
        else:
            col = BLUE if ln.lstrip().startswith(("export", "import")) else TXT
            _txt(d, (CFG[0] + 90, yy), ln, F(26, mono=True), col, "lm")
        yy += 60
    # budget panel
    d.rectangle(BUD, fill=PANEL); d.line([BUD[0], BUD[1], BUD[2], BUD[1]], fill=LINE, width=2)
    _txt(d, (BUD[0] + 30, BUD[1] + 26), "LEAK BUDGET", F(26, b=True), DIM)
    bud = sp.get("budget_mb", 512)
    if saved:
        pct = round(100 * tl.used(t) / bud)
        _txt(d, (BUD[0] + 30, BUD[1] + 160), f"{pct}%", F(130, b=True), OK, "lm")
        _txt(d, (BUD[0] + 30, BUD[1] + 252), "of leak budget used", F(40, b=True), OK, "lm")
        _txt(d, (BUD[0] + 30, BUD[1] + 302), "· on track", F(40, b=True), OK, "lm")
        bx0, bx1 = BUD[0] + 30, BUD[2] - 30
        d.rounded_rectangle([bx0, BUD[1] + 350, bx1, BUD[1] + 386], 10, fill=(60, 64, 70))
        d.rounded_rectangle([bx0, BUD[1] + 350, bx0 + (bx1 - bx0) * min(1.0, tl.used(t) / bud), BUD[1] + 386], 10, fill=OK)
        _txt(d, (bx0, BUD[1] + 420), f"{tl.used(t):.0f} / {bud} MB", F(30, mono=True, b=True), TXT, "lm")
        _txt(d, (bx0, BUD[1] + 470), "budget owner: nobody · next review: Q3", F(24), DIM, "lm")
    else:
        _txt(d, (BUD[0] + 30, BUD[1] + 170), "no budget set", F(56, b=True), DIM, "lm")
        _txt(d, (BUD[0] + 30, BUD[1] + 262), "heap is growing, nobody is worried yet", F(28), DIM, "lm")
    # findings
    d.rectangle(LOGP, fill=BG); d.line([LOGP[0], LOGP[1], LOGP[2], LOGP[1]], fill=LINE, width=2)
    _txt(d, (LOGP[0] + 30, LOGP[1] + 22), "FINDINGS", F(26, b=True), DIM)
    shown = [nt for nt in tl.notes if nt[0] <= t][-8:]
    yy = LOGP[1] + 78
    for (nt0, tx) in shown:
        _txt(d, (LOGP[0] + 30, yy), "• " + tx, F(25, mono=True), TXT if t - nt0 > 1.5 else WARN, "lm")
        yy += 56
    # hover crosshair on the timeline (a profiler always shows the value under the pointer)
    if cur_w and plot[0] < cur_w[0] < plot[1] and plot[2] - 30 < cur_w[1] < plot[3] + 40:
        px0, px1, py0, py1 = plot
        tmax = max(t, 20.0)
        tt = (cur_w[0] - px0) / (px1 - px0) * (tmax + PRE) - PRE
        if tt <= t:
            xx, vv = cur_w[0], tl.heap(tt)
            d.line([xx, py0, xx, py1], fill=(200, 205, 215), width=2)
            d.ellipse([xx - 8, Y(vv) - 8, xx + 8, Y(vv) + 8], fill=TXT)
            bx = min(xx + 16, px1 - 270)
            d.rounded_rectangle([bx, py0 + 8, bx + 250, py0 + 100], 8, fill=(18, 19, 21), outline=LINE)
            _txt(d, (bx + 16, py0 + 32), f"{vv:.1f} MB", F(30, mono=True, b=True), TXT, "lm")
            _txt(d, (bx + 16, py0 + 72), f"t = {tt + PRE:.1f}s", F(22), DIM, "lm")
    return im


def frame(tl: Tl, t: float) -> Image.Image:
    z, cx, cy = tl.cam_at(t)
    w_ = WD / z
    h_ = w_ * tl.vh / tl.vw
    if h_ > HD:
        h_ = HD; w_ = h_ * tl.vw / tl.vh
    x0 = min(max(0, cx - w_ / 2), WD - w_); y0 = min(max(0, cy - h_ / 2), HD - h_)
    sx, sy = cursor_at(tl, t)
    cur_w = (x0 + sx * w_ / tl.vw, y0 + sy * h_ / tl.vh)
    im = world(tl, t, cur_w).crop((int(x0), int(y0), int(x0 + w_), int(y0 + h_))).resize((tl.vw, tl.vh), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    for (k0, k1, lab) in tl.keys:
        if k0 <= t < k1:
            w = d.textlength(lab, font=F(17, b=True)) + 34
            d.rounded_rectangle([tl.vw - w - 26, tl.vh - 70, tl.vw - 26, tl.vh - 24], 10, fill=(60, 60, 60))
            d.text((tl.vw - w / 2 - 26, tl.vh - 47), lab, font=F(17, b=True), fill=(255, 255, 255), anchor="mm")
    pr = any(a <= t < b for a, b in tl.press); s = 1.5 * (0.86 if pr else 1)
    pts = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12.5), (13, 12.5)]
    poly = [(sx + x_ * s, sy + y_ * s) for x_, y_ in pts]
    d.polygon([(x_ + 2, y_ + 3) for x_, y_ in poly], fill=(0, 0, 0)); d.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))
    d.line(poly + [poly[0]], fill=(0, 0, 0), width=2)
    return im


def timeline(spec):
    tl = Tl(spec).build()
    return Tl(spec, total_hint=tl.total).build()     # the staircase is fitted to the real length: second pass


def sim_time(tl, v, secs, start=0.0, tail_v=2.2):
    tail_start, main_v = tl.total - TAIL_S, secs - tail_v
    return start + (tail_start - start) * v / main_v if v < main_v else tail_start + TAIL_S * (v - main_v) / tail_v


def video_time(tl, s, secs, start=0.0, tail_v=2.2):
    tail_start, main_v = tl.total - TAIL_S, secs - tail_v
    return (s - start) * main_v / (tail_start - start) if s < tail_start else main_v + (s - tail_start) * tail_v / TAIL_S


def still(spec, at, out):
    tl = timeline(spec); frame(tl, at * tl.total).save(out); return tl.total


def render(spec, out, secs=14.0, start=0.0, tail_v=2.2):
    tl = timeline(spec); n = int(secs * FPS)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{tl.vw}x{tl.vh}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out],
                          stdin=subprocess.PIPE)
    for k in range(n):
        ff.stdin.write(frame(tl, sim_time(tl, k / FPS, secs, start, tail_v)).tobytes())
    ff.stdin.close(); ff.wait()
    return f"sim {tl.total:.0f}s -> {secs:.0f}s (x{tl.total / secs:.1f}), {tl.vw}x{tl.vh}: {out}"
