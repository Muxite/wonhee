"""Worksim scene "devtools": Chrome DevTools, docked as a real person would have it, for captions about memory leaks,
heap budgets and footprints (AUT-76 v5: "implementing a memory leak budget to preserve our enterprise-grade resource
footprint").

Muk, 2026-12-06 (round 2): DevTools has no canvas zoom, so there is no camera: the whole window sits fixed on screen,
legible at 1080 px, and only the cursor and the app move. What is on screen is what Chrome really shows:

- the Memory panel: a left sidebar (record / clear / collect-garbage icons, the HEAP SNAPSHOTS list with sizes and a
  "Taking snapshot..." spinner), a toolbar (Summary / Comparison dropdown, "Class filter", "All objects" or the
  base-snapshot dropdown), the constructor table (Distance, Shallow Size, Retained Size; "Detached" rows in red; # New /
  # Deleted / # Delta / Size Delta when comparing) and the Retainers pane under it;
- the bottom drawer with two tabs: Performance monitor (CPU usage, JS heap size and DOM Nodes graphs, already
  climbing at 0.0 s) and Console (the person types `window.leakBudgetMB = 512`, the app then logs
  `[leak-budget] NN% of leak budget used · on track` after every snapshot, the last one in a big %c style).

Same time warp, cursor and keystroke-audio contract as `profiler` (keys.py reads press / keys / types); the heap model,
cursor and typed-text helpers are reused from it. Spec: examples/devtools_leak.json.
"""
from __future__ import annotations

import math
import subprocess

from PIL import Image, ImageDraw

from wonhee.edit.worksim import profiler as P
from wonhee.edit.worksim.drawio import ease
from wonhee.edit.worksim.profiler import (BG, BLUE, BLUE_F, DIM, ERR, F, LINE, OK, PANEL, PANEL2, PURPLE, TXT, WARN,
                                          FPS, TAIL_S, cursor_at, fmt, typed)

W, H = 1080, 1000
TABBAR_H = 56
SIDE_W = 270
TOOL_Y0, TOOL_Y1 = 56, 108
HEAD_Y0, HEAD_Y1 = 108, 146
ROW0, ROW_H = 146, 38
RET_Y0 = 496
DRAW_Y0, DRAW_TAB_Y1 = 716, 758
VIEW_DD, FILT, BASE_DD = (284, 66, 444, 98), (456, 66, 702, 98), (716, 66, 1064, 98)
REC_ICON, CLR_ICON, GC_ICON = (36, 82), (96, 82), (156, 82)
CON_TAB, PERF_TAB = (75, 737), (265, 737)
LOG_TOP, LOG_BOT = 798, 954
COLX = {"summary": (("Constructor", 306), ("Distance", 668), ("Shallow Size", 772), ("Retained Size", 895)),
        "compare": (("Constructor", 306), ("# New", 668), ("# Deleted", 772), ("# Delta", 868), ("Size Delta", 952))}
SORTX = {"retained": 895, "shallow": 772, "dist": 668, "name": 306}
GREEN_TXT = (129, 201, 149)
WARN_BG, WARN_FG = (51, 42, 0), (255, 226, 150)
PRELOGS = [("info", "[HMR] connected", "client.js:112"),
           ("warn", "[Violation] 'message' handler took 212ms", "checkout.js:3391"),
           ("info", "[footprint] sampled heap 131.2 MB (dom 9,182)", "footprint.ts:27"),
           ("warn", "Detached DOM tree: 3 nodes held by an observer", "toast.ts:88")]


class Tl(P.Tl):
    """Profiler session on a fixed (camera-less) screen. Heap model, rows and view state come from profiler.Tl."""

    def __init__(s, spec: dict, total_hint: float = 300.0):
        super().__init__(spec, total_hint)
        s.vw, s.vh = W, H
        s.pos = (760.0, 430.0)
        s.curs = [(0.0, 0.0, s.pos, s.pos, 0)]
        s.logs = [(-100.0 + i, k, tx, src, False) for i, (k, tx, src) in enumerate(PRELOGS)]
        s.budget_t = None
        s.total = total_hint

    # no camera: world coordinates are screen coordinates
    def to_screen(s, w, t):
        return w

    def focus(s, *a, **k):
        pass

    def cam_end(s):
        return 0.0

    def pct(s, t):
        return round(100 * s.used(t) / s.spec.get("budget_mb", 512))

    # ---- the table (the profiler's rows with this layout's geometry) ----
    def rows(s, t):
        v = s.view(t)
        sp = s.spec
        f = max(0.3, s.snap_mb(v["snap"]) / 300.0) if s.snaps[v["snap"]]["t"] < s.T else 1.0
        base_f = max(0.3, s.snap_mb(v["base"]) / 300.0) if v["mode"] == "compare" else None
        out = []
        for c in sp["constructors"]:
            k = f if c.get("leak") else 1.0
            r = dict(c, count_i=int(c["count"] * k), shallow_i=int(c["shallow"] * 1e6 * k), ret_i=int(c["ret"] * 1e6 * k))
            if base_f is not None:
                kb = base_f if c.get("leak") else 1.0
                new = max(0, r["count_i"] - int(c["count"] * kb)) + (0 if c.get("leak") else 3 * (c["count"] % 7))
                dele = 0 if c.get("leak") else (c["count"] % 5) * 2
                r.update(new=new, dele=dele, delta=new - dele,
                         sdelta=int((new - dele) * c["shallow"] * 1e6 / max(1, c["count"])))
            out.append(r)
        if v["filt"]:
            out = [r for r in out if v["filt"].lower() in r["name"].lower()]
        key = {"dist": lambda r: (r["dist"], r["name"]), "shallow": lambda r: -r["shallow_i"],
               "retained": lambda r: -r["ret_i"], "name": lambda r: r["name"],
               "delta": lambda r: -r.get("delta", 0)}[v["sort"]]
        out.sort(key=key)
        res, y = [], ROW0
        for r in out:
            res.append((y, "row", r)); y += ROW_H
            if r["name"] in v["open"]:
                for ch in sp.get("children", {}).get(r["name"], []):
                    res.append((y, "child", dict(ch, ret_i=int(ch["ret"] * 1e6 * f), shallow_i=int(ch["shallow"] * 1e6))))
                    y += ROW_H
        return res, v

    def menu(s, t):
        m = None
        for e in s.ev:
            if e[0] > t:
                break
            if e[1] == "menu":
                m = e[2]
        return m

    def drawer(s, t):
        d = "perf"
        for e in s.ev:
            if e[0] > t:
                break
            if e[1] == "drawer":
                d = e[2]
        return d

    def snap_y(s, i):
        n = len(s.snaps)
        first = max(0, n - 8)
        return 154 + 66 * (i - first)

    # ---- actions: all in screen space, no camera ----
    def idle(s, box, secs):
        n = max(1, int(secs / 2.0))
        for _ in range(n):
            s.move_w((s.rng.uniform(box[0], box[2]), s.rng.uniform(box[1], box[3])), 0.8)
            s.wait(max(0.1, secs / n - 0.8))

    def take_snapshot(s):
        s.move_w((REC_ICON[0] + 4, REC_ICON[1] + 2)); s.wait(0.5); s.click()
        i = len(s.snaps)
        s.snaps.append({"t": s.t, "done": s.t + s.rng.uniform(1.6, 2.4)})
        s.move_w((140, s.snap_y(i) + 30), 0.6)
        s.t = max(s.t, s.snaps[-1]["done"] + 0.3)
        s.ev.append((s.t, "select_snap", i))
        if s.budget_t is not None:
            s.logs.append((s.t + 0.2, "info", f"[footprint] sampled heap {s.snap_mb(i):.1f} MB (dom {int(9000 + 61000 * (s.floor(s.t) - P.A_HEAP) / (P.B_HEAP - P.A_HEAP)):,})", "footprint.ts:27", False))
            s.logs.append((s.t + 0.5, "pct", f"[leak-budget] {s.pct(s.t)}% of leak budget used · on track", "leak-budget.ts:58", False))
        s.move_w((820, 300), 0.7)
        s.wait(1.1)

    def sort_by(s, key):
        s.move_w((SORTX[key] + 50, (HEAD_Y0 + HEAD_Y1) / 2)); s.click()
        s.ev.append((s.t, "sort", key)); s.wait(0.9)

    def filter_by(s, text):
        s.move_w(((FILT[0] + FILT[2]) / 2, (FILT[1] + FILT[3]) / 2)); s.click()
        t0 = s.t
        d = s.type("f", text)
        s.ev.append((t0, "typef", (t0, t0 + d, text)))
        s.key("Enter"); s.ev.append((s.t, "filt", text)); s.wait(0.8)

    def clear_filter(s):
        s.move_w((FILT[2] - 18, (FILT[1] + FILT[3]) / 2)); s.click()
        s.ev.append((s.t, "filt", "")); s.wait(0.5)

    def expand(s, name):
        y = s.row_y(name)
        s.move_w((SIDE_W + 26, y + ROW_H / 2)); s.click()
        s.ev.append((s.t, "open", name)); s.wait(0.9)

    def select(s, name):
        y = s.row_y(name)
        s.move_w((SIDE_W + 130, y + ROW_H / 2)); s.click()
        s.ev.append((s.t, "sel", name)); s.wait(2.2)
        s.move_w((SIDE_W + 300, RET_Y0 + 110), 0.8); s.wait(0.7)
        s.move_w((SIDE_W + 330, RET_Y0 + 180), 0.7); s.wait(0.7)

    def compare(s, base):
        cur = len(s.snaps) - 1
        s.move_w((VIEW_DD[0] + 70, (VIEW_DD[1] + VIEW_DD[3]) / 2)); s.click()
        s.ev.append((s.t, "menu", "view")); s.wait(0.5)
        s.move_w((VIEW_DD[0] + 70, HEAD_Y0 - 4 + 38 + 19), 0.4); s.click()
        s.ev.append((s.t, "mode", ("compare", cur - 1))); s.ev.append((s.t, "menu", None)); s.wait(0.6)
        s.move_w(((BASE_DD[0] + BASE_DD[2]) / 2, (BASE_DD[1] + BASE_DD[3]) / 2)); s.click()
        s.ev.append((s.t, "menu", "base")); s.wait(0.5)
        opts = [i for i in range(cur)][-7:]
        s.move_w((BASE_DD[0] + 120, HEAD_Y0 - 4 + 38 * opts.index(base) + 19), 0.5); s.click()
        s.ev.append((s.t, "mode", ("compare", base))); s.ev.append((s.t, "menu", None)); s.wait(1.6)

    def collect_garbage(s):
        s.move_w((GC_ICON[0] + 4, GC_ICON[1] + 2)); s.wait(0.6); s.click()
        s.gc_t = s.t; s.t += 0.4
        s.wait(1.2)

    def watch(s, secs):
        box = (320, 300, 900, 440) if s.budget_t is None else (320, 250, 900, 420)
        s.idle(box, secs)

    def budget(s, text):
        s.move_w(CON_TAB); s.click(); s.ev.append((s.t, "drawer", "console")); s.wait(0.6)
        s.move_w((520, 978)); s.click(); s.wait(0.3)
        t0 = s.t
        s.type("c", text, per=0.075)
        s.cfg_typing = (t0, s.t)
        s.wait(0.4)
        s.key("Enter"); s.cfg_saved = s.cfg_t = s.t
        s.logs.append((s.t, "cmd", text, "", False))
        s.logs.append((s.t + 0.15, "res", "512", "", False))
        s.logs.append((s.t + 1.1, "info", f"[leak-budget] budget set: {s.spec.get('budget_mb', 512)} MB (owner: none)", "leak-budget.ts:14", False))
        s.budget_t = s.t
        s.wait(1.8)
        s.move_w((800, 330), 0.8)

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
            elif k in ("budget", "config"):
                s.budget(step[1])
            elif k == "wait":
                s.t += step[1]
        s.logs.append((s.t + 0.4, "pct", f"{s.pct(s.t + TAIL_S)}% of leak budget used · on track", "leak-budget.ts:58", True))
        s.t += TAIL_S
        s.total = s.t
        return s


# ---------------------------------------------------------------- drawing
def _t(d, xy, s, font, fill, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def _dd(d, box, label, hot=False, font=None):
    d.rounded_rectangle(box, 4, fill=PANEL2 if not hot else (62, 66, 74), outline=LINE)
    _t(d, (box[0] + 12, (box[1] + box[3]) / 2), label, font or F(20), TXT, "lm")
    cx, cy = box[2] - 16, (box[1] + box[3]) / 2
    d.polygon([(cx - 6, cy - 3), (cx + 6, cy - 3), (cx, cy + 4)], fill=DIM)


def _tri(d, x, y, down, col=DIM):
    if down:
        d.polygon([(x - 6, y - 4), (x + 6, y - 4), (x, y + 5)], fill=col)
    else:
        d.polygon([(x - 4, y - 7), (x - 4, y + 7), (x + 5, y)], fill=col)


def _tabs(d, tl, t):
    d.rectangle([0, 0, W, TABBAR_H], fill=PANEL); d.line([0, TABBAR_H, W, TABBAR_H], fill=LINE, width=2)
    x = 20
    for tab in ("Elements", "Console", "Sources", "Network", "Performance", "Memory", "Application", "»"):
        on = tab == "Memory"
        w = d.textlength(tab, font=F(22, b=on))
        _t(d, (x, 28), tab, F(22, b=on), BLUE if on else TXT if tab == "»" else DIM, "lm")
        if on:
            d.line([x - 2, TABBAR_H - 2, x + w + 2, TABBAR_H - 2], fill=BLUE, width=4)
        x += w + 28
    for k in range(3):                                                 # the kebab menu
        d.ellipse([W - 28, 19 + k * 9, W - 24, 23 + k * 9], fill=DIM)
    d.line([W - 62, 20, W - 48, 34], fill=DIM, width=2); d.line([W - 62, 34, W - 48, 20], fill=DIM, width=2)


def _sidebar(d, tl, t, v, cur):
    d.rectangle([0, TOOL_Y0, SIDE_W, DRAW_Y0], fill=PANEL); d.line([SIDE_W, TOOL_Y0, SIDE_W, DRAW_Y0], fill=LINE, width=2)
    d.line([0, TOOL_Y1, SIDE_W, TOOL_Y1], fill=LINE, width=2)
    x, y = REC_ICON
    d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(240, 90, 80))                     # take heap snapshot
    x, y = CLR_ICON
    d.ellipse([x - 12, y - 12, x + 12, y + 12], outline=DIM, width=3); d.line([x - 9, y + 9, x + 9, y - 9], fill=DIM, width=3)
    x, y = GC_ICON
    d.polygon([(x - 10, y - 6), (x + 10, y - 6), (x + 8, y + 13), (x - 8, y + 13)], outline=DIM, width=3)   # trash can
    d.line([x - 13, y - 9, x + 13, y - 9], fill=DIM, width=3); d.line([x - 4, y - 13, x + 4, y - 13], fill=DIM, width=3)
    _t(d, (22, 126), "HEAP SNAPSHOTS", F(17, b=True), DIM)
    n = sum(1 for sn in tl.snaps if sn["t"] <= t)
    first = max(0, n - 8)
    for idx in range(first, n):
        sn = tl.snaps[idx]
        if sn["t"] > t:
            continue
        yy = 154 + 66 * (idx - first)
        sel = idx == v["snap"] and t >= sn["done"]
        d.rectangle([0, yy, SIDE_W - 2, yy + 62], fill=(40, 72, 128) if sel else PANEL)
        _t(d, (24, yy + 8), f"Snapshot {idx + 1}", F(21, b=True), TXT)
        if t < sn["done"]:
            a0 = (t * 420) % 360
            d.arc([SIDE_W - 52, yy + 18, SIDE_W - 26, yy + 44], a0, a0 + 270, fill=BLUE, width=4)
            _t(d, (24, yy + 36), f"Snapshotting {int(100 * (t - sn['t']) / (sn['done'] - sn['t']))}%", F(18), DIM)
        else:
            _t(d, (24, yy + 36), f"{tl.snap_mb(idx):.1f} MB", F(19, mono=True), TXT if sel else DIM)
    if first > 0:
        d.rectangle([SIDE_W - 10, 154, SIDE_W - 4, 154 + 400 * 8 / n], fill=(90, 94, 102))      # scrollbar thumb
    # tooltip when hovering an icon (Chrome shows one after a beat)
    for ic, label in ((REC_ICON, "Take heap snapshot"), (GC_ICON, "Collect garbage")):
        if abs(cur[0] - ic[0]) < 18 and abs(cur[1] - ic[1]) < 18:
            w = d.textlength(label, font=F(18)) + 24
            d.rectangle([ic[0] - 10, ic[1] + 20, ic[0] - 10 + w, ic[1] + 50], fill=(18, 19, 21), outline=LINE)
            _t(d, (ic[0] + 2, ic[1] + 35), label, F(18), TXT, "lm")


def _toolbar(d, tl, t, v):
    d.rectangle([SIDE_W + 1, TOOL_Y0, W, HEAD_Y0], fill=PANEL); d.line([SIDE_W, TOOL_Y1, W, TOOL_Y1], fill=LINE, width=2)
    m = tl.menu(t)
    _dd(d, VIEW_DD, "Comparison" if v["mode"] == "compare" else "Summary", m == "view")
    d.rounded_rectangle(FILT, 4, fill=(24, 25, 28), outline=LINE)
    ft = v["filt"]
    cur = "▌" if int(t * 2.4) % 2 == 0 and any(a <= t < b + 0.3 for (a, b, g, _x) in tl.types if g == ("f",)) else ""
    _t(d, (FILT[0] + 12, (FILT[1] + FILT[3]) / 2), (ft + cur) if (ft or cur) else "Class filter", F(19, mono=bool(ft)),
       TXT if ft else DIM, "lm")
    if ft:
        cx, cy = FILT[2] - 18, (FILT[1] + FILT[3]) / 2
        d.line([cx - 5, cy - 5, cx + 5, cy + 5], fill=DIM, width=2); d.line([cx - 5, cy + 5, cx + 5, cy - 5], fill=DIM, width=2)
    _dd(d, BASE_DD, f"Snapshot {v['base'] + 1}" if v["mode"] == "compare" else "All objects", m == "base")


def _table(d, tl, t, v):
    d.rectangle([SIDE_W + 1, HEAD_Y0, W, RET_Y0], fill=BG)
    d.rectangle([SIDE_W + 1, HEAD_Y0, W, HEAD_Y1], fill=PANEL2); d.line([SIDE_W, HEAD_Y1, W, HEAD_Y1], fill=LINE, width=1)
    for lab, x in COLX[v["mode"]]:
        on = (lab.startswith("Retained") and v["sort"] == "retained") or (lab.startswith("Shallow") and v["sort"] == "shallow") \
            or (lab == "# Delta" and v["sort"] == "delta")
        _t(d, (x, (HEAD_Y0 + HEAD_Y1) / 2), lab + (" ▼" if on else ""), F(19, b=True), TXT if on else DIM, "lm")
    rows, _ = tl.rows(t)
    heap_now = max(1.0, tl.snap_mb(v["snap"]) * 1e6)
    sp = tl.spec
    for k, (y, kind, r) in enumerate(rows):
        if y + ROW_H > RET_Y0:
            continue
        cy = y + ROW_H / 2
        if v["sel"] == r["name"]:
            d.rectangle([SIDE_W + 1, y, W, y + ROW_H], fill=(40, 72, 128))
        elif k % 2:
            d.rectangle([SIDE_W + 1, y, W, y + ROW_H], fill=(35, 36, 40))
        ind = 26 if kind == "child" else 0
        if kind == "row" and sp.get("children", {}).get(r["name"]):
            _tri(d, SIDE_W + 24, cy, r["name"] in v["open"])
        name = r["name"]
        detached = name.startswith("Detached")
        col = (240, 128, 128) if detached else TXT
        if kind == "row":
            cnt = f" ×{r['count_i']}"
            _t(d, (306 + ind, cy), name[:30 - len(cnt)] if len(name) + len(cnt) > 31 else name, F(19, mono=True), col, "lm")
            nw = d.textlength(name if len(name) + len(cnt) <= 31 else name[:30 - len(cnt)], font=F(19, mono=True))
            _t(d, (306 + ind + nw, cy), cnt, F(19, mono=True), DIM, "lm")
        else:
            _t(d, (306 + ind, cy), name[:28], F(19, mono=True), col, "lm")
        if v["mode"] == "compare" and kind == "row":
            vals = [(668, f"+{fmt(r['new'])}", GREEN_TXT if r["new"] else DIM), (772, fmt(r["dele"]), DIM),
                    (868, f"{r['delta']:+,}", ERR if r["delta"] > 1000 else DIM),
                    (952, f"{r['sdelta']:+,}", ERR if r["sdelta"] > 1e6 else DIM)]
            for x, tx, c in vals:
                _t(d, (x, cy), tx, F(19, mono=True), c, "lm")
        elif v["mode"] == "summary":
            _t(d, (668, cy), str(r["dist"]), F(19, mono=True), DIM, "lm")
            _t(d, (772, cy), fmt(r["shallow_i"]), F(19, mono=True), TXT, "lm")
            _t(d, (895, cy), f"{fmt(r['ret_i'])} {100 * r['ret_i'] / heap_now:.0f}%", F(19, mono=True), TXT, "lm")
    return rows


def _retainers(d, tl, t, v):
    sp = tl.spec
    d.rectangle([SIDE_W + 1, RET_Y0, W, DRAW_Y0], fill=BG)
    d.rectangle([SIDE_W + 1, RET_Y0, W, RET_Y0 + 38], fill=PANEL); d.line([SIDE_W, RET_Y0, W, RET_Y0], fill=LINE, width=2)
    _t(d, (SIDE_W + 20, RET_Y0 + 19), "Retainers", F(19, b=True), TXT, "lm")
    d.line([SIDE_W + 14, RET_Y0 + 37, SIDE_W + 106, RET_Y0 + 37], fill=BLUE, width=3)
    _t(d, (SIDE_W + 130, RET_Y0 + 19), "Allocation stack", F(19), DIM, "lm")
    _t(d, (W - 24, RET_Y0 + 19), "Distance", F(17, b=True), DIM, "rm")
    if not v["sel"]:
        _t(d, (SIDE_W + 24, RET_Y0 + 84), "Select an object to see what keeps it alive", F(19), DIM)
        return
    parent = next((p_ for p_, ch in sp.get("children", {}).items() if any(c["name"] == v["sel"] for c in ch)), None)
    chain = sp.get("retainers", {}).get(parent, [])
    sel_t = max([e[0] for e in tl.ev if e[1] == "sel" and e[0] <= t] + [t])
    for i, (rel, holder, dist) in enumerate(chain):
        if t < sel_t + 0.2 + 0.28 * i:
            break
        yy = RET_Y0 + 62 + i * 34
        x = SIDE_W + 24 + 22 * i
        _tri(d, x, yy, i < len(chain) - 1)
        _t(d, (x + 16, yy), rel, F(19, mono=True), PURPLE, "lm")
        w1 = d.textlength(rel, font=F(19, mono=True))
        _t(d, (x + 16 + w1, yy), " in ", F(19, mono=True), DIM, "lm")
        w2 = d.textlength(" in ", font=F(19, mono=True))
        _t(d, (x + 16 + w1 + w2, yy), holder, F(19, mono=True), WARN if i == len(chain) - 1 else TXT, "lm")
        _t(d, (W - 24, yy), str(dist), F(18, mono=True), DIM, "rm")


def _perf(d, tl, t):
    """Performance monitor: three of its stacked graphs (CPU usage, JS heap size, DOM Nodes), a rolling minute."""
    y0 = DRAW_TAB_Y1
    d.rectangle([0, y0, W, H], fill=BG)
    heights = (60, 112, 70)
    win = 120.0
    for r_, (label, colr, fillc) in enumerate((("CPU usage", (240, 130, 100), (80, 48, 40)),
                                                ("JS heap size", BLUE, BLUE_F), ("DOM Nodes", GREEN_TXT, (40, 74, 52)))):
        ry0 = y0 + sum(heights[:r_]); rowh = heights[r_]
        d.line([0, ry0, W, ry0], fill=LINE, width=1)
        gx0, gx1, gy0, gy1 = 270, W - 14, ry0 + 8, ry0 + rowh - 8
        d.rectangle([14, ry0 + 10, 28, ry0 + 24], fill=colr)
        _t(d, (40, ry0 + 17), label, F(19, b=True), TXT, "lm")
        pts = []
        for i in range(0, 361):
            tt = t - win + win * i / 360
            if r_ == 0:
                busy = any(sn["t"] <= tt <= sn["done"] + 0.3 for sn in tl.snaps)
                v = (0.78 if busy else 0.12) * (0.55 + 0.45 * abs(math.sin(tt * 3.1 + math.sin(tt * 1.3) * 2))) + 0.04 * abs(math.sin(tt * 11))
                vmax, vtxt = 1.0, f"{v * 100:.0f} %"
            elif r_ == 1:
                v = tl.heap(tt) / 600.0
                vmax, vtxt = 600.0, f"{tl.heap(tt):.1f} MB"
            else:
                v = 0.12 + 0.88 * (tl.floor(tt) - P.A_HEAP) / (P.B_HEAP - P.A_HEAP) + 0.012 * math.sin(tt * 2.2)
                vmax, vtxt = 1.0, f"{int(9000 + 61000 * (tl.floor(tt) - P.A_HEAP) / (P.B_HEAP - P.A_HEAP)):,}"
            pts.append((gx0 + (gx1 - gx0) * i / 360, gy1 - max(0.0, min(1.0, v)) * (gy1 - gy0)))
        _t(d, (40, ry0 + (50 if rowh > 100 else 44)), vtxt, F(24, mono=True, b=True), colr, "lm")
        if r_ == 1:
            _t(d, (40, ry0 + 78), "scale 0–600 MB", F(16), DIM, "lm")
        d.polygon(pts + [(gx1, gy1), (gx0, gy1)], fill=fillc)
        d.line(pts, fill=colr, width=3)
        d.line([gx0, gy0, gx0, gy1], fill=LINE, width=1)


def _console(d, tl, t, v, rows_visible=True):
    y0 = DRAW_TAB_Y1
    d.rectangle([0, y0, W, H], fill=BG)
    d.rectangle([0, y0, W, y0 + 38], fill=PANEL2)
    _t(d, (16, y0 + 19), "Filter", F(17), DIM, "lm")
    d.rounded_rectangle([70, y0 + 6, 330, y0 + 32], 4, fill=(24, 25, 28), outline=LINE)
    _t(d, (82, y0 + 19), "top ▼", F(17), TXT, "lm")
    _t(d, (350, y0 + 19), "Default levels ▼", F(17), DIM, "lm")
    _t(d, (W - 20, y0 + 19), "No Issues", F(17), DIM, "rm")
    lines = [lg for lg in tl.logs if lg[0] <= t]
    lines.sort(key=lambda x: x[0])
    typed_cmd = typed(tl, t, "c")
    ybot = LOG_BOT
    shown = []
    for lg in reversed(lines):
        h = 46 if lg[4] else 31
        if ybot - h < LOG_TOP:
            break
        ybot -= h
        shown.append((lg, ybot, h))
    for (_ts, kind, text, src, big), y, h in shown:
        cy = y + h / 2
        if kind == "warn":
            d.rectangle([0, y, W, y + h], fill=WARN_BG); d.line([0, y, W, y], fill=(80, 66, 0), width=1)
            d.polygon([(14, cy + 8), (30, cy + 8), (22, cy - 8)], fill=WARN)
            _t(d, (44, cy), text, F(19, mono=True), WARN_FG, "lm")
        elif kind == "cmd":
            _t(d, (14, cy), ">", F(21, mono=True, b=True), BLUE, "lm"); _t(d, (44, cy), text, F(19, mono=True), TXT, "lm")
        elif kind == "res":
            _t(d, (14, cy), "<", F(21, mono=True, b=True), DIM, "lm"); _t(d, (44, cy), text, F(19, mono=True), GREEN_TXT, "lm")
        elif kind == "pct":
            _t(d, (44, cy), text, F(27 if big else 19, mono=True, b=big), GREEN_TXT, "lm")
        else:
            _t(d, (44, cy), text, F(19, mono=True), TXT, "lm")
        if src:
            _t(d, (W - 20, cy), src, F(17), (140, 170, 220), "rm")
        d.line([0, y + h, W, y + h], fill=(44, 46, 50), width=1)
    d.rectangle([0, 956, W, H], fill=BG); d.line([0, 956, W, 956], fill=LINE, width=1)
    _t(d, (14, 978), ">", F(21, mono=True, b=True), BLUE, "lm")
    pre = typed_cmd if not any(lg[1] == "cmd" and lg[0] <= t for lg in tl.logs) else ""
    caret = "▌" if int(t * 2.4) % 2 == 0 and tl.cfg_typing is None or (
        tl.cfg_typing and tl.cfg_typing[0] - 0.9 <= t < tl.cfg_typing[1] + 1.0 and int(t * 2.4) % 2 == 0) else ""
    if tl.drawer(t) == "console":
        _t(d, (44, 978), pre + caret, F(19, mono=True), TXT, "lm")


def _drawer_tabs(d, tl, t):
    on = tl.drawer(t)
    d.rectangle([0, DRAW_Y0, W, DRAW_TAB_Y1], fill=PANEL); d.line([0, DRAW_Y0, W, DRAW_Y0], fill=LINE, width=2)
    for lab, x0, x1, key in (("Console", 8, 142, "console"), ("Performance monitor  ×", 150, 400, "perf")):
        _t(d, ((x0 + x1) / 2, DRAW_Y0 + 21), lab, F(19, b=on == key), TXT if on == key else DIM, "mm")
        if on == key:
            d.line([x0, DRAW_TAB_Y1 - 2, x1, DRAW_TAB_Y1 - 2], fill=BLUE, width=3)
    _t(d, (W - 20, DRAW_Y0 + 21), "⋮", F(24), DIM, "rm")


def _menus(d, tl, t, v):
    m = tl.menu(t)
    if m == "view":
        x0, y0 = VIEW_DD[0], HEAD_Y0 - 4
        d.rectangle([x0, y0, x0 + 200, y0 + 38 * 4], fill=(24, 25, 28), outline=LINE)
        for i, lab in enumerate(("Summary", "Comparison", "Containment", "Statistics")):
            _t(d, (x0 + 14, y0 + 19 + 38 * i), lab, F(20), TXT, "lm")
    elif m == "base":
        cur = len(tl.snaps) - 1
        opts = [i for i in range(cur)][-7:]
        x0, y0 = BASE_DD[0], HEAD_Y0 - 4
        d.rectangle([x0, y0, x0 + 260, y0 + 38 * len(opts)], fill=(24, 25, 28), outline=LINE)
        for k, i in enumerate(opts):
            _t(d, (x0 + 14, y0 + 19 + 38 * k), f"Snapshot {i + 1}", F(20), TXT, "lm")


def frame(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    v = tl.view(t)
    sx, sy = cursor_at(tl, t)
    _tabs(d, tl, t)
    _sidebar(d, tl, t, v, (sx, sy))
    _toolbar(d, tl, t, v)
    _table(d, tl, t, v)
    _retainers(d, tl, t, v)
    _drawer_tabs(d, tl, t)
    if tl.drawer(t) == "console":
        _console(d, tl, t, v)
    else:
        _perf(d, tl, t)
    _menus(d, tl, t, v)
    for (k0, k1, lab) in tl.keys:
        if k0 <= t < k1:
            w = d.textlength(lab, font=F(17, b=True)) + 34
            d.rounded_rectangle([W - w - 26, H - 140, W - 26, H - 94], 10, fill=(60, 60, 60))
            d.text((W - w / 2 - 26, H - 117), lab, font=F(17, b=True), fill=(255, 255, 255), anchor="mm")
    pr = any(a <= t < b for a, b in tl.press); sc = 1.5 * (0.86 if pr else 1)
    pts = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12.5), (13, 12.5)]
    poly = [(sx + x_ * sc, sy + y_ * sc) for x_, y_ in pts]
    d.polygon([(x_ + 2, y_ + 3) for x_, y_ in poly], fill=(0, 0, 0)); d.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))
    d.line(poly + [poly[0]], fill=(0, 0, 0), width=2)
    return im


def timeline(spec):
    tl = Tl(spec).build()
    return Tl(spec, total_hint=tl.total).build()     # the staircase is fitted to the real length: second pass


sim_time, video_time = P.sim_time, P.video_time


def still(spec, at, out):
    tl = timeline(spec); frame(tl, at * tl.total).save(out); return tl.total


def render(spec, out, secs=14.0, start=0.0, tail_v=2.2):
    tl = timeline(spec); n = int(secs * FPS)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out],
                          stdin=subprocess.PIPE)
    for k in range(n):
        ff.stdin.write(frame(tl, sim_time(tl, k / FPS, secs, start, tail_v)).tobytes())
    ff.stdin.close(); ff.wait()
    return f"sim {tl.total:.0f}s -> {secs:.0f}s (x{tl.total / secs:.1f}), {W}x{H}: {out}"
