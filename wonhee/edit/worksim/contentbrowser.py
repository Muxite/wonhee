"""Worksim scene "contentbrowser": a person duplicating one texture in a game engine's content browser until the project
meets a storage requirement (first use: "duplicating textures until my game meets AAA storage requirements", AUT-78).

Muk, 2026-12-06: "the top video has to be the tool a real person would use for this caption's subject". Here that is
an engine's Content Browser: a folder tree, a search box already holding `brick`, a thumbnail grid, a thumbnail-size
slider, a details pane (the texture's size on disk and its content hash), and a project-storage panel with the
"AAA minimum" line. The person right-clicks a brick texture, picks Duplicate, then leans on Ctrl+D, renames copies
(`_final`, `_final_v2`, `_FINAL_real`), then Ctrl+A / Ctrl+D doubles the whole set again and again while the grid
overflows and they drag the thumbnail slider smaller. A last shift-click range copy tips the project past the line:
"AAA storage requirements met". The closing zoom-out shows thousands of identical bricks.
Same time warp, cursor and keystroke-audio contract as `drawio` / `agents` / `profiler` (keys.py reads press / keys /
types). Spec: examples/texture_dupes.json.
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


BG, PANEL, PANEL2, LINE = (24, 25, 28), (34, 35, 39), (46, 48, 53), (64, 67, 73)
TXT, DIM, BLUE, BLUE_F = (230, 232, 236), (146, 152, 162), (92, 160, 255), (34, 62, 108)
OK, WARN, ERR, ORANGE = (110, 214, 130), (255, 205, 90), (240, 110, 100), (255, 150, 60)

TOP = (0, 0, WD, 90)
TREE = (0, 90, 420, 1950)
TOOL = (420, 90, 1640, 200)
GRID = (420, 200, 1640, 1950)
STATUS = (0, 1950, WD, HD)
INSPECT = (1640, 90, WD, 980)
STORE = (1640, 980, WD, 1950)
GX0, GY0, GW, GH = GRID[0] + 24, GRID[1] + 24, GRID[2] - GRID[0] - 48, GRID[3] - GRID[1] - 48
S_MAX, S_MIN = 124.0, 20.0
SL_X0, SL_X1, SL_Y = 1390, 1600, 145      # thumbnail-size slider track in the toolbar
MENU = ("Edit...", "Browse to Asset", "Asset Actions", "Duplicate", "Rename", "Delete", "Reference Viewer", "Size Map")
MENU_KEYS = {"Duplicate": "Ctrl+D", "Rename": "F2", "Delete": "Del"}
SIZES = (124, 84, 58, 42, 31, 24, 20)     # slider stops the person settles on as the grid overflows


def gap(s):
    return max(2, round(s * 0.1))


def lab(s):
    return 44 if s >= 100 else (26 if s >= 56 else 0)


def layout(s):
    """Grid metrics for tile size s: (cols, cell_w, cell_h)."""
    cw, ch = s + gap(s), s + gap(s) + lab(s)
    return max(1, int(GW // cw)), cw, ch


def capacity(s):
    cols, _cw, ch = layout(s)
    return cols * int(GH // ch)


def fmt(n):
    return f"{int(n):,}"


_brick: dict = {}


def brick(px: int, tint=None) -> Image.Image:
    """The one texture every asset is a copy of: running-bond red bricks with mortar and a little noise, so a wall of
    them reads as identical rather than as a flat colour. Cached per pixel size (and per tint)."""
    px = max(4, int(px))
    k = (px, tint)
    if k in _brick:
        return _brick[k]
    base = _brick.get(("base", 0))
    if base is None:
        n, rng = 256, random.Random(11)
        base = Image.new("RGB", (n, n), (176, 168, 156)); d = ImageDraw.Draw(base)
        bh, bw = n // 8, n // 3
        for r in range(8):
            off = (bw // 2) * (r % 2)
            for c in range(-1, 4):
                x0 = c * bw + off + 4
                col = (rng.randint(150, 186), rng.randint(70, 92), rng.randint(52, 70))
                d.rectangle([x0, r * bh + 3, x0 + bw - 8, r * bh + bh - 4], fill=col)
                for _ in range(26):
                    x, y = rng.randint(x0, x0 + bw - 9), rng.randint(r * bh + 3, r * bh + bh - 5)
                    sh = rng.randint(-22, 14)
                    d.point((x, y), fill=(col[0] + sh, col[1] + sh // 2, col[2] + sh // 2))
        _brick[("base", 0)] = base
    im = base.resize((px, px), Image.BILINEAR if px < 256 else Image.NEAREST)
    if tint:
        im = Image.blend(im, Image.new("RGB", im.size, tint), 0.38)
    _brick[k] = im
    return im


class Tl:
    """The scripted session. State is a function of sim time t: events are appended in order while building."""

    def __init__(s, spec: dict):
        s.spec, s.rng, s.t = spec, random.Random(spec.get("seed", 9)), 1.0
        s.vw, s.vh = 1080, int(spec.get("height", 1000))
        # A real content browser has no camera (Muk, round 2): "fixed" keeps one view; the thumbnail slider is the reveal.
        s.fixed = spec.get("camera") == "fixed"
        c0 = tuple(spec.get("fixed_view", (1.2, 1260, 833))) if s.fixed else (1.45, 1100, 700)
        s.cams = [(0.0, 0.0, c0, c0)]
        s.pos = (s.vw * 0.55, s.vh * 0.4)
        s.curs = [(0.0, 0.0, s.pos, s.pos, 0)]
        s.press, s.keys, s.types = [], [], []
        s.pace = float(spec.get("pace", 1.0))
        s.n0 = int(spec.get("pre_n", 28))
        s.final = int(spec.get("final_n", 3432))
        s.base_gb = float(spec.get("base_gb", 11.9))
        s.gb_target = float(spec.get("final_gb", 214.0))
        s.min_gb = float(spec.get("aaa_min_gb", 200.0))
        s.per = (s.gb_target - s.base_gb) / s.final                 # GB per copy: lands the project on final_gb exactly
        s.counts = [(0.0, 0.0, s.n0, s.n0)]                         # (t0, t1, n_from, n_to)
        s.n = s.n0                                                  # asset count while building
        s.sizes = [(0.0, 0.0, S_MAX, S_MAX)]
        s.s_now = S_MAX
        s.sel = [(0.0, "one", 0, 0)]                                # (t, kind, a, b)
        s.births: dict = {}
        s.names = {int(k): v for k, v in spec.get("pre_names", {}).items()}                   # idx -> final name (committed at t)
        s.name_ev: list[tuple] = []                                 # (t_commit, idx, text)
        s.edits: list[tuple] = []                                   # (t0, t1, idx, text): rename box open while typing
        s.menus: list[tuple] = []                                   # (t0, t1, (x, y), t_hover, hover_idx)
        s.progress: list[tuple] = []                                # (t0, t1, n_from, n_to)
        s.toasts: list[tuple] = []                                  # (t0, t1, text, kind)
        s.search = [(0.0, 0.0, spec.get("search", "brick"))]        # (t0, t1, text) typed prefix shows between t0..t1
        s.drag = []                                                 # slider drags (t0, t1)
        s.met_t = None

    # ---- camera / cursor (same feel as drawio / agents / profiler) ----
    def cam_at(s, t):
        for (t0, t1, a, b) in reversed(s.cams):
            if t >= t0:
                u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                return (math.exp(math.log(a[0]) + (math.log(b[0]) - math.log(a[0])) * u),
                        a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
        return s.cams[0][2]

    def focus(s, box, z, dur=0.9):
        if s.fixed:
            return
        x0, y0, x1, y1 = box
        s.cams.append((s.t, s.t + dur, s.cam_at(s.t), (z, (x0 + x1) / 2, (y0 + y1) / 2)))

    def cam_end(s):
        return s.cams[-1][1]

    def to_screen(s, w, t):
        z, cx, cy = s.cam_at(t)
        k = z * s.vw / WD
        return (s.vw / 2 + (w[0] - cx) * k, s.vh / 2 + (w[1] - cy) * k)

    def move_w(s, w, dur=None):
        dur = max((dur or (0.3 + s.rng.uniform(0.1, 0.35))) * (1 + (s.pace - 1) * 0.5), s.cam_end() - s.t + 0.05)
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

    def key(s, label, d=0.7, adv=0.2):
        s.keys.append((s.t, s.t + d, label)); s.t += adv

    def type(s, tgt, text, per=0.065):
        d = max(0.5, len(text) * per * s.pace * 0.8 * s.rng.uniform(0.85, 1.2))
        s.types.append((s.t, s.t + d, (tgt,), text)); s.t += d
        return d

    def wait(s, d):
        s.t += d * s.pace * s.rng.uniform(0.8, 1.25)

    # ---- state at a time ----
    def count_f(s, t):
        for (t0, t1, a, b) in reversed(s.counts):
            if t >= t0:
                return float(b) if t >= t1 else a + (b - a) * (t - t0) / (t1 - t0)
        return float(s.n0)

    def count(s, t):
        return int(s.count_f(t))

    def tile(s, t):
        for (t0, t1, a, b) in reversed(s.sizes):
            if t >= t0:
                return float(b) if t >= t1 else a + (b - a) * ease((t - t0) / (t1 - t0))
        return S_MAX

    def gb(s, t):
        return s.base_gb + s.count_f(t) * s.per

    def selection(s, t):
        cur = s.sel[0]
        for e in s.sel:
            if e[0] <= t:
                cur = e
        return cur

    def tile_xy(s, i, sz):
        cols, cw, ch = layout(sz)
        return GX0 + (i % cols) * cw, GY0 + (i // cols) * ch

    def tile_c(s, i, sz=None):
        sz = s.s_now if sz is None else sz
        x, y = s.tile_xy(i, sz)
        return x + sz / 2, y + sz / 2

    def name(s, i, t):
        best = None
        for (tc, idx, text) in s.name_ev:
            if idx == i and tc <= t:
                best = text
        if best:
            return best
        if i in s.names:
            return s.names[i]
        return "T_Brick_Wall_01_D" if i == 0 else f"T_Brick_Wall_01_D_{i}"

    # ---- actions ----
    def grid_focus(s, z=None, rows=None):
        cols, _cw, ch = layout(s.s_now)
        r = rows if rows is not None else (max(1, -(-s.n // cols)))
        y1 = min(GRID[3], GY0 + r * ch + 80)
        z = z or max(1.15, min(1.9, 1.9 * (700 / max(700, y1 - 90))))
        s.focus((GRID[0], 90, GRID[2], y1), z, 0.9)

    def pick(s, i):
        s.grid_focus()
        s.move_w(s.tile_c(i)); s.click()
        s.sel.append((s.t, "one", i, i)); s.wait(0.5)

    def add_one(s, t_at, dup_of):
        s.births[s.n] = t_at
        s.counts.append((t_at, t_at, s.n, s.n + 1)); s.n += 1
        s.sel.append((t_at, "one", s.n - 1, s.n - 1))

    def rclick_dup(s):
        sel = s.selection(s.t)
        i = sel[2]
        s.grid_focus(1.55)
        s.move_w(s.tile_c(i)); s.t += 0.15
        x, y = s.tile_c(i)
        s.press.append((s.t, s.t + 0.09)); t_open = s.t; s.t += 0.5
        mx, my = x + 20, y + 20
        hov = MENU.index("Duplicate")
        s.move_w((mx + 150, my + 14 + 52 * hov + 26), 0.7)
        t_h = s.t; s.t += 0.5
        s.press.append((s.t, s.t + 0.09)); s.t += 0.2
        s.menus.append((t_open, s.t, (mx, my), t_h, hov))
        s.add_one(s.t, i); s.wait(0.5)

    def ctrld(s, n):
        s.grid_focus()
        for _ in range(n):
            s.key("Ctrl+D", 0.5, 0.0)
            s.add_one(s.t + 0.05, s.n - 1)
            s.t += s.rng.uniform(0.45, 0.8) * s.pace
        s.wait(0.3)

    def rename(s, text):
        i = s.n - 1
        s.grid_focus(1.6)
        s.key("F2", 0.5, 0.25)
        t0 = s.t
        d = s.type("r", text)
        s.edits.append((t0, s.t + 0.2, i, text))
        s.key("Enter", 0.5, 0.2)
        s.name_ev.append((s.t, i, text)); s.wait(0.5)

    def glance(s, secs):
        """Look at the storage panel: the number, the bar against the AAA line."""
        s.focus((STORE[0], 980, STORE[2], 1500), 2.0, 0.9)
        s.move_w((1760, 1150), 0.8)
        for _ in range(2):
            s.wait(secs / 3)
            s.move_w((s.rng.uniform(1700, 2040), s.rng.uniform(1120, 1320)))
        s.wait(secs / 3)

    def shrink(s, new_s):
        """Drag the thumbnail-size slider to a smaller stop; the grid reflows live under the cursor."""
        s.focus((1000, 90, 1640, 300), 2.2, 0.8)
        hx = lambda sz: SL_X0 + (sz - S_MIN) / (S_MAX - S_MIN) * (SL_X1 - SL_X0)  # noqa: E731
        s.move_w((hx(s.s_now), SL_Y)); t_dn = s.t; s.t += 0.15
        a = s.t
        s.move_w((hx(new_s), SL_Y), 0.9)
        s.sizes.append((a, s.t, s.s_now, new_s)); s.s_now = new_s
        s.press.append((t_dn, s.t + 0.05)); s.drag.append((a, s.t)); s.t += 0.35

    def dup_batch(s, n_from, n_to, a, b, label_keys):
        for kname in label_keys:
            s.key(kname, 0.55, 0.3)
        dur = (2.0 + 4.2 * (n_to - n_from) / max(1, s.final)) * s.pace
        s.progress.append((s.t, s.t + dur, n_from, n_to))
        s.counts.append((s.t, s.t + dur, n_from, n_to))
        s.sel.append((s.t + 0.01, "range", n_from, n_to - 1))
        if s.met_t is None and s.base_gb + n_to * s.per >= s.min_gb:     # the line is crossed during this copy
            u = (s.min_gb - s.base_gb) / s.per
            s.met_t = s.t + dur * (u - n_from) / (n_to - n_from)
        return dur

    def all_dup(s):
        n1, n2 = s.n, s.n * 2
        need = [x for x in SIZES if capacity(x) >= n2 and x <= s.s_now]
        if need and need[0] < s.s_now - 0.1 and capacity(s.s_now) < n2:
            s.shrink(float(need[0]))
        s.focus((1000, 90, 1960, 1400), 1.38, 1.0)
        s.move_w((1050, 700), 0.6)
        s.sel.append((s.t, "range", 0, n1 - 1))
        s.key("Ctrl+A", 0.55, 0.5)
        dur = s.dup_batch(n1, n2, 0, n2, ["Ctrl+D"])
        s.n = n2
        s.move_w((1700, 1100), 0.8)
        s.t += dur - 0.8 + 0.4
        s.toasts.append((s.t - 0.2, s.t + 2.4, f"Duplicated {fmt(n2 - n1)} assets", "ok"))
        s.wait(1.6)
        s.sel.append((s.t, "none", 0, 0))

    def range_dup(s, count):
        n1, n2 = s.n, s.n + count
        s.focus((GRID[0], 90, GRID[2], 1400), 1.4, 0.8)
        need = [x for x in SIZES if capacity(x) >= n2]
        if need and capacity(s.s_now) < n2 and need[-1] != s.s_now:
            s.shrink(float(need[-1]))
            s.focus((1000, 90, 1960, 1400), 1.38, 0.8)
        s.move_w(s.tile_c(0), 0.7); s.click()
        s.sel.append((s.t, "one", 0, 0)); s.t += 0.3
        last = min(count, n1) - 1
        s.move_w(s.tile_c(last), 0.8)
        s.key("Shift", 0.7, 0.1); s.click()
        s.sel.append((s.t, "range", 0, last)); s.wait(0.5)
        dur = s.dup_batch(n1, n2, 0, last, ["Ctrl+D"])
        s.n = n2
        s.focus((1000, 90, 1960, 1500), 1.3, 1.0)
        s.move_w((1760, 1200), 1.0)
        s.t += max(0.0, dur - 1.0) + 0.5
        s.toasts.append((s.met_t if s.met_t else s.t, s.t + 5, "Project size 214.0 GB", "ok"))
        s.wait(1.0)

    def build(s):
        for st in s.spec["script"]:
            k = st[0]
            if k == "pick":
                s.pick(st[1])
            elif k == "rclick_dup":
                s.rclick_dup()
            elif k == "ctrld":
                s.ctrld(st[1])
            elif k == "rename":
                s.rename(st[1])
            elif k == "glance":
                s.glance(st[1])
            elif k == "all_dup":
                s.all_dup()
            elif k == "range_dup":
                s.range_dup(s.final - s.n)
            elif k == "search":
                s.focus((420, 90, 1640, 300), 2.0, 0.7)
                s.move_w((1000, 145)); s.click()
                t0 = s.t; d = s.type("s", st[1]); s.search.append((t0, t0 + d, st[1]))
                s.key("Enter", 0.5, 0.3); s.wait(0.6)
            elif k == "shrink":
                s.shrink(float(st[1]))
            elif k == "wait":
                s.t += st[1]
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
    if "✓" in s:   # Liberation has no check mark (it drew a box): DejaVu does
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font.size)
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def _fit(text, font, w):
    if font.getlength(text) <= w:
        return text
    while len(text) > 1 and font.getlength(text + "…") > w:
        text = text[:-1]
    return text + "…"


def _wrap2(text, font, w):
    a = text
    while len(a) > 1 and font.getlength(a) > w:
        a = a[:-1]
    rest = text[len(a):]
    return a, _fit(rest, font, w) if rest else ""


def storage(tl, d, t):
    gb = tl.gb(t)
    met = tl.met_t is not None and t >= tl.met_t
    x0, y0, x1, y1 = STORE
    d.rectangle(STORE, fill=PANEL); d.line([x0, y0, x1, y0], fill=LINE, width=2); d.line([x0, y0, x0, y1], fill=LINE, width=2)
    _txt(d, (x0 + 30, y0 + 24), "PROJECT STORAGE", F(26, b=True), DIM)
    col = OK if met else TXT
    _txt(d, (x0 + 30, y0 + 66), f"{gb:5.1f} GB", F(92, mono=True, b=True), col)
    _txt(d, (x0 + 30, y0 + 200), f"AAA minimum  {tl.min_gb:.0f} GB", F(34, b=True), OK if met else ORANGE)
    bx0, bx1, by = x0 + 30, x1 - 30, y0 + 290
    mx = 230.0
    X = lambda g: bx0 + (bx1 - bx0) * min(g, mx) / mx  # noqa: E731
    d.rounded_rectangle([bx0, by, bx1, by + 54], 10, fill=(18, 19, 22), outline=LINE)
    d.rounded_rectangle([bx0, by, max(bx0 + 12, X(gb)), by + 54], 10, fill=OK if met else BLUE)
    d.line([X(tl.min_gb), by - 20, X(tl.min_gb), by + 74], fill=ORANGE if not met else OK, width=5)
    _txt(d, (X(tl.min_gb), by + 80), "200", F(26, mono=True, b=True), ORANGE if not met else OK, "ma")
    brick_gb = tl.count_f(t) * tl.per
    rows = [("Textures/Environment/Brick", brick_gb, BLUE), ("Meshes", tl.base_gb * 0.34, DIM),
            ("Audio", tl.base_gb * 0.26, DIM), ("Everything else", tl.base_gb * 0.40, DIM)]
    y = y0 + 440
    for (name, g, c) in rows:
        _txt(d, (x0 + 30, y), name, F(28), TXT)
        _txt(d, (x1 - 30, y), f"{g:6.1f} GB", F(28, mono=True, b=True), c if c != DIM else TXT, "ra"); y += 52
    d.line([x0 + 30, y + 6, x1 - 30, y + 6], fill=LINE, width=2); y += 28
    free = 1860.0 - gb
    _txt(d, (x0 + 30, y), "Free on disk", F(28), DIM)
    _txt(d, (x1 - 30, y), f"{free / 1000:5.2f} TB", F(28, mono=True), DIM, "ra"); y += 70
    _txt(d, (x0 + 30, y), "AAA CHECKLIST", F(24, b=True), DIM); y += 46
    for (label, ok) in (("4K textures", True), ("Photoreal bricks", True), (f"{tl.min_gb:.0f} GB install size", met)):
        _txt(d, (x0 + 30, y), ("[x] " if ok else "[ ] ") + label, F(30, mono=True), OK if ok else DIM); y += 46
    if met:
        a = min(1.0, (t - tl.met_t) / 0.5)
        d.rounded_rectangle([x0 + 20, y1 - 150, x1 - 20, y1 - 30], 14, fill=(26, 74, 40), outline=OK, width=3)
        _txt(d, ((x0 + x1) / 2, y1 - 90), "AAA storage requirements met ✓", F(36, b=True), (230, 255, 236), "mm")


def inspector(tl, im, d, t):
    x0, y0, x1, y1 = INSPECT
    d.rectangle(INSPECT, fill=PANEL); d.line([x0, y0, x0, y1], fill=LINE, width=2)
    sel = tl.selection(t)
    n = tl.count(t)
    _txt(d, (x0 + 30, y0 + 24), "DETAILS", F(26, b=True), DIM)
    d.rounded_rectangle([x0 + 30, y0 + 70, x0 + 330, y0 + 370], 12, outline=LINE, fill=BG)
    if sel[1] == "none":
        k, i = 0, 0
    elif sel[1] == "one":
        k, i = 1, min(sel[2], max(0, n - 1))
    else:
        k, i = max(1, min(n, sel[3] + 1) - sel[2]), sel[2]
    img = brick(292)
    im.paste(img, (x0 + 34, y0 + 74))
    if k <= 1:
        nm = tl.name(i, t)
        _txt(d, (x0 + 30, y0 + 394), _fit(nm, F(30, b=True), x1 - x0 - 60), F(30, b=True), TXT)
        _txt(d, (x0 + 30, y0 + 440), "Texture2D  ·  4096 x 4096  ·  BC7", F(25), DIM)
        _txt(d, (x0 + 30, y0 + 490), f"Size on disk    {tl.per * 1000:5.1f} MB", F(28, mono=True), TXT)
    else:
        _txt(d, (x0 + 30, y0 + 394), f"{fmt(k)} assets selected", F(32, b=True), TXT)
        _txt(d, (x0 + 30, y0 + 440), "Texture2D  ·  4096 x 4096  ·  BC7", F(25), DIM)
        _txt(d, (x0 + 30, y0 + 490), f"Size on disk    {tl.per * k:5.1f} GB", F(28, mono=True), TXT)
    _txt(d, (x0 + 30, y0 + 540), "Content hash    a41f09c2", F(28, mono=True), TXT)
    _txt(d, (x0 + 30, y0 + 590), "Referenced by   0 assets", F(28, mono=True), TXT)
    _txt(d, (x0 + 30, y0 + 640), "Source          brick_wall_4k.png", F(28, mono=True), DIM)
    if k > 1:
        _txt(d, (x0 + 30, y0 + 700), "all selected: identical", F(26), WARN)


def grid(tl, im, d, t):
    n = tl.count(t)
    sz = tl.tile(t)
    cols, cw, ch = layout(sz)
    sel = tl.selection(t)
    px = max(4, int(sz))
    plain, hot = brick(px), brick(px, (60, 120, 230))
    ln, lb = lab(sz), gap(sz)
    f1 = F(max(16, min(22, sz * 0.2)))
    lo, hi = (-1, -1)
    if sel[1] == "one":
        lo = hi = sel[2]
    elif sel[1] == "range":
        lo, hi = sel[2], sel[3]
    rows_fit = int(GH // ch)
    for i in range(min(n, cols * rows_fit)):
        x, y = GX0 + (i % cols) * cw, GY0 + (i // cols) * ch
        b = tl.births.get(i)
        if b is not None and 0 <= t - b < 0.28:
            k = 0.55 + 0.45 * ease((t - b) / 0.28)
            q = max(4, int(sz * k))
            im.paste(brick(q), (int(x + (sz - q) / 2), int(y + (sz - q) / 2)))
            continue
        on = lo <= i <= hi
        im.paste(hot if on else plain, (int(x), int(y)))
        if on:
            d.rectangle([x - 1, y - 1, x + px, y + px], outline=BLUE, width=3 if sz > 40 else 1)
        if ln:
            nm = tl.name(i, t)
            editing = next((e for e in tl.edits if e[0] <= t < e[1] and e[2] == i), None)
            if editing:
                txt = typed(tl, t, "r")
                d.rectangle([x - 2, y + px + 4, x + cw - 6, y + px + ln], fill=(250, 250, 252), outline=BLUE, width=2)
                a, rest = _wrap2(txt + ("|" if int(t * 3) % 2 == 0 else ""), f1, cw - 14)
                _txt(d, (x + 3, y + px + 6), a, f1, (20, 20, 24))
                if ln > 30 and rest:
                    _txt(d, (x + 3, y + px + 6 + f1.size + 1), rest, f1, (20, 20, 24))
            elif ln > 30:
                a, rest = _wrap2(nm, f1, cw - 8)
                _txt(d, (x + 1, y + px + 4), a, f1, TXT)
                if rest:
                    _txt(d, (x + 1, y + px + 4 + f1.size + 1), rest, f1, TXT)
            else:
                _txt(d, (x + 1, y + px + 3), _fit(nm, f1, cw - 6), f1, TXT)


def chrome(tl, d, t):
    sp = tl.spec
    # top bar: project, menus, and the always-visible size meter
    d.rectangle(TOP, fill=PANEL); d.line([0, 90, WD, 90], fill=LINE, width=2)
    d.rounded_rectangle([20, 22, 62, 66], 8, fill=(190, 80, 60))
    _txt(d, (80, 24), sp.get("project", "HOLLOWFALL"), F(34, b=True), TXT)
    x = 380
    for m in ("File", "Edit", "Asset", "View", "Window", "Help"):
        _txt(d, (x, 30), m, F(28), DIM); x += F(28).getlength(m) + 38
    gb = tl.gb(t)
    met = tl.met_t is not None and t >= tl.met_t
    d.rounded_rectangle([1130, 10, 2110, 80], 12, fill=(26, 27, 31), outline=OK if met else LINE)
    _txt(d, (1150, 14), "PROJECT", F(18, b=True), DIM)
    _txt(d, (1150, 32), f"{gb:5.1f} GB", F(40, mono=True, b=True), OK if met else TXT)
    bx0, bx1 = 1430, 1850
    X = lambda g: bx0 + (bx1 - bx0) * min(g, 230.0) / 230.0  # noqa: E731
    d.rounded_rectangle([bx0, 40, bx1, 60], 6, fill=(14, 15, 18))
    d.rounded_rectangle([bx0, 40, max(bx0 + 8, X(gb)), 60], 6, fill=OK if met else BLUE)
    d.line([X(tl.min_gb), 30, X(tl.min_gb), 70], fill=OK if met else ORANGE, width=4)
    _txt(d, (X(tl.min_gb), 12), "AAA 200", F(18, b=True), OK if met else ORANGE, "ma")
    _txt(d, (1870, 24), "✓ AAA met" if met else f"{gb / tl.min_gb * 100:3.0f}% of AAA", F(26, b=True), OK if met else DIM)
    # folder tree
    d.rectangle(TREE, fill=PANEL); d.line([TREE[2], 90, TREE[2], TREE[3]], fill=LINE, width=2)
    _txt(d, (24, 110), "CONTENT", F(22, b=True), DIM)
    y = 156
    for (lvl, name, selected) in sp.get("tree", [(0, "Content", 0), (1, "Characters", 0), (1, "Environment", 0),
                                                 (1, "Textures", 0), (2, "Environment", 0), (3, "Brick", 1),
                                                 (3, "Concrete", 0), (3, "Wood", 0), (2, "UI", 0), (1, "Audio", 0)]):
        if selected:
            d.rectangle([8, y - 4, TREE[2] - 8, y + 38], fill=BLUE_F)
        _txt(d, (24 + 28 * lvl, y), ("▾ " if lvl < 3 or selected else "▸ ") + name, F(28), TXT if selected else DIM)
        y += 52
    # toolbar
    d.rectangle(TOOL, fill=PANEL2); d.line([TOOL[0], TOOL[3], TOOL[2], TOOL[3]], fill=LINE, width=2)
    for (bx, lab_, w) in ((440, "+ Add", 120), (570, "Import", 130), (710, "Save All", 150)):
        d.rounded_rectangle([bx, 114, bx + w, 176], 9, fill=(58, 60, 66)); _txt(d, (bx + w / 2, 145), lab_, F(27, b=True), TXT, "mm")
    d.rounded_rectangle([880, 114, 1240, 176], 9, fill=(16, 17, 20), outline=LINE)
    txt = sp.get("search", "brick")
    for (t0, t1, text) in tl.search[1:]:
        if t >= t0:
            txt = text[: int(len(text) * min(1.0, (t - t0) / max(1e-3, t1 - t0)) + 0.5)]
    _txt(d, (900, 128), txt + ("|" if int(t * 2.4) % 2 == 0 else ""), F(30, mono=True), TXT)
    d.rounded_rectangle([1256, 120, 1370, 170], 14, fill=(52, 56, 74)); _txt(d, (1313, 145), "Texture", F(22, b=True), BLUE, "mm")
    sz = tl.tile(t)
    hx = SL_X0 + (sz - S_MIN) / (S_MAX - S_MIN) * (SL_X1 - SL_X0)
    d.line([SL_X0, SL_Y, SL_X1, SL_Y], fill=LINE, width=6)
    d.line([SL_X0, SL_Y, hx, SL_Y], fill=BLUE, width=6)
    dragging = any(a <= t <= b for a, b in tl.drag)
    d.ellipse([hx - 14, SL_Y - 14, hx + 14, SL_Y + 14], fill=(255, 255, 255) if dragging else (205, 208, 214))
    # status bar
    d.rectangle(STATUS, fill=PANEL); d.line([0, STATUS[1], WD, STATUS[1]], fill=LINE, width=2)
    n = tl.count(t)
    sel = tl.selection(t)
    k = 0 if sel[1] == "none" else (1 if sel[1] == "one" else max(1, min(n, sel[3] + 1) - sel[2]))
    _txt(d, (440, 1962), f"{fmt(n)} items" + (f" ({fmt(k)} selected)" if k else ""), F(30, b=True), TXT)
    _txt(d, (WD - 30, 1964), f"{sp.get('project', 'HOLLOWFALL')}  ·  autosave on  ·  source control: off", F(26), DIM, "ra")


def overlays(tl, d, t):
    for (t0, t1, (mx, my), th, hov) in tl.menus:
        if t0 <= t < t1:
            d.rectangle([mx + 5, my + 6, mx + 395, my + 14 + 52 * len(MENU) + 12], fill=(10, 10, 12))
            d.rectangle([mx, my, mx + 390, my + 8 + 52 * len(MENU) + 12], fill=(48, 50, 56), outline=LINE, width=2)
            for j, it in enumerate(MENU):
                yy = my + 14 + 52 * j
                if j == hov and t >= th:
                    d.rectangle([mx + 4, yy, mx + 386, yy + 50], fill=BLUE)
                _txt(d, (mx + 24, yy + 11), it, F(28), TXT)
                if it in MENU_KEYS:
                    _txt(d, (mx + 372, yy + 13), MENU_KEYS[it], F(24), (190, 196, 206), "ra")
                if it == "Asset Actions":
                    _txt(d, (mx + 372, yy + 11), "›", F(28), DIM, "ra")
    for (t0, t1, a, b) in tl.progress:
        if t0 <= t < t1 + 0.5:
            u = min(1.0, (t - t0) / (t1 - t0))
            cx, y = (GRID[0] + GRID[2]) / 2, 480
            d.rounded_rectangle([cx - 330, y - 6, cx + 330, y + 168], 16, fill=(10, 10, 12))
            d.rounded_rectangle([cx - 340, y - 16, cx + 320, y + 158], 16, fill=(52, 54, 60), outline=LINE, width=2)
            _txt(d, (cx - 310, y + 8), "Duplicating assets...", F(32, b=True), TXT)
            _txt(d, (cx + 300, y + 12), f"{fmt(a + (b - a) * u)} / {fmt(b)}", F(28, mono=True), DIM, "ra")
            d.rounded_rectangle([cx - 310, y + 70, cx + 300, y + 100], 8, fill=(16, 17, 20))
            d.rounded_rectangle([cx - 310, y + 70, cx - 310 + 610 * u, y + 100], 8, fill=BLUE)
            _txt(d, (cx - 310, y + 114), "Writing 4096 x 4096 BC7 to disk", F(24), DIM)
    y = GRID[3] - 40
    for (t0, t1, text, kind) in tl.toasts:
        if t0 <= t < t1:
            w = F(30, b=True).getlength(text) + 80
            d.rounded_rectangle([GRID[2] - w - 30, y - 70, GRID[2] - 30, y], 12, fill=(30, 70, 40) if kind == "ok" else (80, 60, 20),
                                outline=OK if kind == "ok" else WARN, width=2)
            _txt(d, (GRID[2] - w / 2 - 30, y - 35), text, F(30, b=True), (232, 255, 238), "mm")
            y -= 86


def world(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (WD, HD), BG); d = ImageDraw.Draw(im)
    d.rectangle(GRID, fill=BG)
    grid(tl, im, d, t)
    inspector(tl, im, d, t)
    storage(tl, d, t)
    chrome(tl, d, t)
    overlays(tl, d, t)
    return im


def frame(tl: Tl, t: float) -> Image.Image:
    z, cx, cy = tl.cam_at(t)
    w_ = WD / z
    h_ = w_ * tl.vh / tl.vw
    if h_ > HD:
        h_ = HD; w_ = h_ * tl.vw / tl.vh
    x0 = min(max(0, cx - w_ / 2), WD - w_); y0 = min(max(0, cy - h_ / 2), HD - h_)
    im = world(tl, t).crop((int(x0), int(y0), int(x0 + w_), int(y0 + h_))).resize((tl.vw, tl.vh), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    for (k0, k1, lab_) in tl.keys:
        if k0 <= t < k1:
            w = d.textlength(lab_, font=F(17, b=True)) + 34
            d.rounded_rectangle([tl.vw - w - 26, tl.vh - 70, tl.vw - 26, tl.vh - 24], 10, fill=(60, 60, 60))
            d.text((tl.vw - w / 2 - 26, tl.vh - 47), lab_, font=F(17, b=True), fill=(255, 255, 255), anchor="mm")
    sx, sy = cursor_at(tl, t)
    pr = any(a <= t < b for a, b in tl.press); s = 1.5 * (0.86 if pr else 1)
    pts = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12.5), (13, 12.5)]
    poly = [(sx + x_ * s, sy + y_ * s) for x_, y_ in pts]
    d.polygon([(x_ + 2, y_ + 3) for x_, y_ in poly], fill=(0, 0, 0)); d.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))
    d.line(poly + [poly[0]], fill=(0, 0, 0), width=2)
    return im


def timeline(spec):
    return Tl(spec).build()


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
