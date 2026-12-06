"""Worksim scene "bench": a person running a benchmark suite in a terminal beside a results dashboard, for captions
about benchmarking and perf work (first use: "electron devs benchmarking electron to make sure their PR hasn't
accidentally introduced any performance gain").

Muk, 2026-12-06: "the top video is the captioned work in the tool a real person would use for it". For perf work that
is a terminal plus a runner dashboard, not a diagram. The session is operated, in the order a person does it: type
`npm run bench -- --runs 500`, watch rows land and a wall of 500 run-cells fill (in random order, as a real runner
shuffles to avoid bias), see one row that is -0.3% (a gain! the PR must not do that), open the diff, flip the flag that
warmed a cache, save, press Up + Enter to re-run, re-run with more flags, then `gh pr review --approve`, and zoom out
on 2,000 runs that all say +/-0.0%. Same camera, cursor, time warp and keystroke-audio contract as `agents` and
`drawio` (keys.py reads press / keys / types). Spec: examples/bench_electron.json.

The camera/cursor rig is copied from agents.py (same feel); promote it to a shared module when a fourth scene needs it.
"""
from __future__ import annotations

import math
import random
import subprocess

from PIL import Image, ImageDraw, ImageFont

from wonhee.edit.worksim.drawio import ease

FPS = 30
WD, HD = 2160, 2000            # world px; the viewport shows it at zoom 1 (everything) to ~2.2
DJ = "/usr/share/fonts/truetype/dejavu/DejaVu"
_fc: dict = {}


def F(sz, mono=False, b=False):
    k = (round(sz), mono, b)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(f"{DJ}Sans{'Mono' if mono else ''}{'-Bold' if b else ''}.ttf", k[0])
    return _fc[k]


BG, PANEL, LINE = (12, 14, 18), (21, 24, 31), (42, 47, 58)
TBG, TXT, DIM = (15, 17, 22), (214, 218, 226), (118, 126, 140)
OK, RUN, WARN, ERR, CY = (110, 210, 120), (120, 170, 255), (240, 190, 80), (240, 100, 90), (110, 200, 230)
BAR, BAN = (0, 0, WD, 80), (0, 80, WD, 170)
TERM = (0, 170, 1160, HD)
DIFF = (1160, 170, WD, 780)
CARDS = (1160, 780, WD, 1170)
WALL = (1160, 1170, WD, HD)
TFONT, LH = 30, 38
CAP = (TERM[3] - TERM[1] - 40) // LH           # terminal rows on screen
COLS, ROWS, CELL = 25, 20, 37                  # the wall: 500 cells
WALL_X0, WALL_Y0 = WALL[0] + 37, WALL[1] + 74
VIEWS = {                                      # (zoom, cx, cy) the camera settles on
    "term": (1.9, 580, 1480), "wall": (2.0, 1660, 1585), "diff": (2.0, 1660, 560), "all": (1.0, WD / 2, HD / 2)}
PROMPT = [("electron:win-opts", CY), ("$ ", TXT)]



class Tl:
    """The scripted session. Everything is a function of sim time t, precomputed from the spec and its seed."""

    def __init__(s, spec: dict):
        s.spec, s.rng, s.t = spec, random.Random(spec.get("seed", 5)), 1.0
        s.vw, s.vh = 1080, int(spec.get("height", 1000))
        s.cams = [(0.0, 0.0, VIEWS["term"], VIEWS["term"])]
        s.pos = (s.vw * 0.55, s.vh * 0.6)
        s.curs = [(0.0, 0.0, s.pos, s.pos, 0)]
        s.press, s.keys, s.types = [], [], []
        s.lines: list[dict] = []        # terminal rows: {t, segs, prompt, cmd, done}
        s.runs: list[dict] = []         # one per benchmark invocation
        s.edit = None                   # the flag flip in the diff
        s.approve_t = None
        s.final_t = 1e9
        s.mets = spec["metrics"]

    # ---- camera / cursor (same feel as agents / drawio) ----
    def cam_at(s, t):
        for (t0, t1, a, b) in reversed(s.cams):
            if t >= t0:
                u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                return (math.exp(math.log(a[0]) + (math.log(b[0]) - math.log(a[0])) * u),
                        a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
        return s.cams[0][2]

    def view(s, name, dur=0.9):
        s.cams.append((s.t, s.t + dur, s.cam_at(s.t), VIEWS[name]))

    def to_screen(s, w, t):
        z, cx, cy = s.cam_at(t)
        k = z * s.vw / WD
        return (s.vw / 2 + (w[0] - cx) * k, s.vh / 2 + (w[1] - cy) * k)

    def move_w(s, w, dur=None):
        cam_end = s.cams[-1][1]
        dur = max(dur or (0.25 + s.rng.uniform(0.1, 0.35)), cam_end - s.t + 0.05)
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
        s.press.append((s.t, s.t + 0.09)); s.t += 0.18

    def pill(s, label, hold=0.5):
        s.keys.append((s.t, s.t + hold, label))

    # ---- terminal ----
    def out(s, t, segs):
        s.lines.append({"t": t, "segs": segs, "prompt": False, "cmd": None, "done": None})

    def new_prompt(s, t):
        s.lines.append({"t": t, "segs": PROMPT, "prompt": True, "cmd": None, "done": None})
        s.cur = s.lines[-1]

    def hist(s):
        """Scrollback from before the reel starts, enough to fill the screen so the prompt sits at the bottom."""
        sp, rng = s.spec, s.rng
        for h in sp.get("history", []):
            s.out(-50, [(h[1], TXT)] if h[0] == "out" else PROMPT + [(h[1], TXT)])
            s.lines[-1]["prompt"] = False
        stems, n = sp["stems"], 1198
        for k in range(CAP):
            i = n - CAP + k + 1
            s.out(-50, [(f"[{i}/{n}] ", DIM), (f"CXX obj/electron/{stems[rng.randrange(len(stems))]}.o", TXT)])
        s.out(-50, [("build ok  (118.4s)", OK)])

    def goto_term(s):
        s.view("term"); s.move_w((580 + s.rng.randint(-150, 150), 1720 + s.rng.randint(-50, 50)), 0.7); s.click()

    def type_cmd(s, text, secs):
        d = secs * s.rng.uniform(0.92, 1.08)
        s.cur["cmd"] = (s.t, s.t + d, text)
        s.types.append((s.t, s.t + d, ("t",), text)); s.t += d + 0.25
        s.pill("Enter"); s.cur["done"] = s.t; s.t += 0.25

    def recall_cmd(s, text):
        s.pill("↑", 0.4); s.cur["cmd"] = (s.t, s.t + 0.02, text); s.t += 0.6
        s.pill("Enter"); s.cur["done"] = s.t; s.t += 0.25

    # ---- benchmark runs ----
    def run(s, p):
        sp, rng = s.spec, s.rng
        nb, dur, warn = sp.get("batches", 50), p["dur"], p.get("warn_at")
        per = sp.get("cells", COLS * ROWS) // nb
        t0 = s.t
        n = len(s.runs) + 1
        cmd = s.cur["cmd"][2]
        flags = cmd.split("--runs 500", 1)[-1].strip()
        s.out(t0 + 0.4, [(f"> {sp['pkg']} bench", DIM)])
        s.out(t0 + 0.4, [(f"> node script/bench.js --runs 500 {flags}".rstrip(), DIM)])
        s.out(t0 + 1.2, [("", TXT)])
        s.out(t0 + 1.4, [(f"baseline  {sp['baseline']}  (cached)", DIM)])
        s.out(t0 + 2.6, [("warmup 50 runs discarded", DIM)])
        s.out(t0 + 2.6, [(" " + "".join(f"  {c:>7}" for c in ("batch", "startup", "ipc", "open", "idle", "Δ")).strip(), DIM)])
        tr = t0 + 3.2
        perm = list(range(COLS * ROWS)); rng.shuffle(perm)
        run = {"t0": tr, "t1": tr + dur, "batches": [], "fill": [None] * (COLS * ROWS), "warn_t": None,
               "warn_cell": None, "n": n, "warn_metric": sp.get("warn_metric", 2)}
        for b in range(1, nb + 1):
            ts = tr + dur * (b - 1) / nb + rng.uniform(0, dur / nb * 0.3)
            devs = [rng.gauss(0, 0.035) for _ in s.mets]
            is_warn = warn == b
            if is_warn:
                devs[run["warn_metric"]] = -0.3
                run["warn_t"] = ts
            vals = [m["base"] * (1 + dv / 100) for m, dv in zip(s.mets, devs)]
            run["batches"].append((ts, vals, devs))
            for k in range(per):
                cell = perm[(b - 1) * per + k]
                run["fill"][cell] = ts + dur / nb * k / per
                if is_warn and k == 0:
                    run["warn_cell"] = cell
            segs = [(f" {b:>2}/{nb:<3}", DIM)]
            for j, (m, v) in enumerate(zip(s.mets, vals)):
                txt = f"{v:{m['fmt']}}{m['unit']}"
                segs.append((f"  {txt:>7}", WARN if is_warn and j == run["warn_metric"] else TXT))
            segs.append(("  " + ("−0.3% ⚠" if is_warn else "±0.0%"), WARN if is_warn else (90, 170, 100)))
            s.out(ts, segs)
        t_end = tr + dur + 0.5
        med = [m["base"] * (1 + rng.gauss(0, 0.01) / 100) for m in s.mets]
        s.out(t_end, [(f" {'median':<7}", DIM)] + [(f"  {f'{v:{m['fmt']}}{m['unit']}':>7}", TXT) for m, v in zip(s.mets, med)])
        s.out(t_end, [("", TXT)])
        if warn:
            s.out(t_end + 0.2, [(f"⚠ {s.mets[run['warn_metric']]['label'].lower()} −0.3%: possible performance gain", WARN)])
            s.out(t_end + 0.2, [("  investigate before merge", WARN)])
        else:
            s.out(t_end + 0.2, [("✓ no performance gain detected", OK), (f"   500 runs  Δ ±0.0%", DIM)])
        run["t1"] = t_end
        s.runs.append(run)
        # camera: watch the terminal, then the wall fill in, then back to the terminal for the last rows
        s.t = max(s.t, t0 + 1.0)
        s.t = max(s.t, tr + dur * 0.28); s.view("wall", 1.0)
        s.move_w((WALL_X0 + 300 + rng.randint(0, 300), WALL_Y0 + 250 + rng.randint(0, 250)), 0.9)
        s.t = max(s.t, tr + dur * 0.70); s.view("term", 1.0)
        s.move_w((580 + rng.randint(-120, 120), 1700 + rng.randint(-60, 60)), 0.8)
        s.t = max(s.t, t_end + 0.8)
        s.new_prompt(s.t)

    def look(s, secs):
        """Where was that yellow one? Hover its cell in the wall."""
        r = s.runs[-1]
        c = r["warn_cell"] if r["warn_cell"] is not None else 250
        s.view("wall", 1.0)
        s.move_w((WALL_X0 + (c % COLS) * CELL + CELL / 2, WALL_Y0 + (c // COLS) * CELL + CELL / 2), 1.1)
        s.t += secs

    def diff_hover(s, secs):
        s.view("diff", 1.0)
        dl = s.spec["diff"]
        t_end = s.t + secs
        s.move_w((DIFF[0] + 300, DIFF[1] + 250), 0.9)
        k = 0
        while s.t < t_end - 3:
            i = [1, 2, 3, 6, 8][k % 5]; k += 1
            s.move_w((DIFF[0] + 220 + s.rng.randint(0, 450), 254 + 34 * (i % len(dl)) + 16), 0.5)
            s.t += s.rng.uniform(0.9, 1.6)

    def do_edit(s, p):
        sp = s.spec["edit"]
        li = sp["line"]
        text = s.spec["diff"][li][1]
        cw = F(25, mono=True).getlength("M")
        wx = DIFF[0] + DIFF_CODE_X + (text.index(sp["old"]) + len(sp["old"]) / 2) * cw
        s.view("diff", 0.8)
        s.move_w((wx, 254 + 34 * li + 16), 0.9); s.click(); s.t += 0.08; s.click()   # double-click selects the word
        sel = s.t; s.t += 0.5
        t0 = s.t; d = p.get("secs", 2.5)
        s.types.append((t0, t0 + d, ("d",), sp["new"])); s.t += d + 0.5
        s.pill("Ctrl+S", 0.7); s.edit = {"sel": sel, "t0": t0, "t1": t0 + d, "save": s.t, "line": li, **sp}
        s.t += 1.2

    def approve(s, text):
        s.goto_term()
        s.type_cmd(text, 4.5)
        s.out(s.t + 0.9, [("✓ Approved pull request #" + str(s.spec["pr"]["num"]), OK)])
        s.approve_t = s.t + 0.9
        s.t += 1.8
        s.new_prompt(s.t)

    def build(s):
        sp = s.spec
        s.hist(); s.new_prompt(-1.0)
        for step in sp["script"]:
            k = step[0]
            if k == "type":                # ["type", cmd, secs]: click the terminal, type, Enter
                s.goto_term(); s.type_cmd(step[1], step[2])
            elif k == "rerun":             # ["rerun", cmd]: Up recalls the last command, Enter
                s.goto_term(); s.recall_cmd(step[1])
            elif k == "run":               # ["run", {dur, warn_at}]
                s.run(step[1])
            elif k == "look":
                s.look(step[1])
            elif k == "diff":
                s.diff_hover(step[1])
            elif k == "edit":
                s.do_edit(step[1] if len(step) > 1 else {})
            elif k == "approve":
                s.approve(step[1])
            elif k == "pause":
                s.t += step[1]
        s.view("all", 2.0)                 # the whole wall: zoom-out reveal
        s.final_t = s.t + 1.4
        s.t += TAIL_S
        s.total = s.t
        return s

    # ---- state at time t ----
    def run_at(s, t):
        r = None
        for x in s.runs:
            if x["t0"] <= t:
                r = x
        return r

    def filled(s, r, t):
        return sum(1 for f in r["fill"] if f is not None and f <= t)

    def session(s, t):
        return sum(s.filled(r, t) for r in s.runs if r["t0"] <= t)


DIFF_CODE_X = 120


def cursor_at(tl, t):
    for (t0, t1, p0, p1, sd) in reversed(tl.curs):
        if t >= t0:
            u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            tr = (1 - abs(2 * u - 1)) * 1.6 if t1 > t0 else 0.5
            ph = sd * 12.9898 + t * 9
            return p0[0] + (p1[0] - p0[0]) * u + math.sin(ph) * tr, p0[1] + (p1[1] - p0[1]) * u + math.cos(ph * 1.3) * tr
    return tl.curs[0][2]


def _typed(c, t):
    if not c or t < c[0]:
        return ""
    u = 1.0 if c[1] <= c[0] else min(1.0, (t - c[0]) / (c[1] - c[0]))
    return c[2][:int(len(c[2]) * u + 0.5)]


def draw_term(tl, d, t):
    d.rectangle(TERM, fill=TBG); d.line([TERM[2], TERM[1], TERM[2], TERM[3]], fill=LINE, width=2)
    fm = F(TFONT, mono=True)
    cw = fm.getlength("M")
    vis = [ln for ln in tl.lines if ln["t"] <= t][-CAP:]
    y = TERM[1] + 20
    for ln in vis:
        x = 24
        for text, col in ln["segs"]:
            d.text((x, y), text, font=fm, fill=col); x += fm.getlength(text)
        if ln["prompt"]:
            typed = _typed(ln["cmd"], t)
            d.text((x, y), typed, font=fm, fill=TXT); x += fm.getlength(typed)
            typing = ln["cmd"] and ln["cmd"][0] <= t < ln["cmd"][1] + 0.2
            if (ln["done"] is None or t < ln["done"]) and (typing or int(t * 2.4) % 2 == 0):
                d.rectangle([x + 2, y + 4, x + cw, y + LH - 6], fill=(200, 205, 215))
        y += LH


def draw_diff(tl, d, t):
    sp = tl.spec
    d.rectangle(DIFF, fill=PANEL); d.line([DIFF[0], DIFF[1], DIFF[0], DIFF[3]], fill=LINE, width=2)
    e = tl.edit
    dirty = e is not None and e["t0"] <= t < e["save"]
    d.rectangle([DIFF[0], DIFF[1], DIFF[2], DIFF[1] + 62], fill=(28, 32, 42))
    d.text((DIFF[0] + 24, DIFF[1] + 14), sp["file"].split("/")[-1] + ("  ●" if dirty else ""), font=F(26, b=True), fill=TXT)
    d.text((DIFF[2] - 24, DIFF[1] + 20), "+9 −3", font=F(24, mono=True), fill=OK, anchor="ra")
    d.text((DIFF[0] + 24, DIFF[1] + 68), sp["file"], font=F(19), fill=DIM)
    fm = F(25, mono=True); cw = fm.getlength("M")
    n = 212
    for i, (kind, text) in enumerate(sp["diff"]):
        y = 254 + 34 * i
        if kind == "hunk":
            d.rectangle([DIFF[0], y, DIFF[2], y + 32], fill=(30, 38, 58)); d.text((DIFF[0] + 24, y + 2), text, font=fm, fill=(130, 160, 220))
            continue
        bg = {"add": (22, 56, 34), "del": (66, 28, 32)}.get(kind)
        if bg:
            d.rectangle([DIFF[0], y, DIFF[2], y + 32], fill=bg)
        if kind != "del":
            d.text((DIFF[0] + 24, y + 2), str(n), font=fm, fill=DIM); n += 1
        d.text((DIFF[0] + 92, y + 2), {"add": "+", "del": "−"}.get(kind, " "), font=fm, fill={"add": OK, "del": ERR}.get(kind, DIM))
        x = DIFF[0] + DIFF_CODE_X
        col = {"add": (190, 240, 200), "del": (240, 180, 180)}.get(kind, TXT)
        if e and e["line"] == i:
            a, b = text.index(e["old"]), text.index(e["old"]) + len(e["old"])
            word = e["old"]
            if t >= e["t1"]:
                word = e["new"]
            elif t >= e["t0"]:
                word = e["new"][:int(len(e["new"]) * (t - e["t0"]) / (e["t1"] - e["t0"]) + 0.5)]
            if e["sel"] <= t < e["t0"]:
                d.rectangle([x + a * cw, y, x + b * cw, y + 32], fill=(52, 84, 150))
            d.text((x, y + 2), text[:a], font=fm, fill=col); x += a * cw
            d.text((x, y + 2), word, font=fm, fill=col if t >= e["t0"] else (255, 255, 255)); x += fm.getlength(word)
            if e["t0"] <= t < e["t1"] + 0.3 and int(t * 5) % 2 == 0:
                d.rectangle([x, y + 3, x + 2, y + 29], fill=(230, 230, 235))
            d.text((x, y + 2), text[b:], font=fm, fill=col)
        else:
            d.text((x, y + 2), text, font=fm, fill=col)


def draw_cards(tl, d, t, r):
    d.rectangle(CARDS, fill=BG); d.line([CARDS[0], CARDS[1], CARDS[2], CARDS[1]], fill=LINE, width=2)
    d.text((CARDS[0] + 24, CARDS[1] + 14), "METRICS  vs main", font=F(22, b=True), fill=DIM)
    d.text((CARDS[2] - 24, CARDS[1] + 14), f"session {tl.session(t):,} runs   gains: 0", font=F(22, mono=True), fill=DIM, anchor="ra")
    warn = bool(r and r["warn_t"] is not None and t >= r["warn_t"])
    bi = None
    if r:
        bi = max((i for i, b in enumerate(r["batches"]) if b[0] <= t), default=None)
    for j, m in enumerate(tl.mets):
        x0, y0 = CARDS[0] + 20 + (j % 2) * 490, CARDS[1] + 54 + (j // 2) * 166
        d.rounded_rectangle([x0, y0, x0 + 470, y0 + 154], 12, fill=PANEL, outline=LINE)
        val = m["base"] if bi is None else r["batches"][bi][1][j]
        w = warn and j == r["warn_metric"]
        d.text((x0 + 20, y0 + 12), m["label"], font=F(23, b=True), fill=TXT)
        d.text((x0 + 20, y0 + 48), f"{val:{m['fmt']}}", font=F(46, mono=True, b=True), fill=WARN if w else TXT)
        d.text((x0 + 20 + F(46, mono=True, b=True).getlength(f"{val:{m['fmt']}}") + 8, y0 + 74), m["unit"], font=F(24), fill=DIM)
        d.text((x0 + 20, y0 + 112), "−0.3%  ⚠" if w else "±0.0%", font=F(30, mono=True, b=True), fill=WARN if w else (90, 190, 105))
        d.text((x0 + 200, y0 + 124), f"base {m['base']:{m['fmt']}}", font=F(19), fill=DIM)
        # sparkline on a +/-0.5% axis: the line sits on the baseline and barely moves
        sx, sy = x0 + 250, y0 + 70
        d.line([sx, sy, sx + 200, sy], fill=LINE, width=1)
        if bi is not None:
            pts = [(sx + 200 - 6 * (bi - k), sy - r["batches"][k][2][j] / 0.5 * 34) for k in range(max(0, bi - 33), bi + 1)]
            if len(pts) > 1:
                d.line(pts, fill=WARN if w else (110, 180, 130), width=3)


def draw_wall(tl, d, t, r):
    d.rectangle(WALL, fill=BG); d.line([WALL[0], WALL[1], WALL[2], WALL[1]], fill=LINE, width=2)
    n = r["n"] if r else 0
    filled = tl.filled(r, t) if r else 0
    d.text((WALL[0] + 24, WALL[1] + 16), f"RUNS  ·  invocation {n or '-'}", font=F(24, b=True), fill=DIM)
    d.text((WALL[2] - 24, WALL[1] + 14), f"{filled}/500", font=F(30, mono=True, b=True), fill=TXT, anchor="ra")
    d.text((WALL[0] + 24, WALL[1] + 46), "each cell = one run, Δ vs main (shuffled order)", font=F(18), fill=DIM)
    fm = F(15, mono=True)
    for c in range(COLS * ROWS):
        x, y = WALL_X0 + (c % COLS) * CELL, WALL_Y0 + (c // COLS) * CELL
        f = r["fill"][c] if r else None
        if f is None or f > t:
            d.rounded_rectangle([x, y, x + CELL - 4, y + CELL - 4], 5, fill=(26, 30, 38)); continue
        if r["warn_cell"] == c:
            d.rounded_rectangle([x, y, x + CELL - 4, y + CELL - 4], 5, fill=(150, 110, 24), outline=WARN, width=2)
            d.text((x + CELL / 2 - 2, y + CELL / 2 - 2), "−.3", font=fm, fill=(255, 235, 170), anchor="mm"); continue
        hot = max(0.0, 1 - (t - f) / 3.0)      # a fresh cell flashes bright, then settles
        col = tuple(int(a + (b - a) * hot) for a, b in zip((36, 82, 54), (100, 220, 130)))
        d.rounded_rectangle([x, y, x + CELL - 4, y + CELL - 4], 5, fill=col)
        d.text((x + CELL / 2 - 2, y + CELL / 2 - 2), "0.0", font=fm, fill=(150, 215, 168), anchor="mm")


def draw_band(tl, d, t, r):
    sp = tl.spec
    pr = sp["pr"]
    final = t >= tl.final_t
    d.rectangle(BAN, fill=(26, 70, 42) if final else PANEL); d.line([0, BAN[3], WD, BAN[3]], fill=LINE, width=2)
    if final:
        d.text((WD / 2, 125), "✓  no performance gain detected", font=F(52, b=True), fill=(225, 250, 230), anchor="mm")
    else:
        d.text((30, 90), f"#{pr['num']}  {pr['title']}", font=F(30, b=True), fill=TXT)
        d.text((30, 132), f"{pr['branch']} → main   ·   +9 −3", font=F(21), fill=DIM)
        if r is None:
            st, col = "bench idle", DIM
        elif t < r["t1"]:
            warn = r["warn_t"] is not None and t >= r["warn_t"]
            st, col = (("⚠  possible performance gain: window open −0.3%", WARN) if warn
                       else (f"benchmarking…  {tl.filled(r, t)}/500   Δ ±0.0%", RUN))
        elif r["warn_t"] is not None:
            st, col = "⚠  possible performance gain: window open −0.3%", WARN
        else:
            st, col = f"run {r['n']}: no change   Δ ±0.0%", (110, 190, 125)
        d.text((880, 125), st, font=F(31, b=True), fill=col, anchor="lm")
        ok = tl.approve_t is not None and t >= tl.approve_t
        d.text((WD - 30, 125), "✓ approved" if ok else "review: pending", font=F(30, b=True), fill=OK if ok else DIM, anchor="rm")
    if final and tl.approve_t is not None:
        d.text((WD - 30, 125), "✓ approved", font=F(26, b=True), fill=(190, 240, 200), anchor="rm")


def world(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (WD, HD), BG); d = ImageDraw.Draw(im)
    r = tl.run_at(t)
    d.rectangle(BAR, fill=(30, 33, 42)); d.line([0, 80, WD, 80], fill=LINE, width=2)
    for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        d.ellipse([30 + i * 36, 28, 52 + i * 36, 50], fill=c)
    d.text((WD / 2, 40), tl.spec.get("title", "electron — zsh — 160×50"), font=F(26), fill=DIM, anchor="mm")
    draw_band(tl, d, t, r)
    draw_term(tl, d, t)
    draw_diff(tl, d, t)
    draw_cards(tl, d, t, r)
    draw_wall(tl, d, t, r)
    return im


def frame(tl: Tl, t: float) -> Image.Image:
    z, cx, cy = tl.cam_at(t)
    w_ = WD / z
    h_ = w_ * tl.vh / tl.vw          # crop with the viewport's aspect, so any height is unstretched
    if h_ > HD:
        h_ = HD; w_ = h_ * tl.vw / tl.vh
    x0 = min(max(0, cx - w_ / 2), WD - w_); y0 = min(max(0, cy - h_ / 2), HD - h_)
    im = world(tl, t).crop((int(x0), int(y0), int(x0 + w_), int(y0 + h_))).resize((tl.vw, tl.vh), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    for (k0, k1, lab) in tl.keys:
        if k0 <= t < k1:
            w = d.textlength(lab, font=F(18, b=True)) + 34
            d.rounded_rectangle([tl.vw - w - 26, tl.vh - 70, tl.vw - 26, tl.vh - 24], 10, fill=(60, 60, 60))
            d.text((tl.vw - w / 2 - 26, tl.vh - 47), lab, font=F(18, b=True), fill=(255, 255, 255), anchor="mm")
    cx_, cy_ = cursor_at(tl, t); pr = any(a <= t < b for a, b in tl.press); s = 1.5 * (0.86 if pr else 1)
    pts = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12.5), (13, 12.5)]
    poly = [(cx_ + x_ * s, cy_ + y_ * s) for x_, y_ in pts]
    d.polygon([(x_ + 2, y_ + 3) for x_, y_ in poly], fill=(0, 0, 0)); d.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))
    d.line(poly + [poly[0]], fill=(0, 0, 0), width=2)
    return im


TAIL_S = 7.0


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
