"""Worksim scene "agents": a person running a multi-agent orchestration dashboard, for captions about juggling AI
agents or subscriptions (first use: "discovering the 8th OSI layer using 3 Claude Max subscriptions").

Muk, 2026-12-06: "if its about using 3 claude subscriptions, it should look like i have orchestration table for 3
agents and dozens of subagents and all sorts of messages are coming in, and it looks real. and all are super sped
up". So: a dark web dashboard with an agent tree (3 agents, subagents spawning by the dozen with live status), a
message log streaming tool calls, usage meters per subscription climbing to their limit, and a person driving it:
typing spawn commands, clicking Approve on permission prompts, scrolling the log. The camera zooms like a screen
recording editor onto whatever the person is doing, then pulls out to the whole wall. Same time warp, cursor and
keystroke audio contract as `drawio` (keys.py reads press / keys / types). Spec: examples/agents_osi.json.
"""
from __future__ import annotations

import math
import random
import subprocess

from PIL import Image, ImageDraw, ImageFont

from wonhee.edit.worksim.drawio import ease

FPS = 30
WD, HD = 2160, 1800            # world (dashboard) pixels; the viewport shows it at zoom 1 (full) to ~2.4
FONT = "/usr/share/fonts/truetype/liberation/Liberation"
_fc: dict = {}


def F(sz, mono=False, b=False):
    k = (round(sz), mono, b)
    if k not in _fc:
        fam = "Mono" if mono else "Sans"
        _fc[k] = ImageFont.truetype(f"{FONT}{fam}-{'Bold' if b else 'Regular'}.ttf", k[0])
    return _fc[k]


BG, PANEL, LINE, TXT, DIM = (13, 15, 20), (20, 23, 30), (40, 45, 56), (225, 228, 235), (120, 128, 142)
ACC = [(124, 170, 255), (255, 166, 87), (130, 220, 140)]           # one colour per agent
OK, RUN, WARN, ERR = (110, 210, 120), (120, 170, 255), (240, 190, 80), (240, 100, 90)
TREE = (0, 90, 640, HD)        # x0, y0, x1, y1 of the panels in world px
LOG = (640, 90, 1560, 1660)
INPUT = (640, 1660, 1560, HD)
USAGE = (1560, 90, WD, HD)
ROW_T, ROW_L = 34, 30


class Tl:
    """The scripted session. Everything is a function of sim time t, precomputed from the spec and its seed."""

    def __init__(s, spec: dict):
        s.spec, s.rng, s.t = spec, random.Random(spec.get("seed", 3)), 1.0
        s.auto = True
        s.vw, s.vh = 1080, int(spec.get("height", 900))
        s.agents = [dict(a, subs=[]) for a in spec["agents"]]
        s.msgs: list[tuple] = []        # (t, agent_idx, text, kind, approve_id)
        s.approvals: dict = {}          # id -> (t_shown, t_clicked)
        s.cams = [(0.0, 0.0, (1.15, WD * 0.45, HD * 0.5), (1.15, WD * 0.45, HD * 0.5))]
        s.pos = (s.vw * 0.6, s.vh * 0.5)
        s.curs = [(0.0, 0.0, s.pos, s.pos, 0)]
        s.press, s.keys, s.types, s.scroll = [], [], [], []
        s.input_text = []               # (t0, t1, text) typed into the prompt box
        s.sub_n = 0

    # ---- camera / cursor (same feel as drawio) ----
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
        dur = max(dur or (0.25 + s.rng.uniform(0.1, 0.35)), s.cam_end() - s.t + 0.05)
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

    def type_prompt(s, text):
        d = max(0.4, len(text) * 0.06 * s.rng.uniform(0.85, 1.2))
        s.types.append((s.t, s.t + d, ("p",), text)); s.input_text.append((s.t, s.t + d, text)); s.t += d
        s.keys.append((s.t, s.t + 0.6, "Enter")); s.t += 0.15

    # ---- the session's content ----
    def spawn(s, ai, n, t0, span):
        a = s.agents[ai]
        tasks = s.spec["tasks"]
        for j in range(n):
            ts = t0 + span * j / max(n, 1) + s.rng.uniform(0, 0.4)
            s.sub_n += 1
            sid = f"sub-{s.sub_n:02d}"
            life = s.rng.uniform(40, 150)
            fate = "done" if s.rng.random() > 0.08 else "failed"
            a["subs"].append({"id": sid, "task": tasks[s.rng.randrange(len(tasks))], "t0": ts, "t1": ts + life,
                              "fate": fate, "tok": s.rng.randint(4, 60)})
            s.msgs.append((ts, ai, f"{a['name']} → {sid}  spawn  \"{a['subs'][-1]['task']}\"", "spawn", None))
            k, tt = 0, ts + s.rng.uniform(0.5, 2)
            while tt < ts + life:      # each subagent chatters while it lives
                verb, arg = s.rng.choice(s.spec["tools"])
                s.msgs.append((tt, ai, f"{sid}  {verb}({arg})", "tool", None)); k += 1
                tt += s.rng.uniform(1.2, 4.5)
            s.msgs.append((ts + life, ai, f"{sid}  {fate}  {s.rng.randint(3, 40)}k tok", fate, None))

    def approve(s, ai, text):
        aid = len(s.approvals)
        s.msgs.append((s.t, ai, text, "ask", aid)); s.approvals[aid] = (s.t, None)
        s.t += 0.5
        yi = LOG[3] - 60
        s.focus((LOG[0], LOG[3] - 420, LOG[2], LOG[3]), 1.9, 0.7)
        s.move_w((LOG[2] - 110, yi)); s.click()
        s.approvals[aid] = (s.approvals[aid][0], s.t)
        s.t += 0.3

    def build(s):
        sp, rng = s.spec, s.rng
        inp = (INPUT[0] + 40, (INPUT[1] + INPUT[3]) / 2)
        for step in sp["script"]:
            kind = step[0]
            if kind == "prompt":           # ["prompt", agent_idx, n_subagents, text]
                _, ai, n, text = step
                s.focus((INPUT[0], INPUT[1] - 380, INPUT[2], INPUT[3]), 2.0)
                s.move_w((inp[0] + rng.randint(0, 200), inp[1])); s.click()
                s.type_prompt(text)
                s.spawn(ai, n, s.t + 0.5, n * rng.uniform(1.0, 2.2))
                s.t += 0.6
                s.focus((TREE[0], TREE[1], TREE[2], TREE[1] + 900), 1.7)
                s.move_w((TREE[0] + 300, TREE[1] + 300 + rng.randint(-80, 160)), 0.7)
                for _ in range(rng.randint(2, 4)):   # watch the tree: hover rows as subagents spawn
                    s.t += rng.uniform(2.5, 5)
                    s.move_w((TREE[0] + rng.randint(120, 520), TREE[1] + rng.randint(150, 850)))
            elif kind == "approve":        # ["approve", agent_idx, text]
                s.approve(step[1], step[2])
            elif kind == "scroll":         # ["scroll", seconds]
                s.focus((LOG[0], LOG[1], LOG[2], LOG[1] + 760), 1.6)
                s.move_w(((LOG[0] + LOG[2]) / 2, LOG[1] + 400))
                s.scroll.append((s.t, s.t + step[1])); s.t += step[1]
            elif kind == "usage":          # ["usage", seconds]
                s.focus(USAGE, 1.6)
                s.move_w((USAGE[0] + 300, USAGE[1] + 300))
                for k in range(3):
                    s.t += step[1] / 3
                    s.move_w((USAGE[0] + rng.randint(150, 450), USAGE[1] + 120 + 280 * k + rng.randint(0, 60)))
            elif kind == "wait":
                s.t += step[1]
        s.focus((0, 0, WD, HD), 1.0, 2.0)  # the whole wall
        s.t += 7.0
        s.total = s.t
        s.msgs.sort(key=lambda m: m[0])
        return s

    # ---- state at time t ----
    def usage(s, i, t):
        """Climbs from start_pct to 100% at full_at (fraction of the session), faster when subagents spawn: the
        subscriptions running out is the payoff, so each meter hits its limit before the reveal."""
        a = s.agents[i]
        base, full = a.get("start_pct", 20), a.get("full_at", 0.8) * s.total
        n_all = max(1, len(a["subs"]))
        live = sum(1 for x in a["subs"] if x["t0"] <= t) / n_all
        u = 0.55 * min(1.0, t / full) + 0.45 * live * min(1.0, t / full) ** 0.3
        return min(100.0, base + (100 - base) * min(1.0, u * 1.02))


def cursor_at(tl, t):
    for (t0, t1, p0, p1, sd) in reversed(tl.curs):
        if t >= t0:
            u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            tr = (1 - abs(2 * u - 1)) * 1.6 if t1 > t0 else 0.5
            ph = sd * 12.9898 + t * 9
            return p0[0] + (p1[0] - p0[0]) * u + math.sin(ph) * tr, p0[1] + (p1[1] - p0[1]) * u + math.cos(ph * 1.3) * tr
    return tl.curs[0][2]


def _clock(t):
    s0 = 41 * 60 + 7 + t
    return f"05:{int(s0 // 60) % 60:02d}:{s0 % 60:06.3f}"


def world(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (WD, HD), BG); d = ImageDraw.Draw(im)
    sp = tl.spec
    # top bar
    d.rectangle([0, 0, WD, 90], fill=PANEL); d.line([0, 90, WD, 90], fill=LINE, width=2)
    d.text((30, 26), sp.get("app", "conductor"), font=F(34, b=True), fill=TXT)
    d.text((250, 34), sp.get("run", "run #4821 · osi-survey"), font=F(24), fill=DIM)
    x = 760
    for i, tab in enumerate(("Agents", "Messages", "Usage", "Traces", "Settings")):
        d.text((x, 32), tab, font=F(26, b=i < 2), fill=TXT if i < 2 else DIM); x += d.textlength(tab, font=F(26)) + 46
    live = sum(1 for a in tl.agents for x_ in a["subs"] if x_["t0"] <= t < x_["t1"])
    d.ellipse([WD - 420, 34, WD - 400, 54], fill=ERR if int(t * 2) % 2 else (150, 60, 55))
    d.text((WD - 390, 30), f"LIVE  {live} running  {int(t // 60):02d}:{int(t % 60):02d}", font=F(26, mono=True), fill=TXT)
    # tree
    d.rectangle(TREE, fill=PANEL); d.line([TREE[2], TREE[1], TREE[2], TREE[3]], fill=LINE, width=2)
    rows = []
    for ai, a in enumerate(tl.agents):
        rows.append(("agent", ai, a))
        for sub in a["subs"]:
            if sub["t0"] <= t:
                rows.append(("sub", ai, sub))
    cap = (TREE[3] - TREE[1] - 60) // ROW_T
    if len(rows) > cap:       # keep the agent headers, scroll the newest subagents into view
        rows = rows[:1] + rows[-(cap - 1):]
    y = TREE[1] + 20
    d.text((24, y), "AGENTS", font=F(22, b=True), fill=DIM); y += 40
    for kind, ai, r in rows:
        if kind == "agent":
            d.rectangle([12, y - 2, TREE[2] - 12, y + ROW_T + 4], fill=(28, 32, 42))
            d.ellipse([24, y + 10, 38, y + 24], fill=ACC[ai % 3])
            d.text((48, y + 3), r["name"], font=F(25, b=True), fill=TXT)
            d.text((300, y + 6), r.get("plan", ""), font=F(20), fill=DIM)
            n = sum(1 for x_ in r["subs"] if x_["t0"] <= t)
            d.text((TREE[2] - 130, y + 6), f"{n} subs", font=F(20, mono=True), fill=ACC[ai % 3])
            y += ROW_T + 10
            continue
        st = "running" if t < r["t1"] else r["fate"]
        col = {"running": RUN, "done": OK, "failed": ERR}[st]
        d.line([40, y + ROW_T / 2, 58, y + ROW_T / 2], fill=LINE, width=2)
        if st == "running":
            a0 = (t * 400) % 360; d.arc([64, y + 8, 82, y + 26], a0, a0 + 270, fill=col, width=3)
        else:
            d.ellipse([66, y + 10, 80, y + 24], fill=col)
        d.text((92, y + 5), r["id"], font=F(21, mono=True), fill=TXT)
        task = r["task"][:30]
        d.text((180, y + 6), task, font=F(20), fill=DIM if st != "running" else TXT)
        tok = r["tok"] * min(1.0, (t - r["t0"]) / max(1e-3, r["t1"] - r["t0"]))
        d.text((TREE[2] - 100, y + 6), f"{tok:4.0f}k", font=F(19, mono=True), fill=DIM)
        y += ROW_T
    # log
    d.rectangle(LOG, fill=BG)
    d.text((LOG[0] + 24, LOG[1] + 18), "MESSAGES", font=F(22, b=True), fill=DIM)
    rate = sum(1 for m in tl.msgs if t - 5 <= m[0] <= t) / 5
    d.text((LOG[2] - 230, LOG[1] + 18), f"{rate:5.1f} msg/s", font=F(22, mono=True), fill=TXT)
    shown = [m for m in tl.msgs if m[0] <= t]
    off = 0
    for (a0, a1) in tl.scroll:      # the person scrolls back up through the history
        if a0 <= t:
            off += int(min(t, a1) - a0) * 9
    cap = (LOG[3] - LOG[1] - 70) // ROW_L
    vis = shown[max(0, len(shown) - cap - off): max(0, len(shown) - off)]
    y = LOG[1] + 60
    for (mt, ai, text, kind, aid) in vis:
        d.text((LOG[0] + 20, y + 3), _clock(mt), font=F(19, mono=True), fill=DIM)
        d.rectangle([LOG[0] + 200, y + 6, LOG[0] + 206, y + ROW_L - 6], fill=ACC[ai % 3])
        col = {"spawn": ACC[ai % 3], "done": OK, "failed": ERR, "ask": WARN}.get(kind, TXT)
        d.text((LOG[0] + 218, y + 3), text[:62], font=F(20, mono=True), fill=col)
        if kind == "ask":
            clicked = tl.approvals[aid][1]
            done = clicked is not None and t >= clicked
            bx = LOG[2] - 170
            d.rounded_rectangle([bx, y + 1, bx + 130, y + ROW_L - 1], 6, fill=(40, 90, 50) if done else (70, 60, 25),
                                outline=OK if done else WARN)
            d.text((bx + 65, y + ROW_L / 2), "approved" if done else "Approve", font=F(18, b=True), fill=TXT, anchor="mm")
        y += ROW_L
    # input
    d.rectangle(INPUT, fill=PANEL); d.line([INPUT[0], INPUT[1], INPUT[2], INPUT[1]], fill=LINE, width=2)
    cur = ""
    for (a0, a1, text) in tl.input_text:
        if a0 <= t < a1 + 0.35:
            cur = text[:int(len(text) * min(1, (t - a0) / (a1 - a0)))]
    caret = "▌" if int(t * 2.4) % 2 == 0 else ""
    d.text((INPUT[0] + 24, (INPUT[1] + INPUT[3]) / 2), "> " + cur + caret, font=F(26, mono=True), fill=TXT, anchor="lm")
    # usage
    d.rectangle(USAGE, fill=PANEL); d.line([USAGE[0], USAGE[1], USAGE[0], USAGE[3]], fill=LINE, width=2)
    d.text((USAGE[0] + 24, USAGE[1] + 18), "USAGE · 5h window", font=F(22, b=True), fill=DIM)
    y = USAGE[1] + 70
    for ai, a in enumerate(tl.agents):
        p = tl.usage(ai, t)
        d.rounded_rectangle([USAGE[0] + 20, y, WD - 20, y + 250], 12, fill=(26, 30, 40), outline=LINE)
        d.text((USAGE[0] + 44, y + 22), a.get("sub_label", f"Claude Max #{ai + 1}"), font=F(26, b=True), fill=TXT)
        d.text((USAGE[0] + 44, y + 62), a["name"], font=F(20), fill=ACC[ai % 3])
        col = OK if p < 70 else (WARN if p < 95 else ERR)
        d.rounded_rectangle([USAGE[0] + 44, y + 110, WD - 44, y + 140], 8, fill=(40, 44, 56))
        d.rounded_rectangle([USAGE[0] + 44, y + 110, USAGE[0] + 44 + (WD - USAGE[0] - 88) * p / 100, y + 140], 8, fill=col)
        d.text((USAGE[0] + 44, y + 160), f"{p:5.1f}%", font=F(40, mono=True, b=True), fill=col)
        left = max(0, 4 * 3600 + 12 * 60 - t * 7)
        d.text((USAGE[0] + 44, y + 212), "limit reached" if p >= 100 else f"resets in {int(left // 3600)}h {int(left % 3600 // 60)}m",
               font=F(20), fill=ERR if p >= 100 else DIM)
        y += 280
    y += 10
    d.text((USAGE[0] + 24, y), sp.get("checklist_title", "LAYERS PROBED"), font=F(22, b=True), fill=DIM); y += 44
    for (lab, at) in sp.get("checklist", []):
        on = t >= (at * tl.total if at <= 1 else at)   # <= 1: fraction of the session
        d.text((USAGE[0] + 44, y), ("[x] " if on else "[ ] ") + lab, font=F(24, mono=True), fill=OK if on else DIM); y += 40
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
            w = d.textlength(lab, font=F(17, b=True)) + 34
            d.rounded_rectangle([tl.vw - w - 26, tl.vh - 70, tl.vw - 26, tl.vh - 24], 10, fill=(60, 60, 60))
            d.text((tl.vw - w / 2 - 26, tl.vh - 47), lab, font=F(17, b=True), fill=(255, 255, 255), anchor="mm")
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
