"""Worksim scene "tmux": several Claude Code agents running in one tmux window, the way it really looks.

Muk, 2026-12-06: "you don't need to zoom around or pan around … the reason we zoom and pan in ER is because it's a
draw.io-like diagram editor. you don't need to zoom and pan around an agent dashboard … you may look to
lastdayclaudemax cuz that's actually what it looks like to run 6 Claude agents in 1 tmux window … copy something real
in a real format." So this is not a web dashboard: it is a terminal. One lead pane on top and a grid of agent panes,
each drawn in Claude Code's own format (`● Bash(cmd)`, `└ result` (⎿ in the real app; this font lacks it), `✻ Spinning… (12m 03s · ↓ 156.1k tokens)`, the
`>` prompt), a header with the run's cost and subagent count, and tmux's green status line. No camera and no mouse:
the person types prompts into the lead pane (and @-mentions agents), the agents answer with tool calls, results and
background subagents, sped up ~15x. Keystroke audio comes from `types` / `keys` like the other scenes.
Spec: examples/tmux_osi.json.
"""
from __future__ import annotations

import random
import subprocess

from PIL import Image, ImageDraw, ImageFont

FPS = 30
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono"
_fc: dict = {}


def F(sz, b=False):
    k = (sz, b)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(f"{MONO}{'-Bold' if b else ''}.ttf", sz)
    return _fc[k]


BG, BORDER, ACTIVE = (14, 15, 19), (74, 78, 90), (63, 185, 80)
TXT, DIM, FAINT = (214, 216, 222), (128, 133, 145), (88, 92, 104)
ORANGE, GREEN, RED, BLUE, YEL = (226, 128, 84), (98, 200, 110), (232, 96, 88), (110, 160, 240), (225, 196, 90)
PROMPT_BG = (40, 42, 50)
SPIN = "·✢✳✶✻✽✻✶✳✢"
TAIL_S = 7.0


class Tl:
    def __init__(s, spec: dict):
        s.spec, s.rng = spec, random.Random(spec.get("seed", 5))
        s.vw, s.vh = 1080, int(spec.get("height", 1000))
        s.fs = int(spec.get("font", 21))
        s.cw, s.lh = F(s.fs).getlength("M"), int(s.fs * 1.32)
        s.agents = [dict(a, lines=[], subs=0, done=None) for a in spec["agents"]]
        s.press, s.keys, s.types = [], [], []      # the keystroke-audio contract (keys.py)
        s.inputs = []                              # (t0, t1, agent_idx, text) typed at that pane's prompt
        s.focus = [(0.0, 0)]                       # (t, pane idx): tmux's active pane
        s.t = 1.0

    # ---- what happens
    def line(s, ai, t, segs):
        s.agents[ai]["lines"].append((t, segs))

    def say(s, ai, t, text):
        s.line(ai, t, [("● ", TXT, False), (text, TXT, False)])

    def tool(s, ai, t, name, arg, result=None, rcol=DIM, dt=None):
        s.line(ai, t, [("● ", GREEN, False), (name, TXT, True), (f"({arg})", DIM, False)])
        if result:
            s.line(ai, t + (dt if dt is not None else s.rng.uniform(0.8, 3.0)), [("  └ ", FAINT, False), (result, rcol, False)])

    def spawn(s, ai, t, items):
        s.line(ai, t, [("● ", TXT, False), (f"{len(items)} background agents launched", TXT, False),
                       (" (↓ to manage)", DIM, False)])
        for k, it in enumerate(items):
            s.line(ai, t + 0.25 * (k + 1), [("  ○ ", DIM, False), ("Explore  ", DIM, False), (it, TXT, False)])
        s.agents[ai]["subs"] += len(items)
        s.agents[ai].setdefault("spawns", []).append((t, len(items)))

    def type_at(s, ai, text, cps=9.0):
        """The person types at agent ai's prompt: tmux focus moves there first, then the text, then Enter."""
        if s.focus[-1][1] != ai:
            s.focus.append((s.t, ai)); s.keys.append((s.t, s.t + 0.3, "Ctrl+B")); s.t += 0.6
        t0 = s.t; t1 = t0 + len(text) / cps * s.rng.uniform(0.9, 1.15)
        s.types.append((t0, t1, ai, text)); s.inputs.append((t0, t1, ai, text))
        s.keys.append((t1 + 0.15, t1 + 0.5, "Enter"))
        s.line(ai, t1 + 0.2, [("> ", DIM, False), (text, TXT, False), ("", None, "prompt")])
        s.t = t1 + 0.8
        return s.t

    # ---- the script
    def build(s):
        sp, rng = s.spec, s.rng
        n = len(s.agents)
        busy = {}                                  # agent -> time it is free for the next background tool call
        for step in sp["script"]:
            kind = step[0]
            if kind == "prompt":                   # ["prompt", agent, text, {replies}]
                _, ai, text, *rest = step
                t = s.type_at(ai, text)
                for r in (rest[0] if rest else []):
                    tgt, what, *args = r
                    tt = t + r[-1] if isinstance(r[-1], (int, float)) else t + rng.uniform(1, 3)
                    if what == "say":
                        s.say(tgt, tt, args[0])
                    elif what == "spawn":
                        s.spawn(tgt, tt, args[0])
                    elif what == "tool":
                        s.tool(tgt, tt, args[0], args[1], args[2] if len(args) > 3 else None)
                    busy[tgt] = max(busy.get(tgt, 0), tt + 2)
            elif kind == "work":                   # ["work", seconds]: every agent keeps calling its tools
                t_end = s.t + step[1]
                for ai in range(n):
                    a = s.agents[ai]; pool = a.get("tools", [])
                    if not pool:
                        continue
                    t = max(busy.get(ai, s.t), s.t) + rng.uniform(0, 2)
                    while t < t_end:
                        name, arg, res = pool[rng.randrange(len(pool))]
                        col = GREEN if any(w in res for w in ("passed", "✓", "0 errors", "merged")) else (
                            RED if any(w in res for w in ("FAIL", "error", "429")) else DIM)
                        s.tool(ai, t, name, arg, res, col)
                        if rng.random() < 0.18 and a.get("thoughts"):
                            s.say(ai, t + 3.2, a["thoughts"][rng.randrange(len(a["thoughts"]))])
                        t += rng.uniform(*a.get("pace", (3.5, 7.0)))
                    busy[ai] = t
                s.t = t_end
            elif kind == "wait":
                s.t += step[1]
            elif kind == "done":                   # ["done", agent, final lines...]
                _, ai, *lines = step
                for k, ln in enumerate(lines):
                    s.line(ai, s.t + 0.6 * k, [(ln, GREEN if ln.startswith("✓") else TXT, ln.startswith("✓"))])
                s.agents[ai]["done"] = s.t
                s.t += 0.6 * len(lines)
        for a in s.agents:
            a["lines"].sort(key=lambda x: x[0])
            if a["done"] is None:
                a["done"] = s.t
        s.total = s.t + TAIL_S
        s.bursts = s._bursts()
        return s

    def _bursts(s):
        """Cost tracker: flat for a while, then a short burst of tokens being burnt (t0, dollars, ramp seconds)."""
        r, t, out = random.Random(s.spec.get("seed", 5) + 99), 2.0, []
        while t < s.total:
            out.append((t, r.uniform(28, 95), r.uniform(0.8, 1.6)))
            t += r.uniform(5.0, 12.0)
        return out

    # ---- numbers that climb
    def elapsed(s, t):
        sec = int(s.spec.get("start_min", 31) * 60 + t * s.spec.get("clock_x", 3.0))
        return f"{sec // 60}m {sec % 60:02d}s"

    def tokens(s, ai, t):
        a = s.agents[ai]
        return a.get("tok0", 40.0) + a.get("tok_rate", 0.55) * min(t, a["done"])

    def subs(s, ai, t):
        return sum(k for t0, k in s.agents[ai].get("spawns", []) if t0 <= t)

    def cost(s, t):
        if not s.spec.get("cost_bursts"):
            return s.spec.get("cost0", 212.4) + s.spec.get("cost_rate", 4.6) * t
        c = s.spec.get("cost0", 1028.0)
        for t0, usd, ramp in s.bursts:
            x = min(max((t - t0) / ramp, 0.0), 1.0)
            c += usd * x * x * (3 - 2 * x)
        return c

    def bursting(s, t):
        return any(t0 <= t < t0 + ramp for t0, _u, ramp in s.bursts)


def _pane_rects(tl):
    """Lead pane on top (full width), the rest in a 2-column grid, a header row and tmux's status row."""
    W, H, lh = tl.vw, tl.vh, tl.lh
    top = lh + 4; bottom = H - lh
    lead_h = int((bottom - top) * tl.spec.get("lead_frac", 0.3))
    rects = [(4, top, W - 4, top + lead_h)]
    rest = len(tl.agents) - 1; rows = (rest + 1) // 2
    gh = (bottom - top - lead_h - 4) / rows
    for k in range(rest):
        r, c = divmod(k, 2)
        x0 = 4 if c == 0 else W // 2 + 2
        x1 = W // 2 - 2 if c == 0 else W - 4
        if rest % 2 and k == rest - 1:
            x0, x1 = 4, W - 4
        y0 = top + lead_h + 4 + r * gh
        rects.append((x0, int(y0), x1, int(y0 + gh - 4)))
    return rects


def _draw_segs(d, x, y, segs, fs, maxw):
    used = 0.0
    for text, col, b in segs:
        if col is None:
            continue
        f = F(fs, b is True)
        w = f.getlength(text)
        if used + w > maxw:
            room = maxw - used
            while text and f.getlength(text + "…") > room:
                text = text[:-1]
            if text:
                d.text((x + used, y), text + "…", font=f, fill=col)
            return
        d.text((x + used, y), text, font=f, fill=col)
        used += w


def frame(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (tl.vw, tl.vh), BG)
    d = ImageDraw.Draw(im)
    fs, lh, cw = tl.fs, tl.lh, tl.cw
    active = [a for t0, a in tl.focus if t0 <= t][-1]
    # header: ✻ fable ×9 · 37 subagents · 41m 12s ............ $1,284.36
    nsub = sum(tl.subs(i, t) for i in range(len(tl.agents)))
    hdr = [("✻ ", ORANGE, False), (tl.spec.get("model", "fable") + f" ×{len(tl.agents) - 1} + orchestrator", TXT, True),
           (f" · {nsub} subagents · {tl.elapsed(t)} · ~/code/{tl.spec.get('repo', 'osi')}", DIM, False)]
    _draw_segs(d, 8, 2, hdr, fs, tl.vw - 260)
    # cost tracker in the corner: starts flat, jumps in short red bursts
    c = f"${tl.cost(t):,.2f}"
    hot = tl.bursting(t) if hasattr(tl, "bursts") else False
    cf = F(fs + 3, True); cwid = cf.getlength(c) + 24
    d.rounded_rectangle([tl.vw - 8 - cwid, 0, tl.vw - 6, lh + 2], 6, fill=(70, 24, 24) if hot else (30, 32, 40),
                        outline=RED if hot else BORDER, width=2)
    d.text((tl.vw - 8 - cwid + 12, 1), c, font=cf, fill=RED if hot else TXT)
    for i, (x0, y0, x1, y1) in enumerate(_pane_rects(tl)):
        a = tl.agents[i]
        d.rounded_rectangle([x0, y0 + lh // 2, x1, y1], 8, outline=ACTIVE if i == active else BORDER, width=2)
        busy = t < a["done"]
        sp = SPIN[int(t * 1.6 + i) % len(SPIN)] if busy else "✓"
        title = [(f" {sp} ", ORANGE if busy else GREEN, False), (a["name"], TXT, True)]
        if a.get("tag"):
            title += [(" ", TXT, False), (f" {a['tag']} ", (30, 30, 30), "tag")]
        right = f" claude {tl.spec.get('model', 'fable')} · {tl.subs(i, t)} subagents "
        tx = x0 + 14
        for text, col, b in title:
            f = F(fs, b is True)
            if b == "tag":
                d.rectangle([tx, y0 + 1, tx + f.getlength(text), y0 + lh - 1], fill=(222, 190, 150))
            else:
                d.rectangle([tx, y0 + lh // 2 - 2, tx + f.getlength(text), y0 + lh // 2 + 2], fill=BG)
            d.text((tx, y0), text, font=f, fill=col); tx += f.getlength(text)
        rw = F(fs - 3).getlength(right)
        if x1 - 14 - rw > tx + 20:
            d.rectangle([x1 - 14 - rw, y0 + lh // 2 - 2, x1 - 14, y0 + lh // 2 + 2], fill=BG)
            d.text((x1 - 14 - rw, y0 + 3), right, font=F(fs - 3), fill=DIM)
        # body: last lines that fit, then the spinner line and the prompt
        inner_w = x1 - x0 - 30
        typing = [(a0, a1, txt) for a0, a1, ai, txt in tl.inputs if ai == i and a0 <= t]
        cur = typing[-1] if typing and t < typing[-1][1] + 0.15 else None
        rows = int((y1 - y0 - lh * 1.4) // lh)
        foot = 2 if busy or cur else 1
        vis = [ln for ln in a["lines"] if ln[0] <= t][-(rows - foot):]
        y = y0 + lh + 2
        for _t0, segs in vis:
            if any(c_ is None for _x, c_, _b in segs):
                d.rectangle([x0 + 8, y - 1, x1 - 8, y + lh - 3], fill=PROMPT_BG)
            _draw_segs(d, x0 + 14, y, segs, fs, inner_w)
            y += lh
        yb = y1 - lh * (2 if foot == 2 else 1) - 4
        if busy:
            verb = a.get("verb", "Orchestrating")
            tok = tl.tokens(i, t)
            _draw_segs(d, x0 + 14, yb, [(SPIN[int(t * 2.2 + i * 3) % len(SPIN)] + " ", ORANGE, False),
                                        (f"{verb}… ", ORANGE, False),
                                        (f"({tl.elapsed(t)} · ↓ {tok:.1f}k tokens)", DIM, False)], fs, inner_w)
        else:
            _draw_segs(d, x0 + 14, yb, [("✓ ", GREEN, False), ("done", GREEN, True),
                                        (f" · {tl.tokens(i, t):.1f}k tokens", DIM, False)], fs, inner_w)
        if cur:
            a0, a1, txt = cur
            k = int(len(txt) * min(1.0, (t - a0) / max(a1 - a0, 1e-6)))
            shown = txt[:k]
            yp = y1 - lh - 2
            _draw_segs(d, x0 + 14, yp, [("> ", DIM, False), (shown, TXT, False)], fs, inner_w - cw)
            cx = x0 + 14 + F(fs).getlength("> " + shown)
            if cx < x1 - 16:
                d.rectangle([cx, yp + 2, cx + cw * 0.9, yp + lh - 4], fill=(205, 205, 230))
    # tmux status line
    sy = tl.vh - lh
    d.rectangle([0, sy, tl.vw, tl.vh], fill=(0, 158, 60))
    left = f"[{tl.spec.get('session', 'osi')}] 0:agents* 1:zsh"
    done = sum(1 for a in tl.agents if t >= a["done"])
    right = f"● {done}/{len(tl.agents)} done  \"jifan\" {tl.spec.get('clock', '19:30')}"
    d.text((6, sy + 2), left, font=F(fs - 1), fill=(0, 0, 0))
    d.text((tl.vw - 8 - F(fs - 1).getlength(right), sy + 2), right, font=F(fs - 1), fill=(0, 0, 0))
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
