"""Worksim scene "termbench": a tmux window with two stacked panes, the way an Electron dev really benchmarks a PR.

Muk, 2026-12-06: "a real terminal and a CI/bench page have no camera ... copy something real in a real format". So this
is a fixed, full-screen terminal, keyboard only: the top pane runs `./bench.sh <name>` (a wrapper around hyperfine, whose
`Summary ... ran 1.00 ± 0.01 times faster than ...` is the joke in its own words) and `ninja`; the bottom pane is the
shell for `git diff`, `sed` and `gh pr`. oh-my-zsh prompt, hyperfine's spinner and bar, ninja's single rewriting line,
tmux's green borders and status line. Sped up ~16x; the last 7 sim seconds run near real time.
Spec: examples/termbench_electron.json. Keystroke audio comes from `types` / `keys` (keys.py contract).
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


BG, TXT, DIM = (12, 12, 15), (212, 214, 220), (122, 126, 138)
GREEN, RED, BLUE, YEL, CYAN, MAG = (88, 200, 100), (236, 90, 84), (96, 150, 240), (230, 200, 90), (90, 205, 215), (190, 120, 230)
TMUX_GREEN = (0, 158, 60)
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
TAIL_S = 7.0


def prompt(branch, dirty=True):
    return [("➜  ", GREEN, True), ("electron ", CYAN, True), ("git:(", BLUE, True), (branch, RED, True), (")", BLUE, True),
            (" ✗ " if dirty else " ", YEL, False)]


def wrap(segs, cols):
    """Hard-wrap a segment list at `cols` characters, like a terminal does."""
    rows, cur, n = [], [], 0
    for text, col, b in segs:
        while text:
            room = cols - n
            cur.append((text[:room], col, b)); n += len(text[:room]); text = text[room:]
            if n >= cols:
                rows.append(cur); cur, n = [], 0
    if cur or not rows:
        rows.append(cur)
    return rows


class Tl:
    def __init__(s, spec: dict):
        s.spec, s.rng = spec, random.Random(spec.get("seed", 5))
        s.vw, s.vh = 1080, int(spec.get("height", 1000))
        s.fs = int(spec.get("font", 21))
        s.cw, s.lh = F(s.fs).getlength("M"), int(s.fs * 1.32)
        s.cols = int(s.vw // s.cw) - 1
        s.pr = spec.get("pr", 48213)
        s.branch = spec.get("branch", "pr-48213")
        s.panes = [dict(name="bench", lines=[], busy=[], live=[], rows=0), dict(name="shell", lines=[], busy=[], live=[], rows=0)]
        s.press, s.keys, s.types = [], [], []
        s.inputs = []                               # (t0, t1, pane, text)
        s.focus = [(0.0, 0)]
        s.t = 1.0
        s.branch_at = [(0.0, s.branch, True)]       # (t, branch, dirty): the prompt's git segment over time

    # ---- primitives
    def out(s, p, t, segs):
        s.panes[p]["lines"].append((t, segs if isinstance(segs, list) else [(segs, TXT, False)]))

    def prompt_segs(s, t):
        b = [x for x in s.branch_at if x[0] <= t][-1]
        return prompt(b[1], b[2])

    def type(s, p, text, cps=10.0):
        """Focus moves to pane p (Ctrl+B o) if needed, the person types the command and presses Enter."""
        if s.focus[-1][1] != p:
            s.focus.append((s.t + 0.3, p)); s.keys.append((s.t, s.t + 0.2, "Ctrl+B")); s.keys.append((s.t + 0.25, s.t + 0.4, "o"))
            s.t += 0.9
        t0 = s.t; t1 = t0 + len(text) / cps * s.rng.uniform(0.9, 1.15)
        s.types.append((t0, t1, p, text)); s.inputs.append((t0, t1, p, text))
        s.keys.append((t1 + 0.15, t1 + 0.5, "Enter"))
        te = t1 + 0.4
        s.out(p, te, s.prompt_segs(t0) + [(text, TXT, False)])
        s.panes[p]["busy"].append([te, te])
        s.t = te
        return te

    def done(s, p, t):
        s.panes[p]["busy"][-1][1] = t
        s.t = max(s.t, t)

    def live(s, p, t0, t1, fn):
        s.panes[p]["live"].append((t0, t1, fn))

    # ---- real tools
    def hyperfine(s, p, t, runs, names, means, sig, dur):
        """Two hyperfine benchmarks; returns end time. Output format follows hyperfine 1.18."""
        res = []
        for k, (nm, mean) in enumerate(zip(names, means)):
            t0 = t
            s.out(p, t0, [(f"Benchmark {k + 1}: {nm}", GREEN, True)])
            sd = sig * s.rng.uniform(0.8, 1.2)
            lo, hi = mean - sd * 2.1, mean + sd * 2.6

            def fn(tt, a=t0, b=t0 + dur, mean=mean, nm=nm):
                f = max(0.0, min(1.0, (tt - a) / (b - a)))
                est = mean + s.rng.uniform(-0.25, 0.25) * sig
                w = 38; full = int(w * f)
                bar = "█" * full + "░" * (w - full)
                eta = max(0, int((1 - f) * dur * 3.2))
                return [[(f" {SPIN[int(tt * 12) % 10]} ", CYAN, False), ("Current estimate: ", TXT, False),
                         (f"{est:.1f} ms", GREEN, True), ("  ", TXT, False), (bar, CYAN, False),
                         (f" {int(f * runs)}/{runs}", DIM, False)]]
            s.live(p, t0, t0 + dur, fn)
            te = t0 + dur
            s.out(p, te, [("  Time (", TXT, True), ("mean", GREEN, True), (" ± ", TXT, False), ("σ", GREEN, False), ("):", TXT, True),
                          (f"     {mean:.1f} ms ±  {sd:.1f} ms", GREEN, True),
                          (f"    [User: {mean * 0.91:.1f} ms, System: {mean * 0.1:.1f} ms]", DIM, False)])
            s.out(p, te, [("  Range (", TXT, False), ("min", CYAN, False), (" … ", TXT, False), ("max", MAG, False), ("):", TXT, False),
                          (f"   {lo:.1f} ms", CYAN, False), (" … ", TXT, False), (f"{hi:.1f} ms", MAG, False),
                          (f"    {runs} runs", DIM, False)])
            s.out(p, te, " ")
            res.append((nm, mean, sd))
            t = te + 0.3
        a, b = res
        ratio = b[1] / a[1]
        fast, slow = (a, b) if a[1] <= b[1] else (b, a)
        r = max(fast and slow[1] / fast[1], 1.0)
        err = r * ((fast[2] / fast[1]) ** 2 + (slow[2] / slow[1]) ** 2) ** 0.5
        s.out(p, t, [("Summary", TXT, True)])
        s.out(p, t, [(f"  {fast[0]}", CYAN, False), (" ran", TXT, False)])
        s.out(p, t + 0.2, [("    ", TXT, False), (f"{r:.2f} ± {err:.2f}", GREEN, True), (" times faster than ", TXT, False),
                           (slow[0], MAG, False)])
        return t + 0.8, ratio

    # ---- the script
    def build(s):
        sp, rng = s.spec, s.rng
        pr = s.branch
        # scrollback that is already there when the video opens
        for k, ln in enumerate([
                [("[1243/1243] ", DIM, False), ("LINK ./electron", TXT, False)],
                [("➜  ", GREEN, True), ("electron ", CYAN, True), ("git:(", BLUE, True), (pr, RED, True), (")", BLUE, True),
                 (" ✗ ", YEL, False), ("clear", TXT, False)]]):
            s.out(0, -10 + k, ln)
        for k, ln in enumerate(["On branch " + pr, "Your branch is up to date with 'origin/" + pr + "'.", "",
                                "Changes not staged for commit:"]):
            s.out(1, -10 + k, [(ln, TXT, False)])
        mean_s, mean_i, mean_w, mean_m = 412.3, 38.4, 181.7, 96.2

        def bench(name, mean, sig, runs=50, gain=0.0, dur=14.0):
            te = s.type(0, f"./bench.sh {name}")
            end, _ = s.hyperfine(0, te + 0.4, runs, [f"main", pr], [mean, mean * (1 - gain)], sig, dur)
            s.done(0, end)
            s.t = end + 1.2

        bench("startup", mean_s, 3.1)
        bench("ipc", mean_i, 0.4, gain=0.031)                       # the scare: pr is 3% faster
        s.t += 1.0
        # bottom pane: what did I change?
        te = s.type(1, "git diff main --stat")
        for k, ln in enumerate([" shell/browser/native_window.cc | 2 +-", " shell/browser/api/ipc_main.cc   | 6 ++--",
                                " docs/api/ipc-main.md            | 2 +-", " 3 files changed, 6 insertions(+), 4 deletions(-)"]):
            s.out(1, te + 0.2 + 0.1 * k, [(ln.replace("+-", "+-"), TXT, False)])
        s.done(1, te + 0.6); s.t += 1.4
        te = s.type(1, "git diff main -- shell/browser/native_window.cc")
        diff = [("diff --git a/shell/browser/native_window.cc b/shell/browser/native_window.cc", TXT, True),
                ("@@ -212,7 +212,7 @@ void NativeWindow::InitFromOptions(", CYAN, False),
                ("   // cache the compositor surface between show/hide", TXT, False),
                ("-  constexpr bool kWarmCache = false;", RED, False),
                ("+  constexpr bool kWarmCache = true;", GREEN, False),
                ("   if (kWarmCache)", TXT, False)]
        for k, (ln, col, b) in enumerate(diff):
            s.out(1, te + 0.2 + 0.08 * k, [(ln, col, b)])
        s.done(1, te + 0.7); s.t += 2.2
        te = s.type(1, "sed -i 's/kWarmCache = true/kWarmCache = false/' shell/browser/native_window.cc", cps=13)
        s.done(1, te + 0.2); s.t += 0.9
        te = s.type(1, "git diff main --stat | tail -2")
        s.out(1, te + 0.2, [(" shell/browser/api/ipc_main.cc | 6 ++--", TXT, False)])
        s.out(1, te + 0.3, [(" 2 files changed, 4 insertions(+), 4 deletions(-)", TXT, False)])
        s.done(1, te + 0.5); s.t += 1.0
        # rebuild in the top pane: ninja's single rewriting line, then the sources flicker past
        te = s.type(0, "ninja -C out/Release electron")
        s.out(0, te + 0.1, [("ninja: Entering directory `out/Release'", TXT, False)])
        stems = ["obj/electron/shell/browser/native_window.o", "obj/electron/shell/browser/api/electron_api_web_contents.o",
                 "obj/electron/shell/common/gin_converters/net_converter.o", "obj/electron/shell/browser/ui/views/frameless_view.o",
                 "obj/electron/shell/renderer/electron_renderer_client.o", "obj/electron/shell/browser/api/ipc_main.o",
                 "obj/electron/shell/browser/electron_browser_main_parts.o", "obj/electron/shell/browser/ui/inspectable_web_contents.o"]
        n0, t0, dur = 1190, te + 0.4, 10.0

        def ninja(tt, n0=n0, t0=t0, dur=dur):
            f = max(0.0, min(1.0, (tt - t0) / dur)); n = n0 + int(52 * f)
            return [[(f"[{n}/1243] ", DIM, False), (("CXX " if f < 0.9 else "LINK ") + (stems[int(f * 40) % 8] if f < 0.9 else "./electron"), TXT, False)]]
        s.live(0, t0, t0 + dur, ninja)
        s.out(0, t0 + dur, [("[1243/1243] ", DIM, False), ("LINK ./electron", TXT, False)])
        s.done(0, t0 + dur + 0.2); s.t += 1.0
        bench("ipc", mean_i, 0.4, runs=50)                           # clean again: 1.00 ± 0.01
        # the whole suite, 500 runs each
        te = s.type(0, "./bench.sh --all --runs 500")
        rows = [("startup", mean_s, 3.1), ("ipc-roundtrip", mean_i, 0.4), ("window-open", mean_w, 1.6), ("idle-mem", mean_m, 0.5)]
        hdr = [("bench            ", TXT, True), ("   main", TXT, True), ("   pr-" + str(s.pr), TXT, True), ("       Δ", TXT, True)]
        s.out(0, te + 0.2, hdr)
        t = te + 0.5
        for nm, mean, sd in rows:
            unit = "MB" if nm == "idle-mem" else "ms"
            tt0 = t

            def prog(x, a=tt0, b=tt0 + 8.0, nm=nm):
                f = max(0.0, min(1.0, (x - a) / (b - a)))
                return [[(f"{nm:<16}", TXT, False), (f"   {SPIN[int(x * 12) % 10]} ", CYAN, False),
                         (f"{int(f * 500)}/500", DIM, False)]]
            s.live(0, tt0, tt0 + 8.0, prog)
            m2 = mean + rng.uniform(-0.12, 0.12) * sd
            s.out(0, tt0 + 8.0, [(f"{nm:<16}", TXT, False), (f"{mean:>8.1f} {unit}", TXT, False), (f"{m2:>8.1f} {unit}", TXT, False),
                                 ("   ±0.0%", GREEN, True)])
            t = tt0 + 8.2
        s.out(0, t + 0.3, [("✓ ", GREEN, True), ("no performance gain detected", GREEN, True), (" (4/4 within ±0.0%, 2000 runs)", DIM, False)])
        s.done(0, t + 0.4); s.t = t + 1.0
        # bottom pane: ship it
        te = s.type(1, "gh pr checks " + str(s.pr) + " | tail -3")
        s.out(1, te + 0.3, [("✓ ", GREEN, True), ("perf-no-gain   ", TXT, False), ("pass  8m12s", DIM, False)])
        s.out(1, te + 0.4, [("✓ ", GREEN, True), ("lint           ", TXT, False), ("pass  41s", DIM, False)])
        s.out(1, te + 0.5, [("✓ ", GREEN, True), ("build-linux    ", TXT, False), ("pass  22m03s", DIM, False)])
        s.done(1, te + 0.6); s.t += 1.2
        te = s.type(1, f"gh pr review {s.pr} --approve -b 'perf unchanged'")
        s.out(1, te + 0.5, [("✓ ", GREEN, True), (f"Approved pull request #{s.pr}", TXT, False)])
        s.done(1, te + 0.6)
        s.total = s.t + TAIL_S
        return s


def frame(tl: Tl, t: float) -> Image.Image:
    im = Image.new("RGB", (tl.vw, tl.vh), BG)
    d = ImageDraw.Draw(im)
    fs, lh, cw = tl.fs, tl.lh, tl.cw
    total_rows = tl.vh // lh
    text_rows = total_rows - 2                     # status row + one border row
    top_rows = int(text_rows * tl.spec.get("top_frac", 0.62))
    layout = [(0, top_rows), (top_rows + 1, text_rows - top_rows)]    # (first row, row count) per pane
    active = [a for t0, a in tl.focus if t0 <= t][-1]
    for pi, pane in enumerate(tl.panes):
        r0, nrows = layout[pi]
        rows = []
        for t0, segs in pane["lines"]:
            if t0 <= t:
                rows += wrap(segs, tl.cols)
        busy = any(a <= t < b for a, b in pane["busy"])
        tail = []
        for a, b, fn in pane["live"]:
            if a <= t < b:
                tail = fn(t)
        typing = [(a, b, txt) for a, b, p, txt in tl.inputs if p == pi and a <= t < b + 0.4]
        cursor = None
        if typing:
            a, b, txt = typing[-1]
            k = int(len(txt) * min(1.0, (t - a) / max(b - a, 1e-6)))
            rows_t = wrap(tl.prompt_segs(t) + [(txt[:k], TXT, False)], tl.cols)
            tail = rows_t
            cursor = len("".join(x[0] for x in rows_t[-1]))
        elif not busy and not tail:
            rows_t = wrap(tl.prompt_segs(t), tl.cols)
            tail = rows_t
            cursor = len("".join(x[0] for x in rows_t[-1]))
        allrows = rows + tail
        vis = allrows[-nrows:]
        y = (r0 + (nrows - len(vis)) * 0) * lh + 2
        for segs in vis:
            x = 6
            for text, col, b in segs:
                for ch in text:   # DejaVu Sans Mono has no braille: take the spinner glyph from DejaVu Sans
                    f = F(fs, bool(b)) if not 0x2800 <= ord(ch) < 0x2900 else ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", fs)
                    d.text((x, y), ch, font=f, fill=col)
                    x += cw
            y += lh
        if cursor is not None:
            cy = (r0 + len(vis) - 1) * lh + 2
            if pi == active and (typing or int(t * 1.8) % 2 == 0):
                d.rectangle([6 + cursor * cw, cy + 3, 6 + (cursor + 1) * cw, cy + lh - 3], fill=(200, 200, 215))
    # borders: tmux colours the active pane's side green
    by = top_rows * lh + lh // 2 + 1
    d.line([0, by, tl.vw, by], fill=(60, 200, 90), width=2)
    # status line
    sy = (total_rows - 1) * lh
    d.rectangle([0, sy, tl.vw, tl.vh], fill=TMUX_GREEN)
    d.text((6, sy + 2), f"[{tl.spec.get('session', 'electron')}] 0:bench* 1:editor-", font=F(fs - 1), fill=(0, 0, 0))
    right = f"\"jifan\" {tl.spec.get('clock', '17:42')} 06-Dec-26"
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
