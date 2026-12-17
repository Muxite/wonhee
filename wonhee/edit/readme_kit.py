"""readme_kit: presentation assets for a project README, in one shared identity.

A README's first screen has four jobs: say what the reader gets, show it, prove it, and let them try it. This kit
makes the pictures for that, from small JSON specs, deterministically (no image model):

  hero     banner (default 1600x560): a wonhee.art effect bled in from the right, title, value line and a proof
           chip (the number, its baseline and how it was measured). An honest label is required on the chip.
  diagram  one nested architecture diagram as SVG: zones (columns) hold modules, modules hold nodes; colour = role,
           shape = kind of thing; edges carry labels; a legend lists only what is used.
  curve    a looping GIF of measured series drawing in (a learning curve, a before/after), end values labelled.
  term     a looping GIF of a real terminal session typing out (commands typed, output printed), for CLI demos.
  sheet    a contact sheet of images (all heroes side by side) as one JPEG.

Identity: the dark ultramarine canvas and amber signal colour of wonhee.art's `ultramarine` palette, Inter Tight
for words, Noto Sans Mono for numbers and code. Amber is reserved for the proof and for "the thing that matters" in
a picture; it is never decoration. Specs and every option are in docs/production/readme-kit.md.
"""
from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
SANS = FONTS / "InterTight-VF.ttf"
MONO = FONTS / "NotoSansMono-Regular.ttf"

# one identity for every README this kit draws
INK = {"canvas": "#060b18", "panel": "#0c1428", "line": "#22314f", "text": "#e9eef8", "muted": "#8d9ab8",
       "accent": "#fdc010", "structure": "#486fcc"}
ROLES = {  # role -> (colour, legend label)
    "core": ("#5b84e6", "core logic"),
    "store": ("#2bb3a0", "storage"),
    "external": ("#e2557f", "outside / untrusted"),
    "agent": ("#9b7bf0", "agent or model"),
    "person": ("#fdc010", "person"),
    "gate": ("#ff8a4c", "gate / check"),
    "io": ("#8fa3c7", "file or report"),
}
SHAPES = {  # shape -> legend label
    "box": "module", "cyl": "store", "hex": "agent", "diamond": "decision", "pill": "person",
    "doc": "file", "cloud": "outside service",
}
FX_PALETTE = "ultramarine"


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def font(size: int, weight: str = "Regular", mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        return ImageFont.truetype(str(MONO), size)
    f = ImageFont.truetype(str(SANS), size)
    try:
        f.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return f


def _wrap(draw: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=f) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


# ---- hero --------------------------------------------------------------------------------------------------

@dataclass
class Hero:
    title: str
    value: str                      # the value line: what the reader gets
    proof: str = ""                 # the number, big: "0.85 vs 0.04"
    proof_label: str = ""           # what it is and how measured: "precision@10, synthetic transcripts, 20 seeds"
    kicker: str = ""                # small mono line above the title: "python cli · mit"
    effect: str = "flow-streaks"    # any wonhee.art effect name
    seed: int = 3
    size: tuple[int, int] = (1600, 560)
    bleed: float = 0.62             # share of the width the art covers, from the right
    effect_params: dict | None = None


def hero(spec: Hero) -> Image.Image:
    from wonhee import art
    art.discover()
    W, H = spec.size
    canvas = np.zeros((H, W, 3), np.float32) + np.array(_hex(INK["canvas"]), np.float32) / 255
    aw = int(W * spec.bleed)
    fx = art.render_effect(spec.effect, size=(aw, H), seed=spec.seed, palette=FX_PALETTE,
                           params=spec.effect_params or {})
    # fade the art into the canvas: off-centre, the art owns the right, the words own the left
    x = np.linspace(0, 1, aw, dtype=np.float32)
    ramp = np.clip((x - 0.02) / 0.55, 0, 1) ** 1.6
    alpha = (ramp[None, :] * np.ones((H, 1), np.float32))[..., None] * 0.92
    canvas[:, W - aw:] = canvas[:, W - aw:] * (1 - alpha) + fx * alpha
    img = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    s = H / 560
    pad = int(72 * s)
    tw = int(W * 0.56)
    y = int(70 * s)
    if spec.kicker:
        d.text((pad, y), spec.kicker.upper(), font=font(int(23 * s), mono=True), fill=INK["muted"])
        y += int(42 * s)
    tf = font(int(104 * s), "ExtraBold")
    d.text((pad - int(4 * s), y), spec.title, font=tf, fill=INK["text"])
    y += int(124 * s)
    vf = font(int(33 * s), "Medium")
    for line in _wrap(d, spec.value, vf, tw)[:3]:
        d.text((pad, y), line, font=vf, fill=INK["text"])
        y += int(44 * s)
    if spec.proof:
        y = max(y + int(26 * s), H - int(150 * s))
        pf = font(int(46 * s), mono=True)
        lf = font(int(22 * s), mono=True)
        pw = d.textlength(spec.proof, font=pf)
        lw = max((d.textlength(t, font=lf) for t in _wrap(d, spec.proof_label, lf, int(tw * 0.9))), default=0)
        bw = int(max(pw, lw) + 2 * 22 * s)
        lab = _wrap(d, spec.proof_label, lf, int(tw * 0.9))[:2]
        bh = int((68 + 29 * len(lab)) * s)
        d.rectangle([pad, y, pad + bw, y + bh], fill=INK["panel"], outline=INK["accent"], width=max(2, int(2 * s)))
        d.rectangle([pad, y, pad + int(6 * s), y + bh], fill=INK["accent"])
        d.text((pad + int(22 * s), y + int(8 * s)), spec.proof, font=pf, fill=INK["accent"])
        ly = y + int(64 * s)
        for t in lab:
            d.text((pad + int(22 * s), ly), t, font=lf, fill=INK["muted"])
            ly += int(29 * s)
    return img


# ---- diagram (SVG) -------------------------------------------------------------------------------------------

def _shape_svg(shape: str, x: float, y: float, w: float, h: float, col: str, dashed: bool) -> str:
    st = f'fill="{col}22" stroke="{col}" stroke-width="1.6"' + (' stroke-dasharray="5 4"' if dashed else "")
    if shape == "cyl":
        e = 7
        return (f'<path d="M{x},{y + e} a{w / 2},{e} 0 0 1 {w},0 v{h - 2 * e} a{w / 2},{e} 0 0 1 {-w},0 z" {st}/>'
                f'<path d="M{x},{y + e} a{w / 2},{e} 0 0 0 {w},0" fill="none" stroke="{col}" stroke-width="1.6"/>')
    if shape == "hex":
        k = 12
        pts = f"{x + k},{y} {x + w - k},{y} {x + w},{y + h / 2} {x + w - k},{y + h} {x + k},{y + h} {x},{y + h / 2}"
        return f'<polygon points="{pts}" {st}/>'
    if shape == "diamond":
        x, w = x + w * 0.09, w * 0.82
        pts = f"{x + w / 2},{y - 5} {x + w},{y + h / 2} {x + w / 2},{y + h + 5} {x},{y + h / 2}"
        return f'<polygon points="{pts}" {st}/>'
    if shape == "pill":
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" {st}/>'
    if shape == "doc":
        f = 10
        return (f'<path d="M{x},{y} h{w - f} l{f},{f} v{h - f} h{-w} z" {st}/>'
                f'<path d="M{x + w - f},{y} v{f} h{f}" fill="none" stroke="{col}" stroke-width="1.2"/>')
    if shape == "cloud":
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" {st}' + ("" if dashed else ' stroke-dasharray="5 4"') + "/>"
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" {st}/>'


def _text_w(s: str, px: float) -> float:
    return len(s) * px * 0.56


def diagram(spec: dict) -> str:
    """Spec: {"title": str?, "width": 1100?, "zones": [{"label", "role"?, "modules": [{"label", "role"?,
    "nodes": [{"id", "label", "sub"?, "shape"?, "role"?, "hot"?}]}]}], "edges": [[from, to, label?, "hot"?]],
    "note": str?}. Zones are columns left to right; a zone holds modules stacked top to bottom; a module holds
    nodes in a column. `hot` marks the one path that matters (amber). Returns SVG text."""
    W = int(spec.get("width", 1100))
    zones = spec["zones"]
    gap, zpad, mpad, nh, nvgap = 34, 16, 12, 46, 14
    top = 64 if spec.get("title") else 22
    zw = (W - 40 - gap * (len(zones) - 1)) / len(zones)
    pos: dict[str, tuple[float, float, float, float]] = {}
    parts: list[str] = []
    used_roles, used_shapes = set(), set()
    zone_h = []
    layout = []
    for zi, z in enumerate(zones):
        x0 = 20 + zi * (zw + gap)
        y = top + 34
        mods = []
        for m in z.get("modules", []):
            n = len(m["nodes"])
            mh = 30 + n * nh + (n - 1) * nvgap + mpad
            mods.append((m, y, mh))
            y += mh + 14
        zone_h.append(y - top)
        layout.append((z, x0, mods))
    H = top + max(zone_h) + 20 + 44
    for z, x0, mods in layout:
        zr = z.get("role", "core")
        zc = ROLES[zr][0]
        parts.append(f'<rect x="{x0}" y="{top}" width="{zw}" height="{max(zone_h) + 4}" rx="10" fill="{INK["panel"]}" '
                     f'stroke="{INK["line"]}" stroke-width="1.2"/>')
        parts.append(f'<rect x="{x0}" y="{top}" width="{zw}" height="4" rx="2" fill="{zc}"/>')
        parts.append(f'<text x="{x0 + zpad}" y="{top + 24}" class="z">{html.escape(z["label"].upper())}</text>')
        for m, my, mh in mods:
            mc = ROLES[m.get("role", zr)][0]
            mx, mw = x0 + 10, zw - 20
            parts.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="8" fill="{mc}0d" stroke="{mc}55" '
                         f'stroke-width="1"/>')
            parts.append(f'<text x="{mx + 10}" y="{my + 19}" class="m" fill="{mc}">{html.escape(m["label"])}</text>')
            ny = my + 30
            for nd in m["nodes"]:
                r = nd.get("role", m.get("role", zr))
                sh = nd.get("shape", "box")
                used_roles.add(r)
                used_shapes.add(sh)
                col = INK["accent"] if nd.get("hot") else ROLES[r][0]
                nx, nw = mx + 14, mw - 28
                parts.append(_shape_svg(sh, nx, ny, nw, nh, col, r == "external" or sh == "cloud"))
                ty = ny + (19 if nd.get("sub") else 28) + (4 if sh == "cyl" else 0)  # clear the cylinder's lid
                parts.append(f'<text x="{nx + nw / 2}" y="{ty}" class="n" text-anchor="middle">'
                             f'{html.escape(nd["label"])}</text>')
                if nd.get("sub"):
                    parts.append(f'<text x="{nx + nw / 2}" y="{ny + 36 + (3 if sh == "cyl" else 0)}" class="s" '
                                 f'text-anchor="middle">'
                                 f'{html.escape(nd["sub"])}</text>')
                pos[nd["id"]] = (nx, ny, nw, nh)
                ny += nh + nvgap
    # edges: right side -> left side across zones, bottom -> top inside a zone
    eparts, lparts = [], []
    for e in spec.get("edges", []):
        a, b = pos[e[0]], pos[e[1]]
        label = e[2] if len(e) > 2 else ""
        hot = len(e) > 3 and e[3] == "hot"
        col = INK["accent"] if hot else "#8da2cc"
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        if abs(ax - bx) < 5:  # same column
            down = by > ay
            x1, y1 = ax + aw * 0.5, (ay + ah if down else ay)
            x2, y2 = bx + bw * 0.5, (by if down else by + bh)
            anchor = "start"
            if abs(y2 - y1) > nh + nvgap + 5:  # skip over nodes: route along a side, inside the zone
                last = ax + aw > W - 60
                sx, off = (ax, -20) if last else (ax + aw, 20)
                x1, y1, x2, y2 = sx, ay + ah / 2, sx, by + bh / 2
                d = f"M{x1},{y1} C{x1 + off},{y1} {x2 + off},{y2} {x2},{y2}"
                mxp, myp = x1 + off * 0.75, (y1 + y2) / 2
                anchor = "rot"   # label runs along the side route, rotated, so it stays in the zone
            else:
                d = f"M{x1},{y1} L{x2},{y2}"
                mxp, myp = x1 + 8, (y1 + y2) / 2
        else:
            fwd = bx > ax
            x1, y1 = (ax + aw if fwd else ax), ay + ah / 2
            x2, y2 = (bx if fwd else bx + bw), by + bh / 2
            dx = (x2 - x1) * 0.45
            d = f"M{x1},{y1} C{x1 + dx},{y1} {x2 - dx},{y2} {x2},{y2}"
            mxp, myp = (x1 + x2) / 2, (y1 + y2) / 2
            anchor = "middle"
        mk = "ah" if hot else "a"
        eparts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{2.2 if hot else 1.4}" '
                      f'marker-end="url(#{mk})" opacity="{1 if hot else 0.85}"/>')
        if label:
            lw = _text_w(label, 11) + 10
            rx = {"middle": mxp - lw / 2, "start": mxp, "rot": mxp - lw / 2}[anchor]
            rot = f' transform="rotate(-90 {mxp} {myp})"' if anchor == "rot" else ""
            lparts.append(f'<g{rot}><rect x="{rx}" y="{myp - 9}" width="{lw}" height="17" rx="8" '
                          f'fill="{INK["canvas"]}" stroke="{col}55"/><text x="{rx + lw / 2}" y="{myp + 3.5}" '
                          f'class="e" text-anchor="middle" fill="{col}">{html.escape(label)}</text></g>')
    # legend: only what is used, flowed into as many rows as the width needs
    items = []
    for r in [r for r in ROLES if r in used_roles]:
        c, name = ROLES[r]
        items.append((30 + _text_w(name, 12), lambda x, y, c=c, name=name:
                      f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{c}33" stroke="{c}"/>'
                      f'<text x="{x + 18}" y="{y}" class="l">{name}</text>'))
    for s_ in [s_ for s_ in SHAPES if s_ in used_shapes and s_ != "box"]:
        items.append((54 + _text_w(SHAPES[s_], 12), lambda x, y, s_=s_:
                      f'<g opacity="0.9">{_shape_svg(s_, x + 2, y - 11, 28, 14, "#8da2cc", s_ == "cloud")}</g>'
                      f'<text x="{x + 38}" y="{y}" class="l">{SHAPES[s_]}</text>'))
    if spec.get("hot_label"):
        hl = spec["hot_label"]
        items.append((40 + _text_w(hl, 12), lambda x, y, hl=hl:
                      f'<line x1="{x}" y1="{y - 4}" x2="{x + 26}" y2="{y - 4}" stroke="{INK["accent"]}" '
                      f'stroke-width="2.2"/><text x="{x + 32}" y="{y}" class="l">{html.escape(hl)}</text>'))
    rows_, cur, cw = [], [], 0.0
    for w_, fn in items:
        if cur and cw + w_ > W - 40:
            rows_.append(cur)
            cur, cw = [], 0.0
        cur.append((w_, fn))
        cw += w_ + 10
    rows_ += [cur] if cur else []
    H += 22 * (len(rows_) - 1)
    leg = []
    for ri, row in enumerate(rows_):
        lx, ly = 20, H - 30 - 22 * (len(rows_) - 1 - ri)
        for w_, fn in row:
            leg.append(fn(lx, ly))
            lx += w_ + 10
    title = (f'<text x="20" y="38" class="t">{html.escape(spec["title"])}</text>' if spec.get("title") else "")
    note = (f'<text x="{W - 20}" y="38" class="l" text-anchor="end">{html.escape(spec["note"])}</text>'
            if spec.get("note") else "")
    style = (f'<style>text{{font-family:"Inter Tight","Inter","Segoe UI",Helvetica,Arial,sans-serif;fill:{INK["text"]}}}'
             f'.t{{font-size:20px;font-weight:800}}.z{{font-size:12px;font-weight:700;letter-spacing:.12em;'
             f'fill:{INK["muted"]}}}.m{{font-size:13px;font-weight:700}}.n{{font-size:14px;font-weight:600}}'
             f'.s,.e,.l{{font-family:"Noto Sans Mono",ui-monospace,Menlo,Consolas,monospace}}'
             f'.s{{font-size:10.5px;fill:{INK["muted"]}}}.e{{font-size:11px}}.l{{font-size:12px;fill:{INK["muted"]}}}'
             f'</style>')
    defs = ('<defs>' + "".join(
        f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for i, c in (("a", "#8da2cc"), ("ah", INK["accent"])))
            + '</defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" width="{W}" height="{H:.0f}">'
            f'{style}{defs}<rect width="{W}" height="{H:.0f}" rx="14" fill="{INK["canvas"]}"/>{title}{note}'
            + "".join(parts) + "".join(eparts) + "".join(lparts) + "".join(leg) + "</svg>")


# ---- curve GIF ---------------------------------------------------------------------------------------------------

def curve_gif(spec: dict, out: Path) -> Path:
    """Spec: {"title", "x_label", "y_label", "y_range": [lo, hi]?, "note"?, "series": [{"label", "values": [...],
    "hot"?: bool, "role"?: str}], "size": [w, h]?, "frames": 48?}. Series draw in left to right; the hot series is
    amber and drawn last; every series gets its final value at the line end. Holds on the last frame."""
    w, h = spec.get("size", [960, 420])
    series = spec["series"]
    n = max(len(s["values"]) for s in series)
    vals = [v for s in series for v in s["values"]]
    lo, hi = spec.get("y_range", [min(vals), max(vals)])
    L, R, T, B = 70, 200, 66, 54
    frames_n = int(spec.get("frames", 48))
    cols = ["#5b84e6", "#2bb3a0", "#9b7bf0", "#e2557f", "#8fa3c7"]
    tf, lf, mf = font(24, "ExtraBold"), font(15, "Medium"), font(14, mono=True)

    def px(i, v):
        return L + (w - L - R) * i / max(1, n - 1), T + (h - T - B) * (1 - (v - lo) / (hi - lo))

    frames = []
    for f in range(frames_n + 1):
        t = min(1.0, f / frames_n)
        im = Image.new("RGB", (w, h), INK["canvas"])
        d = ImageDraw.Draw(im)
        d.text((L - 4, 18), spec.get("title", ""), font=tf, fill=INK["text"])
        if spec.get("note"):
            d.text((w - 20, 26), spec["note"], font=mf, fill=INK["muted"], anchor="ra")
        for k in range(5):
            v = lo + (hi - lo) * k / 4
            _, yy = px(0, v)
            d.line([(L, yy), (w - R, yy)], fill=INK["line"], width=1)
            d.text((L - 10, yy), f"{v:.2f}".rstrip("0").rstrip(".") if hi - lo < 5 else f"{v:.0f}", font=mf,
                   fill=INK["muted"], anchor="rm")
        d.text((L, h - 30), spec.get("x_label", ""), font=mf, fill=INK["muted"])
        d.text((w - R, h - 30), str(n), font=mf, fill=INK["muted"], anchor="ra")
        order = sorted(range(len(series)), key=lambda i: bool(series[i].get("hot")))
        ci = 0
        for i in order:
            s = series[i]
            col = INK["accent"] if s.get("hot") else (ROLES[s["role"]][0] if s.get("role") else cols[ci % len(cols)])
            ci += 0 if s.get("hot") else 1
            vs = s["values"]
            pos_ = (len(vs) - 1) * t   # continuous: the line grows between samples, not in jumps
            k = int(pos_)
            pts = [px(j, v) for j, v in enumerate(vs[:k + 1])]
            if k < len(vs) - 1:
                fr = pos_ - k
                pts.append(px(k + fr, vs[k] + (vs[k + 1] - vs[k]) * fr))
            if len(pts) < 2:
                pts = pts * 2
            d.line(pts, fill=col, width=5 if s.get("hot") else 3, joint="curve")
            ex, ey = pts[-1]
            d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=col)
            if t >= 1.0:
                d.text((ex + 14, ey), f'{s["values"][-1]:.2f}  {s["label"]}', font=lf, fill=col, anchor="lm")
        frames.append(im)
    hold = [frames[-1]] * 30
    seq = [frames[-1]] * 20 + frames + hold   # opens on the finished chart: a still preview reads complete
    out = Path(out)
    pal = seq[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in seq]
    q[0].save(out, save_all=True, append_images=q[1:], duration=50, loop=0, optimize=True, disposal=1)
    return out


# ---- terminal GIF --------------------------------------------------------------------------------------------

def term_gif(spec: dict, out: Path) -> Path:
    """Spec: {"title"?, "prompt": "$ ", "steps": [{"cmd": "...", "out": ["line", ...], "hot": [line_index, ...]?}],
    "size": [w, h]?, "font_px": 17?}. Commands type at ~30 chars/s, output prints line by line. Lines in `hot` print
    in amber (the result that matters). Keep it a real transcript: copy what the tool printed."""
    fp = int(spec.get("font_px", 17))
    mf = font(fp, mono=True)
    lh = int(fp * 1.5)
    w0 = spec.get("size", [960])[0]
    cols = int((w0 - 32) // mf.getlength("M"))
    n_rows = sum(1 + sum(1 + max(0, len(o) - 3) // cols for o in st.get("out", [])) for st in spec["steps"])
    w, h = spec.get("size", [w0, 44 + 14 + lh * min(n_rows, 18)])
    prompt = spec.get("prompt", "$ ")
    rows: list[tuple[str, str]] = []   # (text, colour) committed so far
    frames: list[tuple[list[tuple[str, str]], int]] = []  # (rows, duration ms)

    def snap(extra=None, ms=60):
        frames.append((rows + ([extra] if extra else []), ms))

    for st in spec["steps"]:
        cmd = st["cmd"]
        for i in range(0, len(cmd) + 1, 2):
            snap((prompt + cmd[:i] + "▋", INK["text"]), 55)
        rows.append((prompt + cmd, INK["text"]))
        snap(ms=300)
        hot = set(st.get("hot", []))
        for j, line in enumerate(st.get("out", [])):
            col = INK["accent"] if j in hot else INK["muted"]
            while len(line) > cols:   # wrap like a terminal instead of clipping at the frame edge
                rows.append((line[:cols], col))
                line = "  " + line[cols:]
            rows.append((line, col))
            snap(ms=90)
        snap(ms=900)
    frames.append((rows, 2600))
    frames.insert(0, (rows, 1800))   # opens on the finished transcript: a still preview reads complete
    top = 44
    max_rows = (h - top - 14) // lh
    ims, durs = [], []
    for rs, ms in frames:
        im = Image.new("RGB", (w, h), INK["canvas"])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, 30], fill=INK["panel"])
        for k, c in enumerate(("#e2557f", "#fdc010", "#2bb3a0")):
            d.ellipse([14 + k * 20, 10, 26 + k * 20, 22], fill=c)
        if spec.get("title"):
            d.text((w / 2, 15), spec["title"], font=font(14, mono=True), fill=INK["muted"], anchor="mm")
        for k, (txt, col) in enumerate(rs[-max_rows:]):
            d.text((16, top + k * lh), txt, font=mf, fill=col)
        ims.append(im)
        durs.append(ms)
    pal = ims[-1].quantize(colors=32, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in ims]
    out = Path(out)
    q[0].save(out, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    return out


# ---- contact sheet -------------------------------------------------------------------------------------------

def sheet(paths: list[Path], out: Path, cols: int = 2, width: int = 1600, quality: int = 82) -> Path:
    ims = [Image.open(p).convert("RGB") for p in paths]
    cw = width // cols
    tiles = [im.resize((cw, int(im.height * cw / im.width)), Image.Resampling.LANCZOS) for im in ims]
    rows = math.ceil(len(tiles) / cols)
    rh = [max(t.height for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    S = Image.new("RGB", (width, sum(rh)), INK["canvas"])
    y = 0
    for r in range(rows):
        for c, t in enumerate(tiles[r * cols:(r + 1) * cols]):
            S.paste(t, (c * cw, y))
        y += rh[r]
    out = Path(out)
    S.save(out, quality=quality, optimize=True)
    return out


def save_hero(img: Image.Image, out: Path, max_kb: int = 480) -> Path:
    """JPEG under max_kb (README images load on phones); quality steps down until it fits."""
    out = Path(out).with_suffix(".jpg")
    for q in (88, 82, 76, 70, 62):
        img.save(out, quality=q, optimize=True, progressive=True)
        if out.stat().st_size <= max_kb * 1024:
            break
    return out


# ---- build: one spec file -> every asset ------------------------------------------------------------------------

EXAMPLE = {
    "hero": {"title": "mytool", "value": "One line: what the reader gets.", "proof": "0.85 vs 0.04",
             "proof_label": "metric vs named baseline, how it was measured", "kicker": "python cli · mit",
             "effect": "flow-streaks", "seed": 3},
    "diagram": {"zones": [{"label": "in", "role": "io", "modules": [{"label": "sources", "nodes": [
        {"id": "a", "label": "input", "shape": "doc"}]}]}, {"label": "core", "modules": [{"label": "engine", "nodes": [
            {"id": "b", "label": "step", "sub": "what it does", "hot": True}]}]}], "edges": [["a", "b", "data", "hot"]]},
    "curve": None, "term": None,
}


def build(spec_path: Path, only: list[str] | None = None) -> list[Path]:
    """Render every asset a readme.json names into its folder: hero.jpg, diagram.svg, curve.gif, demo.gif.
    Keys set to null are skipped. Returns the files written."""
    import json
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    d = spec_path.parent
    out: list[Path] = []
    want = set(only or ("hero", "diagram", "curve", "term"))
    if spec.get("hero") and "hero" in want:
        h = dict(spec["hero"])
        if "size" in h:
            h["size"] = tuple(h["size"])
        out.append(save_hero(hero(Hero(**h)), d / "hero.jpg"))
    if spec.get("diagram") and "diagram" in want:
        p = d / "diagram.svg"
        p.write_text(diagram(spec["diagram"]), encoding="utf-8")
        out.append(p)
    if spec.get("curve") and "curve" in want:
        out.append(curve_gif(spec["curve"], d / "curve.gif"))
    if spec.get("term") and "term" in want:
        out.append(term_gif(spec["term"], d / "demo.gif"))
    return out


# ---- shot: see the README the way a visitor does ---------------------------------------------------------------

GH_CSS = """
body{margin:0;background:#fff;color:#1f2328;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",
Helvetica,Arial,sans-serif}
main{box-sizing:border-box;max-width:1012px;margin:24px auto;padding:32px;border:1px solid #d1d9e0;border-radius:6px}
h1,h2{border-bottom:1px solid #d1d9e0;padding-bottom:.3em}h1{font-size:2em}h2{font-size:1.5em;margin-top:24px}
h3{font-size:1.25em}img{max-width:100%}a{color:#0969da;text-decoration:none}
code{font:85% ui-monospace,SFMono-Regular,Menlo,monospace;background:#818b981f;padding:.2em .4em;border-radius:6px}
pre{background:#f6f8fa;padding:16px;border-radius:6px;overflow:auto;font-size:85%;line-height:1.45}pre code{background:none;padding:0}
table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #d1d9e0;padding:6px 13px}
tr:nth-child(2n){background:#f6f8fa}blockquote{color:#59636e;border-left:.25em solid #d1d9e0;margin:0;padding:0 1em}
details{margin:8px 0}summary{cursor:pointer;font-weight:600}
@media (max-width:600px){main{margin:0;border:0;padding:16px}}
"""


def shot(readme: Path, out_dir: Path, widths: dict | None = None) -> list[Path]:
    """Render README.md as GitHub would (pandoc gfm, GitHub's light-theme metrics) and screenshot it full-page at
    desktop and phone width. Images resolve relative to the README. Needs pandoc and Playwright's Chromium."""
    import subprocess
    readme, out_dir = Path(readme).resolve(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    body = subprocess.run(["pandoc", "-f", "gfm", "-t", "html", str(readme)], capture_output=True, text=True,
                          check=True).stdout
    page = readme.parent / ".readme-shot.html"
    page.write_text(f"<!doctype html><meta charset=utf-8><style>{GH_CSS}</style><main>{body}</main>", encoding="utf-8")
    from playwright.sync_api import sync_playwright
    outs = []
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            for name, w in (widths or {"desktop": 1280, "phone": 390}).items():
                pg = b.new_page(viewport={"width": w, "height": 900}, device_scale_factor=1)
                pg.goto(page.as_uri())
                pg.wait_for_load_state("networkidle")
                o = out_dir / f"{readme.parent.name}-{name}.png"
                pg.screenshot(path=str(o), full_page=True)
                outs.append(o)
            b.close()
    finally:
        page.unlink(missing_ok=True)
    return outs
