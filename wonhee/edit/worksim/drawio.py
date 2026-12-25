"""Fake draw.io session: the engine behind the released ER-diagram POV reel (2026-11-30, Muk's best POV piece).

A scripted cursor drags tables (or Chen shapes) out of the palette, types names and fields, and wires them with
connectors on a canvas that pans and zooms like the real app, with editor chrome (menu bar, zoom %, "Unsaved
changes", shape palette, shortcut pills). The illusion that a person is doing real work is the whole point: Muk
rejected motion-graphics stand-ins (bars filling, stacks appearing) for this format. Built to be sped up 20-30x so
hand jitter hides imperfections; the closing zoom-out plays near real time so the sprawl lands.
Ported unchanged in behaviour from data/posts/2026-11-26-er-diagram/tools/fake_drawio.py; playbook:
docs/playbooks/codesweat.md. Spec: {caption, seed, camera:"static"|"auto", zoom, pre:[ids], layout:"split",
height, style:"uml", entities:[{id,title,x,y,fields:[[name,type,key]], shape?, w?, h?, pk?}],
edges:[{a,b,ca,cb,label,dash}], order:[["drop",id],["fill",id],["edge",i],...]}
"""
import json, math, os, random, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
CAP_H, BAR, PAL_W = 250, 76, 200
CX0, CY0 = PAL_W, CAP_H + BAR
CWID, CHT = W - PAL_W, H - CY0   # canvas viewport on screen
FD = "/usr/share/fonts/truetype/liberation/LiberationSans-"
_fc = {}


def F(sz, b=False):
    k = (max(5, round(sz)), b)
    if k not in _fc: _fc[k] = ImageFont.truetype(FD + ("Bold" if b else "Regular") + ".ttf", k[0])
    return _fc[k]


TW, HDR, ROW = 250, 36, 30
BLUE, BLUE_D, GRID, INK, SEL = (218, 232, 252), (108, 142, 191), (236, 236, 236), (30, 30, 30), (0, 120, 215)


def ease(u):
    u = max(0.0, min(1.0, u)); return u * u * u * (10 - 15 * u + 6 * u * u)


def th(e): return e["h"] if "h" in e else HDR + ROW * len(e["fields"])
def tw(e): return e.get("w", TW)


def anchors(a, b):
    """Facing side midpoints of two boxes (x,y,w,h): stacked -> bottom/top, otherwise left/right."""
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    stacked = by > ay + ah + 60 or ay > by + bh + 60
    if ax + aw + 20 < bx and not stacked: return (ax + aw, ay + ah / 2), (bx, by + bh / 2)
    if bx + bw + 20 < ax and not stacked: return (ax, ay + ah / 2), (bx + bw, by + bh / 2)
    if by >= ay: return (ax + aw / 2, ay + ah), (bx + bw / 2, by)
    return (ax + aw / 2, ay), (bx + bw / 2, by + bh)


def route(pa, pb, vertical):
    if abs(pa[1] - pb[1]) < 1 or abs(pa[0] - pb[0]) < 1: return [pa, pb]
    if not vertical:
        mx = (pa[0] + pb[0]) / 2; return [pa, (mx, pa[1]), (mx, pb[1]), pb]
    my = (pa[1] + pb[1]) / 2; return [pa, (pa[0], my), (pb[0], my), pb]


class Tl:
    def __init__(s, spec):
        s.spec, s.t, s.rng = spec, 0.6, random.Random(spec.get("seed", 1))
        s.ents = {e["id"]: e for e in spec["entities"]}
        s.auto = spec.get("camera", "static") == "auto"
        c0 = (1.0, CWID / 2, CHT / 2)
        if s.auto:
            e0 = spec["entities"][0]; c0 = (0.85, e0["x"] + tw(e0) / 2, e0["y"] + 100)
            pre = [s.ents[i] for i in spec.get("pre", [])]
            if pre:   # start framed on the tables that already exist
                xs = [e["x"] for e in pre] + [e["x"] + tw(e) for e in pre]; ys = [e["y"] for e in pre] + [e["y"] + th(e) for e in pre]
                z0 = 0.8 if any(e.get("shape") for e in pre) else min(0.9, 0.8 * min(CWID / (max(xs) - min(xs) + 200), CHT / (max(ys) - min(ys) + 200)))
                c0 = (z0, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) if not any(e.get("shape") for e in pre) else (z0, pre[0]["x"] + tw(pre[0]) / 2, pre[0]["y"] + th(pre[0]) / 2)
        s.zoom = float(spec.get("zoom", 1.0))             # camera closeness: Chen shapes are smaller than tables
        c0 = (c0[0] * s.zoom, c0[1], c0[2])
        s.cams = [(0.0, 0.0, c0, c0)]                      # (t0, t1, from, to) of (zoom, cx, cy)
        s.pos = (CX0 + CWID * 0.6, CY0 + CHT * 0.4)
        s.curs, s.press, s.ghost, s.sel, s.drops, s.types, s.keys = [(0.0, 0.0, s.pos, s.pos, 0)], [], [], [], {}, [], []
        s.row_t, s.title_t, s.edge_t = {}, {}, {}

    # ---- camera ----
    def cam_at(s, t):
        for (t0, t1, a, b) in reversed(s.cams):
            if t >= t0:
                u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                return (math.exp(math.log(a[0]) + (math.log(b[0]) - math.log(a[0])) * u),
                        a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
        return s.cams[0][2]

    def focus(s, pts, zmax=0.9, zmin=0.38, dur=1.0, margin=140):
        if not s.auto: return
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bw, bh = max(xs) - min(xs) + margin, max(ys) - min(ys) + margin
        z = max(zmin * s.zoom, min(zmax * s.zoom, CWID / bw, CHT / bh))
        s.cams.append((s.t, s.t + dur, s.cam_at(s.t), (z, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)))

    def cam_end(s): return s.cams[-1][1]

    def to_screen(s, w, t):
        z, cx, cy = s.cam_at(t)
        return (CX0 + CWID / 2 + (w[0] - cx) * z, CY0 + CHT / 2 + (w[1] - cy) * z)

    # ---- primitive actions ----
    def wait(s, d): s.t += d * s.rng.uniform(0.8, 1.25)

    def move_s(s, p, dur=None):
        d = math.dist(s.pos, p)
        dur = dur or (0.2 + d / 2200) * s.rng.uniform(0.85, 1.2)
        ang = math.atan2(p[1] - s.pos[1], p[0] - s.pos[0])
        o = s.rng.uniform(3, 11) if d > 150 else 0                # overshoot, then correct
        q = (p[0] + o * math.cos(ang), p[1] + o * math.sin(ang))
        s.curs.append((s.t, s.t + dur, s.pos, q, s.rng.randint(0, 9999))); s.t += dur
        if o: s.curs.append((s.t, s.t + 0.12, q, p, 1)); s.t += 0.12
        s.pos = p

    def move_w(s, w, dur=None):
        """Cursor to a world point. Waits for the camera to settle so the point is where the cursor lands."""
        d0 = math.dist(s.pos, s.to_screen(w, s.cam_end()))
        dur = dur or (0.2 + d0 / 2200) * s.rng.uniform(0.85, 1.2)
        dur = max(dur, s.cam_end() - s.t + 0.05)
        s.move_s(s.to_screen(w, s.t + dur), dur)

    def click(s, dbl=False):
        for _ in range(2 if dbl else 1): s.press.append((s.t, s.t + 0.09)); s.t += 0.16
        s.t += 0.05

    def key(s, label, d=0.7): s.keys.append((s.t, s.t + d, label))

    def type(s, tgt, text, per=0.075):
        d = max(0.2, len(text) * per * s.rng.uniform(0.8, 1.3)); s.types.append((s.t, s.t + d, tgt, text)); s.t += d
        return (s.t - d, s.t)

    def select(s, who): s.sel.append((s.t, who))

    def box(s, eid): e = s.ents[eid]; return (e["x"], e["y"], tw(e), th(e))

    # ---- composite steps ----
    def do_drop(s, e):
        rng = s.rng; yo = th(e) / 2 if "h" in e else 18; ctr = (e["x"] + tw(e) / 2, e["y"] + yo)
        s.move_s((70 + rng.randint(-4, 4), CAP_H + 322)); s.focus([ctr], 0.9); s.wait(0.2)
        s.press.append((s.t, s.t + 1.6)); s.t += 0.12
        g0 = s.t
        s.move_w((ctr[0] + rng.randint(-50, 50), ctr[1] + rng.randint(-35, 35)), 0.8)
        s.move_w(ctr, 0.35); s.ghost.append((g0, s.t, e["id"])); s.drops[e["id"]] = s.t; s.t += 0.12
        s.select(e["id"]); s.wait(0.3)
        s.move_w((e["x"] + tw(e) / 2 + rng.randint(-20, 20) * (0.3 if "h" in e else 1), e["y"] + yo)); s.click(True)
        s.title_t[e["id"]] = s.type(("t", e["id"]), e["title"], 0.09); s.key("Enter"); s.wait(0.25)

    def do_fill(s, e):
        if not e["fields"]: return
        rng = s.rng; s.focus([(e["x"], e["y"]), (e["x"] + tw(e), e["y"] + th(e))], 0.9); s.select(e["id"])
        for i, (n, ty, k) in enumerate(e["fields"]):
            s.move_w((e["x"] + 120, e["y"] + HDR + ROW * i + 15)); s.click(True)
            s.row_t[(e["id"], i)] = s.type(("r", e["id"], i), n, 0.07)
            if rng.random() < 0.2: s.wait(0.5)
            s.key("Tab", 0.5); s.wait(0.1)
        s.wait(0.4)

    def do_edge(s, k, ed):
        rng = s.rng; pa, pb = anchors(s.box(ed["a"]), s.box(ed["b"]))
        s.focus([pa, pb], 0.85, 0.36); s.select(None)
        s.move_w(pa); s.wait(0.15); s.press.append((s.t, s.t + 1.0)); s.t += 0.1
        t0 = s.t; s.move_w((pb[0] + rng.randint(-9, 9), pb[1] + rng.randint(-9, 9)), 0.9 + math.dist(pa, pb) / 1500)
        s.edge_t[k] = (t0, s.t); s.t += 0.1; s.wait(0.2)
        if ed.get("label"):
            s.move_w(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)); s.click(True)
            s.types.append((s.t, s.t + 0.35 + 0.08 * len(ed["label"]), ("l", k), ed["label"])); s.t += 0.5 + 0.08 * len(ed["label"])
        s.wait(0.25)

    def build(s):
        sp = s.spec; order = sp.get("order")
        if not order:
            order, have, done = [], set(), set()
            for e in sp["entities"]:
                order += [["drop", e["id"]], ["fill", e["id"]]]; have.add(e["id"])
                for k, ed in enumerate(sp["edges"]):
                    if k not in done and ed["a"] in have and ed["b"] in have: done.add(k); order.append(["edge", k])
        pre = set(sp.get("pre", []))                        # tables (and the edges between them) that are already on the canvas at t=0
        for i in pre:
            e = s.ents[i]; s.drops[i] = -3.0; s.title_t[i] = (-3.0, -2.9)
            for r, (n_, ty_, k_) in enumerate(e["fields"]): s.row_t[(i, r)] = (-3.0, -2.9); s.types.append((-3.0, -2.9, ("r", i, r), n_))
        for k, ed in enumerate(sp["edges"]):
            if ed["a"] in pre and ed["b"] in pre:
                s.edge_t[k] = (-3.0, -2.9)
                if ed.get("label"): s.types.append((-3.0, -2.9, ("l", k), ed["label"]))
        order = [st for st in order if not ((st[0] in ("drop", "fill") and st[1] in pre) or (st[0] == "edge" and sp["edges"][st[1]]["a"] in pre and sp["edges"][st[1]]["b"] in pre))]
        for st in order:
            if st[0] == "drop": s.do_drop(s.ents[st[1]])
            elif st[0] == "fill": s.do_fill(s.ents[st[1]])
            else: s.do_edge(st[1], sp["edges"][st[1]])
        s.select(None)
        if s.auto:   # zoom out to show the whole monster
            pts = [(e["x"], e["y"]) for e in sp["entities"]] + [(e["x"] + tw(e), e["y"] + th(e)) for e in sp["entities"]]
            s.focus(pts, 1.0, 0.1, dur=2.4, margin=60)
            s.move_s((CX0 + CWID * 0.7, CY0 + CHT * 0.88)); s.t += 2.5
        else:
            s.move_s((CX0 + 560, CY0 + 700))
        s.key("Ctrl+S", 1.0); s.wait(1.4)
        s.total = s.t
        return s


def cursor_at(tl, t):
    for (t0, t1, p0, p1, sd) in reversed(tl.curs):
        if t >= t0:
            u = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            x, y = p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u
            tr = (1 - abs(2 * u - 1)) * 1.6 if t1 > t0 else 0.5
            ph = sd * 12.9898 + t * 9
            return x + math.sin(ph) * tr, y + math.cos(ph * 1.3) * tr
    return tl.curs[0][2]


def typed(tl, t, tgt, default):
    for (t0, t1, key, text) in tl.types:
        if key == tgt:
            if t < t0: return default
            n = len(text) if t >= t1 else int(len(text) * (t - t0) / (t1 - t0))
            return text[:n] + ("|" if (t < t1 and int(t * 2.2) % 2 == 0) else "")
    return default


def crow(d, p, direction, kind, z, col=INK):
    dx, dy = direction; nx, ny = -dy, dx; w = max(1, round(2 * z))
    if kind in ("inherit", "aggr", "compose", "arrow"):      # UML ends: hollow triangle, hollow/filled diamond, open arrow
        tip, L, Wd = p, (18 if kind != "compose" and kind != "aggr" else 22) * z, 9 * z
        if kind == "arrow":
            for s_ in (-1, 1): d.line([p, (p[0] + dx * 15 * z + nx * s_ * 8 * z, p[1] + dy * 15 * z + ny * s_ * 8 * z)], fill=col, width=w)
        elif kind == "inherit":
            pts = [p, (p[0] + dx * L + nx * Wd, p[1] + dy * L + ny * Wd), (p[0] + dx * L - nx * Wd, p[1] + dy * L - ny * Wd)]
            d.polygon(pts, fill=(255, 255, 255), outline=col); d.line(pts + [pts[0]], fill=col, width=w)
        else:
            m = (p[0] + dx * L / 2, p[1] + dy * L / 2); e = (p[0] + dx * L, p[1] + dy * L)
            pts = [p, (m[0] + nx * Wd, m[1] + ny * Wd), e, (m[0] - nx * Wd, m[1] - ny * Wd)]
            d.polygon(pts, fill=(col if kind == "compose" else (255, 255, 255)), outline=col); d.line(pts + [pts[0]], fill=col, width=w)
    elif kind == "none": pass
    elif kind in ("1", "N"):
        d.text((p[0] + dx * 24 * z + nx * 12 * z, p[1] + dy * 24 * z + ny * 12 * z), kind, font=F(18 * z, True), fill=col, anchor="mm")
    elif kind == "many":
        b = (p[0] + dx * 16 * z, p[1] + dy * 16 * z)
        for s_ in (-9, 0, 9): d.line([b, (p[0] + nx * s_ * z, p[1] + ny * s_ * z)], fill=col, width=w)
    else:
        b = (p[0] + dx * 14 * z, p[1] + dy * 14 * z)
        d.line([(b[0] + nx * 9 * z, b[1] + ny * 9 * z), (b[0] - nx * 9 * z, b[1] - ny * 9 * z)], fill=col, width=w)


def frame(tl, t):
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    z, cx, cy = tl.cam_at(t)
    S = lambda x, y: (CX0 + CWID / 2 + (x - cx) * z, CY0 + CHT / 2 + (y - cy) * z)
    lw = max(1, round(2 * z))
    gs = 20 * z                                   # grid moves and scales with the camera
    while gs < 8: gs *= 5
    ox, oy = S(0, 0)
    x = CX0 + ((ox - CX0) % gs)
    while x < W: d.line([x, CY0, x, H], fill=GRID); x += gs
    y = CY0 + ((oy - CY0) % gs)
    while y < H: d.line([CX0, y, W, y], fill=GRID); y += gs
    sel_now = None
    for (ts, who) in tl.sel:
        if ts <= t: sel_now = who
    for k, ed in enumerate(tl.spec["edges"]):     # connectors sit under the tables, so crossings stay tidy
        if k not in tl.edge_t or t < tl.edge_t[k][0]: continue
        ba, bb = tl.box(ed["a"]), tl.box(ed["b"]); pa, pb = anchors(ba, bb)
        path = [S(*p) for p in route(pa, pb, pa[1] != ba[1] + ba[3] / 2)]
        t0, t1 = tl.edge_t[k]; u = ease((t - t0) / (t1 - t0)) if t < t1 else 1.0
        L = sum(math.dist(path[i], path[i + 1]) for i in range(len(path) - 1)); goal = L * u; acc = 0
        for i in range(len(path) - 1):
            seg = math.dist(path[i], path[i + 1]) or 1; take = min(seg, max(0, goal - acc))
            if take > 0:
                f = take / seg; q = (path[i][0] + (path[i + 1][0] - path[i][0]) * f, path[i][1] + (path[i + 1][1] - path[i][1]) * f)
                if ed.get("dash"):
                    n_ = max(1, int(take * 0 + math.dist(path[i], q) / (16 * z)))
                    for j in range(n_ + 1):
                        a0 = j / (n_ + 1); a1 = a0 + 0.62 / (n_ + 1)
                        d.line([(path[i][0] + (q[0] - path[i][0]) * a0, path[i][1] + (q[1] - path[i][1]) * a0), (path[i][0] + (q[0] - path[i][0]) * a1, path[i][1] + (q[1] - path[i][1]) * a1)], fill=INK, width=lw)
                else: d.line([path[i], q], fill=INK, width=lw)
            acc += seg
        if u >= 1.0:
            for p, nb, kind in ((path[0], path[1], ed.get("ca", "one")), (path[-1], path[-2], ed.get("cb", "many"))):
                dd = math.dist(p, nb) or 1; crow(d, p, ((nb[0] - p[0]) / dd, (nb[1] - p[1]) / dd), kind, z)
            lab = typed(tl, t, ("l", k), "")
            if lab:
                mx = (path[0][0] + path[-1][0]) / 2; my = (path[0][1] + path[-1][1]) / 2; tlw = d.textlength(lab, font=F(17 * z))
                d.rectangle([mx - tlw / 2 - 5 * z, my - 11 * z, mx + tlw / 2 + 5 * z, my + 11 * z], fill=(255, 255, 255))
                d.text((mx, my), lab, font=F(17 * z), fill=INK, anchor="mm")
    for e in tl.spec["entities"]:
        eid = e["id"]; td = tl.drops.get(eid)
        if td is None or t < td: continue
        x0, y0 = S(e["x"], e["y"]); w_, h_ = tw(e) * z, th(e) * z
        if x0 > W or y0 > H or x0 + w_ < CX0 or y0 + h_ < CY0: continue
        if e.get("shape"):                                    # Chen notation: rectangle entity, diamond relationship, ellipse attribute, triangle ISA
            sh = e["shape"]; cx0, cy0, x1, y1 = x0 + w_ / 2, y0 + h_ / 2, x0 + w_, y0 + h_
            fill = (255, 255, 255)
            if sh == "rect":
                d.rectangle([x0, y0, x1, y1], fill=fill, outline=BLUE_D, width=lw)
                if e.get("weak"): d.rectangle([x0 + 5 * z, y0 + 5 * z, x1 - 5 * z, y1 - 5 * z], outline=BLUE_D, width=max(1, lw - 1))
            elif sh == "diamond": d.polygon([(cx0, y0), (x1, cy0), (cx0, y1), (x0, cy0)], fill=fill, outline=BLUE_D); d.line([(cx0, y0), (x1, cy0), (cx0, y1), (x0, cy0), (cx0, y0)], fill=BLUE_D, width=lw)
            elif sh == "ellipse": d.ellipse([x0, y0, x1, y1], fill=fill, outline=BLUE_D, width=lw)
            elif sh == "component":
                d.rectangle([x0, y0, x1, y1], fill=fill, outline=BLUE_D, width=lw)
                for fy in (0.28, 0.62): d.rectangle([x0 - 10 * z, y0 + h_ * fy, x0 + 10 * z, y0 + h_ * fy + 12 * z], fill=fill, outline=BLUE_D, width=max(1, lw - 1))
            elif sh == "lollipop": d.ellipse([x0, y0, x1, y1], fill=fill, outline=BLUE_D, width=lw)
            elif sh == "triangle": d.polygon([(cx0, y0), (x1, y1), (x0, y1)], fill=fill, outline=BLUE_D); d.line([(cx0, y0), (x1, y1), (x0, y1), (cx0, y0)], fill=BLUE_D, width=lw)
            lab_ = typed(tl, t, ("t", eid), "" if (eid not in tl.title_t or t < tl.title_t[eid][0]) else e["title"])
            ty_ = cy0 + (h_ * 0.18 if sh == "triangle" else (h_ / 2 + 14 * z if sh == "lollipop" else 0)); fs = (13 if sh == "lollipop" else 15) * z
            d.text((cx0, ty_), lab_, font=F(fs, sh in ("rect", "component")), fill=INK, anchor="mm")
            if e.get("pk") and lab_ and not lab_.endswith("|"):
                tw_ = d.textlength(lab_, font=F(fs)); d.line([cx0 - tw_ / 2, ty_ + fs * 0.62, cx0 + tw_ / 2, ty_ + fs * 0.62], fill=INK, width=max(1, round(z)))
            if sel_now == eid: d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=SEL, width=1)
            continue
        d.rectangle([x0 + 3 * z, y0 + 3 * z, x0 + w_ + 3 * z, y0 + h_ + 3 * z], fill=(225, 225, 225))
        d.rectangle([x0, y0, x0 + w_, y0 + h_], fill=(255, 255, 255), outline=BLUE_D, width=lw)
        d.rectangle([x0, y0, x0 + w_, y0 + HDR * z], fill=BLUE, outline=BLUE_D, width=lw)
        title = typed(tl, t, ("t", eid), "Table" if (eid not in tl.title_t or t < tl.title_t[eid][0]) else e["title"])
        d.text((x0 + w_ / 2, y0 + HDR * z / 2), title, font=F(17 * z, True), fill=INK, anchor="mm")
        for i, (n_, ty_, k_) in enumerate(e["fields"]):
            yy = y0 + (HDR + ROW * i) * z
            d.line([x0, yy, x0 + w_, yy], fill=(BLUE_D if i == e.get("split") else (190, 205, 225)), width=(lw if i == e.get("split") else 1)); d.line([x0 + 40 * z, yy, x0 + 40 * z, yy + ROW * z], fill=(190, 205, 225))
            if (eid, i) not in tl.row_t or t < tl.row_t[(eid, i)][0]: continue
            d.text((x0 + 50 * z, yy + ROW * z / 2), typed(tl, t, ("r", eid, i), ""), font=F(17 * z), fill=INK, anchor="lm")
            if t >= tl.row_t[(eid, i)][1]:
                d.text((x0 + 20 * z, yy + ROW * z / 2), k_, font=F(14 * z), fill=(90, 90, 90), anchor="mm")
                d.text((x0 + w_ - 10 * z, yy + ROW * z / 2), ty_, font=F(14 * z), fill=(120, 120, 120), anchor="rm")
        if sel_now == eid:
            d.rectangle([x0 - 2, y0 - 2, x0 + w_ + 2, y0 + h_ + 2], outline=SEL, width=1)
            for hx in (x0, x0 + w_ / 2, x0 + w_):
                for hy in (y0, y0 + h_ / 2, y0 + h_):
                    if (hx, hy) != (x0 + w_ / 2, y0 + h_ / 2): d.rectangle([hx - 4, hy - 4, hx + 4, hy + 4], fill=(255, 255, 255), outline=SEL)
    for (g0, g1, eid) in tl.ghost:
        if g0 <= t < g1:
            gx, gy = cursor_at(tl, t); ge = tl.ents[eid]
            if ge.get("shape"): d.rectangle([gx - tw(ge) * z / 2, gy - th(ge) * z / 2, gx + tw(ge) * z / 2, gy + th(ge) * z / 2], outline=BLUE_D, width=2)
            else: d.rectangle([gx - TW * z / 2, gy - 18 * z, gx + TW * z / 2, gy + (18 + ROW * 2) * z], outline=BLUE_D, width=2)
    # chrome painted over the canvas, so tables that run off the edges are clipped like the real app
    d.rectangle([0, 0, W, CAP_H], fill=(255, 255, 255))
    y = 28
    for ln in tl.spec["caption"].split("\n"): d.text((54, y), ln, font=F(60, True), fill=(10, 10, 10)); y += 76
    d.rectangle([0, CAP_H, W, CAP_H + BAR], fill=(247, 247, 247)); d.line([0, CAP_H + BAR, W, CAP_H + BAR], fill=(200, 200, 200))
    d.text((18, CAP_H + 10), tl.spec.get("file", "er-diagram.drawio"), font=F(18, True), fill=(40, 40, 40))
    saved = any(k[2] == "Ctrl+S" and t > k[0] for k in tl.keys)
    d.text((220, CAP_H + 12), "All changes saved" if saved else "Unsaved changes", font=F(14), fill=(120, 120, 120))
    x = 18
    for m in ("File", "Edit", "View", "Arrange", "Extras", "Help"):
        d.text((x, CAP_H + 44), m, font=F(17), fill=(50, 50, 50)); x += d.textlength(m, font=F(17)) + 22
    d.text((W - 90, CAP_H + 44), f"{round(z * 100)}%", font=F(15), fill=(90, 90, 90))
    d.rectangle([0, CAP_H + BAR, PAL_W, H], fill=(250, 250, 250)); d.line([PAL_W, CAP_H + BAR, PAL_W, H], fill=(200, 200, 200))
    d.rectangle([10, CAP_H + BAR + 10, PAL_W - 10, CAP_H + BAR + 40], fill=(255, 255, 255), outline=(190, 190, 190))
    d.text((18, CAP_H + BAR + 16), "Search Shapes", font=F(14), fill=(150, 150, 150))
    d.text((12, CAP_H + 150), tl.spec.get("palette", "Entity Relation"), font=F(17, True), fill=(70, 70, 70))
    for i in range(6):
        px, py = 18 + (i % 2) * 88, CAP_H + 182 + (i // 2) * 74
        d.rectangle([px, py, px + 70, py + 54], fill=(255, 255, 255), outline=BLUE_D); d.rectangle([px, py, px + 70, py + 14], fill=BLUE, outline=BLUE_D)
        for r in range(2): d.line([px, py + 28 + r * 13, px + 70, py + 28 + r * 13], fill=BLUE_D)
    for (k0, k1, lab) in tl.keys:
        if k0 <= t < k1:
            w = d.textlength(lab, font=F(17, True)) + 34
            d.rounded_rectangle([W - w - 26, H - 90, W - 26, H - 40], 10, fill=(40, 40, 40))
            d.text((W - w / 2 - 26, H - 65), lab, font=F(17, True), fill=(255, 255, 255), anchor="mm")
    cx_, cy_ = cursor_at(tl, t); pr = any(a <= t < b for a, b in tl.press); s = 1.5 * (0.86 if pr else 1)
    pts = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12.5), (13, 12.5)]
    poly = [(cx_ + x_ * s, cy_ + y_ * s) for x_, y_ in pts]
    d.polygon([(x_ + 2, y_ + 3) for x_, y_ in poly], fill=(160, 160, 160)); d.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))
    d.line(poly + [poly[0]], fill=(0, 0, 0), width=2)
    return im


TAIL_S = 7.0   # sim seconds of the closing zoom-out


def configure(spec: dict) -> dict:
    """Set the frame geometry and palette a spec asks for (module state, as in the original script) and return a
    copy of the spec ready for Tl. "split": draw.io fills only the top `height` px and the caption is stacked in
    later (the posted reels use this)."""
    global H, CAP_H, CY0, CHT, BLUE, BLUE_D
    spec = dict(spec)
    H, CAP_H = 1920, 250
    BLUE, BLUE_D = (218, 232, 252), (108, 142, 191)
    if spec.get("layout") == "split":
        H, CAP_H = spec.get("height", 900), 0
        spec["caption"] = ""
    CY0 = CAP_H + BAR; CHT = H - CY0
    if spec.get("style") == "uml":   # class-diagram look: warm boxes (draw.io's UML palette)
        BLUE, BLUE_D = (255, 242, 204), (214, 182, 86)
    spec.setdefault("caption", "")
    return spec


def timeline(spec: dict) -> "Tl":
    return Tl(configure(spec)).build()


def sim_time(tl: "Tl", v: float, secs: float, start: float = 0.0, tail_v: float = 2.2) -> float:
    """Video second -> sim second. The build is squeezed into secs - tail_v; the last TAIL_S sim seconds (the
    zoom-out reveal) play over tail_v video seconds, near real time, so the sprawl is readable at 30x."""
    if not tl.auto:
        return tl.total * v / secs
    tail_start, main_v = tl.total - TAIL_S, secs - tail_v
    return start + (tail_start - start) * v / main_v if v < main_v else tail_start + TAIL_S * (v - main_v) / tail_v


def video_time(tl: "Tl", s: float, secs: float, start: float = 0.0, tail_v: float = 2.2) -> float:
    """Inverse of sim_time, for syncing audio events."""
    if not tl.auto:
        return s * secs / tl.total
    tail_start, main_v = tl.total - TAIL_S, secs - tail_v
    return (s - start) * main_v / (tail_start - start) if s < tail_start else main_v + (s - tail_start) * tail_v / TAIL_S


def lint(spec: dict) -> list[str]:
    """Where the finished diagram misleads a reader, measured on the same anchors and routes `frame` draws. Two of
    diagram-design's connector rules (github.com/cathrynlavery/diagram-design, primitives-core.md; read 2026-12-16):
    a connector must not pass behind a table that is not one of its ends (connectors sit under the tables, so it
    reads as ending there), and connectors must not share an end point (their crow's feet stack into one mark).
    Measurement only: the routing is unchanged, so released reels re-render the same. On the 2026-11-26 ER specs,
    up to 18 of 62 connectors ran behind another table."""
    ents = {e["id"]: e for e in spec.get("entities", [])}
    box = lambda e: (e["x"], e["y"], tw(e), th(e))   # noqa: E731
    behind, ends = [], {}
    for k, ed in enumerate(spec.get("edges", [])):
        if ed["a"] not in ents or ed["b"] not in ents:
            continue
        ba, bb = box(ents[ed["a"]]), box(ents[ed["b"]])
        pa, pb = anchors(ba, bb)
        path = route(pa, pb, pa[1] != ba[1] + ba[3] / 2)
        for o in ents.values():
            if o["id"] in (ed["a"], ed["b"]):
                continue
            x, y, w, h = box(o)
            if any(min(p[0], q[0]) < x + w - 2 and max(p[0], q[0]) > x + 2 and min(p[1], q[1]) < y + h - 2
                   and max(p[1], q[1]) > y + 2 for p, q in zip(path, path[1:])):
                behind.append(f"{ed['a']}-{ed['b']} behind {o['id']}")
                break
        for p in (pa, pb):
            ends.setdefault((round(p[0]), round(p[1])), []).append(k)
    out = []
    if behind:
        out.append(f"{len(behind)} connector(s) run behind a table that is not their end: " + "; ".join(behind[:6])
                   + (" ..." if len(behind) > 6 else "") + ". Move a table so the line clears it.")
    shared = [v for v in ends.values() if len(v) > 1]
    if shared:
        out.append(f"{sum(len(v) for v in shared)} connector ends share {len(shared)} point(s): their crow's feet "
                   f"stack. Give the busy tables more room or fewer edges on one side.")
    return out


def still(spec: dict, at: float, out: str) -> float:
    """One frame at fraction `at` of the sim. Returns sim seconds."""
    tl = timeline(spec)
    frame(tl, at * tl.total).save(out)
    return tl.total


def render(spec: dict, out: str, secs: float = 14.0, start: float = 0.0, tail_v: float = 2.2) -> str:
    """The video. start: sim seconds of empty-canvas opening to skip; tail_v: video seconds for the reveal."""
    tl = timeline(spec)
    n = int(secs * FPS)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out],
                          stdin=subprocess.PIPE)
    for k in range(n):
        ff.stdin.write(frame(tl, sim_time(tl, k / FPS, secs, start, tail_v)).tobytes())
    ff.stdin.close(); ff.wait()
    warn = "".join(f"\nWARN {w}" for w in lint(spec))
    return f"sim {tl.total:.0f}s -> {secs:.0f}s (x{tl.total / secs:.1f}), {W}x{H}: {out}{warn}"


# ---- diagram placement (AUT-463) ------------------------------------------------------------------------------
# Replaces the placement block that was copied into five codesweat generators (random points on rings around a
# centre box, first one that clears the gap rule). That block never looked at the lines; this one scores them.
WORLD = (2100, 3000)
GAP_X, GAP_Y, MARGIN, STEP = 70, 60, 20, 10


def _box(e): return (e["x"], e["y"], tw(e), th(e))


def _line_cost(ba, bb, others):
    """(length, boxes crossed) of the line `frame` draws between two boxes, on the same anchors and route."""
    pa, pb = anchors(ba, bb)
    path = route(pa, pb, abs(pa[0] - (ba[0] + ba[2] / 2)) < 1)
    n = 0
    for x, y, w, h in others:
        n += any(min(p[0], q[0]) < x + w - 2 and max(p[0], q[0]) > x + 2 and min(p[1], q[1]) < y + h - 2
                 and max(p[1], q[1]) > y + 2 for p, q in zip(path, path[1:]))
    return sum(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(path, path[1:])), n


def _cost(i, me, placed, adj, edges):
    """Lines of box `i` at `me` against the boxes in `placed`: their length plus a heavy charge per box crossed,
    and the same charge for every other line that would then run behind `me`."""
    cost = 0.0
    for j in adj.get(i, []):
        if j in placed:
            ln, n = _line_cost(me, placed[j], [b for k, b in placed.items() if k != j])
            cost += ln * 0.2 + n * 1500
    for a, b in edges:
        if a in placed and b in placed and i not in (a, b):
            cost += 1500 * _line_cost(placed[a], placed[b], [me])[1]
    return cost


def _best(i, w, h, ok, proxy, placed, adj, edges, rng, gx, gy, keep=None):
    """Cheapest grid point among the 48 nearest to its neighbours and 48 spread over the free space."""
    import numpy as np
    prox = np.where(ok, proxy + rng.random(ok.shape) * 3.0, np.inf)
    near = np.argsort(prox, axis=None)[:48]
    free = np.flatnonzero(ok)
    wide = rng.choice(free, size=min(48, len(free)), replace=False) if len(free) else []
    best = (_cost(i, keep, placed, adj, edges), keep) if keep else None
    for k in list(near) + list(wide):
        ix, iy = np.unravel_index(k, ok.shape)
        if not ok[ix, iy]:
            continue
        me = (int(gx[ix, iy]), int(gy[ix, iy]), w, h)
        c = _cost(i, me, placed, adj, edges) + float(prox[ix, iy]) * 0.05
        if best is None or c < best[0]:
            best = (c, me)
    if best is None:
        raise ValueError(f"no room for {i!r}")
    return best[1]


def _squeeze(w, h, placed, gx, gy):
    """No grid point clears the gap rule: take the one overlapping the placed boxes least (the old scripts fell
    back to a random point; this is the same never-raise behaviour, but the least bad one)."""
    import numpy as np
    pen = np.zeros(gx.shape)
    for px, py, pw, ph in placed.values():
        pen += (np.clip(np.minimum(gx + w, px + pw) - np.maximum(gx, px), 0, None)
                * np.clip(np.minimum(gy + h, py + ph) - np.maximum(gy, py), 0, None))
    pen = np.where((gx + w <= gx.max() + STEP) & (gy + h <= gy.max() + STEP), pen, np.inf)
    ix, iy = np.unravel_index(int(np.argmin(pen)), pen.shape)
    return (int(gx[ix, iy]), int(gy[ix, iy]), w, h)


def place(spec: dict, world: tuple[int, int] = WORLD) -> dict:
    """Return a copy of the spec with every entity placed: no overlaps, GAP_X sideways / GAP_Y down between
    boxes, inside `world`. Entities go breadth-first from the root (`spec["root"]`, else the most connected); each
    takes the grid point that minimises the length of its lines to boxes already placed plus a heavy charge per
    box a line would run behind (its own lines, and old lines running through the new box). `seed` only breaks
    ties, so a seed always gives the same layout. Entities that already have x and y are kept when
    `spec["keep_placed"]` is true."""
    import numpy as np
    ents = [dict(e) for e in spec["entities"]]
    by = {e["id"]: e for e in ents}
    edges = [(d["a"], d["b"]) for d in spec.get("edges", []) if d["a"] in by and d["b"] in by and d["a"] != d["b"]]
    adj: dict[str, list[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    deg = lambda i: len(adj.get(i, []))   # noqa: E731
    root = spec.get("root") or max(by, key=lambda i: (deg(i), -list(by).index(i)))
    order, seen, q = [], set(), []
    for start in [root] + [i for i in by if i != root]:   # disconnected pieces follow, each walked from its start
        if start in seen:
            continue
        seen.add(start); q.append(start)
        while q:
            c = q.pop(0); order.append(c)
            for n in sorted(adj.get(c, []), key=lambda i: (-deg(i), list(by).index(i))):
                if n not in seen:
                    seen.add(n); q.append(n)
    rng = np.random.default_rng(int(spec.get("seed") or 0))
    W, H = world
    gx, gy = np.meshgrid(np.arange(MARGIN, W - MARGIN, STEP), np.arange(MARGIN, H - MARGIN, STEP), indexing="ij")
    placed: dict[str, tuple] = {}
    degraded: list[str] = []   # entities that found no free spot and were squeezed in; layout_report names them
    for i in order:
        e = by[i]; w, h = tw(e), th(e)
        ok = (gx + w <= W - MARGIN) & (gy + h <= H - MARGIN)
        for j, (px, py, pw, ph) in placed.items():
            ok &= (gx >= px + pw + GAP_X) | (px >= gx + w + GAP_X) | (gy >= py + ph + GAP_Y) | (py >= gy + h + GAP_Y)
        if placed and not ok.any():
            placed[i] = _squeeze(w, h, placed, gx, gy); degraded.append(i); continue
        if not placed:
            x, y = (W - w) // 2 // STEP * STEP, (H - h) // 2 // STEP * STEP
            placed[i] = (x, y, w, h); continue
        nb = [placed[j] for j in adj.get(i, []) if j in placed]
        cx, cy = gx + w / 2, gy + h / 2
        if nb:
            proxy = sum(np.abs(cx - (b[0] + b[2] / 2)) + np.abs(cy - (b[1] + b[3] / 2)) for b in nb)
        else:   # no placed neighbour yet: sit next to the centre of what exists
            mx = np.mean([b[0] + b[2] / 2 for b in placed.values()]); my = np.mean([b[1] + b[3] / 2 for b in placed.values()])
            proxy = np.abs(cx - mx) + np.abs(cy - my)
        placed[i] = _best(i, w, h, ok, proxy, placed, adj, edges, rng, gx, gy)
    for _ in range(int(spec.get("sweeps", 4))):   # refine: re-seat each box against the lines placed since
        moved = False
        for i in order[1:]:
            e = by[i]; w, h = tw(e), th(e)
            rest = {j: b for j, b in placed.items() if j != i}
            ok = (gx + w <= W - MARGIN) & (gy + h <= H - MARGIN)
            if i in degraded:
                continue
            for px, py, pw, ph in rest.values():
                ok &= (gx >= px + pw + GAP_X) | (px >= gx + w + GAP_X) | (gy >= py + ph + GAP_Y) | (py >= gy + h + GAP_Y)
            nb = [rest[j] for j in adj.get(i, []) if j in rest]
            cx, cy = gx + w / 2, gy + h / 2
            proxy = sum(np.abs(cx - (b[0] + b[2] / 2)) + np.abs(cy - (b[1] + b[3] / 2)) for b in nb) if nb else 0 * cx
            new = _best(i, w, h, ok, proxy, rest, adj, edges, rng, gx, gy, keep=placed[i])
            moved |= new != placed[i]; placed[i] = new
        if not moved:
            break
    for e in ents:
        e["x"], e["y"] = placed[e["id"]][0], placed[e["id"]][1]
    return {**spec, "entities": ents, **({"placement_degraded": degraded} if degraded else {})}


def measure(spec: dict, world: tuple[int, int] = WORLD) -> dict:
    """The numbers a layout is judged on (same rules as the 2026-12-25 reference table): overlapping box pairs,
    pairs closer than 20 px, lines running through a box that is not their end, total line length, area, fit."""
    ents = [e for e in spec["entities"] if "x" in e and "y" in e]
    bx = {e["id"]: _box(e) for e in ents}
    k = list(bx)
    hit = lambda a, b, p=0: (a[0] < b[0] + b[2] + p and b[0] < a[0] + a[2] + p   # noqa: E731
                             and a[1] < b[1] + b[3] + p and b[1] < a[1] + a[3] + p)
    pairs = [(bx[a], bx[b]) for n, a in enumerate(k) for b in k[n + 1:]]
    thru = length = 0
    for d in spec.get("edges", []):
        if d["a"] in bx and d["b"] in bx:
            ln, n = _line_cost(bx[d["a"]], bx[d["b"]], [bx[m] for m in k if m not in (d["a"], d["b"])])
            length += ln; thru += n
    x0 = min(b[0] for b in bx.values()); y0 = min(b[1] for b in bx.values())
    x1 = max(b[0] + b[2] for b in bx.values()); y1 = max(b[1] + b[3] for b in bx.values())
    return {"boxes": len(k), "lines": len(spec.get("edges", [])),
            "overlaps": sum(hit(a, b) for a, b in pairs), "pairs_under_20px": sum(hit(a, b, 20) for a, b in pairs),
            "lines_through_boxes": thru, "line_px": round(length), "area": f"{x1 - x0:.0f}x{y1 - y0:.0f}",
            "degraded": list(spec.get("placement_degraded", [])),
            "fits_world": x0 >= 0 and y0 >= 0 and x1 <= world[0] and y1 <= world[1]}


def layout_report(old: dict | None, new: dict) -> str:
    """Old-vs-new table with the tolerances; names every row outside tolerance in its first line."""
    rows, bad = [], []

    def row(name, o, n, ok, tol):
        rows.append(f"| {name} | {'-' if o is None else o} | {n} | {tol} | {'ok' if ok else 'OUT'} |")
        if not ok:
            bad.append(name)
    o = old or {}
    row("overlaps", o.get("overlaps"), new["overlaps"], new["overlaps"] == 0, "0")
    row("box pairs < 20 px", o.get("pairs_under_20px"), new["pairs_under_20px"], new["pairs_under_20px"] == 0, "0")
    row("lines through a box", o.get("lines_through_boxes"), new["lines_through_boxes"],
        old is None or new["lines_through_boxes"] <= o["lines_through_boxes"], "<= old")
    row("line length px", o.get("line_px"), new["line_px"], old is None or new["line_px"] <= o["line_px"] * 1.05,
        "<= old +5%")
    row("area px", o.get("area"), new["area"], new["fits_world"], f"fits {WORLD[0]}x{WORLD[1]}")
    if new.get("degraded"):
        rows.append(f"| degraded placement | - | {', '.join(new['degraded'])} | none | OUT |"); bad.append("degraded placement")
    head = "ALL ROWS IN TOLERANCE" if not bad else "OUTSIDE TOLERANCE: " + ", ".join(bad)
    return head + "\n| row | old | new | tolerance | |\n|---|---|---|---|---|\n" + "\n".join(rows)
