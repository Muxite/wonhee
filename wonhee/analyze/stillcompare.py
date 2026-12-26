"""Measured compare for stills: does the new picture match the original (the golden)?

The still twin of `breakdown --golden` for video. It knows nothing about posters, jackets or any one palette: it
finds the picture's main colours, cuts it into elements (a solid blob of one colour, or a line of text made of
small same-colour pieces), and measures texture (dots, grain) outside the elements by thirds. The new picture is
matched to the golden element by element and one table says pass or fail per row. CPU only, no model, about 1 s.

Why: the poster kit (AUT-461, AUT-468) was judged by eye for six rounds and the first review passed a poster with
no person in it. Every number here is in pixels at 1080 px wide, whatever the file's size.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

WIDTH = 1080            # both pictures are scaled to this width before anything is measured
K = 14                   # palette size
MERGE_RGB = 40          # palette colours closer than this are one colour (a gradient is not two colours)
OPEN = 9                # a blob thinner than this (px) is text, texture or an edge fringe, not a solid shape
DOT_MAX = 10            # a piece no larger than this (px) is texture
GAP = (45, 8)           # same-colour pieces closer than this (x, y px) are one element (letters into a title)
TOL_POS = 4.0           # px, centre of an element
TOL_SIZE_PX, TOL_SIZE_PCT = 4.0, 2.0   # width or height: the larger of the two
TOL_COLOUR = 16         # largest channel difference, 0-255 (JPEG q90 moves a flat colour by 1-3)
TOL_TEXTURE = 5.0       # points of texture density per third (a 15-point change is the case to catch)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class Element:
    box: tuple[int, int, int, int]      # x0, y0, x1, y1
    colour: tuple[int, int, int]
    kind: str                           # "shape" or "text"
    area: int
    ident: str = ""
    cls: int = -1

    @property
    def w(self): return self.box[2] - self.box[0]

    @property
    def h(self): return self.box[3] - self.box[1]

    @property
    def c(self): return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


@dataclass
class Scan:
    img: np.ndarray                     # RGB uint8 at WIDTH
    palette: np.ndarray                 # (n, 3) merged colours
    share: np.ndarray                   # area share of each palette colour
    elements: list[Element] = field(default_factory=list)
    ground: int = 0
    blend: tuple = ()                   # palette ids that are only the blur between two real colours
    backdrop: tuple = ()                # palette ids that are the page, not elements (ground, dense texture)
    element_mask: np.ndarray | None = None
    lab: np.ndarray | None = None


@dataclass
class Row:
    element: str
    original: str
    new: str
    tol: str
    ok: bool
    ids: tuple[str, ...] = ()           # element ids that fail (drawn on the picture)


def hexc(c) -> str:
    return "#%02x%02x%02x" % tuple(int(round(float(v))) for v in c)


def load(path: str | Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot read picture: {path}")
    im = im[..., ::-1]
    if im.shape[1] != WIDTH:
        h = max(1, round(im.shape[0] * WIDTH / im.shape[1]))
        im = cv2.resize(im, (WIDTH, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(im)


def _lloyd(px: np.ndarray, centres: np.ndarray, rounds: int = 12) -> np.ndarray:
    for _ in range(rounds):
        lab = np.argmin(((px[:, None, :] - centres[None]) ** 2).sum(2), 1)
        for i in range(len(centres)):
            m = lab == i
            if m.any():
                centres[i] = px[m].mean(0)
    return centres


def _init_centres(px: np.ndarray, k: int) -> np.ndarray:
    """Most common colours first, each at least 14 apart from the ones already taken. A blend of two colours (the
    fringe of an edge) is never as common as the colours themselves, so it gets no centre."""
    q = (px // 8).astype(np.int32)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    bins, cnt = np.unique(key, return_counts=True)
    cs: list[np.ndarray] = []
    for b in bins[np.argsort(-cnt)]:
        c = np.array([b // 1024, (b // 32) % 32, b % 32], np.float32) * 8 + 4
        if all(np.abs(c - o).max() >= 14 for o in cs):
            cs.append(c)
            if len(cs) == k:
                break
    return np.array(cs, np.float32)


def _palette(img: np.ndarray) -> np.ndarray:
    px = img.reshape(-1, 3)[::11].astype(np.float32)
    return _init_centres(px, K)   # no Lloyd rounds: they drag a small colour (white text) into the page colour


def _labels(img: np.ndarray, centres: np.ndarray) -> np.ndarray:
    f = img.reshape(-1, 3).astype(np.float32)
    best = np.full(len(f), np.inf, np.float32)
    lab = np.zeros(len(f), np.int32)
    for i, c in enumerate(centres):
        d = ((f - c) ** 2).sum(1)
        m = d < best
        best[m] = d[m]
        lab[m] = i
    return lab.reshape(img.shape[:2])


def _merge(centres: np.ndarray, lab: np.ndarray):
    """Union palette colours closer than MERGE_RGB; returns an empty palette (filled by the caller), shares, map."""
    n = len(centres)
    big = np.bincount(lab.ravel(), minlength=n) >= 0.05 * lab.size    # only page-sized colours merge (a gradient)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if big[i] and big[j] and np.abs(centres[i] - centres[j]).max() < MERGE_RGB:
                parent[find(j)] = find(i)
    roots = sorted({find(i) for i in range(n)})
    remap = np.array([roots.index(find(i)) for i in range(n)], np.int32)
    lab = remap[lab]
    cnt = np.bincount(lab.ravel(), minlength=len(roots)).astype(np.float64)
    return np.zeros((len(roots), 3), np.float32), cnt / cnt.sum(), lab


def _blends(pal: np.ndarray, share: np.ndarray, backdrop) -> tuple:
    """A small colour lying on the line between two real colours is the anti-aliased edge between them (it forms
    a thin ring round a shape that would otherwise read as an element of its own)."""
    real = [i for i in range(len(pal)) if share[i] >= 0.01 or i in backdrop]
    out = []
    for i in range(len(pal)):
        if i in real:
            continue
        for a in real:
            for b in real:
                if a >= b:
                    continue
                d = pal[b].astype(float) - pal[a]
                t = float((pal[i] - pal[a]) @ d) / max(1.0, float(d @ d))
                if 0.03 <= t <= 0.97 and np.linalg.norm(pal[a] + t * d - pal[i]) < 18:
                    out.append(i)
                    break
            else:
                continue
            break
    return tuple(out)


def _is_fringe(fine: np.ndarray, lab: np.ndarray, b, blend) -> bool:
    """A thin piece with two different colours on its two sides is the edge between them. Text has one colour
    (its background) all round it."""
    x0, y0, x1, y1 = max(0, b[0] - 4), max(0, b[1] - 4), b[2] + 4, b[3] + 4
    piece = fine[y0:y1, x0:x1]
    ring = cv2.dilate(piece, np.ones((3, 3), np.uint8), iterations=2) & (1 - piece)
    nb = lab[y0:y1, x0:x1][ring > 0]
    nb = nb[~np.isin(nb, blend)]
    if nb.size < 8:
        return False
    return float(np.bincount(nb).max()) / nb.size < 0.75


def _boxes_of(mask: np.ndarray):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3]), int(s[4])) for s in st[1:]]


def scan(img: np.ndarray) -> Scan:
    centres = _palette(img)
    lab = _labels(img, centres)
    pal, share, lab = _merge(centres, lab)
    flat = img.reshape(-1, 3)
    lf = lab.ravel()
    for i in range(len(pal)):                   # a merged colour is the median of its own pixels
        sel = flat[lf == i]
        if len(sel):
            pal[i] = np.median(sel[::7], 0)
    k9 = np.ones((OPEN, OPEN), np.uint8)
    opened, opened_area = {}, np.zeros(len(pal))
    for i in range(len(pal)):
        o = cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_OPEN, k9)
        opened[i] = o
        opened_area[i] = o.sum()
    ground = int(np.argmax(share))
    # a big colour that opening shreds is a texture (dots, grain) or the page itself, not an element
    backdrop = tuple(i for i in range(len(pal))
                     if i == ground or (share[i] >= 0.015 and opened_area[i] < 0.35 * share[i] * lab.size))
    s = Scan(img, pal, share, [], ground, backdrop=backdrop)
    s.lab = lab
    s.blend = _blends(pal, share, backdrop)
    min_area = int(0.0006 * img.shape[0] * img.shape[1])
    kgap = np.ones((GAP[1], GAP[0]), np.uint8)
    k3 = np.ones((7, 7), np.uint8)
    els: list[Element] = []
    for i in range(len(pal)):
        if i in backdrop or i in s.blend:
            continue
        mask_i = (lab == i).astype(np.uint8)
        members = []                            # (box, solid?)
        for b in _boxes_of(opened[i]):
            if b[4] >= min_area // 4:
                members.append((b, True))
        fine = mask_i & ~cv2.dilate(opened[i], k3)
        for b in _boxes_of(fine):
            if max(b[2] - b[0], b[3] - b[1]) > DOT_MAX and not _is_fringe(fine, lab, b, s.blend):
                members.append((b, False))
        if not members:
            continue
        canvas = np.zeros(mask_i.shape, np.uint8)
        for b, _ in members:
            canvas[b[1]:b[3], b[0]:b[2]] = 1
        ng, gl, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(canvas, kgap), connectivity=8)
        for g in range(1, ng):
            ms = [(b, sol) for b, sol in members if gl[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2] == g]
            if not ms:
                continue
            x0 = min(b[0] for b, _ in ms); y0 = min(b[1] for b, _ in ms)
            x1 = max(b[2] for b, _ in ms); y1 = max(b[3] for b, _ in ms)
            area = int(mask_i[y0:y1, x0:x1].sum())
            if area < min_area:
                continue
            big = max(((b[2] - b[0]) * (b[3] - b[1]) for b, sol in ms if sol), default=0)
            kind = "shape" if big >= 0.5 * (x1 - x0) * (y1 - y0) else "text"   # one solid body vs many pieces
            els.append(Element((x0, y0, x1, y1), tuple(int(v) for v in pal[i]), kind, area, cls=i))
    els.sort(key=lambda e: -e.area)
    for n_, e in enumerate(els, 1):
        e.ident = f"E{n_}"
    s.elements = els
    em = np.zeros(lab.shape, np.uint8)
    for e in els:
        em[e.box[1]:e.box[3], e.box[0]:e.box[2]] = 1
    s.element_mask = cv2.dilate(em, np.ones((5, 5), np.uint8))
    return s


def _texture(img: np.ndarray, em: np.ndarray, ref) -> list[float | None]:
    """Texture density by thirds: how much of the ground outside the elements is the texture colour, 0-100.
    `ref` = (ground colour, texture colour) from the golden, so both pictures are measured in one colour frame
    (a mean is preserved by blur and resize; counting dots is not)."""
    if ref is None:
        return [None, None, None]
    g, d = ref
    ax = d - g
    t = np.clip(((img.astype(np.float32) - g) @ ax) / float(ax @ ax), 0, 1)
    out, h = [], img.shape[0]
    for a in range(3):
        sl = slice(h * a // 3, h * (a + 1) // 3)
        free = em[sl] == 0
        out.append(round(100 * float(t[sl][free].mean()), 1) if free.sum() > 2000 else None)
    return out


def _texture_ref(sc: Scan):
    """(page colour, texture colour) from the two biggest backdrop colours; the darker is the texture."""
    if len(sc.backdrop) < 2:
        return None
    two = sorted(sc.backdrop, key=lambda i: -sc.share[i])[:2]
    two.sort(key=lambda i: -float(sc.palette[i].sum()))
    return sc.palette[two[0]].astype(np.float32), sc.palette[two[1]].astype(np.float32)


def _faint(a: Element, gs: Scan, new_img: np.ndarray) -> bool:
    """The golden element was not found in the new picture's own cut. Is it still there, only softer (blur, a
    resize, hard JPEG)? Look at the pixels the element covered in the golden: if most are still near its colour
    in the new picture it is present, if they now show the page it is missing."""
    x0, y0, x1, y1 = a.box
    if new_img.shape != gs.img.shape:
        return False
    m = gs.lab[y0:y1, x0:x1] == a.cls
    if m.sum() < 20:
        return False
    px = new_img[y0:y1, x0:x1][m].astype(int)
    return float(np.median(np.abs(px - np.array(a.colour)).max(1))) <= 110


def _match(g: list[Element], n: list[Element]):
    cand = []
    for a in g:
        for b in n:
            dist = float(np.hypot(a.c[0] - b.c[0], a.c[1] - b.c[1]))
            ratio = (b.w * b.h) / max(1, a.w * a.h)
            if dist > 0.3 * max(a.w, a.h) + 30 or not 0.4 <= ratio <= 2.5:
                continue
            cand.append((dist + abs(a.w - b.w) + abs(a.h - b.h) + (100 if a.kind != b.kind else 0), a, b))
    cand.sort(key=lambda t: t[0])
    pairs, ug, un = [], set(), set()
    for _, a, b in cand:
        if id(a) in ug or id(b) in un:
            continue
        pairs.append((a, b)); ug.add(id(a)); un.add(id(b))
    return pairs, [a for a in g if id(a) not in ug], [b for b in n if id(b) not in un]


def compare(golden: np.ndarray, new: np.ndarray):
    """Returns (rows, scan_golden, scan_new, pairs, missing, extra)."""
    gs, ns = scan(golden), scan(new)
    rows: list[Row] = []
    ga, na = golden.shape[1] / golden.shape[0], new.shape[1] / new.shape[0]
    rows.append(Row("picture shape (width / height)", f"{ga:.3f}", f"{na:.3f}", "1%", abs(ga - na) / ga < 0.01))
    # main colours: the page colour here; every element's own colour is a row of that element below
    ref_g = _texture_ref(gs)
    if ref_g is not None:
        near = ns.palette[np.argmin(np.abs(ns.palette - ref_g[0]).max(1))]
        rows.append(Row(f"page colour {hexc(ref_g[0])}", hexc(ref_g[0]), hexc(near), f"±{TOL_COLOUR}",
                        int(np.abs(near - ref_g[0]).max()) <= TOL_COLOUR))
    pairs, missing, extra = _match(gs.elements, ns.elements)
    pairs.sort(key=lambda p: p[0].ident)
    for a, b in pairs:
        nm = f"{a.ident} {a.kind} {hexc(a.colour)}"
        dx, dy = b.c[0] - a.c[0], b.c[1] - a.c[1]
        rows.append(Row(f"{nm} position (centre)", f"{a.c[0]:.0f},{a.c[1]:.0f}", f"{b.c[0]:.0f},{b.c[1]:.0f}",
                        f"±{TOL_POS:.0f} px", max(abs(dx), abs(dy)) <= TOL_POS, (a.ident,)))
        for lab_, va, vb in (("width", a.w, b.w), ("text box height" if a.kind == "text" else "height", a.h, b.h)):
            tol = max(TOL_SIZE_PX, va * TOL_SIZE_PCT / 100)
            rows.append(Row(f"{nm} {lab_}", f"{va} px", f"{vb} px", f"±{tol:.0f} px", abs(va - vb) <= tol, (a.ident,)))
        dc = int(np.abs(np.array(a.colour) - np.array(b.colour)).max())
        rows.append(Row(f"{nm} colour", hexc(a.colour), hexc(b.colour), f"±{TOL_COLOUR}", dc <= TOL_COLOUR, (a.ident,)))
    still_missing = []
    for a in missing:
        if _faint(a, gs, ns.img):
            rows.append(Row(f"{a.ident} {a.kind} {hexc(a.colour)} present", f"{a.w}x{a.h} px at {a.box[0]},{a.box[1]}",
                            "present but too soft to measure", "must exist", True, (a.ident,)))
            continue
        still_missing.append(a)
        rows.append(Row(f"{a.ident} {a.kind} {hexc(a.colour)} present", f"{a.w}x{a.h} px at {a.box[0]},{a.box[1]}",
                        "MISSING", "must exist", False, (a.ident,)))
    for b in extra:
        rows.append(Row(f"extra {b.kind} {hexc(b.colour)} (not in the original)", "none",
                        f"{b.w}x{b.h} px at {b.box[0]},{b.box[1]}", "none", False, ("+" + b.ident,)))
    ref = _texture_ref(gs)
    tg = _texture(gs.img, gs.element_mask, ref)
    tn = _texture(ns.img, gs.element_mask if gs.img.shape == ns.img.shape else ns.element_mask, ref)
    for name, a, b in zip(("top third", "middle third", "bottom third"), tg, tn):
        if a is None and b is None:
            continue
        ok = a is not None and b is not None and abs(a - b) <= TOL_TEXTURE
        rows.append(Row(f"texture density {name}", "n/a" if a is None else f"{a}%", "n/a" if b is None else f"{b}%",
                        f"±{TOL_TEXTURE:g} points", ok))
    return rows, gs, ns, pairs, still_missing, extra


def side_by_side(rows: list[Row], gs: Scan, ns: Scan, pairs, missing, extra, path: Path) -> Path:
    bad = {i for r in rows if not r.ok for i in r.ids}
    ga, na = gs.img[..., ::-1].copy(), ns.img[..., ::-1].copy()
    red, green, orange = (40, 40, 230), (60, 190, 60), (0, 140, 255)

    def draw(im, e, col, tag):
        cv2.rectangle(im, (e.box[0], e.box[1]), (e.box[2], e.box[3]), col, 3)
        cv2.putText(im, tag, (e.box[0] + 4, e.box[1] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    for a, b in pairs:
        c = red if a.ident in bad else green
        draw(ga, a, c, a.ident); draw(na, b, c, a.ident)
    for a in missing:
        draw(ga, a, red, a.ident + " MISSING")
    for b in extra:
        draw(na, b, orange, "extra")
    h = max(ga.shape[0], na.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    both = np.hstack([pad(ga), pad(na)])
    if both.shape[1] > 2400:
        both = cv2.resize(both, (1200, round(both.shape[0] * 1200 / both.shape[1])), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), both)
    return path


def table_md(rows: list[Row], new: str, golden: str) -> str:
    fails = [r for r in rows if not r.ok]
    head = (f"# {Path(new).name} vs golden {Path(golden).name}: "
            + (f"FAIL ({len(fails)} of {len(rows)} rows)" if fails else f"PASS ({len(rows)} rows)"))
    out = [head, "", "Pixels at 1080 px wide. Boxes drawn on the picture: red = fails, green = passes, orange = extra.", "",
           "| element | original | new | tolerance | verdict |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.element} | {r.original} | {r.new} | {r.tol} | {'pass' if r.ok else '**FAIL**'} |")
    return "\n".join(out)


def run(new: str, golden: str, out: str | None = None) -> tuple[bool, str]:
    """Compare two pictures. Writes `<out>.md` and a side-by-side `.png` beside it; returns (ok, markdown)."""
    n, g = Path(new).expanduser(), Path(golden).expanduser()
    rows, gs, ns, pairs, missing, extra = compare(load(g), load(n))
    md_path = Path(out).expanduser() if out else n.with_name(n.stem + ".vs-golden.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    png = side_by_side(rows, gs, ns, pairs, missing, extra, md_path.with_suffix(".png"))
    md = table_md(rows, str(n), str(g)) + f"\n\nside-by-side picture (golden left): {png}"
    md_path.write_text(md + "\n")
    return all(r.ok for r in rows), md + f"\nwritten: {md_path}"
