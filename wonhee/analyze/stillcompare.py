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
TOL_PAGE_COLOUR = 24    # wider: the page-colour row is a mean over a whole backdrop area, not one clean edge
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


def _combined_centres(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One palette for a golden/new pair, picked from both pictures' pixels together, so the same literal colour
    always gets the same id in both scans."""
    pa = a.reshape(-1, 3)[::11].astype(np.float32)
    pb = b.reshape(-1, 3)[::11].astype(np.float32)
    return _init_centres(np.concatenate([pa, pb]), K)


def _shared_merge(centres: np.ndarray, lab_g: np.ndarray, lab_n: np.ndarray) -> np.ndarray:
    """Which centres merge, decided once from both pictures' combined colour counts, so two scans of the same
    shared centres never disagree on which ids are one colour."""
    n = len(centres)
    size = lab_g.size + lab_n.size
    cnt = (np.bincount(lab_g.ravel(), minlength=n) + np.bincount(lab_n.ravel(), minlength=n)).astype(np.float64)
    big = cnt >= 0.05 * size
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
    return np.array([roots.index(find(i)) for i in range(n)], np.int32)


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


def _is_fringe(fine: np.ndarray, lab: np.ndarray, pal: np.ndarray, b, blend, i: int) -> bool:
    """A thin piece with two different colours on its two sides is the edge between them. Text has one colour
    (its background) all round it — but a grainy/paper-textured photo quantises its own flat background into
    several near-identical ids (checked: a real deck's white caption card reads as ids 0 and 1, a few pixels apart
    in colour, salt-and-pepper across every few pixels), and bold kerned letters put another letter's ink, or its
    own anti-aliased edge id, in the ring too. None of those is a second real neighbour colour, so ids within
    MERGE_RGB of each other (including this piece's own id) are pooled as one neighbour before the dominant share
    is read — only a ring genuinely split between two unrelated colours still reads as fringe."""
    x0, y0, x1, y1 = max(0, b[0] - 4), max(0, b[1] - 4), b[2] + 4, b[3] + 4
    piece = fine[y0:y1, x0:x1]
    ring = cv2.dilate(piece, np.ones((3, 3), np.uint8), iterations=2) & (1 - piece)
    nb = lab[y0:y1, x0:x1][ring > 0]
    nb = nb[~np.isin(nb, blend)]
    if nb.size < 8:
        return False
    ids, counts = np.unique(nb, return_counts=True)
    parent = {int(x): int(x) for x in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in ids:
        for b2 in ids:
            if a < b2 and np.abs(pal[a] - pal[b2]).max() < MERGE_RGB:
                parent[find(int(b2))] = find(int(a))
    groups: dict[int, int] = {}
    for idv, c in zip(ids, counts):
        r = find(int(idv))
        groups[r] = groups.get(r, 0) + int(c)
    return max(groups.values()) / nb.size < 0.75


def _boxes_of(mask: np.ndarray):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3]), int(s[4])) for s in st[1:]]


def _median_pal(img: np.ndarray, lab: np.ndarray, n_ids: int) -> np.ndarray:
    pal = np.zeros((n_ids, 3), np.float32)
    flat = img.reshape(-1, 3)
    lf = lab.ravel()
    for i in range(n_ids):
        sel = flat[lf == i]
        if len(sel):
            pal[i] = np.median(sel[::7], 0)
    return pal


def scan(img: np.ndarray) -> Scan:
    """Scan one picture on its own (its own palette). `compare()` below shares one palette and one merge decision
    between golden and new instead, so editing one region of the new picture cannot shift how an untouched region
    elsewhere is grouped (an id picked from this image's own colour counts would not exist, or would merge
    differently, in the other image's independent scan)."""
    centres = _palette(img)
    lab = _labels(img, centres)
    _, _, lab = _merge(centres, lab)
    pal = _median_pal(img, lab, lab.max() + 1)
    return _classify(img, pal, lab)


def _classify(img: np.ndarray, pal: np.ndarray, lab: np.ndarray) -> Scan:
    """Everything after a picture's pixels are already assigned a (shared or own) colour id: opening, backdrop,
    blend and element extraction. `pal` and `lab` may come from this image alone, or from a basis shared with
    another picture (`compare()`)."""
    k9 = np.ones((OPEN, OPEN), np.uint8)
    opened, opened_area = {}, np.zeros(len(pal))
    for i in range(len(pal)):
        o = cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_OPEN, k9)
        opened[i] = o
        opened_area[i] = o.sum()
    share = np.bincount(lab.ravel(), minlength=len(pal)).astype(np.float64) / lab.size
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
        if i == s.ground or i in s.blend:
            continue
        # a colour classified `backdrop` because most of its pixel mass is scattered (texture, or a thin stroke
        # repeated in several unrelated places) still gets its small solid pieces read as text: only the big
        # "opened" blobs of a backdrop colour are assumed to be the texture/page and skipped, never a thin caption.
        mask_i = (lab == i).astype(np.uint8)
        members = []                            # (box, solid?)
        if i not in backdrop:
            for b in _boxes_of(opened[i]):
                if b[4] >= min_area // 4:
                    members.append((b, True))
        fine = mask_i & ~cv2.dilate(opened[i], k3)
        for b in _boxes_of(fine):
            if max(b[2] - b[0], b[3] - b[1]) > DOT_MAX and not _is_fringe(fine, lab, pal, b, s.blend, i):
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
    resize, hard JPEG), or has the content actually changed? A colour check alone cannot tell: new ink of the same
    colour, in roughly the same box (an edited caption kept its font and its card), reads as "the old colour is
    still mostly there" even though every letter is different — so this compares *structure*, not colour: the
    golden crop and the new crop at the same box, mean-centred and correlated. A blur, a resize or a JPEG q90 pass
    barely moves where the dark and light pixels sit, so the correlation stays high; different letters move the
    strokes to different pixels and the correlation collapses, even when the ink colour, the box and the
    background are all unchanged."""
    x0, y0, x1, y1 = a.box
    if new_img.shape != gs.img.shape:
        return False
    pad = 2
    gy0, gy1 = max(0, y0 - pad), min(gs.img.shape[0], y1 + pad)
    gx0, gx1 = max(0, x0 - pad), min(gs.img.shape[1], x1 + pad)
    if gy1 - gy0 < 3 or gx1 - gx0 < 3:
        return False
    g_crop = gs.img[gy0:gy1, gx0:gx1].astype(np.float64).mean(2)
    n_crop = new_img[gy0:gy1, gx0:gx1].astype(np.float64).mean(2)
    g_c, n_c = g_crop - g_crop.mean(), n_crop - n_crop.mean()
    denom = np.linalg.norm(g_c) * np.linalg.norm(n_c)
    if denom < 1e-6:
        return False
    return float((g_c * n_c).sum() / denom) >= 0.6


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


def _scan_pair(golden: np.ndarray, new: np.ndarray) -> tuple[Scan, Scan]:
    """Scan both pictures off one shared palette and one shared merge decision (`_combined_centres`,
    `_shared_merge`): the same literal colour gets the same id, and the same pair of ids merges, in both scans.
    Without this, editing one small region of `new` can shift its own independent colour-count palette enough to
    relabel an untouched region elsewhere differently from how golden's scan labelled the same pixels, and a part
    of the picture nobody touched reports a false fail."""
    centres = _combined_centres(golden, new)
    lab_g, lab_n = _labels(golden, centres), _labels(new, centres)
    remap = _shared_merge(centres, lab_g, lab_n)
    lab_g, lab_n = remap[lab_g], remap[lab_n]
    n_ids = int(max(lab_g.max(), lab_n.max())) + 1
    pal_g, pal_n = _median_pal(golden, lab_g, n_ids), _median_pal(new, lab_n, n_ids)
    return _classify(golden, pal_g, lab_g), _classify(new, pal_n, lab_n)


def compare(golden: np.ndarray, new: np.ndarray):
    """Returns (rows, scan_golden, scan_new, pairs, missing, extra)."""
    gs, ns = _scan_pair(golden, new)
    rows: list[Row] = []
    ga, na = golden.shape[1] / golden.shape[0], new.shape[1] / new.shape[0]
    rows.append(Row("picture shape (width / height)", f"{ga:.3f}", f"{na:.3f}", "1%", abs(ga - na) / ga < 0.01))
    # main colours: the page colour here; every element's own colour is a row of that element below. gs and ns
    # share one palette (_scan_pair), so every backdrop id is the same id in both; read the mean over the union
    # of them all, not one id alone. A resize blurs a dot pattern into the page it sits on, and a shared quantiser
    # can tip a blurred pixel either side of the page/dot boundary differently in the two pictures, reshuffling
    # how much area each single backdrop id ends up with (checked: +24% for one id after a half-size round trip)
    # — but the union of every backdrop id together still covers the same underlying wash either way, so its mean
    # barely moves (9.8 of 255 on that same round trip, against a lone id's 41).
    gc = gs.img[np.isin(gs.lab, gs.backdrop)].astype(np.float64).mean(0)
    nc = ns.img[np.isin(ns.lab, gs.backdrop)].astype(np.float64).mean(0)
    rows.append(Row(f"page colour {hexc(gc)}", hexc(gc), hexc(nc), f"±{TOL_PAGE_COLOUR}",
                    int(np.abs(nc - gc).max()) <= TOL_PAGE_COLOUR))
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
