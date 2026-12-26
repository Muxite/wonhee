"""Which pixels a mask covers. Every mask ends up as a soft 0..1 map of the whole frame at proxy size.

Named things (sky, tram, building, person, road) come from OneFormer trained on COCO panoptic (MIT, runs on the CPU in
about 14 s the first time per photo, then cached on disk). Words it does not know go to Grounding-DINO + SAM when the GPU has room.
Edges are then snapped to the photo's own edges, so a mask does not glow past a roofline.
"""
from __future__ import annotations

import hashlib
import threading

import cv2
import numpy as np

from wonhee.darkroom import raw
from wonhee.darkroom.recipe import Mask, Recipe

F = np.float32
SEG_ID = "shi-labs/oneformer_coco_swin_large"
SEG_VERSION = 1
# everyday words -> the model's own classes. COCO has no tram: it calls one a bus or a train
WORDS = {
    "sky": ("sky-other-merged",), "tram": ("train", "bus"), "streetcar": ("train", "bus"), "train": ("train",),
    "bus": ("bus",), "vehicles": ("car", "bus", "truck", "train", "motorcycle", "bicycle"), "cars": ("car", "truck"),
    "car": ("car", "truck"), "people": ("person",), "person": ("person",),
    "building": ("building-other-merged", "house", "wall-brick", "wall-stone", "wall-other-merged", "roof", "window-other"),
    "buildings": ("building-other-merged", "house", "wall-brick", "wall-stone", "wall-other-merged", "roof", "window-other"),
    "sign": ("banner", "tv", "stop sign"), "signs": ("banner", "tv", "stop sign"), "screens": ("banner", "tv"),
    "road": ("road", "pavement-merged", "railroad", "platform"), "street": ("road", "pavement-merged", "railroad"),
    "ground": ("road", "pavement-merged", "railroad", "platform", "dirt-merged", "sand", "gravel", "snow", "grass-merged",
               "floor-wood", "floor-other-merged"),
    "trees": ("tree-merged", "potted plant", "flower", "grass-merged"), "tree": ("tree-merged",),
    "plants": ("tree-merged", "potted plant", "flower", "grass-merged"), "water": ("water-other", "sea", "river"),
    "mountain": ("mountain-merged", "rock-merged"), "lights": ("light", "traffic light"),
    "food": ("banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
             "food-other-merged", "fruit"),
    "table": ("dining table", "table-merged"),
}
_seg: dict = {}
_lock = threading.Lock()


def _model() -> dict:
    with _lock:
        if not _seg:
            import torch
            from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

            from wonhee.edit.mask import _pretrained
            _seg.update(torch=torch, proc=_pretrained(OneFormerProcessor, SEG_ID),
                        model=_pretrained(OneFormerForUniversalSegmentation, SEG_ID).eval())
    return _seg


def release() -> None:
    with _lock:
        _seg.clear()


def segment(rgb: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    """Class id per pixel and the names of the ids."""
    from PIL import Image
    m = _model()
    x = m["proc"](images=Image.fromarray(rgb), task_inputs=["semantic"], return_tensors="pt")
    with m["torch"].inference_mode():
        o = m["model"](**x)
    ids = m["proc"].post_process_semantic_segmentation(o, target_sizes=[rgb.shape[:2]])[0].numpy().astype(np.uint8)
    return ids, {int(k): v for k, v in m["model"].config.id2label.items()}


def _plain_view(session) -> np.ndarray:
    """An evenly lit view of the unedited frame for the models: masks must not move when a slider does."""
    a = session._pyramid("clean", session.fit(1280))
    y = float(np.percentile(a.max(2), 60))
    s = cv2.transform(a * F(np.clip(0.25 / max(y, 1e-4), 0.5, 16)), raw.M_SRGB_FROM_2020.astype(F))
    s = np.maximum(s, 0)
    s = s / (1 + 0.6 * s.max(2, keepdims=True))
    return (np.clip(raw.linear_to_srgb(s), 0, 1) * 255).astype(np.uint8)


def _cached(session, name: str, make) -> np.ndarray:
    """Model output for the unedited frame, on disk beside the developed photo."""
    key = ("model", name)
    if key not in session._masks:
        d = raw.cache_dir() / "masks"
        d.mkdir(parents=True, exist_ok=True)
        st = session.photo.path.stat()
        h = hashlib.sha256(f"{SEG_VERSION}|{raw.VERSION}|{session.photo.path.resolve()}|{st.st_size}|{int(st.st_mtime)}|"
                           f"{session.photo.size}|{name}".encode()).hexdigest()[:24]
        f = d / f"{h}.npy"
        if not f.exists():
            tmp = d / f"{h}.tmp.npy"
            np.save(tmp, make(_plain_view(session)))
            tmp.replace(f)
        session._masks[key] = np.load(f)
    return session._masks[key]


def classes(session) -> tuple[np.ndarray, dict[str, float]]:
    """The class map and what is in the photo: name -> share of the frame."""
    def make(rgb):
        ids, names = segment(rgb)
        (raw.cache_dir() / "masks").mkdir(parents=True, exist_ok=True)
        import json
        (raw.cache_dir() / "masks" / "names.json").write_text(json.dumps(names))
        return ids
    import json
    ids = _cached(session, "classes", make)
    names = {int(k): v for k, v in json.loads((raw.cache_dir() / "masks" / "names.json").read_text()).items()}
    u, n = np.unique(ids, return_counts=True)
    return ids, {names.get(int(i), "?"): float(c / ids.size) for i, c in zip(u, n)}


def things(session) -> list[str]:
    """Words that would find something in this photo, biggest first."""
    _, have = classes(session)
    seen, out = set(), []
    for w, cl in WORDS.items():
        share = sum(have.get(c, 0) for c in cl)
        key = tuple(c for c in cl if have.get(c, 0) > 0.002)
        if share > 0.003 and key not in seen:
            seen.add(key)
            out.append((share, w))
    return [w for _, w in sorted(out, reverse=True)]


def _thing(session, what: str) -> np.ndarray:
    import json
    words = [w.strip().lower() for w in what.split(",") if w.strip()]
    if not words:
        raise ValueError("say what the mask is of, for example what=tram")
    ids, _ = classes(session)
    names = {v: int(k) for k, v in json.loads((raw.cache_dir() / "masks" / "names.json").read_text()).items()}
    out = np.zeros(ids.shape, F)
    for w in words:
        cl = WORDS.get(w) or ((w,) if w in names else None)
        if cl:
            out = np.maximum(out, np.isin(ids, [names[c] for c in cl if c in names]).astype(F))
            continue

        def ask(rgb, w=w):
            from wonhee.edit import mask as em
            if not em.gpu_available():
                raise RuntimeError(f"{w!r} is not a word the quick model knows ({', '.join(WORDS)}), and the model that "
                                   "takes any word needs 1.8 GB of free GPU memory. Use one of those, or brush it")
            m = em.subject_text(rgb[..., ::-1].copy(), w, feather=0)
            return np.zeros(rgb.shape[:2], F) if m is None else m
        out = np.maximum(out, _cached(session, f"text:{w}", ask))
    return out


def _subject(session) -> np.ndarray:
    def make(rgb):
        from wonhee.config import get_settings
        from wonhee.edit import mask as em
        return em.subject(rgb[..., ::-1].copy(), get_settings().home / "models", "object", feather=0)
    return _cached(session, "subject", make)


def _depth(session) -> np.ndarray:
    def make(rgb):
        from wonhee.analyze import depth
        return depth.depth(rgb[..., ::-1].copy())
    return _cached(session, "depth", make)


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def shape(session, r: Recipe, m: Mask, g) -> np.ndarray:
    """One mask before inverting and before `within`, at proxy size."""
    h, w = g.lin.shape[:2]
    L = max(h, w)
    soft = m.feather / 100
    if m.kind in ("subject", "thing", "sky", "depth"):
        a = {"subject": _subject, "depth": _depth, "sky": lambda s: _thing(s, "sky"),
             "thing": lambda s: _thing(s, m.what)}[m.kind](session)
        a = cv2.resize(a.astype(F), (w, h), interpolation=cv2.INTER_AREA)
        mat = session.matrix(r, w, h)
        if mat is not None:
            a = cv2.warpPerspective(a, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if m.kind == "depth":
            lo, hi = m.range
            f = 0.02 + 0.3 * soft
            return (_smooth((a - lo) / f + 1) * _smooth((hi - a) / f + 1)).astype(F)
        from wonhee.darkroom.engine import guide_fit, luma
        y = np.cbrt(np.maximum(luma(g.lin), 0))
        c = guide_fit(y, a, max(2, L // 170), 4e-4)  # snap to the photo's edges
        a = _smooth((c[..., 0] * y + c[..., 1] - 0.15) / 0.7)
        s = L * 0.03 * soft * soft
        return cv2.GaussianBlur(a.astype(F), (0, 0), s) if s > 0.4 else a.astype(F)
    yy, xx = np.mgrid[:h, :w].astype(F)
    xx, yy = (xx + 0.5) / w, (yy + 0.5) / h
    if m.kind == "all":
        return np.ones((h, w), F)
    if m.kind == "linear":  # full at a, gone at b
        ax, ay, bx, by = m.a[0] * w, m.a[1] * h, m.b[0] * w, m.b[1] * h
        dx, dy = bx - ax, by - ay
        t = ((xx * w - ax) * dx + (yy * h - ay) * dy) / max(dx * dx + dy * dy, 1e-6)
        return _smooth(1 - t).astype(F)
    if m.kind == "radial":
        d = np.hypot((xx - m.a[0]) / max(m.b[0], 1e-3), (yy - m.a[1]) / max(m.b[1], 1e-3))
        return _smooth((1 - d) / max(soft, 0.02) + 0.0).astype(F)
    if m.kind == "luma":
        from wonhee.darkroom.engine import luma
        y = np.clip(raw.linear_to_srgb(np.clip(luma(g.lin), 0, 1)), 0, 1)
        lo, hi = m.range
        f = 0.02 + 0.3 * soft
        a = _smooth((y - lo) / f + 1) * _smooth((hi - y) / f + 1)
        return cv2.GaussianBlur(a.astype(F), (0, 0), 1.0)
    if m.kind == "colour":
        from wonhee.darkroom.engine import oklab
        lab = oklab(np.maximum(g.lin / (1 + g.lin), 0))
        hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
        lo, hi = m.range
        mid, half = (lo + ((hi - lo) % 360) / 2) % 360, ((hi - lo) % 360) / 2
        d = np.abs((hue - mid + 180) % 360 - 180)
        f = 3 + 30 * soft
        a = _smooth((half - d) / f + 1) * _smooth(np.hypot(lab[..., 1], lab[..., 2]) / 0.05 - 0.3)
        return cv2.GaussianBlur(a.astype(F), (0, 0), 1.5)
    a = np.zeros((h, w), F)  # brush
    for s in m.strokes:
        pts = (np.array(s.pts, F).reshape(-1, 2) * [w, h] * 16).round().astype(np.int32)
        layer = np.zeros((h, w), F)
        if len(pts) == 1:
            cv2.circle(layer, tuple(int(v) for v in pts[0]), max(1, round(s.r * L * 16)), 1.0, -1, shift=4)
        elif len(pts):
            cv2.polylines(layer, [pts[:, None]], False, 1.0, max(1, round(2 * s.r * L)), cv2.LINE_8, shift=4)
        sg = s.r * L * 0.5 * soft
        if sg > 0.3:
            layer = cv2.GaussianBlur(layer, (0, 0), sg)
        a = a * (1 - layer) if s.erase else np.maximum(a, layer)
    return a


def build(session, r: Recipe, g) -> dict[str, np.ndarray]:
    by = {m.name: m for m in r.masks}
    done: dict[str, np.ndarray] = {}

    def one(name: str) -> np.ndarray:
        if name not in done:
            m = by[name]
            a = shape(session, r, m, g)
            if m.invert:
                a = 1 - a
            if m.within:
                a = a * one(m.within)
            done[name] = np.clip(a, 0, 1).astype(F)
        return done[name]
    need = [m.name for m in r.masks if m.on]
    for n in need:
        one(n)
    return done
