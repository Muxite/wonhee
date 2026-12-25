"""Animated photo stack: stills of a clip (or photos) land one after another as framed prints on a blurred,
saturated backdrop of the current photo, earlier prints piling up underneath (Muk 12-18: framing, positioning, how
they appear, transitions). Replaces the project scripts foodstack19/20/21.py and sharp19.py of wakeup-christmas.

Two parts, both CPU-only and DB-free:
- `sharpest` picks the crispest frames of a clip (variance of the Laplacian on the centre two thirds at half size,
  every third frame, picks at least `gap` s apart). The same measure the old sharp19.py used, but it keeps only the
  scores while scanning and decodes just the winners, so a 4K clip does not sit in RAM.
- `render` turns a spec (cards: source, time or "sharp" pick, frame style, entrance, size, angle, spot) into an mp4.
  Each card's graded print and its backdrop are prepared once and the full-size still is dropped before the next
  card is decoded, so the peak is a few prints, not every still at source size.

Frames, not seconds, are the unit: a card's slot is `beats` half-beats long and entrances last 4 frames."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

FRAMES = ("polaroid", "thin", "bleed")
ENTRANCES = ("pop", "slide_r", "slide_l", "drop", "spin", "punch")
_BORDER = {"polaroid": (20, 54), "thin": (9, 9)}


def _scores(clip: Path, step: int = 3) -> tuple[list[tuple[float, float, int]], float]:
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            h, w = g.shape
            g = cv2.resize(g[h // 6:5 * h // 6, w // 6:5 * w // 6], None, fx=0.5, fy=0.5)
            out.append((float(cv2.Laplacian(g, cv2.CV_64F).var()), i / fps, i))
        i += 1
    cap.release()
    return out, fps


def sharpest(clip: Path, n: int = 3, gap: float = 0.8, step: int = 3) -> list[dict]:
    """The `n` crispest frames of `clip`, best first, each at least `gap` s from the better ones:
    [{"t": seconds, "frame": index, "sharp": Laplacian variance}]. Nothing but the scores is held while scanning."""
    scores, _ = _scores(Path(clip), step)
    scores.sort(key=lambda s: -s[0])
    picked: list[tuple[float, float, int]] = []
    for s in scores:
        if all(abs(s[1] - p[1]) > gap for p in picked):
            picked.append(s)
        if len(picked) == n:
            break
    return [{"t": round(t, 3), "frame": i, "sharp": round(s, 1)} for s, t, i in picked]


def grab(src: Path, t: float | None, frame: int | None = None) -> np.ndarray:
    """A BGR frame: the image itself (t None), the clip's frame number `frame`, or the clip at `t` seconds."""
    if t is None:
        im = cv2.imread(str(src))
        if im is None:
            raise ValueError(f"cannot read image {src}")
        return im
    cap = cv2.VideoCapture(str(src))
    if frame is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read {src} at {t}s")
    return f


def grade(f: np.ndarray) -> np.ndarray:
    """The food grade: slight lift, unsharp, soft S-curve, +38% saturation, a touch warm. BGR uint8 -> float 0-1."""
    x = f.astype(np.float32) / 255
    x = x ** 0.94
    x = x + (x - cv2.GaussianBlur(x, (0, 0), 3)) * 0.55
    x = np.clip(x, 0, 1)
    x = x * x * (3 - 2 * x) * 0.35 + x * 0.65
    hsv = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.38, 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    x[..., 2] *= 1.05
    x[..., 0] *= 0.95
    return np.clip(x, 0, 1)


def crop_to(img: np.ndarray, aspect: float, crop) -> np.ndarray:
    """Crop to `aspect` (w/h); `crop` = (cx, cy, height fraction) of the source, default the whole centre."""
    h, w = img.shape[:2]
    cx, cy, hf = crop if crop else (0.5, 0.5, 1.0)
    ch = round(h * hf)
    cw = round(ch * aspect)
    if cw > w:
        cw = w
        ch = round(cw / aspect)
    y = int(min(max(cy * h - ch / 2, 0), h - ch))
    x = int(min(max(cx * w - cw / 2, 0), w - cw))
    return img[y:y + ch, x:x + cw]


def build_card(img: np.ndarray, size: tuple[int, int], c: dict) -> np.ndarray:
    """The print: crop, resize to `width` x the canvas width, then the frame (polaroid / thin / bleed)."""
    pic = crop_to(img, c["aspect"], c.get("crop"))
    cw = round(size[0] * c["width"])
    ch = round(cw / c["aspect"])
    pic = cv2.resize(pic, (cw, ch), interpolation=cv2.INTER_AREA)
    if c["frame"] == "bleed":
        return pic
    b, bot = _BORDER[c["frame"]]
    k = np.full((ch + b + bot, cw + 2 * b, 3), 0.97, np.float32)
    k[b:b + ch, b:b + cw] = pic
    return k


def backdrop(still: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The current photo, blurred, more saturated (x1.6), at 72% brightness, at canvas size."""
    w, h = size
    bg = cv2.GaussianBlur(cv2.resize(still, (w // 4, h // 4)), (0, 0), 9)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    hb = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_BGR2HSV)
    hb[..., 1] = np.clip(hb[..., 1] * 1.6, 0, 1)
    return cv2.cvtColor(hb, cv2.COLOR_HSV2BGR) * 0.72


def place(canvas: np.ndarray, k: np.ndarray, ang: float, cx: float, cy: float, zoom: float,
          shadow: bool = True) -> np.ndarray:
    h, w = canvas.shape[:2]
    h2, w2 = k.shape[:2]
    M = cv2.getRotationMatrix2D((w2 / 2, h2 / 2), ang, zoom)
    M[:, 2] += (w * cx - w2 / 2, h * cy - h2 / 2)
    lay = cv2.warpAffine(k, M, (w, h), flags=cv2.INTER_CUBIC)
    a = cv2.warpAffine(np.ones((h2, w2), np.float32), M, (w, h), flags=cv2.INTER_LINEAR)
    if shadow:
        sh = cv2.GaussianBlur(np.roll(a, (18, 14), axis=(0, 1)), (0, 0), 22) * 0.55
        canvas = canvas * (1 - sh[..., None])
    return lay * a[..., None] + canvas * (1 - a[..., None])


def pose(c: dict, fi: float, lt: float, hold: float) -> tuple[float, float, float, float, float]:
    """Where card c sits `fi` frames into its slot: (angle, cx, cy, zoom, smear px). Entrances ease out over 4 frames."""
    ang, cx, cy, ent = c["angle"], c["cx"], c["cy"], c["entrance"]
    push = 1 + 0.025 * lt / hold
    e = max(0.0, 1 - fi / 4) ** 2
    if ent == "slide_r":
        return ang, cx + 0.9 * e, cy, push, 60 * e
    if ent == "slide_l":
        return ang, cx - 0.9 * e, cy, push, 60 * e
    if ent == "drop":
        return ang + 6 * e, cx, cy - 0.8 * e, push, 0
    if ent == "spin":
        return ang + 160 * e, cx, cy, push * (1 - 0.5 * e), 0
    if ent == "punch":
        return ang, cx, cy, push * (1 + 0.18 * e), 0
    return ang * (1 + 1.6 * e), cx, cy, push * (1 + 0.3 * e), 0  # pop


def load_spec(path: Path) -> dict:
    spec = json.loads(Path(path).read_text())
    spec.setdefault("size", [1080, 1920])
    spec.setdefault("fps", 30)
    spec.setdefault("beat", 0.9230769230769231)
    spec.setdefault("pile", 3)
    for i, c in enumerate(spec["cards"]):
        c.setdefault("beats", 1)
        c.setdefault("crop", None)
        if c["frame"] not in FRAMES or c["entrance"] not in ENTRANCES:
            raise ValueError(f"card {i + 1}: frame {c['frame']!r} / entrance {c['entrance']!r} unknown")
    return spec


def resolve(spec: dict, root: Path, log=print) -> list[dict]:
    """Fill in each card's still: `t` a number (seconds), null (an image file) or "sharp" (the clip's crispest frame;
    `rank` picks which of the top `n`, default 0). Returns the cards with `t` and `frame` resolved."""
    out = []
    for i, c in enumerate(spec["cards"]):
        c = dict(c)
        if c.get("t") == "sharp":
            picks = sharpest(root / c["src"], n=c.get("rank", 0) + 1, gap=c.get("gap", 0.8))
            c["t"], c["frame_idx"] = picks[c.get("rank", 0)]["t"], picks[c.get("rank", 0)]["frame"]
            log(f"card {i + 1}: sharpest of {c['src']} at {c['t']}s")
        out.append(c)
    return out


def _slot_starts(cards: list[dict], hb: float) -> np.ndarray:
    return np.cumsum([0] + [c["beats"] * hb for c in cards])


def render(spec_path: Path, out: Path, root: Path | None = None, log=print) -> dict:
    spec = load_spec(spec_path)
    root = Path(root) if root else Path(spec_path).resolve().parent
    W, H = spec["size"]
    fps = spec["fps"]
    hb = spec["beat"] / 2
    cards = resolve(spec, root, log)
    prints, bgs = [], []
    for c in cards:  # one full-size still alive at a time
        g = grade(grab(root / c["src"], c["t"], c.get("frame_idx")))
        prints.append(build_card(g, (W, H), c))
        bgs.append(backdrop(g, (W, H)))
        del g
    starts = _slot_starts(cards, hb)
    n = round(starts[-1] * fps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "slow",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / fps
        k = min(int(np.searchsorted(starts, t, side="right") - 1), len(cards) - 1)
        lt = t - starts[k]
        fi = lt * fps
        c = cards[k]
        canvas = bgs[k]
        for j in range(max(0, k - spec["pile"]), k):  # the pile: framed prints stay under
            if cards[j]["frame"] != "bleed":
                canvas = place(canvas, prints[j], cards[j]["angle"], cards[j]["cx"], cards[j]["cy"], 1.0)
        ang, cx, cy, zoom, smear = pose(c, fi, lt, c["beats"] * hb)
        f = place(canvas, prints[k], ang, cx, cy, zoom, shadow=c["frame"] != "bleed")
        if smear > 1:  # whip smear while it slides
            f = cv2.blur(f, (int(smear) | 1, 1))
        if c["entrance"] in ("punch", "pop") and fi < 1:
            f = f * 0.5 + 0.5  # flash on the hard landings
        elif c["entrance"] in ("punch", "pop") and fi < 2:
            f = f * 0.8 + 0.2
        enc.stdin.write((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    if enc.returncode:
        raise RuntimeError(f"ffmpeg exited {enc.returncode}")
    return {"out": str(out), "frames": n, "seconds": round(float(starts[-1]), 3),
            "starts": [round(int(np.ceil(s * fps - 1e-9))) for s in starts[:-1]]}
