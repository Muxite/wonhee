"""The photobash scene spec: a plate and layers, rendered by the stage modules into one believable picture or clip.

An agent writes the spec (JSON or TOML), not code. Paths are relative to the spec file; `image` / `plate` may also be
an index into a list of images the caller passes (the node does that). Example (TOML)::

    plate = "road.jpg"
    [[layers]]
    image = "woman.jpg"            # any photo: the matte model cuts the subject out (or a PNG with alpha)
    matte = "birefnet-lite"        # birefnet | object | person | alpha | text:<prompt>
    place = { at = [0.42, 0.88], horizon = 0.46, real_height_m = 1.7 }
    harmony = { wb = 0.75, tone = 0.5 }
    shadow = { azimuth = -25, length = 0.7, cast = 0.5 }
    wrap = 0.3

`naive=True` renders the same placement as a plain paste (IS-Net mask, no refine, no decontamination, no harmony,
no shadow, no wrap): the "before" in every before/after.

A clip plate (mp4/mov/webm/mkv) is read through an ffmpeg pipe; the cut-out, placement, grade and shadow are worked
out once on the first frame, then each frame only darkens, composites, wraps and gets fresh grain, in a thread pool
(cv2 and numpy release the GIL), so the grade is steady and a 1080p frame costs tens of ms. A layer with `track`
(a `track.json` from `wonhee track`) follows the tracked box.
"""
from __future__ import annotations

import json
import subprocess
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wonhee.edit.composite import check as K, color as C, ground as G, harmonize as Hm, matte as Mt, place as P

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str | int
    matte: str = Field(default="birefnet-lite", description="birefnet-lite | birefnet | object | person | alpha | "
                                                            "text:<prompt>")
    mask: str | None = Field(default=None, description="a grey mask file to use instead of a model")
    refine: bool = True
    decontam: bool = True
    place: P.Placement = P.Placement()
    harmony: Hm.Harmony | None = Hm.Harmony()
    shadow: G.Shadow = G.Shadow()
    wrap: float = Field(default=0.3, ge=0, le=1)
    occlude: bool = False
    opacity: float = Field(default=1.0, ge=0, le=1)
    track: str | None = Field(default=None, description="track.json (wonhee track) the layer follows in a clip")


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plate: str | int
    layers: list[Layer] = Field(min_length=1)
    max_side: int | None = Field(default=None, ge=64, le=8192, description="resize the plate to this long side")
    seed: int = 0
    grain: float = Field(default=0.0, ge=0, le=20, description="extra grain over the whole frame (0..255 units)")
    seconds: float | None = Field(default=None, gt=0, description="clip plates: render only this long")
    naive: bool = False


def load(path: str | Path) -> tuple[Scene, Path]:
    p = Path(path).expanduser()
    raw = tomllib.loads(p.read_text()) if p.suffix.lower() == ".toml" else json.loads(p.read_text())
    return Scene.model_validate(raw), p.parent


def naive(s: Scene) -> Scene:
    """The same scene as a plain paste: the baseline every check and bench compares against."""
    layers = [l.model_copy(update={"matte": "object" if l.matte not in ("alpha",) and not l.mask else l.matte,
                                   "refine": False, "decontam": False, "harmony": None,
                                   "shadow": G.Shadow(cast=0, contact=0), "wrap": 0.0, "occlude": False})
              for l in s.layers]
    return s.model_copy(update={"layers": layers, "naive": True, "grain": 0.0})


def _path(ref: str | int, base: Path, images: list[Path] | None) -> Path:
    if isinstance(ref, int):
        if not images or ref >= len(images):
            raise ValueError(f"image index {ref} but only {len(images or [])} image(s) given")
        return images[ref]
    p = Path(ref).expanduser()
    return p if p.is_absolute() else base / p


def _read(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError(f"{p}: not a readable image")
    if im.dtype == np.uint16:
        im = (im / 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return im


def _fit_side(im: np.ndarray, side: int | None) -> np.ndarray:
    if not side or max(im.shape[:2]) <= side:
        return im
    k = side / max(im.shape[:2])
    return cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)


@dataclass
class Env:
    models_dir: Path
    cache_dir: Path | None = None
    depth_fn: Callable[[np.ndarray], np.ndarray] | None = None
    workers: int = 4


@dataclass
class Prepared:
    """One layer worked out against the first frame: everything a clip reuses per frame."""
    layer: Layer
    cut: Mt.Cutout
    placed: P.Placed
    fg: np.ndarray
    alpha: np.ndarray
    corr: Hm.Correction | None
    shadow: np.ndarray | None
    tint: np.ndarray | None
    report: dict = field(default_factory=dict)


def _cutouts(s: Scene, base: Path, images, env: Env) -> list[Mt.Cutout]:
    def one(l: Layer) -> Mt.Cutout:
        im = _read(_path(l.image, base, images))
        a = None
        if l.mask:
            m = cv2.imread(str(_path(l.mask, base, images)), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise ValueError(f"{l.mask}: not a readable mask")
            a = cv2.resize(m, (im.shape[1], im.shape[0])).astype(np.float32) / 255
        if l.matte == "alpha" and (im.ndim < 3 or im.shape[2] != 4) and a is None:
            raise ValueError(f"{l.image}: matte=alpha but the image has no alpha channel")
        return Mt.cutout(im, env.models_dir, model=l.matte if l.matte != "alpha" else "object", do_refine=l.refine,
                         decontam=l.decontam, cache_dir=env.cache_dir, alpha=a)
    # the ONNX sessions use every core already: two at a time overlaps I/O and the CPU-side pre/post work only
    with ThreadPoolExecutor(max_workers=min(2, len(s.layers))) as ex:
        return list(ex.map(one, s.layers))


def prepare(s: Scene, plate: np.ndarray, cuts: list[Mt.Cutout], env: Env) -> list[Prepared]:
    """Place, occlude, fit the grade and draw the shadow mask of every layer, back to front, on `plate`."""
    out = []
    comp = plate
    for i, (l, cut) in enumerate(zip(s.layers, cuts)):
        t0 = time.perf_counter()
        placed = P.place(cut.fg, cut.alpha, l.place, plate.shape[:2])
        rep: dict = {"matte": cut.report, "model": cut.model, "scale": round(placed.scale, 4),
                     "height_px": round(placed.height_px, 1), "overflow": placed.overflow,
                     "foot": [round(placed.foot[0] / plate.shape[1], 4), round(placed.foot[1] / plate.shape[0], 4)],
                     "bbox": None if placed.bbox is None else [round(placed.bbox[0] / plate.shape[1], 4),
                                                              round(placed.bbox[1] / plate.shape[0], 4),
                                                              round(placed.bbox[2] / plate.shape[1], 4),
                                                              round(placed.bbox[3] / plate.shape[0], 4)]}
        alpha = placed.alpha
        if l.occlude and env.depth_fn is not None and placed.bbox is not None:
            alpha, rep["occlusion"] = P.occlusion(comp, placed, env.depth_fn)
        fg, corr = placed.fg, None
        if l.harmony is not None and placed.bbox is not None:
            corr = Hm.fit(fg, alpha, comp, l.harmony, placed.bbox)
            fg, alpha = Hm.apply(fg, alpha, corr, bbox=placed.bbox, grain=False)
            rep["harmony"] = corr.to_json()
        sh = tint = None
        if l.shadow.cast > 0 or l.shadow.contact > 0:
            sh = G.shadow_mask(alpha, placed.foot, placed.height_px, l.shadow)
            tint = G.tint(comp, l.shadow.tint)
        rep["ms_prepare"] = round((time.perf_counter() - t0) * 1000, 1)
        pr = Prepared(l, cut, placed, fg, alpha, corr, sh, tint, rep)
        out.append(pr)
        comp = composite_layer(comp, pr, seed=s.seed + i)
    return out


def _bbox(a: np.ndarray, pad: int = 4):
    ys, xs = np.nonzero(a > 0.002)
    if not ys.size:
        return None
    H, W = a.shape
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad))


def composite_layer(comp: np.ndarray, pr: Prepared, *, seed: int, under: list | None = None) -> np.ndarray:
    """Shadow, then the element over, then light wrap. `under` (a list) receives the plate as it was under the
    element (shadow included), which the halo check needs."""
    base = G.darken(comp, pr.shadow, pr.tint) if pr.shadow is not None else comp
    if under is not None:
        under.append(base)
    fg = pr.fg
    if pr.corr is not None and pr.corr.grain > 0.2:
        fg = Hm.add_grain(fg, pr.alpha, pr.corr.grain, seed, _bbox(pr.alpha))
    a = (pr.alpha * pr.layer.opacity)[..., None]
    out = fg * a + base * (1 - a)
    if pr.layer.wrap > 0:
        out = G.light_wrap(out, base, pr.alpha * pr.layer.opacity, pr.layer.wrap, pr.placed.height_px)
    return out.astype(np.float32)


def _finish(comp: np.ndarray, s: Scene, seed: int) -> np.ndarray:
    if s.grain > 0:
        rng = np.random.default_rng(10_000 + seed)
        comp = comp + rng.standard_normal(comp.shape[:2]).astype(np.float32)[..., None] * (s.grain / 255)
    return np.clip(comp, 0, 1)


@dataclass
class Still:
    image: np.ndarray            # uint8 BGR
    layers: list[dict]           # per layer: stage report + checks
    timings: dict


def render(s: Scene, base: Path, env: Env, *, images: list[Path] | None = None) -> Still:
    """Render a still scene; every layer is checked as it lands (see check.py)."""
    t = {}
    t0 = time.perf_counter()
    plate_p = _path(s.plate, base, images)
    if plate_p.suffix.lower() in VIDEO_EXT:
        raise ValueError("the plate is a clip: use render_clip")
    plate = C.to_float(_fit_side(_read(plate_p), s.max_side))
    t["load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    t1 = time.perf_counter()
    cuts = _cutouts(s, base, images, env)
    t["matte_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    t2 = time.perf_counter()
    prepared = prepare(s, plate, cuts, env)
    t["prepare_ms"] = round((time.perf_counter() - t2) * 1000, 1)
    t3 = time.perf_counter()
    comp = plate
    reports = []
    for i, pr in enumerate(prepared):
        under: list = []
        comp = composite_layer(comp, pr, seed=s.seed + i, under=under)
        chk = K.layer_metrics(comp, under[0], pr.alpha, matte=pr.cut.report, overflow=pr.placed.overflow,
                              ring=pr.layer.harmony.ring if pr.layer.harmony else 0.6)
        reports.append({**pr.report, "check": chk})
    comp = _finish(comp, s, s.seed)
    t["composite_ms"] = round((time.perf_counter() - t3) * 1000, 1)
    t["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return Still(C.to_u8(comp), reports, t)


# ---------------------------------------------------------------- clips

def _probe(p: Path) -> tuple[int, int, float, float]:
    out = subprocess.run(["ffprobe", "-protocol_whitelist", "file,pipe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(p)],
                         capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    st = d["streams"][0]
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    return int(st["width"]), int(st["height"]), num / max(den, 1), float(d.get("format", {}).get("duration") or 0)


def _track_boxes(path: Path) -> tuple[dict[int, list[int]], tuple[int, int]]:
    d = json.loads(path.read_text())
    return {r["f"]: r["box"] for r in d["frames"] if r.get("box")}, tuple(d["size"])  # type: ignore[return-value]


def render_clip(s: Scene, base: Path, env: Env, dest: Path, *, images: list[Path] | None = None,
                progress=None) -> dict:
    plate_p = _path(s.plate, base, images)
    W0, H0, fps, dur = _probe(plate_p)
    k = min(1.0, (s.max_side or max(W0, H0)) / max(W0, H0))
    W, H = (round(W0 * k) // 2) * 2, (round(H0 * k) // 2) * 2
    seconds = min(dur, s.seconds) if s.seconds else dur
    n_frames = max(1, int(round(seconds * fps)))
    dec = subprocess.Popen(["ffmpeg", "-protocol_whitelist", "file,pipe", "-v", "error", "-i", str(plate_p),
                            "-t", f"{seconds:.3f}", "-vf", f"scale={W}:{H}:flags=lanczos", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-protocol_whitelist", "file,pipe,fd", "-v", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-", "-i", str(plate_p),
                            "-map", "0:v", "-map", "1:a?", "-t", f"{seconds:.3f}", "-c:v", "libx264", "-crf", "17",
                            "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(dest)],
                           stdin=subprocess.PIPE)
    size = W * H * 3
    t0 = time.perf_counter()
    first = dec.stdout.read(size)
    if len(first) != size:
        raise ValueError(f"{plate_p}: no frames")
    f0 = C.to_float(np.frombuffer(first, np.uint8).reshape(H, W, 3))
    cuts = _cutouts(s, base, images, env)
    prepared = prepare(s, f0, cuts, env)
    tracks = {}
    for i, pr in enumerate(prepared):
        if pr.layer.track:
            boxes, (tw, th) = _track_boxes(_path(pr.layer.track, base, images))
            b0 = boxes.get(min(boxes)) if boxes else None
            if b0:
                tracks[i] = (boxes, tw, th, b0)
    prep_ms = (time.perf_counter() - t0) * 1000

    def frame_at(idx: int, raw: bytes) -> bytes:
        comp = C.to_float(np.frombuffer(raw, np.uint8).reshape(H, W, 3))
        for i, pr in enumerate(prepared):
            if i in tracks and idx in tracks[i][0]:
                pr = _moved(pr, tracks[i], idx, (H, W))
            comp = composite_layer(comp, pr, seed=s.seed + i + 7919 * idx)
        return C.to_u8(_finish(comp, s, s.seed + idx)).tobytes()

    done = 0
    with ThreadPoolExecutor(max_workers=env.workers) as ex:
        pending = [ex.submit(frame_at, 0, first)]
        idx = 1
        while pending:
            while len(pending) < env.workers * 2 and idx < n_frames:
                raw = dec.stdout.read(size)
                if len(raw) != size:
                    n_frames = idx
                    break
                pending.append(ex.submit(frame_at, idx, raw))
                idx += 1
            enc.stdin.write(pending.pop(0).result())
            done += 1
            if progress and done % 60 == 0:
                progress(f"photobash: frame {done}/{n_frames}")
    dec.kill()
    dec.wait()
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    wall = time.perf_counter() - t0
    return {"frames": done, "size": [W, H], "fps": round(fps, 3), "prepare_ms": round(prep_ms, 1),
            "ms_per_frame": round((wall * 1000 - prep_ms) / max(done, 1), 1),
            "layers": [pr.report for pr in prepared]}


def _moved(pr: Prepared, tr, idx: int, hw) -> Prepared:
    """The layer shifted (and scaled) with its tracked box: same grade, shadow redrawn at the new place."""
    boxes, tw, th, b0 = tr
    b = boxes[idx]
    H, W = hw
    sx, sy = W / tw, H / th
    dx = ((b[0] + b[2]) / 2 - (b0[0] + b0[2]) / 2) * sx
    dy = (b[3] - b0[3]) * sy
    ks = max(1e-3, (b[3] - b[1]) / max(1, b0[3] - b0[1]))
    M = np.float32([[ks, 0, 0], [0, ks, 0]])
    fx, fy = pr.placed.foot
    M[0, 2] = fx + dx - ks * fx
    M[1, 2] = fy + dy - ks * fy
    a = cv2.warpAffine(pr.alpha, M, (W, H), flags=cv2.INTER_LINEAR)
    f = cv2.warpAffine(pr.fg * pr.alpha[..., None], M, (W, H), flags=cv2.INTER_LINEAR)
    f = np.where(a[..., None] > 1e-4, f / np.maximum(a[..., None], 1e-4), 0).astype(np.float32)
    foot = (fx + dx, fy + dy)
    placed = P.Placed(f, a, foot, pr.placed.height_px * ks, pr.placed.bbox, pr.placed.overflow, pr.placed.scale * ks)
    sh = G.shadow_mask(a, foot, placed.height_px, pr.layer.shadow) if pr.shadow is not None else None
    return Prepared(pr.layer, pr.cut, placed, f, a, pr.corr, sh, pr.tint, pr.report)
