"""Subject masks on the box (ONNX, CPU, about a second a photo): who or what to keep apart from the background.

Models are the public ONNX weights that rembg publishes. They are downloaded on first use into <home>/models and
checked by size, never committed. `person` (U²-Net, Apache-2.0) is trained on people; `object` (IS-Net, Apache-2.0)
cuts out any salient thing (a plush on a desk, a laptop, a drink). `birefnet-lite` / `birefnet` (BiRefNet, MIT) are
the high-resolution dichotomous models the photobash cut-out uses: much cleaner edges and thin parts (straps, hair
strands) at 1024 px, but slower on the CPU (lite ~8 s a photo, full ~3x that; measured 2026-12-17 on jifan).
They run in strips (`onnx_strips`): a cut-out with lite peaks at about 3 GB instead of 7 to 10.
"""
from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import httpx
import numpy as np

Kind = Literal["person", "object", "birefnet-lite", "birefnet"]
_BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"


@dataclass(frozen=True)
class Spec:
    file: str
    size: int  # input side the model was trained at
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    sigmoid: bool = False  # the model outputs logits (BiRefNet), not a 0..1 saliency map


_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
MODELS: dict[str, Spec] = {
    "person": Spec("u2net_human_seg.onnx", 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "object": Spec("isnet-general-use.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)),
    "birefnet-lite": Spec("BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", 1024, *_IMAGENET, sigmoid=True),
    "birefnet": Spec("BiRefNet-general-epoch_244.onnx", 1024, *_IMAGENET, sigmoid=True),
}
_sessions: dict[str, object] = {}
_sess_lock = threading.Lock()
_run_lock = threading.Lock()


def model_path(models_dir: Path, kind: str) -> Path:
    spec = MODELS[kind]
    p = models_dir / spec.file
    if p.exists() and p.stat().st_size > 1_000_000:
        return p
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    with httpx.stream("GET", _BASE + spec.file, follow_redirects=True, timeout=300) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(p)
    return p


def _session(models_dir: Path, kind: str):
    with _sess_lock:  # two threads must not both download / build the same session
        if kind not in _sessions:
            import onnxruntime as ort
            path, opts = model_path(models_dir, kind), ort.SessionOptions()
            if kind.startswith("birefnet"):
                from wonhee.edit.onnx_strips import strip_file
                path = strip_file(path)
                opts.enable_cpu_mem_arena = False  # the arena keeps the peak for the life of the process
            opts.log_severity_level = 3
            _sessions[kind] = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return _sessions[kind]


def _release_sessions() -> None:
    """Drop the ONNX sessions; the next call rebuilds them."""
    with _sess_lock:
        _sessions.clear()


def subject(im: np.ndarray, models_dir: Path, kind: Kind = "person", feather: float = 0.004) -> np.ndarray:
    """A float32 0..1 mask the size of `im` (1 = subject), edges feathered by `feather` x the long side."""
    spec = MODELS[kind]
    h, w = im.shape[:2]
    x = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (spec.size, spec.size), interpolation=cv2.INTER_AREA)
    x = x.astype(np.float32) / max(float(x.max()), 1.0)
    x = (x - np.array(spec.mean, np.float32)) / np.array(spec.std, np.float32)
    sess = _session(models_dir, kind)
    # one photo in BiRefNet at a time: callers on several threads would each add a full peak
    with _run_lock if kind.startswith("birefnet") else contextlib.nullcontext():
        out = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
    if spec.sigmoid:  # logits: an empty photo stays empty instead of being stretched to 0..1
        out = 1.0 / (1.0 + np.exp(-np.clip(out, -30, 30)))
    else:
        out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    m = cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, feather * max(h, w)))
    return np.clip(m, 0, 1)


def logo_mask(im: np.ndarray, tol: int = 24, feather: float = 0.003) -> np.ndarray:
    """A float32 0..1 mask (1 = the mark) for a flat/vector logo on a near-flat or gently-graded background (a
    badge, an icon on a plain or sky backdrop): no model, a corner flood-fill by colour distance (`tol`, 0..255
    scale per channel, fixed to each seed so it can't drift across a long gradient) from several edge seeds,
    closed up with morphology so thin strokes stay solid, then lightly feathered. `im` may be RGB or RGBA; real
    transparency (an alpha that is not just uniformly opaque) is trusted outright instead of flood-filled. For a
    logo over a busy photo background use `subject(..., kind="object")` instead."""
    h, w = im.shape[:2]
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[..., 3].astype(np.float32) / 255
        if a.min() < 0.98:
            if feather > 0:
                a = cv2.GaussianBlur(a, (0, 0), max(1.0, feather * max(h, w)))
            return np.clip(a, 0, 1)
        im = im[..., :3]
    bg = np.zeros((h, w), np.uint8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]
    diff = (int(tol),) * 3
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8) | cv2.FLOODFILL_FIXED_RANGE
    for sx, sy in seeds:
        if bg[sy, sx]:
            continue
        m = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(im.copy(), m, (sx, sy), 255, loDiff=diff, upDiff=diff, flags=flags)
        bg |= m[1:-1, 1:-1]
    fg = (255 - bg).astype(np.float32) / 255
    k = max(1, round(min(h, w) * 0.003))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    if feather > 0:
        fg = cv2.GaussianBlur(fg, (0, 0), max(1.0, feather * max(h, w)))
    return np.clip(fg, 0, 1)


# --- GPU: a mask from a text prompt ("person", "plush toy", "laptop") ---------------------------------------------
# Grounding-DINO finds boxes for the words, SAM 2.1 turns each box into an exact mask. Both are Apache-2.0 and loaded
# through `transformers` (pure PyTorch, so no custom CUDA kernels to build on Blackwell). Needs the `gpu` dependency
# group (`uv sync --group gpu`); without torch, `gpu_available()` is False and callers use the ONNX models above.
DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam2.1-hiera-base-plus"
_gpu: dict[str, object] = {}
_gpu_lock = threading.Lock()
_gpu_ready = False  # set last: a half-loaded dict is never handed out


GPU_NEED_MB = 1800  # DINO-tiny + SAM 2.1 base+ in fp32 with one 1080p image in flight (bench.py mask task)


def gpu_available() -> bool:
    """True when the GPU models are loaded, or torch is installed and they fit in free VRAM right now. A GPU
    held by llama-servers or another session makes callers take the CPU (ONNX) path instead of crashing."""
    if _gpu_ready:
        return True
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except ImportError:
        return False
    from wonhee.resources import cuda_fits
    return cuda_fits(GPU_NEED_MB)


def _release() -> None:
    """Drop the GPU models (wonhee.resources.release_gpu); the next call reloads them."""
    global _gpu_ready
    with _gpu_lock:
        _gpu_ready = False
        _gpu.clear()


def _pretrained(cls, model_id: str):
    try:
        return cls.from_pretrained(model_id, local_files_only=True)  # cached: no network round trip
    except OSError:
        return cls.from_pretrained(model_id)


def _gpu_models():
    global _gpu_ready
    if _gpu_ready:
        return _gpu
    with _gpu_lock:
        if not _gpu_ready:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
            loaded = {"torch": torch,  # a local dict, published only once every model is up (a failure leaves none)
                      "dp": _pretrained(AutoProcessor, DINO_ID),
                      "dm": _pretrained(AutoModelForZeroShotObjectDetection, DINO_ID).to("cuda").eval(),
                      "sp": _pretrained(Sam2Processor, SAM_ID),
                      "sm": _pretrained(Sam2Model, SAM_ID).to("cuda").eval()}
            _gpu.update(loaded)
            _gpu_ready = True
    return _gpu


def boxes_for(im: np.ndarray, prompt: str, threshold: float = 0.3, top: int = 3) -> list[tuple[list[float], float]]:
    """Grounding-DINO boxes (pixel xyxy, score) for a text prompt, best first."""
    from PIL import Image
    g = _gpu_models()
    pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    text = prompt.strip().lower().rstrip(".") + "."  # Grounding-DINO wants lower-case phrases ending in a dot
    inputs = g["dp"](images=pil, text=text, return_tensors="pt").to("cuda")
    with g["torch"].no_grad():
        out = g["dm"](**inputs)
    res = g["dp"].post_process_grounded_object_detection(out, inputs["input_ids"], threshold=threshold,
                                                         text_threshold=threshold,
                                                         target_sizes=[(pil.height, pil.width)])[0]
    pairs = sorted(zip(res["boxes"].tolist(), res["scores"].tolist()), key=lambda bs: -bs[1])
    # keep boxes near the best one: weak extras are usually a second guess at the same thing or a background
    # patch. Scores can't tell present from absent (pure noise scores 0.43 for "person"), so callers only ask
    # for things a reviewer saw in the photo.
    return [bs for bs in pairs[:top] if bs[1] >= 0.75 * pairs[0][1]] if pairs else []


def subject_text(im: np.ndarray, prompt: str, feather: float = 0.003) -> np.ndarray | None:
    """A 0..1 mask of everything matching `prompt` (union of the top boxes' SAM masks), or None if nothing found."""
    from PIL import Image
    from wonhee.resources import is_cuda_oom, release_gpu
    try:
        found = boxes_for(im, prompt)
        if not found:
            return None
        g = _gpu_models()
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        inputs = g["sp"](images=pil, input_boxes=[[b for b, _ in found]], return_tensors="pt").to("cuda")
        with g["torch"].no_grad():
            out = g["sm"](**inputs, multimask_output=False)
    except Exception as e:  # noqa: BLE001 - only a CUDA OOM is turned into "no mask"; the rest propagates
        if not is_cuda_oom(e):
            raise
        release_gpu()  # someone else took the VRAM: give ours back, the caller falls back to the CPU mask
        return None
    masks = g["sp"].post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"], binarize=True)[0]
    m = np.asarray(masks).astype(np.float32).reshape(-1, im.shape[0], im.shape[1]).max(axis=0)
    if not m.any():  # SAM found no pixels: treat as no mask so callers fall back
        return None
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, feather * max(im.shape[:2])))
    return np.clip(m, 0, 1)


# --- softening: masks that blend instead of cutting out -------------------------------------------------------

def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided(m: np.ndarray, guide: np.ndarray, r: int, eps: float = 1e-3) -> np.ndarray:
    """He et al.'s guided filter: smooths the mask but lets its edge follow real edges in the photo (hair, sleeves),
    so a soft mask does not glow past the subject's outline."""
    g = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    mg, mm = _box(g, r), _box(m, r)
    a = (_box(g * m, r) - mg * mm) / (_box(g * g, r) - mg * mg + eps)
    b = mm - a * mg
    return _box(a, r) * g + _box(b, r)


def soften(m: np.ndarray, im: np.ndarray, feather: float = 0.015, opacity: float = 0.65) -> np.ndarray:
    """A hard subject mask turned into a gentle one: edge-aware smoothing, a wide feather (`feather` x the long
    side) and an `opacity` cap, so the subject is only partly held back from the grade and nothing looks cut out."""
    h, w = m.shape[:2]
    side = max(h, w)
    m = guided(m.astype(np.float32), im, max(2, round(side * 0.006)))
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, feather * side))
    return np.clip(m, 0, 1) * opacity
