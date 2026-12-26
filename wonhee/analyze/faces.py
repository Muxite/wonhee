"""Face boxes over time, so a caption stays clear of the face for its whole span, not just in a few sample frames.

Why: a caption planned on 6 stills sat on the owner's head in the twin-reel walk (he walks into the top third for a
second). Approach after ghost-editor (github.com/kurbaitaev/ghost-editor, scripts/face_track.py; MIT, Copyright (c) 2026
kurbaitaev): OpenCV's YuNet detector (opencv_zoo face_detection_yunet_2023mar.onnx; MIT, Copyright (c) 2020 Shiqi Yu)
at a few fps on quarter-size frames, the box grown for hair (+35% above) and chin (+12% below). See docs/THIRD_PARTY.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL = "face_detection_yunet_2023mar.onnx"
URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


@dataclass
class Face:
    t: float
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in source px, grown for hair and chin


def model_path(models_dir: Path) -> Path:
    p = Path(models_dir) / MODEL
    if not p.exists():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, p)
    return p


def _detector(src, models_dir: Path, score: float):
    """(cap, detector, vfps, n, (W, H), q) shared by `track` and `track_all`."""
    import cv2

    try:   # YuNet on OpenCV 5 prints a harmless 'targets are not supported' warning on every create
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    cap = cv2.VideoCapture(str(src))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    q = 4 if min(W, H) >= 720 else 2
    det = cv2.FaceDetectorYN.create(str(model_path(models_dir)), "", (W // q, H // q), score)
    return cap, det, vfps, n, (W, H), q


def _grow(x, y, w, h, W, H) -> tuple[int, int, int, int]:
    return (int(max(0, x - 0.08 * w)), int(max(0, y - 0.35 * h)), int(min(W, x + 1.08 * w)), int(min(H, y + 1.12 * h)))


def track(src: Path, models_dir: Path, *, fps: float = 5.0, start: float = 0.0, end: float | None = None,
          score: float = 0.6) -> tuple[list[Face], tuple[int, int]]:
    """Largest face per sample at `fps` between start and end. Returns (faces, (w, h)); samples with no face are
    left out."""
    import cv2

    cap, det, vfps, n, (W, H), q = _detector(src, models_dir, score)
    step = max(1, round(vfps / fps))
    f0 = int(start * vfps)
    f1 = min(n, int(end * vfps)) if end else n
    out = []
    for f in range(f0, f1, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            break
        _, faces = det.detect(cv2.resize(fr, (W // q, H // q)))
        if faces is None or not len(faces):
            continue
        x, y, w, h = (max(faces, key=lambda r: r[2] * r[3])[:4] * q).tolist()
        out.append(Face(round(f / vfps, 3), _grow(x, y, w, h, W, H)))
    cap.release()
    return out, (W, H)


def track_all(src: Path, models_dir: Path, *, start: float = 0.0, end: float | None = None,
              score: float = 0.5) -> tuple[list[list[tuple[int, int, int, int]]], tuple[int, int]]:
    """Every face box on every frame between start and end (no fps thinning: a censor following a turning face
    needs every frame, not a sampled one it would have to interpolate). Returns (per-frame list of boxes, grown for
    hair/chin like `track`; a frame with no detection gets an empty list, (w, h)). The caller decides how to fail
    safe on an empty frame (hold the last known boxes, widen them)."""
    import cv2

    cap, det, vfps, n, (W, H), q = _detector(src, models_dir, score)
    f0 = int(start * vfps)
    f1 = min(n, int(end * vfps)) if end else n
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = []
    for _f in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        _, faces = det.detect(cv2.resize(fr, (W // q, H // q)))
        boxes = [] if faces is None else [_grow(*(r[:4] * q).tolist(), W, H) for r in faces]
        out.append(boxes)
    cap.release()
    return out, (W, H)
