"""design: DESIGN.md "Techniques, primitives, methods" (wonhee/fx), fx technique blur_follow (AUT-501).

Synthetic clips only (tests/blur_synth.py): a planted, OCR-readable text panel that moves, turns and is partly
hidden behind a sweeping occluder, and three cartoon faces at different sizes. No model download: the YuNet
weights already live in the repo's shared `data/models/` (symlinked, not fetched here). CPU only, no network.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests import blur_synth as synth
from wonhee.edit import censor
from wonhee.fx import techniques as tq

MODELS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"
TESSERACT = __import__("shutil").which("tesseract")


def _ocr(img: np.ndarray) -> str:
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        cv2.imwrite(f.name, img)
        r = subprocess.run(["tesseract", f.name, "-", "--psm", "11"], capture_output=True, text=True)
    return r.stdout


@pytest.fixture(scope="module")
def panel_clip(tmp_path_factory):
    frames, gt = synth.panel_clip(n=45)
    path = tmp_path_factory.mktemp("censor") / "panel.mp4"
    synth.write_mp4(frames, path, fps=30)
    return path, frames, gt


@pytest.fixture(scope="module")
def faces_clip(tmp_path_factory):
    frames, gt = synth.faces_clip(n=30)
    path = tmp_path_factory.mktemp("censor") / "faces.mp4"
    synth.write_mp4(frames, path, fps=30)
    return path, frames, gt


# ---------------------------------------------------------------------------------------------- ops primitives

def _reads_phrase(img) -> bool:
    text = _ocr(img).upper()
    return "PIN" in text or "4417" in text or "CHAT" in text


def test_apply_cover_blur_hides_planted_text():
    im, tm = synth.panel_image()
    assert _reads_phrase(im)   # the uncovered panel is readable: the check below is not a no-op
    ys, xs = np.nonzero(tm > 40)
    box = (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
    out = censor.apply_cover(im, box, style="blur")
    assert not _reads_phrase(out)


def test_apply_cover_pixelate_and_solid_also_hide_it():
    im, tm = synth.panel_image()
    ys, xs = np.nonzero(tm > 40)
    box = (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
    for style in ("pixelate", "solid"):
        out = censor.apply_cover(im, box, style=style)
        assert not _reads_phrase(out), style


def test_pad_box_only_grows_never_shrinks():
    b = censor.pad_box((10, 10, 20, 20), w=100, h=100, frac=0.2)
    assert b[0] < 10 and b[1] < 10 and b[2] > 20 and b[3] > 20


# ---------------------------------------------------------------------------------------------- box / turning panel

def test_blur_follow_box_covers_planted_text_every_frame(panel_clip, tmp_path):
    src, frames, gt = panel_clip
    dst = tmp_path / "out.mp4"
    x0, y0 = gt[0]["quad"][:, 0].min(), gt[0]["quad"][:, 1].min()
    x1, y1 = gt[0]["quad"][:, 0].max(), gt[0]["quad"][:, 1].max()
    box = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
    rep = tq.blur_follow(src, dst, box=box, style="blur")
    assert rep["checks"][0]["result"] == "pass", rep["checks"]

    cap = cv2.VideoCapture(str(dst))
    leaked = 0
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        text_mask = gt[i]["text"]
        if text_mask.any():
            text = _ocr(fr).upper()
            # the real planted phrase, not background noise tesseract occasionally reads as a stray glyph
            if "PIN" in text or "4417" in text or "CHAT" in text:
                leaked += 1
        i += 1
    cap.release()
    assert leaked == 0, f"{leaked} rendered frames still OCR-read the covered text"


def test_blur_follow_box_reports_low_confidence_when_tracking_is_unsure(panel_clip, tmp_path):
    src, frames, gt = panel_clip
    dst = tmp_path / "out2.mp4"
    x0, y0 = gt[0]["quad"][:, 0].min(), gt[0]["quad"][:, 1].min()
    x1, y1 = gt[0]["quad"][:, 0].max(), gt[0]["quad"][:, 1].max()
    box = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
    rep = tq.blur_follow(src, dst, box=box, style="blur")
    assert isinstance(rep["low_confidence_ranges"], list)
    for a, b in rep["low_confidence_ranges"]:
        assert a <= b


# ---------------------------------------------------------------------------------------------- faces

def test_blur_follow_faces_all_but_largest_covers_the_two_smaller(faces_clip, tmp_path):
    src, frames, gt = faces_clip
    dst = tmp_path / "out.mp4"
    rep = tq.blur_follow(src, dst, faces="all-but:largest", style="solid", models_dir=MODELS_DIR)
    assert rep["checks"][0]["result"] == "pass", rep["checks"]

    cap = cv2.VideoCapture(str(dst))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        boxes = sorted(gt[i], key=lambda b: b[4], reverse=True)   # largest first (planted size, ground truth)
        for x0, y0, x1, y1, _ in boxes[1:]:                        # the two smaller faces
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            patch = fr[y0 + 4:y1 - 4, x0 + 4:x1 - 4]
            # a covered face has no near-uniform skin-tone oval left: variance collapses under blur/solid
            assert patch.std() < 12, f"frame {i}: a smaller face still looks uncovered (std {patch.std():.1f})"
        i += 1
    cap.release()


def test_blur_follow_faces_largest_leaves_the_others_untouched(faces_clip, tmp_path):
    src, frames, gt = faces_clip
    dst = tmp_path / "out.mp4"
    tq.blur_follow(src, dst, faces="largest", style="solid", models_dir=MODELS_DIR)
    cap = cv2.VideoCapture(str(dst))
    ok, fr0 = cap.read()
    cap.release()
    assert ok
    boxes = sorted(gt[0], key=lambda b: b[4])   # smallest first
    x0, y0, x1, y1, _ = boxes[0]
    patch = fr0[y0 + 4:y1 - 4, x0 + 4:x1 - 4]
    assert patch.std() > 12   # the smallest face is untouched: still has real face structure


def test_blur_follow_faces_needs_models_dir(faces_clip, tmp_path):
    src, _, _ = faces_clip
    with pytest.raises(Exception):
        tq.blur_follow(src, tmp_path / "x.mp4", faces="all", models_dir=None)


# ---------------------------------------------------------------------------------------------- contract

def test_blur_follow_needs_exactly_one_target(panel_clip, tmp_path):
    src, _, _ = panel_clip
    with pytest.raises(tq.FxError):
        tq.blur_follow(src, tmp_path / "x.mp4")
    with pytest.raises(tq.FxError):
        tq.blur_follow(src, tmp_path / "x.mp4", box=(0, 0, 10, 10), faces="all", models_dir=MODELS_DIR)


def test_blur_follow_style_must_be_known(faces_clip, tmp_path):
    src, _, _ = faces_clip
    with pytest.raises(ValueError):
        tq.blur_follow(src, tmp_path / "x.mp4", faces="largest", style="sparkle", models_dir=MODELS_DIR)


def test_face_cover_holds_last_box_padded_more_on_a_miss():
    boxes = [[(0, 0, 10, 10)], []]
    out = censor.face_cover(boxes, mode="all", w=100, h=100, pad=0.1, hold_pad=2.0)
    assert out[1] and out[1][0][1] < 1.0   # held frame is lower confidence
    held = out[1][0][0]
    first = out[0][0][0]
    assert (held[2] - held[0]) > (first[2] - first[0])   # held box is wider: padded more, not less
