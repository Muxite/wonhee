"""design: DESIGN.md "Text behind the subject". Synthetic clips and a fake person mask: no model, no network."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from wonhee.edit import textbehind
from wonhee.edit.text import TextSpec, render_layer

W, H, N, FPS = 202, 360, 12, 12
RED = (30, 30, 220)  # BGR


def _frames(block_x=lambda i: 40 + 8 * i):
    for i in range(N):
        im = np.full((H, W, 3), 90, np.uint8)
        x = block_x(i)
        im[100:300, x:x + 60] = RED
        yield im


def _clip(path, block_x=lambda i: 40 + 8 * i):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest",
           "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in _frames(block_x):
        pr.stdin.write(im.tobytes())
    pr.stdin.close()
    pr.wait()
    return path


def red_person(im):
    """A fake person model: the red block is the person."""
    return ((im[..., 2] > 150) & (im[..., 1] < 100)).astype(np.float32)


SPEC = TextSpec(content="HI", position="center", size_frac=0.25, colours=("#ffffff", "#ffffff"))


def _read(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            return out
        out.append(fr)


def _text_alpha():
    return np.asarray(render_layer(SPEC, (W, H)), np.float32)[..., 3] / 255.0


def test_person_stays_in_front_of_the_text(tmp_path):
    src = _clip(tmp_path / "in.mp4", block_x=lambda i: 60)         # the block sits on the text the whole clip
    rep = textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, subject_fn=red_person, every=2)
    fr = _read(tmp_path / "o.mp4")[5]
    a = _text_alpha()
    block = np.zeros((H, W), bool)
    block[104:296, 64:116] = True                                  # inside the block, clear of the edge
    on_text_behind_block = (a > 0.95) & block
    on_text_in_clear = (a > 0.95) & ~np.pad(block, 0)[:, :] & (np.arange(W)[None, :] > 130)
    assert on_text_behind_block.sum() > 50, "the text must pass behind the block for this test to mean anything"
    assert (fr[on_text_behind_block][:, 2].astype(int) - fr[on_text_behind_block][:, 1]).mean() > 100   # still red
    assert on_text_in_clear.sum() > 20 and fr[on_text_in_clear].mean() > 220                          # white elsewhere
    assert rep["behind_frames"] == N and rep["flags"] == []
    assert rep["text_occluded"] > 0.05


def test_front_until_draws_over_then_goes_behind(tmp_path):
    src = _clip(tmp_path / "in.mp4", block_x=lambda i: 60)
    rep = textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, front_until=0.5, subject_fn=red_person, every=1)
    frames = _read(tmp_path / "o.mp4")
    a = _text_alpha()
    block = np.zeros((H, W), bool)
    block[104:296, 64:116] = True
    px = (a > 0.95) & block
    assert px.sum() > 50
    assert frames[1][px].mean() > 220                    # frame 1: text OVER the block, so white
    assert (frames[9][px][:, 2].astype(int) - frames[9][px][:, 1]).mean() > 100   # frame 9: behind, so red
    assert rep["front_frames"] == 6 and rep["behind_frames"] == N - 6


def test_window_limits_where_the_text_exists(tmp_path):
    src = _clip(tmp_path / "in.mp4", block_x=lambda i: 0)            # the block stays at the left edge
    textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, start=0.5, end=0.75, subject_fn=red_person)
    frames = _read(tmp_path / "o.mp4")
    a = _text_alpha() > 0.95
    clear = a & (np.arange(W)[None, :] > 70)
    assert frames[2][clear].mean() < 150                 # before start: plain background
    assert frames[7][clear].mean() > 200                 # inside the window: text
    assert frames[11][clear].mean() < 150                # after end: gone


def test_audio_is_kept(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, subject_fn=red_person)
    info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                           str(tmp_path / "o.mp4")], capture_output=True, text=True).stdout
    assert "audio" in info and "video" in info


def test_flags_nobody_and_never_occluded(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    nobody = textbehind.text_behind(src, tmp_path / "a.mp4", SPEC, subject_fn=lambda im: np.zeros(im.shape[:2], np.float32))
    assert "PERSON_NOT_FOUND" in nobody["flags"]
    far = TextSpec(content="HI", position="upper", size_frac=0.08, at=(0.5, 0.08), colours=("#ffffff",))
    away = textbehind.text_behind(src, tmp_path / "b.mp4", far, subject_fn=red_person)       # text above the block
    assert "TEXT_NOT_OCCLUDED" in away["flags"] and away["person_coverage"] > 0.02


def test_unknowns_are_none_not_zero(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    rep = textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, front_until=99, subject_fn=red_person)
    assert rep["behind_frames"] == 0 and rep["person_coverage"] is None and rep["text_occluded"] is None
    assert rep["flags"] == []


def test_mask_interpolates_between_key_frames():
    a, b = np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)
    keys = {0: a, 4: b}
    assert np.allclose(textbehind.mask_at(keys, 0), 0) and np.allclose(textbehind.mask_at(keys, 4), 1)
    assert np.allclose(textbehind.mask_at(keys, 1), 0.25) and np.allclose(textbehind.mask_at(keys, 3), 0.75)
    assert np.allclose(textbehind.mask_at({4: b}, 2), 1)            # before the first key: hold it
    assert textbehind.mask_at({}, 2) is None


def test_key_masks_run_the_model_only_every_nth_frame(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    calls = []
    def spy(im):
        calls.append(1)
        return red_person(im)
    keys = textbehind.key_masks(src, range(0, N), 4, spy)
    assert sorted(keys) == [0, 4, 8, 11] and len(calls) == 4


def test_bad_inputs(tmp_path):
    src = _clip(tmp_path / "in.mp4")
    with pytest.raises(ValueError):
        textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, start=5, subject_fn=red_person)    # empty window
    with pytest.raises(ValueError):
        textbehind.text_behind(src, tmp_path / "o.mp4", SPEC, every=0, subject_fn=red_person)
    with pytest.raises(ValueError):
        textbehind.text_behind(src, tmp_path / "o.mp4", SPEC)                                    # no model, no fn
    with pytest.raises(ValueError):
        textbehind.text_behind(tmp_path / "missing.mp4", tmp_path / "o.mp4", SPEC, subject_fn=red_person)


def test_params_reject_unknown_values():
    from pydantic import ValidationError
    from wonhee.nodes.textbehind import TextBehindParams
    for bad in ({}, {"text": ""}, {"text": "x", "preset": "neon"}, {"text": "x", "every": 0},
                {"text": "x", "at": [0.5]}, {"text": "x", "nope": 1}):
        with pytest.raises(ValidationError):
            TextBehindParams(**bad)


def test_node_end_to_end_with_stored_report(conn, settings, tmp_path, monkeypatch):
    from wonhee import media
    from wonhee.db import repo
    from wonhee.edit import mask as mk
    from wonhee.nodes import registry
    from wonhee.nodes.textbehind import TextBehindParams, text_behind_fn
    assert "text_behind" in registry.all_nodes()
    monkeypatch.setattr(mk, "subject", lambda im, models_dir, kind="person", feather=0.004: red_person(im))
    sha = repo.save_file(conn, settings.media_dir, _clip(tmp_path / "in.mp4", block_x=lambda i: 60), "video", "video/mp4")

    class Ctx:
        pass
    ctx = Ctx(); ctx.conn, ctx.settings, ctx.flagged = conn, settings, []
    ctx.flag = lambda code, msg="": ctx.flagged.append(code)
    out = text_behind_fn(ctx, {"video": sha}, TextBehindParams(text="HI", size_frac=0.25, front_until=0.25))
    rep = json.loads(media.path_for(settings.media_dir, out["report"]).read_text())
    assert out["video"] and rep["front_frames"] == 3 and rep["behind_frames"] == N - 3 and ctx.flagged == []
