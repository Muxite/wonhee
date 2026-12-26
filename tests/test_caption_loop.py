"""caption_loop: one clip, one caption, a grade, optional forward-then-back (wonhee/edit/captionloop.py). Synthetic clip."""
import json
import subprocess

import numpy as np
import pytest

from wonhee import formats
from wonhee.analyze import loops
from wonhee.edit import captionloop as cl
from wonhee.review.gates import SAFE


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("cl") / "moving.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


def _probe(p, entry):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                        f"stream={entry}", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return r.stdout.strip()


def _has_audio(p):
    return bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                                "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip())


def test_default_length_is_words_over_four_plus_two():
    assert cl.default_length("one two three four") == 3.0
    assert cl.default_length(" ".join(["w"] * 38)) == 11.5


def test_spec_rejects_unknown_key_and_bad_loop():
    with pytest.raises(ValueError, match="unknown spec key"):
        cl.check_spec({"name": "a", "clip": "x", "text": "t", "colour": "red"})
    with pytest.raises(ValueError, match="loop must be"):
        cl.check_spec({"name": "a", "clip": "x", "text": "t", "loop": "bounce"})


def test_long_text_is_fitted_clear_of_the_button_areas():
    text = "when you give up the lazy genius gimmick and realize youre just stupid and not lazy at all today"
    s = cl.check_spec({"name": "a", "clip": "x", "text": text, "scale": 0.9, "y": 0.3, "fit_safe": False})
    _, wide, _ = cl.caption_layer(s)
    assert wide[0] + wide[2] > 1080 * (1 - SAFE["right"])          # as typed it runs under the buttons
    s["fit_safe"] = True
    _, box, _ = cl.caption_layer(s)
    assert box[0] >= SAFE["left"] * 1080 and box[0] + box[2] <= 1080 * (1 - SAFE["right"])
    assert box[1] >= SAFE["top"] * 1920 and box[1] + box[3] <= 1920 * (1 - SAFE["bottom"])


def test_straight_render_writes_preview_with_caption_and_blank_without(clip, tmp_path):
    spec = {"name": "r", "clip": str(clip), "in": 0.5, "text": "short one", "grade": "dusk"}
    r = cl.render(spec, tmp_path, draft=True)
    assert abs(int(_probe(r["preview"], "nb_read_frames")) - round(r["length"] * 30)) <= 1
    assert r["length"] == cl.default_length("short one")
    slot = json.loads((tmp_path / "r-preview.slot.json").read_text())
    assert slot["frame"] == [540, 960] and slot["box"][2] > slot["box"][0]
    f = lambda p: subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", p, "-frames:v", "1", "-f", "rawvideo",
                                  "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    d = np.abs(np.frombuffer(f(r["preview"]), np.uint8).astype(int)
               - np.frombuffer(f(r["blank"]), np.uint8).astype(int)).reshape(960, 540, 3).max(axis=2)
    x0, y0, x1, y1 = slot["box"]
    inside = np.zeros_like(d, bool)
    inside[max(0, y0 - 30):y1 + 30, max(0, x0 - 30):x1 + 30] = True   # the box and its soft shadow
    assert d[inside].mean() > 3 * d[~inside].mean() and d[~inside].mean() < 3   # the caption is only in the box
    assert _has_audio(r["blank"]) and _has_audio(r["preview"])


def test_pingpong_loop_has_no_seam_and_long_text_gets_a_longer_default_length(clip, tmp_path):
    text = " ".join(["word"] * 24)   # 8 s by the default rule
    r = cl.render({"name": "p", "clip": str(clip), "text": text, "loop": "pingpong", "length": 3.0}, tmp_path, draft=True)
    th = loops.thumbs(r["blank"], fps=30)
    assert float(np.abs(th[0] - th[-1]).mean()) <= 0.02
    assert cl.default_length(text) == 8.0
    assert abs(len(th) - 90) <= 1


def test_silent_audio_mode_has_no_audio_track(clip, tmp_path):
    r = cl.render({"name": "s", "clip": str(clip), "text": "quiet", "audio": "none", "length": 1.0}, tmp_path, draft=True)
    assert not _has_audio(r["preview"]) and not _has_audio(r["blank"])


def test_make_caption_loop_is_a_registered_format(clip, tmp_path):
    assert "caption_loop" in formats.names()
    out = formats.run("caption_loop", {"name": "f", "clip": str(clip), "text": "hi", "length": 1.0}, tmp_path)
    assert (tmp_path / "f-preview.mp4").exists() and "f-blank.mp4" in out


def test_a_reel_longer_than_the_clip_is_refused_not_silently_cut_short(clip, tmp_path):
    with pytest.raises(ValueError, match="past its end"):
        cl.render({"name": "x", "clip": str(clip), "in": 3.0, "text": "t", "length": 3.0}, tmp_path, draft=True)
