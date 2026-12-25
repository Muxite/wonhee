import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from wonhee.edit import photostack as ps


@pytest.fixture(scope="session")
def sharp_video(tmp_path_factory):
    """A clip whose middle second is testsrc (sharp detail) and whose ends are plain mid-grey (flat, blurry), so
    the sharpest-frame picker has an unambiguous correct answer: the sharpest frames sit around t=1.0-2.0."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("sharp") / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=gray:s=320x240:d=1:r=10",
        "-f", "lavfi", "-i", "testsrc=s=320x240:d=1:r=10",
        "-f", "lavfi", "-i", "color=c=gray:s=320x240:d=1:r=10",
        "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
    ], check=True)
    return out


@pytest.fixture(scope="session")
def still_image(tmp_path_factory):
    p = tmp_path_factory.mktemp("img") / "pic.jpg"
    im = (np.random.default_rng(0).random((400, 300, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(p), im)
    return p


def test_sharpest_picks_the_detailed_section(sharp_video):
    picks = ps.sharpest(sharp_video, n=3, gap=0.1)
    assert len(picks) <= 3
    assert all(1.0 <= p["t"] <= 2.0 for p in picks)
    assert picks == sorted(picks, key=lambda p: -p["sharp"])  # best first


def test_sharpest_respects_gap(sharp_video):
    picks = ps.sharpest(sharp_video, n=3, gap=0.5)
    times = sorted(p["t"] for p in picks)
    assert all(b - a >= 0.5 - 1e-6 for a, b in zip(times, times[1:]))


def test_grade_stays_in_unit_range(tiny_video):
    cap = cv2.VideoCapture(str(tiny_video))
    ok, f = cap.read()
    assert ok
    g = ps.grade(f)
    assert g.min() >= 0 and g.max() <= 1


def test_crop_to_matches_aspect():
    img = np.zeros((400, 300, 3), np.uint8)
    out = ps.crop_to(img, 9 / 16, None)
    h, w = out.shape[:2]
    assert abs(w / h - 9 / 16) < 1e-6


def test_build_card_polaroid_adds_border():
    img = np.ones((200, 150, 3), np.float32)
    c = {"width": 0.5, "aspect": 0.75, "frame": "polaroid", "crop": None}
    card = ps.build_card(img, (300, 500), c)
    assert card.shape[0] > round(300 * 0.5 / 0.75)  # the frame border adds height


def test_build_card_bleed_has_no_border():
    img = np.ones((200, 150, 3), np.float32)
    c = {"width": 1.0, "aspect": 0.75, "frame": "bleed", "crop": None}
    card = ps.build_card(img, (300, 500), c)
    assert card.shape[1] == 300


def test_load_spec_rejects_unknown_frame(tmp_path):
    spec = {"cards": [{"src": "x.jpg", "t": None, "width": 1, "aspect": 1, "angle": 0, "cx": .5, "cy": .5,
                        "frame": "oval", "entrance": "pop"}]}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        ps.load_spec(p)


def test_render_two_card_spec(tmp_path, still_image, sharp_video):
    spec = {
        "size": [120, 160], "fps": 10, "beat": 0.4, "pile": 3,
        "cards": [
            {"src": str(still_image), "t": None, "beats": 1, "width": 1.0, "aspect": 0.75, "angle": 0,
             "cx": .5, "cy": .5, "frame": "bleed", "entrance": "punch"},
            {"src": str(sharp_video), "t": "sharp", "gap": 0.5, "beats": 1, "width": 0.8, "aspect": 0.75,
             "angle": 4, "cx": .5, "cy": .5, "frame": "polaroid", "entrance": "slide_r"},
        ],
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    out = tmp_path / "out.mp4"
    r = ps.render(p, out, root=tmp_path)
    assert out.is_file()
    assert r["frames"] == round(r["seconds"] * 10)
    assert r["starts"] == [0, round(0.4 * 10 / 2)]  # card 1 at 0, card 2 after one half-beat (0.4s/beat, 10fps)
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == r["frames"]
