"""stabilize_shot (wonhee/edit/stabilize.py): synthetic clips with known shake, a known pan, and none at all."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from wonhee.edit import stabilize as st
from wonhee.fx import techniques as tq
from wonhee.fx.bundle import frames

pytestmark = pytest.mark.skipif(subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True,
                                               text=True).stdout.find("vidstabdetect") < 0, reason="no vidstab")
W, H, N = 320, 180, 90


def _scene() -> np.ndarray:
    r = np.random.RandomState(1)
    im = np.zeros((600, 900, 3), np.float32)
    for s, a in ((40, 1.0), (14, 0.6), (5, 0.4)):
        im += a * cv2.resize(r.rand(600 // s + 2, 900 // s + 2, 3).astype(np.float32), (900, 600),
                             interpolation=cv2.INTER_CUBIC)
    im = (im - im.min()) / (im.max() - im.min())
    return (im * 200 + 30).astype(np.uint8)


def _make(path: Path, *, shake: float = 0.0, pan: float = 0.0) -> Path:
    scene, r = _scene(), np.random.RandomState(5)
    jx, jy = r.randn(N) * shake, r.randn(N) * shake
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
           "-f", "lavfi", "-i", f"sine=frequency=440:duration={N / 30}", "-c:v", "libx264", "-crf", "12",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N):
        x, y = int(round(200 + pan * i + jx[i])), int(round(200 + jy[i]))
        p.stdin.write(scene[y:y + H, x:x + W].tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


def _audio_md5(p: Path) -> str:
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a:0", "-c", "copy", "-f", "md5", "-"],
                          capture_output=True, text=True).stdout


def test_shake_drops_by_70_percent_within_10_percent_crop_no_black_edges_audio_untouched(tmp_path):
    src = _make(tmp_path / "shake.mp4", shake=4.0)
    out = tmp_path / "out.mp4"
    rep = st.stabilize(src, out)
    a, b = st.shake_score(src), st.shake_score(out)
    assert b["shake_px"] <= 0.3 * a["shake_px"]
    assert rep["crop_frac"] <= 0.10
    assert st.black_edge_frames(out) == 0
    assert _audio_md5(out) == _audio_md5(src) != ""


def test_steady_pan_speed_is_kept_within_5_percent(tmp_path):
    src = _make(tmp_path / "pan.mp4", pan=2.0)
    out = tmp_path / "out.mp4"
    st.stabilize(src, out)
    a, b = st.shake_score(src), st.shake_score(out)
    assert abs(b["pan_px_per_frame"] / a["pan_px_per_frame"] - 1) <= 0.05
    assert st.black_edge_frames(out) == 0


def test_a_still_clip_comes_out_within_1_of_255(tmp_path):
    src = _make(tmp_path / "still.mp4")
    out = tmp_path / "out.mp4"
    st.stabilize(src, out)
    diff = [np.abs(x.astype(float) - y.astype(float)).mean() for x, y in zip(frames(src), frames(out))]
    assert len(diff) == N and np.mean(diff) <= 1.0


def test_crop_limit_that_cannot_be_met_raises(tmp_path):
    src = _make(tmp_path / "shake.mp4", shake=4.0)
    with pytest.raises(st.StabilizeError):
        st.stabilize(src, tmp_path / "o.mp4", max_crop=0.005)


def test_strength_maps_to_a_longer_window():
    assert st.smoothing_frames(0.0, 30) < st.smoothing_frames(0.5, 30) < st.smoothing_frames(1.0, 30)


def test_technique_report_has_passing_checks(tmp_path):
    src = _make(tmp_path / "shake.mp4", shake=4.0)
    rep = tq.TECHNIQUES["stabilize_shot"](src, tmp_path / "o.mp4", None, strength=0.6)
    assert {c["check"] for c in rep["checks"]} == {"crop", "black_edges", "shake"}
    assert all(c["result"] == "pass" for c in rep["checks"]), rep["checks"]
