"""wonhee demo: the recorder on a local test site (virtual clock hides a slow API), the compositor, and the motion
check validated on videos with a known freeze and a known jump. The motion modules (ease, cursor, keystrokes,
camera) have their requirement suites in tests/demo_reqs/ (the held-out suites the interns were graded on)."""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from wonhee.demo import check as CHK
from wonhee.demo import compose as CMP
from wonhee.demo.camera import Focus

SITE = pathlib.Path(__file__).parent / "fixtures" / "demo_site"


def _video(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def _pan(n, w=320, h=180, speed=2.0, freeze_at=None, jump_at=None):
    rng = np.random.default_rng(0)
    world = (rng.random((h, w * 4)) * 255).astype(np.uint8)
    world = np.asarray(Image.fromarray(world).resize((w * 4 // 4, h // 4)).resize((w * 4, h)))  # blobs, not noise
    out, x = [], 0.0
    for i in range(n):
        if i != freeze_at:
            x += speed * (6 if i == jump_at else 1)
        out.append(world[:, int(x):int(x) + w])
    return out


def test_check_passes_smooth_pan(tmp_path):
    _video(tmp_path / "ok.mp4", _pan(60))
    r = CHK.check(tmp_path / "ok.mp4")
    assert r["verdict"] == "ok" and not r["freezes"] and not r["jumps"]


def test_check_catches_freeze_and_jump(tmp_path):
    _video(tmp_path / "freeze.mp4", _pan(60, freeze_at=30))
    assert CHK.check(tmp_path / "freeze.mp4")["freezes"] == [30]
    _video(tmp_path / "jump.mp4", _pan(60, jump_at=30))
    assert 30 in CHK.check(tmp_path / "jump.mp4")["jumps"]


def test_cursor_sprite_has_tip_and_alpha():
    img, (ox, oy) = CMP.cursor_sprite(2.0)
    a = np.asarray(img)[..., 3]
    assert img.mode == "RGBA" and a.max() == 255 and a[0, 0] == 0
    assert a[int(oy) + 6, int(ox) + 2] > 200      # body just below the tip is opaque


def test_reveal_focus_finds_what_a_click_changed(tmp_path):
    W, H = 640, 360
    for i in range(40):
        img = np.full((H, W, 3), 240, np.uint8)
        if i >= 20:
            img[250:330, 400:620] = 30                      # a toast appears after the click
        Image.fromarray(img).save(tmp_path / f"{i:06d}.jpg")
    take = {"fps": 30, "size": [W, H], "n_frames": 40, "clicks": [[0.5, 100, 100]]}
    fs = CMP.reveal_focuses(tmp_path, take, after=0.8)
    assert len(fs) == 1
    x, y, w, h = fs[0].rect
    assert 380 <= x <= 420 and 230 <= y <= 270 and x + w >= 600 and y + h >= 310


def test_record_hides_slow_api(tmp_path):
    """End to end on the fixture site: a 1.5 s backend shows up as a hidden wait, not as frames; the typed text
    lands in the page; JS timers run on video time; the render passes the motion check."""
    pytest.importorskip("playwright")
    sys.path.insert(0, str(SITE))
    import serve
    import threading
    srv = serve.serve(0, delay=1.5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from wonhee.demo import record as REC
    script = {"url": f"http://127.0.0.1:{srv.server_address[1]}/", "viewport": [640, 360], "scale": 1, "fps": 30,
              "seed": 3, "wpm": 140, "typo_rate": 0.0,
              "steps": [{"click": "#q"}, {"type": "radiohead"}, {"click": "#go"}, {"wait_for": "#results li"},
                        {"look": "#results", "hold": 0.6}], "tail": 0.3}
    try:
        take = REC.record(script, tmp_path / "take")
    finally:
        srv.shutdown()
    assert take.stalls and max(w for _f, w in take.stalls) >= 1.2       # the slow API was waited out off-screen
    secs = take.n_frames / take.fps
    assert secs < 7                                                       # ...and not shown as video time
    keys = "".join(k for _t, k in take.keys if len(k) == 1)
    assert keys == "radiohead"
    assert len(take.clicks) == 2 and take.focuses
    data = json.loads((tmp_path / "take" / "take.json").read_text())
    assert data["n_frames"] == take.n_frames == len(data["cursor"])
    out = CMP.compose(tmp_path / "take", tmp_path / "demo.mp4", out_size=(640, 360), audio=False)
    r = CHK.check(out)
    assert r["frames"] == take.n_frames and r["verdict"] == "ok", r


def test_check_catches_low_cadence(tmp_path):
    """A recorder that delivers every 3rd frame (the usual screencast under load) reads as stutter."""
    fr = _pan(90)
    _video(tmp_path / "cad.mp4", [fr[i - i % 3] for i in range(90)])
    r = CHK.check(tmp_path / "cad.mp4")
    assert r["stutter_share"] > 0.5 and r["verdict"] == "stutter"
