"""Reel library: add with a measured or given anchor, search, and lib: references in a timeline spec."""
import subprocess

import pytest

from wonhee import service
from wonhee.db.repo import library


def _two_shots(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x568:r=30:d=1",
                    "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=1", "-f", "lavfi", "-i", "sine=f=220:d=2",
                    "-filter_complex", "[0][1]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True)
    return path


def test_add_with_measured_cut_and_named_time(conn, settings, tmp_path):
    v = _two_shots(tmp_path / "m.mp4")
    msg = service.clip_add(conn, settings.home, v, name="flash", kind="meme", anchor="cut", tags="arms up, drop")
    c = library.get(conn, "flash")
    assert "cut at 1.0" in msg and abs(c["anchor_t"] - 1.0) < 0.15
    assert (settings.home / "library" / "meme" / "flash.mp4").exists()
    service.clip_add(conn, settings.home, v, name="snapguy", kind="reaction", anchor="snap=1.7", audio="keep")
    assert library.get(conn, "snapguy")["anchor_name"] == "snap"
    assert service.clip_find(conn, "arms drop").splitlines()[0].startswith("flash")
    assert "snapguy" in service.clip_find(conn)


def test_bad_anchor_says_how(conn, settings, tmp_path):
    v = _two_shots(tmp_path / "b.mp4")
    with pytest.raises(ValueError, match="drop, cut"):
        service.clip_add(conn, settings.home, v, name="x", kind="meme", anchor="sometime")


def test_lib_references_resolve_in_a_spec(conn, settings, tmp_path):
    v = _two_shots(tmp_path / "r.mp4")
    service.clip_add(conn, settings.home, v, name="flash", kind="meme", anchor="0.5")
    spec = {"video": [{"src": "lib:flash", "in": "lib:flash@anchor-0.12", "at": "drop"}]}
    out = service.resolve_library(conn, spec)
    assert out["video"][0]["src"].endswith("library/meme/flash.mp4") and out["video"][0]["in"] == 0.38
    assert out["video"][0]["at"] == "drop"
    with pytest.raises(ValueError, match="no library part"):
        service.resolve_library(conn, {"src": "lib:nope"})
