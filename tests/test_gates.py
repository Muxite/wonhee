"""Review gates on synthetic renders."""
import subprocess

from wonhee.review import gates


def _make(path, vf, secs=2.0, size="1080x1920", audio=True):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={secs}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={secs}"]
    cmd += ["-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def test_black_tail_fails_and_format_passes(tmp_path):
    v = _make(tmp_path / "b.mp4", "drawbox=c=black:t=fill:enable='gte(t,1.6)'")
    g = {x.name: x for x in gates.run_all(v)}
    assert g["format"].status == "pass"
    assert g["black"].status == "fail" and "loop point" in g["black"].detail


def test_wrong_size_fails_format(tmp_path):
    v = _make(tmp_path / "s.mp4", "null", size="640x360")
    assert {x.name: x for x in gates.run_all(v)}["format"].status == "fail"


def test_safe_zone_flags_text_under_the_ui():
    ok = gates.gate_safe([{"label": "mid", "box": [200, 800, 600, 150]}])
    bad = gates.gate_safe([{"label": "low", "box": [200, 1700, 600, 150]}])
    assert ok.status == "pass" and bad.status == "warn" and "low" in bad.detail


def test_check_service_writes_json(tmp_path):
    from wonhee import service
    v = _make(tmp_path / "c.mp4", "null")
    msg = service.check(v)
    assert msg.startswith("check c.mp4") and (tmp_path / "c.check.json").exists()


def test_half_size_draft_warns_instead_of_failing(tmp_path):
    v = _make(tmp_path / "h.mp4", "null", size="540x960")
    g = {x.name: x for x in gates.run_all(v)}["format"]
    assert g.status == "warn" and "--final" in g.detail


def test_single_black_last_frames_fail_even_under_blackdetect_minimum(tmp_path):
    v = _make(tmp_path / "f.mp4", "drawbox=c=black:t=fill:enable='gte(t,1.95)'")
    assert {x.name: x for x in gates.run_all(v)}["black"].status == "fail"
