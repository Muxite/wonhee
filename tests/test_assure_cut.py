"""Assurance pyramid for cuts (docs/production/assurance.md): layer 2 proves the timeline from numbers before render,
layer 3 proves the export. design: production/assurance § video layers."""
import json
import shutil
import subprocess

import pytest

from wonhee import service
from wonhee.review import timeline as tl

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _clip(path, secs=3.0, size="540x960"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={secs}",
                    "-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _spec(**kw):
    s = {"canvas": [1080, 1920], "fps": 30, "duration": 2.0,
         "video": [{"src": "take.mp4", "in": 0.5, "out": 2.5, "at": 0}],
         "text": [{"text": "this is fine", "at": 0.2, "until": 1.8, "y": 0.4}]}
    s.update(kw)
    return s


@pytest.fixture
def proj(tmp_path):
    _clip(tmp_path / "take.mp4")
    return tmp_path


def g(gates):
    return {x.name: x.status for x in gates}


def test_clean_timeline_passes(proj):
    gates, asks, decides = tl.check_spec(_spec(), proj)
    assert set(g(gates).values()) <= {"pass"}, gates
    assert not asks and not decides


def test_missing_asset_fails_before_render(proj):
    gates, _, _ = tl.check_spec(_spec(video=[{"src": "gone.mp4", "in": 0, "out": 1, "at": 0}]), proj)
    assert g(gates)["assets"] == "fail"


def test_clip_past_its_source_fails(proj):
    gates, _, _ = tl.check_spec(_spec(video=[{"src": "take.mp4", "in": 2.0, "out": 4.0, "at": 0}]), proj)
    assert g(gates)["bounds"] == "fail"


def test_caption_past_the_end_fails_and_flash_warns(proj):
    gates, _, _ = tl.check_spec(_spec(text=[{"text": "late", "at": 1.5, "until": 2.6, "y": 0.4}]), proj)
    assert g(gates)["captions"] == "fail"
    gates, _, _ = tl.check_spec(_spec(text=[{"text": "blink", "at": 0.5, "until": 0.7, "y": 0.4}]), proj)
    assert g(gates)["captions"] == "warn"


def test_must_keep_range_cut_out_fails(proj):
    keep = [{"src": "take.mp4", "in": 0.0, "out": 1.0, "why": "the finished build"}]
    gates, _, _ = tl.check_spec(_spec(must_keep=keep), proj)
    assert g(gates)["must keep"] == "fail"           # the cut starts at 0.5 s of the take
    gates, _, _ = tl.check_spec(_spec(must_keep=[{"src": "take.mp4", "in": 0.6, "out": 2.4}]), proj)
    assert g(gates)["must keep"] == "pass"


def test_uncertain_material_and_public_go_to_the_owner(proj):
    _, asks, decides = tl.check_spec(_spec(uncertain=[{"src": "take.mp4", "why": "a stranger's face"}], public=True,
                                           review={"ask": ["Does the cold open make sense before the title (0-1.2 s)?"]}),
                                     proj)
    assert any("stranger" in d for d in decides) and any("public" in d for d in decides)
    assert asks == ["Does the cold open make sense before the title (0-1.2 s)?"]


def test_export_checks_decode_and_length(proj):
    v = _clip(proj / "cut.mp4", secs=2.0, size="1080x1920")
    (proj / "cut.resolved.json").write_text(json.dumps({"duration": 2.0}))
    gates = tl.check_export(v)
    assert g(gates)["decode"] == "pass" and g(gates)["duration"] == "pass"
    (proj / "cut.resolved.json").write_text(json.dumps({"duration": 3.5}))
    assert g(tl.check_export(v))["duration"] == "fail"
    bad = proj / "broken.mp4"
    bad.write_bytes(v.read_bytes()[: len(v.read_bytes()) // 2])
    assert g(tl.check_export(bad))["decode"] == "fail"


def test_service_prints_runner_protocol(proj):
    (proj / "cut.json").write_text(json.dumps(_spec(public=True)))
    text, ok = service.assure("timeline", proj)
    assert ok and text.startswith("assure timeline cut.json: PASS")
    assert "ASSURE-DECIDE: marked for public release" in text
