"""breakdown: measured shot-by-shot package and the golden compare (DESIGN.md, Breakdown). Synthetic clips, CPU."""
import re
import shutil
import subprocess

import pytest
import yaml

from wonhee import service
from wonhee.analyze import breakdown as bd

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _clip(path, top: str, audio: str, secs: float = 3.0):
    """A 216x384 codesweat-shaped clip: `top` is an ffmpeg source for the top 52%, a grey face strip below.
    audio: 'clicks' (a 12 Hz train of short hits over a quiet bed) or 'none'."""
    v = [f"{top}:s=216x200:d={secs}:r=24", f"color=c=gray:s=216x184:d={secs}:r=24"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", v[0], "-f", "lavfi", "-i", v[1]]
    fc = "[0][1]vstack[v]"
    maps = ["-map", "[v]"]
    if audio == "clicks":
        cmd += ["-f", "lavfi", "-i",
                "aevalsrc=0.4*sin(2*PI*3000*t)*lt(mod(t\\,1/12)\\,0.004)+0.01*sin(2*PI*200*t)"
                f":s=44100:d={secs}"]
        maps += ["-map", "2"]
    cmd += ["-filter_complex", fc, *maps, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("bd")
    busy = "testsrc2=rate=24"                     # moving pattern + counter: operated-looking change everywhere
    still = "color=c=0x202830"              # a static dashboard: nothing moves
    return {"golden": _clip(d / "golden.mp4", busy, "clicks"),
            "good": _clip(d / "good.mp4", busy, "clicks"),
            "static": _clip(d / "static.mp4", still, "clicks"),
            "silent": _clip(d / "silent.mp4", busy, "none")}


def test_measure_regions_and_audio(clips):
    b = bd.measure(clips["golden"], "codesweat")
    assert [r.name for r in b.regions] == ["top", "band", "face"]
    top, face = b.region("top"), b.region("face")
    assert top.p90 > 0.05 and top.spread > 10
    assert face.p90 < 0.01                      # the grey strip never moves
    assert len(top.curve) == 6                  # 3 s at one digit per 0.5 s
    assert b.audio and b.lufs is not None and 8 <= b.onsets_s <= 14   # the 12 Hz click train
    assert not b.black_start and b.shots and b.shots[0].start == 0.0


def test_static_top_fails_compare(clips):
    g = bd.measure(clips["golden"], "codesweat")
    checks = bd.compare(g, bd.measure(clips["static"], "codesweat"))
    status = {c.name.split(" (")[0]: c.status for c in checks}
    assert status["top motion"] == "fail" and status["top spread"] == "fail"
    assert bd.verdict(checks) == "fail"


def test_good_draft_passes(clips):
    g = bd.measure(clips["golden"], "codesweat")
    checks = bd.compare(g, bd.measure(clips["good"], "codesweat"))
    assert bd.verdict(checks) == "pass", bd.compare_md(g, bd.measure(clips["good"], "codesweat"), checks)


def test_silent_draft_fails(clips):
    g = bd.measure(clips["golden"], "codesweat")
    checks = bd.compare(g, bd.measure(clips["silent"], "codesweat"))
    assert any(c.name == "audio" and c.status == "fail" for c in checks)


def test_layout_mismatch_and_unknown_layout(clips):
    with pytest.raises(ValueError):
        bd.measure(clips["good"], "nope")
    g = bd.measure(clips["golden"], "codesweat")
    with pytest.raises(ValueError):
        bd.compare(g, bd.measure(clips["good"], "full"))


# The VIDEO.md v1 conformance rules the package must meet (github.com/videomd/videomd SPEC.md, reader 1.2.0).
_LINE = re.compile(r"^#(\d+) (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)((?: \| [a-z][a-z0-9_-]*~? [^|]+?)*)$")
_MAP = re.compile(r"^(\S+) \| (\d+|-) \| ([^|]+)$")


def _front(p):
    t = p.read_text()
    fm, _, body = t[4:].partition("\n---\n")
    return yaml.safe_load(fm), body


def _block(body, name):
    m = re.search(rf"^```{name}[ \t]*\n(.*?)^```", body, re.S | re.M)
    return [x for x in m.group(1).split("\n") if x.strip()]


def test_package_conforms_to_videomd(clips, tmp_path):
    root = bd.write_package(bd.measure(clips["golden"], "codesweat"), tmp_path / "pkg", name="G1 Golden!")
    card, body = _front(root / "VIDEO.md")
    assert card["videomd"] == 1 and re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,62}[a-z0-9])?", card["name"])
    assert {"description", "source", "shots", "lang"} <= card.keys() and card["source"]["duration"] > 0
    for ln in _block(body, "videomd-map"):
        m = _MAP.match(ln)
        assert m, ln
        assert list(root.glob(m.group(1))), m.group(1)
    tl_fm, tl = _front(root / "video" / "timeline.md")
    assert tl_fm["part"] == "timeline" and tl_fm["shots"] == card["shots"] and tl_fm["tokens"] >= 0
    lines = _block(tl, "videomd-timeline")
    assert len(lines) == card["shots"] and all(_LINE.match(x) for x in lines)
    for n in range(1, card["shots"] + 1):
        fm, _ = _front(root / "video" / "shots" / f"{n:02d}.md")
        assert fm["part"] == "shot" and fm["shot"] == n and len(fm["time"]) == 2
    for p in (root / "video").glob("*.md"):
        fm, _ = _front(p)
        assert re.fullmatch(r"(x-)?[a-z][a-z0-9_]*", fm["part"]) and "tokens" in fm
    try:   # the reference validator, when it happens to be installed
        import videomd
    except ImportError:
        return
    assert videomd.check(root) == []


def test_breakdown_json_round_trips(clips):
    b = bd.measure(clips["good"], "full")
    assert bd.Breakdown.from_json(b.to_json()) == b


def test_service_package_and_compare(clips, tmp_path):
    ok, text = service.breakdown(str(clips["good"]), str(tmp_path / "pkg"), "codesweat")
    assert ok and "videomd: 1" in text and (tmp_path / "pkg" / "video" / "timeline.md").exists()
    ok, text = service.breakdown(str(clips["static"]), str(tmp_path / "cmp.md"), "codesweat",
                                 golden=str(clips["golden"]))
    assert not ok and "Measured compare: fail" in (tmp_path / "cmp.md").read_text()
    ok, text = service.breakdown(str(tmp_path / "missing.mp4"))
    assert not ok and "no such file" in text


def test_still_golden_makes_motion_not_the_bar(clips):
    """A locked-shot golden (G2, the plane skit) must not fail a still draft on motion, nor pass a busy one on it."""
    g = bd.measure(clips["static"], "codesweat")
    for draft in ("static", "good"):
        checks = bd.compare(g, bd.measure(clips[draft], "codesweat"))
        motion = [c for c in checks if c.name.startswith("top")]
        assert [c.status for c in motion] == ["n/a"], motion
        assert not any(c.status == "fail" for c in checks)


def test_side_by_side_video(clips, tmp_path):
    from wonhee.media import probe
    out = bd.side_by_side(clips["golden"], clips["silent"], tmp_path / "sbs.mp4", height=384)
    p = probe(out)
    assert p.height == 384 and p.width == 2 * 216 + 16
    assert abs(p.duration_ms / 1000 - 3.0) < 0.2


def test_service_compare_writes_video_beside_md(clips, tmp_path):
    ok, text = service.breakdown(str(clips["good"]), str(tmp_path / "c.md"), "codesweat", golden=str(clips["golden"]))
    assert ok and (tmp_path / "c.mp4").exists() and "side-by-side video" in (tmp_path / "c.md").read_text()


def test_golden_compare_logs_a_trial_against_the_last_one(clips, tmp_path, trial_log):
    """design: Trial ledger hooks (wonhee-golden). Baseline and parent = the last compare against the same golden."""
    ok1, _ = service.breakdown(str(clips["good"]), str(tmp_path / "a.md"), "codesweat", golden=str(clips["golden"]))
    ok2, _ = service.breakdown(str(clips["static"]), str(tmp_path / "b.md"), "codesweat", golden=str(clips["golden"]))
    a, b = trial_log()
    assert a["loop"] == "wonhee-golden" and a["metric"] == "checks_passed" and a["decision"] == "keep" and ok1
    assert "baseline" not in a and "parent" not in a and a["evidence"] == str(tmp_path / "a.md")
    assert int(a["value"]) <= int(a["n"]) and float(a["wall-s"]) > 0 and a["ref"]
    assert b["decision"] == "discard" and not ok2                       # a failed check is never kept
    assert b["baseline"] == a["value"] and b["parent"] == "good.mp4" and int(b["value"]) < int(a["value"])


def test_golden_compare_unchanged_when_the_ledger_is_down(clips, tmp_path, trial_log, monkeypatch, capsys):
    monkeypatch.setenv("AUTOMAX_TRIAL", str(tmp_path / "missing"))
    ok, text = service.breakdown(str(clips["good"]), str(tmp_path / "c.md"), "codesweat", golden=str(clips["golden"]))
    out, err = capsys.readouterr()
    assert ok and "Measured compare" in text and "trial not logged" in err and out == ""
    assert trial_log() == []
