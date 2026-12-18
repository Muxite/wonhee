"""Trend pin, build gate and version cap (docs/playbooks/trend.md, DESIGN.md › Trend pin). Synthetic audio and video
made with numpy + ffmpeg in tmp dirs; no network, no models."""
import json
import shutil
import subprocess
import wave

import numpy as np
import pytest

from wonhee import service, trend

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
SR = trend.SR


def _bed(drop=4.6, gap=0.6, total=10.0, period=0.5, seed=0):
    """A trend-shaped bed: soft clicks on the beat, a quiet gap, then kicks + bass from the drop."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(total * SR)) / SR
    y = 0.003 * rng.standard_normal(t.size)
    for b in np.arange(0.0, total, period):
        i = int(b * SR)
        n = int(0.06 * SR)
        env = np.exp(-np.arange(n) / (0.012 * SR))
        if b < drop - gap - 1e-6:
            y[i:i + n] += 0.25 * env * rng.standard_normal(n)[:len(y[i:i + n])]
        elif b >= drop - 1e-6:
            kick = np.sin(2 * np.pi * 60 * np.arange(n) / SR) * env
            y[i:i + n] += (0.9 * kick + 0.2 * env * rng.standard_normal(n))[:len(y[i:i + n])]
    before = t < drop - gap  # a continuous pad under the intro, so the gap is quieter than the music around it
    y[before] += 0.08 * np.sin(2 * np.pi * 330 * t[before]) * (1 + 0.3 * np.sin(2 * np.pi * 0.7 * t[before]))
    after = t >= drop
    y[after] += 0.15 * np.sin(2 * np.pi * 82 * t[after])
    return y.astype(np.float32)


def _wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def _video(path, colors, seconds_each, audio=None, size="180x320"):
    """Solid colour shots (hard cuts between them), optional audio track."""
    parts = []
    for k, c in enumerate(colors):
        p = path.parent / f"_{path.stem}_{k}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"color=c={c}:s={size}:d={seconds_each[k]}:r=30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(p)], check=True)
        parts.append(p)
    lst = path.parent / f"_{path.stem}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
    cmd += (["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-shortest"] if audio else [])
    subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_drop_found_at_the_end_of_the_quiet_gap():
    d = trend.detect_drop(_bed(drop=4.6))
    assert d["drop"] == pytest.approx(4.6, abs=0.05)
    assert d["gap"] is not None and d["gap"][1] == pytest.approx(4.6, abs=0.06)
    assert d["period"] == pytest.approx(0.5, abs=0.02)


def test_xcorr_recovers_a_known_shift_within_one_frame():
    y = _bed(seed=1)
    for shift in (0.37, 1.234):
        k = int(shift * SR)
        sig = np.concatenate([np.zeros(k, np.float32), y])[: len(y) - 2000]  # later and cut short
        off, peak = trend.xcorr(y, sig)
        assert off == pytest.approx(shift, abs=1 / 30)
        assert peak > 0.9
    off, _ = trend.xcorr(y, y[int(0.8 * SR):])  # the other way: sig starts 0.8 s into the sound
    assert off == pytest.approx(-0.8, abs=1 / 30)


def test_consensus_takes_the_median_of_agreeing_refs():
    c = trend.consensus([[-2.0, -1.0, 0.5], [-1.04, 0.46], [-0.97, 0.55, 2.0]])
    agreed = [k for k in c if k["consensus"]]
    assert [k["rel"] for k in agreed] == [-1.0, 0.5]
    assert all(k["support"] == 3 for k in agreed)


def _beats_project(tmp_path, kind="trend"):
    proj = tmp_path / "proj"
    (proj / "work").mkdir(parents=True)
    _wav(proj / "bed.wav", _bed(total=6))
    _video(proj / "a.mp4", ["gray"], [2])
    spec = {"root": "..", "name": "t", "size": [90, 160], "fps": 30, "beat": 0.5,
            "audio": {"src": "bed.wav", "loudnorm": None, "fade_out": 0},
            "shots": [{"src": "a.mp4", "dur": 0.5}, {"src": "a.mp4", "in": 0.5, "dur": 0.5}]}
    (proj / "work" / "v_beats.json").write_text(json.dumps(spec))
    (proj / "reel.json").write_text(json.dumps({"kind": kind, "versions": [], "cap": 3, "state": "open"}))
    return proj, proj / "work" / "v_beats.json"


def test_cut_beats_refuses_a_trend_project_without_a_pin(tmp_path):
    proj, spec = _beats_project(tmp_path)
    ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / "x"))
    assert not ok and "pin" in text
    assert not (proj / "outputs" / "x").exists()
    ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / "x"), no_pin="smoke test, Muk said so")
    assert ok, text
    assert "NO PIN" in text
    r = json.loads((proj / "reel.json").read_text())
    assert r["versions"][0]["no_pin"] == "smoke test, Muk said so"
    assert r["log"][0]["event"] == "no_pin"


def test_cut_beats_without_reel_json_or_for_other_kinds_still_works(tmp_path):
    proj, spec = _beats_project(tmp_path, kind="footage")
    ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / "x"))
    assert ok, text
    (proj / "reel.json").unlink()
    ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / "y"))
    assert ok, text
    assert not (proj / "reel.json").exists()


def test_trend_build_refuses_without_a_pin(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    ok, text = service.trend("v1", str(proj))
    assert not ok and "pin" in text


def test_version_cap_at_three(tmp_path):
    proj = tmp_path / "p"
    (proj / "pin").mkdir(parents=True)
    (proj / "pin" / "pin.json").write_text(json.dumps({"status": "pinned"}))
    for n in (1, 2):
        trend.gate(proj)
        assert "v3" not in trend.record(proj, spec=None, out=f"v{n}")
    assert json.loads((proj / "reel.json").read_text())["state"] == "building"
    trend.gate(proj)
    msg = trend.record(proj, spec=None, out="v3")
    assert trend.DECIDE_MSG.upper() in msg
    assert json.loads((proj / "reel.json").read_text())["state"] == "decide"
    assert trend.DECIDE_MSG in (proj / "DECIDE.md").read_text()
    with pytest.raises(trend.TrendError, match="over-cap"):
        trend.gate(proj)
    notes = trend.gate(proj, over_cap="Muk: one more for the caption")
    assert "OVER CAP" in notes[0]
    trend.record(proj, spec=None, out="v4", over_cap="Muk: one more for the caption")
    r = json.loads((proj / "reel.json").read_text())
    assert r["versions"][3]["over_cap"] == "Muk: one more for the caption" and r["state"] == "over_cap"


def test_cut_beats_counts_versions_and_refuses_the_fourth(tmp_path):
    proj, spec = _beats_project(tmp_path, kind="footage")
    for n in (1, 2, 3):
        ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / f"v{n}"))
        assert ok, text
    assert "LAST VERSION" in text and (proj / "DECIDE.md").is_file()
    ok, text = service.cut("beats", str(spec), out=str(proj / "outputs" / "v4"))
    assert not ok and "cap" in text


def test_pin_then_v1_lands_the_drop_where_the_refs_put_it(tmp_path):
    """Two refs of the same sound, the second starting 0.4 s later in the song (so its drop is 0.4 s earlier), with
    a cut 1 s before and on the drop. The pin aligns them; v1's bed puts the drop at the refs' median."""
    src = tmp_path / "src"
    src.mkdir()
    y = _bed(drop=4.6, total=9)
    a1 = _wav(src / "a1.wav", y)
    a2 = _wav(src / "a2.wav", y[int(0.4 * SR):])
    r1 = _video(src / "ref1.mp4", ["red", "blue", "green"], [3.6, 1.0, 4.4], audio=a1)
    r2 = _video(src / "ref2.mp4", ["red", "blue", "green"], [3.2, 1.0, 4.4], audio=a2)
    clip = _video(src / "mine.mp4", ["yellow"], [3])
    proj = tmp_path / "proj"
    ok, text = service.trend("pin", str(proj), refs=[str(r1), str(r2)], clips=[str(clip), str(clip), str(clip)])
    assert ok, text
    p = json.loads((proj / "pin" / "pin.json").read_text())
    assert p["status"] == "pinned" and len(p["inputs_sha256"]) == 64
    assert p["refs"][1]["offset_to_ref1"] == pytest.approx(-0.4, abs=1 / 30)
    assert p["refs"][1]["drop_offset_to_ref1"] == pytest.approx(-0.4, abs=0.06)
    assert p["consensus"]["drop_at"] == pytest.approx(4.4, abs=0.06)
    assert p["clips"][0]["audio"] is False and p["clips"][0]["sheets"]
    for f in ("timing.md", "timing.json", "taste_questions.md"):
        assert (proj / "pin" / f).is_file()
    assert (proj / "pin" / "taste_questions.md").read_text().count("\n1. ") == 1
    rels = [k["rel"] for k in p["consensus"]["cuts"] if k["consensus"]]
    assert any(abs(r + 1.0) < 0.1 for r in rels) and any(abs(r) < 0.1 for r in rels)
    assert json.loads((proj / "reel.json").read_text())["kind"] == "trend"

    ok, text = service.trend("v1", str(proj))
    assert ok, text
    spec = json.loads((proj / "work" / "v1_beats.json").read_text())
    assert spec["_trend"]["drop_lands_at"] == pytest.approx(p["consensus"]["drop_at"], abs=1 / 30)
    starts = np.cumsum([0] + [s["dur"] for s in spec["shots"]])
    assert np.min(np.abs(starts - p["consensus"]["drop_at"])) < 1 / 30  # a cut on the drop
    assert (proj / "outputs" / "v1" / "taste_questions.md").is_file()
    assert json.loads((proj / "reel.json").read_text())["versions"][0]["n"] == 1
