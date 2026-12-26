"""Speed curves in the timeline (edit/speedramp.py, edit/edl.py). Source frames carry their own index as 12 black or
white blocks, so a test reads which source frame shows at each output frame without any OCR."""
import json
import subprocess

import numpy as np
import pytest

from wonhee.edit import edl, speedramp

FPS, BLK = 30, 20
W, H = 12 * BLK, 120


def _frame(n: int) -> bytes:
    f = np.full((H, W, 3), 128, np.uint8)
    for b in range(12):
        f[:BLK * 2, b * BLK:(b + 1) * BLK] = 255 if (n >> b) & 1 else 0
    return f.tobytes()


@pytest.fixture(scope="module")
def counter(tmp_path_factory):
    p = tmp_path_factory.mktemp("sr") / "counter.mp4"
    raw = b"".join(_frame(n) for n in range(FPS * 8))   # 8 s
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(p)],
                   input=raw, check=True)
    return p


def _read(path):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                       capture_output=True, check=True)
    fr = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)
    out = []
    for f in fr:
        out.append(sum(1 << b for b in range(12) if f[BLK // 2, b * BLK + BLK // 2] > 128))
    return out


def _spec(counter, speed, **kw):
    return {"canvas": [W, H], "fps": FPS, "duration": kw.pop("duration", 4), "bg": "#000000",
            "video": [{"src": str(counter), "in": 1, "at": kw.pop("at", 0), "speed": speed, "audio": "mute", **kw}]}


CURVE = {"points": [[0, 0.5], [1, 0.5], [2, 3.0]], "ease": "smooth"}


def test_ramp_source_frame_within_one_frame_of_curve_at_every_output_frame(counter, tmp_path):
    spec = _spec(counter, CURVE, duration=3.4)   # the source (8 s) runs out at about 3.5 s of output
    out = tmp_path / "o.mp4"
    edl.render(spec, out, draft=False)
    got = _read(out)
    c = speedramp.parse(CURVE)
    assert len(got) == round(3.4 * FPS)
    for n, g in enumerate(got):
        want = (1 + c.source_at(n / FPS)) * FPS
        assert abs(g - want) <= 1.0, (n, g, want)


def test_planned_length_equals_rendered_length_for_a_clip_with_no_until(counter, tmp_path):
    spec = _spec(counter, CURVE, duration=6, out=5)   # source 1..5 s, length decided by the curve
    plan = edl.render(spec, tmp_path / "o.mp4", plan=True)
    v = plan["video"][0]
    spec["duration"] = v["until"]
    out = tmp_path / "o2.mp4"
    edl.render(spec, out, draft=False)
    got = _read(out)
    assert abs(len(got) - v["length"] * FPS) <= 1
    assert abs(got[-1] - 5 * FPS) <= 1.5 * 3.0 + 1   # ends on the planned out-point (last frame is up to 3 src frames early)


def test_constant_curve_gives_same_frames_as_constant_speed(counter, tmp_path):
    for sp in (2.0, 0.5):
        a, b = tmp_path / f"a{sp}.mp4", tmp_path / f"b{sp}.mp4"
        edl.render(_spec(counter, sp), a, draft=False)
        edl.render(_spec(counter, {"points": [[0, sp], [1, sp]], "remap": True}), b, draft=False)
        ga, gb = _read(a), _read(b)
        assert len(ga) == len(gb)
        assert max(abs(x - y) for x, y in zip(ga, gb)) <= 1


def test_constant_curve_plans_to_the_old_ffmpeg_command(counter, tmp_path):
    a = edl.render(_spec(counter, 2), tmp_path / "o.mp4", plan=True)["ffmpeg"]
    b = edl.render(_spec(counter, {"points": [[0, 2], [3, 2]]}), tmp_path / "o.mp4", plan=True)["ffmpeg"]
    assert a == b and "setpts=(PTS-STARTPTS)/2.0" in a


def test_cut_after_the_ramp_stays_on_time(counter, tmp_path):
    spec = _spec(counter, CURVE, duration=4, until=2.5)
    spec["video"].append({"src": str(counter), "in": 5, "at": 2.5, "until": 4, "audio": "mute"})
    out = tmp_path / "o.mp4"
    edl.render(spec, out, draft=False)
    got = _read(out)
    assert abs(got[int(2.5 * FPS) + 1] - 5 * FPS) <= 2 and abs(got[int(2.5 * FPS) - 2] - got[int(2.5 * FPS) - 3]) < 20
    assert abs(got[-1] - (5 + 1.5) * FPS) <= 2


def test_text_after_the_ramp_is_planned_on_the_output_clock(counter, tmp_path):
    pytest.importorskip("cv2")
    spec = _spec(counter, CURVE, duration=4, until=2.5)
    spec["text"] = [{"text": "hi", "at": 2.5, "until": 4}]
    r = edl.render(spec, tmp_path / "o.mp4", plan=True)
    assert r["text"][0]["at"] == 2.5 and r["video"][0]["until"] == 2.5


def test_below_half_speed_is_flagged_unless_interpolated(counter, tmp_path):
    slow = {"points": [[0, 0.25], [1, 1]]}
    assert "SPEED_REPEAT" in edl.render(_spec(counter, slow), tmp_path / "o.mp4", plan=True)["video"][0]["flags"][0]
    r = edl.render(_spec(counter, {**slow, "interp": "blend"}), tmp_path / "o.mp4", plan=True)
    assert "flags" not in r["video"][0] and "minterpolate" in r["ffmpeg"]


def test_presets_and_bad_values():
    c = speedramp.parse({"preset": "slow_fast", "slow": 0.3, "fast": 2.5})
    assert c.speed_at(0.2) == 0.3 and c.speed_at(5) == 2.5
    assert speedramp.parse({"preset": "hit_hold"}).speed_at(0) > speedramp.parse({"preset": "hit_hold"}).speed_at(2)
    with pytest.raises(ValueError):
        speedramp.parse({"preset": "nope"})
    with pytest.raises(ValueError):
        speedramp.parse({"points": [[0, 0.01], [1, 1]]})
    with pytest.raises(ValueError):
        speedramp.parse({"points": [[0, 1], [1, 2]], "audio": "loud"})


def test_audio_modes_build_a_piece_per_segment(counter, tmp_path):
    for mode in ("pitch", "follow"):
        c = speedramp.parse({**CURVE, "audio": mode})
        lines = speedramp.audio_pieces(c, 0, 1.0, 3.0, "x", 0)
        assert lines[-1].startswith("[vp0_0]") and "concat" in lines[-1]
        assert ("atempo" in lines[0]) == (mode == "pitch")
