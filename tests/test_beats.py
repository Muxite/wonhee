"""Beat cuts and the listen check (DESIGN.md › Beat cuts, Audio listen check). Small synthetic clips, no models."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from wonhee.analyze import listen
from wonhee.edit import beats, vfx

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _clip(path, color, seconds=2, size="180x320"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:d={seconds}:r=30",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _tone_bed(path, seconds=6):
    # a sweep, so every half second sounds different and can be located
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"aevalsrc='sin(2*PI*(200+120*t)*t)+0.3*sin(2*PI*55*t*t)':s=44100:d={seconds}",
                    "-c:a", "pcm_s16le", str(path)], check=True)
    return path


@pytest.fixture()
def spec(tmp_path):
    _clip(tmp_path / "grey.mp4", "gray")
    _clip(tmp_path / "red.mp4", "red")
    _clip(tmp_path / "wide.mp4", "blue", size="320x180")
    _tone_bed(tmp_path / "bed.wav")
    s = {"name": "t", "size": [180, 320], "fps": 30, "beat": 0.5,
         "audio": {"src": "bed.wav", "loudnorm": None, "fade_out": 0},
         "shots": [{"src": "grey.mp4", "beats": 1, "caption": "one", "out": "white", "dip": [3, 3]},
                   {"src": "red.mp4", "beats": 1, "caption": "two", "out": "black", "dip": [3, 3]},
                   {"src": "wide.mp4", "dur": 0.4, "fit": "width"},
                   {"src": "red.mp4", "in": 0.5, "beats": 0.5, "intro_blur": {"amount": 0.9, "frames": 4},
                    "vfx": [{"fx": "soft_light", "amount": 0.3}], "bw": 1.4}]}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(s))
    return p


def test_plan_rounds_edges_once_so_cuts_stay_on_the_beat():
    s = {"fps": 30, "beat": 60 / 130 * 2, "shots": [{"beats": 0.5}] * 7}
    spans = beats.plan(s)
    ends = [f0 + n for f0, n in spans]
    assert ends == [round((k + 1) * 0.5 * s["beat"] * 30) for k in range(7)]
    assert all(spans[k + 1][0] == ends[k] for k in range(6))


def test_length_trims_the_last_shot():
    spans = beats.plan({"fps": 30, "length": 1.0, "shots": [{"dur": 0.6}, {"dur": 0.6}]})
    assert spans == [(0, 18), (18, 12)]


def test_dip_peaks_on_the_boundary_with_its_colour(spec):
    s = beats.load(spec)
    spans = beats.plan(s)
    a, col = beats.dip_curve(s, spans)
    b1, b2 = spans[1][0], spans[2][0]
    assert a[b1] == 1 and col[b1] == 1          # white, caption swaps here
    assert a[b2] == 1 and col[b2] == 0          # black
    assert 0 < a[b1 - 1] < 1 and a[b1 - 4] == 0
    assert a[spans[3][0]] == 0                  # plain cut


def test_render_writes_preview_blank_events_and_holds_frames(spec, tmp_path):
    r = beats.render(spec, tmp_path / "out")
    for k in ("preview", "blank", "events"):
        assert (tmp_path / "out").joinpath(r[k]).exists()
    frames, _ = vfx.decode(tmp_path / "out" / "t_blank.mp4", 0, None, 320, 30)
    assert len(frames) == r["frames"] == 15 + 15 + 12 + 8
    assert frames[15].mean() > 235                  # full white on the first boundary
    assert frames[30].mean() < 20                   # full black on the second
    letter = frames[33]
    assert letter[:60].mean() < 25 and letter[160, 90, 0] > 150   # blue band in the middle, black above
    last = frames[-1]
    assert abs(int(last[..., 0].mean()) - int(last[..., 2].mean())) < 6   # bw: channels equal
    plan = json.loads((tmp_path / "out" / "plan.json").read_text())
    assert [x["first_frame"] for x in plan["shots"]] == [0, 15, 30, 42]


def test_load_refuses_bad_specs(tmp_path, spec):
    s = json.loads(spec.read_text())
    s["shots"][0]["out"] = "fade"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(s))
    with pytest.raises(beats.BeatsError):
        beats.load(p)
    s["shots"][0]["out"] = "cut"
    s["shots"][1]["src"] = "missing.mp4"
    p.write_text(json.dumps(s))
    with pytest.raises(beats.BeatsError, match="no such clip"):
        beats.load(p)


def test_listen_passes_one_take_and_fails_a_loop(tmp_path):
    bed = _tone_bed(tmp_path / "bed.wav")
    one = tmp_path / "one.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-t", "4", "-i", str(bed), str(one)], check=True)
    ok, text = listen.listen(one, bed, 0.5)
    assert ok, text
    looped = tmp_path / "loop.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(bed), "-filter_complex",
                    "[0]atrim=0:3,asetpts=N/SR/TB[a];[0]atrim=2:4,asetpts=N/SR/TB[b];[a][b]concat=n=2:v=0:a=1",
                    str(looped)], check=True)
    ok, text = listen.listen(looped, bed)
    assert not ok and "loop at 3.0 s" in text


def test_repeats_finds_a_looped_slice_without_a_ref():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000).astype(np.float32) * 0.2        # one second of noise
    y = np.concatenate([rng.standard_normal(8000).astype(np.float32) * 0.2, x, x, x])
    found = listen.repeats(y)
    assert found and found[0]["lag"] == pytest.approx(1.0, abs=0.06)
