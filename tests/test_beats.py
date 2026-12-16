"""Beat cuts and the listen check (DESIGN.md › Beat cuts, Audio listen check). Small synthetic clips, no models."""
import json
import shutil
import subprocess
from pathlib import Path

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


def test_print_pops_a_tilted_white_bordered_card_over_a_dark_blur(tmp_path):
    """The photo-stack move from the trend's template: the dish arrives as a print, not full frame."""
    _clip(tmp_path / "red.mp4", "red")
    s = {"size": [180, 320], "fps": 30, "beat": 0.5, "shots": [
        {"src": "red.mp4", "dur": 0.5, "print": {"scale": 0.7, "angle": 5, "border": 8, "pop": 4}}]}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(s))
    spec = beats.load(p)
    frames = beats._shot_frames(spec, spec["shots"][0], 15)
    last = frames[-1]
    assert last[160, 90, 2] > 180 and last[160, 90, 1] < 60       # red picture in the middle of the card
    assert last[5, 5].mean() < 120                                  # corner: darkened background, not red-bright
    bgr = last.astype(int)
    white = (bgr.min(axis=2) > 220).sum()
    assert white > 150                                              # the white border is there
    assert not np.array_equal(frames[0], frames[-1])                # it pops: first frame differs from the settled one


def test_caption_pos_places_the_text_and_load_checks_it(tmp_path, spec):
    s = json.loads(spec.read_text())
    s["shots"][0]["caption_pos"] = [0.3, 0.25]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(s))
    sp = beats.load(p)
    f = beats._caption_filter(sp, beats.plan(sp))
    assert "x=w*0.3-text_w/2" in f and "y=h*0.25" in f
    s["shots"][0]["caption_pos"] = [2, 0.25]
    p.write_text(json.dumps(s))
    with pytest.raises(beats.BeatsError, match="caption_pos"):
        beats.load(p)


def test_three_value_dip_is_exact_and_the_vignette_measures(spec, tmp_path):
    from wonhee.analyze import ledger
    s = json.loads(spec.read_text())
    s["shots"][0]["dip"] = [3, 2, 3]
    s["shots"][1]["out"] = "cut"
    s["dip_vignette"] = 0.615
    spec.write_text(json.dumps(s))
    loaded = beats.load(spec)
    spans = beats.plan(loaded)
    a, col = beats.dip_curve(loaded, spans)
    b = spans[1][0]
    assert list(a[b - 4:b + 6]) == [0, 0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0]
    r = beats.render(spec, tmp_path / "out")
    led = ledger.build(tmp_path / "out" / Path(r["blank"]).name)
    dips = [t for t in led.transitions if t.kind == "dip_white"]
    assert len(dips) == 1
    d = dips[0]
    assert (d.up, d.hold, d.down) == (3, 2, 3)
    assert abs(d.vignette - 0.615) < 0.02


def test_vertical_intro_blur_smears_up_down_then_resolves(spec):
    s = beats.load(spec)
    base = {"src": "wide.mp4", "dur": 0.4, "fit": "width"}  # letterbox bars: horizontal edges to smear
    frames = beats._shot_frames(s, {**base, "intro_blur": {"kind": "vertical", "amount": 0.9, "frames": 4}}, 6)
    plain = beats._shot_frames(s, base, 6)
    col = lambda f: f[:, f.shape[1] // 2].astype(int)  # noqa: E731
    row = lambda f: f[f.shape[0] // 2].astype(int)  # noqa: E731
    assert np.abs(col(frames[0]) - col(plain[0])).max() > 30   # the bar edges smear up and down
    assert np.abs(row(frames[0]) - row(plain[0])).max() < 3    # nothing smears sideways
    assert np.array_equal(frames[5], plain[5])


def test_pil_caption_is_pushed_out_of_the_instagram_ui(tmp_path, spec):
    s = json.loads(spec.read_text())
    s["size"] = [1080, 1920]
    s["caption"] = {"engine": "pil", "font": "Archivo-VF.ttf", "axes": {"wght": 900}, "size": 100, "stroke": 8}
    sp = beats.load(spec)
    sp.update(size=[1080, 1920], caption=s["caption"])
    # asks for the top strip, then for the right rail band: both must come back inside the safe zones
    top = beats.caption_layer(sp, {"caption": "tickets", "caption_pos": [0.5, 0.0]})[2]["box"]
    assert top[1] >= 1920 * beats.UI_TOP
    rail = beats.caption_layer(sp, {"caption": "pull request", "caption_pos": [0.95, 0.5]})
    assert rail[2]["moved"] and rail[2]["box"][2] <= 1080 * beats.UI_RAIL_X + 1
    assert rail[1].max() > 0.9  # the text is actually drawn, heavy and opaque


def test_blank_can_carry_captions_and_no_audio_track(spec, tmp_path):
    s = json.loads(spec.read_text())
    s["caption"] = {"engine": "pil", "font": "Archivo-VF.ttf", "size": 40, "stroke": 4}
    s["blank"] = {"captions": True, "audio": False}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(s))
    r = beats.render(p, tmp_path / "out")
    streams = lambda f: subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of",
                                        "csv=p=0", f], capture_output=True, text=True).stdout.split()
    assert streams(r["blank"]) == ["video"] and "audio" in streams(r["preview"])
    pre, _ = vfx.decode(Path(r["preview"]), 0, None, 320, 30)
    bl, _ = vfx.decode(Path(r["blank"]), 0, None, 320, 30)
    assert np.abs(pre[5].astype(int) - bl[5].astype(int)).mean() < 3  # same captioned picture in both
    assert (tmp_path / "out" / "captions_ui").is_dir()


def test_fit_blur_keeps_the_whole_picture_over_a_blurred_fill():
    import numpy as np
    wide = np.zeros((100, 200, 3), np.uint8)
    wide[:, :10] = (0, 0, 255)  # a red left edge that a cover crop would lose
    out = beats._fit(wide, {"fit": "blur"}, 108, 192)
    assert out.shape == (192, 108, 3)
    assert out[96, 2, 2] > 200 and out[96, 2, 0] < 50  # the picture's own left edge is there, sharp
    assert out[5, 54].max() < 120  # the fill above it is the darkened blur


def test_render_measures_caption_contrast_on_every_sampled_frame(spec, tmp_path):
    s = json.loads(spec.read_text())
    s["caption"] = {"engine": "pil", "font": "Archivo-VF.ttf", "size": 60, "color": "white", "stroke": 0}
    p = tmp_path / "w.json"
    p.write_text(json.dumps(s))
    leg = beats.render(p, tmp_path / "plain")["legible"]
    assert leg["verdict"] == "fail" and leg["frames_with_caption"] > 3   # white letters over the white dip
    assert any(abs(f["t"] - 0.5) < 0.1 for f in leg["flagged"]) and "black" in leg["flagged"][0]["fix"]
    s["caption"]["stroke"] = 6
    p.write_text(json.dumps(s))
    assert beats.render(p, tmp_path / "stroked")["legible"]["verdict"] == "pass"
