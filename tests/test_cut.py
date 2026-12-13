"""The footage-reel toolkit (wonhee/edit/cut.py, wonhee/analyze/footage.py; DESIGN.md › Footage reels)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from wonhee.analyze import footage as fs
from wonhee.edit import cut

STYLE = {"font_time": "Figtree-VF.ttf", "size_time": 67, "time_weight": 700, "font_caption": "Figtree-VF.ttf",
         "size_caption": 57, "caption_weight": 500, "text_y": 520, "box": 0, "shadow": 0.9, "shadow_r": 7,
         "type_on_s": 0.6, "ambient_volume": 0.4,
         "looks": {"one": {"knobs": {"contrast": 0.18, "shadow_hue": "teal", "shadow_tone": 0.06},
                           "texture": {"sharpen": 0.35, "vignette": "PI/7"}}}}


def edit_of(segments):
    return {"name": "t", "version": "v1", "default_look": "one", "style": json.loads(json.dumps(STYLE)),
            "segments": segments}


def test_durations_and_single_shot_cards():
    s = {"n": 1, "time": "9:32am", "src": "a.mp4", "in": 1.0, "out": 5.0, "speed": 2.0}
    assert cut.shots_of(s) == [{"src": "a.mp4", "in": 1.0, "out": 5.0, "speed": 2.0}]
    assert cut.seg_dur(s) == 2.0
    two = {"shots": [{"src": "a", "in": 0, "out": 3}, {"src": "b", "in": 0, "out": 10, "speed": 5}]}
    assert cut.seg_dur(two) == 5.0


def test_pace_gate_counts_read_time_after_type_on():
    words8 = "one two three four five six seven eight"
    e = edit_of([{"n": 1, "time": "9am", "caption": words8, "shots": [{"src": "a", "in": 0, "out": 3.6}]},
                 {"n": 2, "time": "9am", "caption": words8, "shots": [{"src": "a", "in": 0, "out": 3.7}]}])
    rows, total = cut.pace(e)
    # need = 0.6 type-on + 0.6 + 8 / 3.2 = 3.7
    assert [r["ok"] for r in rows] == [False, True]
    assert rows[0]["need"] == 3.7 and total == 7.3


def test_fit_speeds_up_whole_shot_instead_of_cutting():
    e = edit_of([{"n": 1, "time": "1pm", "caption": "lunch", "shots": [{"src": "a", "in": 0, "out": 60, "speed": 6}]},
                 {"n": 2, "time": "2pm", "caption": "desk", "shots": [{"src": "b", "in": 2, "out": 12}]}])
    cut.fit(e, slack=0.7, min_s=2.2)
    a, b = e["segments"][0]["shots"][0], e["segments"][1]["shots"][0]
    assert (a["in"], a["out"]) == (0, 60) and a["speed"] > 6  # whole action kept, faster
    assert b["in"] == 2 and b.get("speed", 1) == 1 and b["out"] < 12  # a 1x shot is trimmed from its end
    assert all(r["ok"] for r in cut.pace(e)[0])
    assert cut.seg_dur(e["segments"][0]) == pytest.approx(0.6 + 0.6 + 1 / 3.2 + 0.7, abs=0.01)


def test_gamma_matches_dayinlife_v13_measurement():
    # v13 card 1 measured luma 91.78 and shipped gamma 1.152 for a target of 105
    assert cut.gamma_for(91.78) == pytest.approx(1.152, abs=0.002)
    assert cut.gamma_for(20) == 1.4 and cut.gamma_for(250) == 0.85  # clamped both ways


def test_clock_spin_eases_between_times():
    assert cut.fmt_clock(cut._minutes("1:40pm")) == "1:40pm"
    assert cut.fmt_clock(cut._minutes("11:59am") + 2) == "12:01pm"


@pytest.fixture()
def project(tmp_path, tiny_video):
    """A project laid out like dayinlife: broll/ (with a nested folder), work/edit.json."""
    (tmp_path / "broll" / "day2").mkdir(parents=True)
    shutil.copy(tiny_video, tmp_path / "broll" / "20261203_093245.mp4")
    shutil.copy(tiny_video, tmp_path / "broll" / "day2" / "PXL_20261204_144829679.mp4")
    (tmp_path / "work").mkdir()
    e = edit_of([
        {"n": 1, "time": "9:32am", "caption": "Day in my life", "shots": [{"src": "20261203_093245.mp4", "in": 0,
                                                                           "out": 3, "speed": 1.5}]},
        {"n": 2, "time": "1:40pm", "caption": "Long meeting", "spin": {"from": "1:40pm", "to": "4:43pm",
                                                                       "start": 0.6, "dur": 0.7},
         "enh": ["nlmeans"], "shots": [{"src": "day2/PXL_20261204_144829679.mp4", "in": 0, "out": 2.0,
                                        "gamma": 1.2}]},
    ])
    (tmp_path / "work" / "edit.json").write_text(json.dumps(e))
    return tmp_path


def duration(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(p)], capture_output=True, text=True).stdout)


def test_render_cards_preview_contact_and_clicks(project):
    e = json.loads((project / "work" / "edit.json").read_text())
    paths = cut.Paths(footage=project / "broll", work=project / "work", out=project / "outputs" / "v1")
    f = cut.render(e, paths, progress=lambda m: None)
    assert f.name == "t_v1.mp4" and duration(f) == pytest.approx(4.0, abs=0.1)
    assert (paths.out / "t_v1_preview.mp4").is_file() and (paths.out / "t_v1_contact.jpg").is_file()
    assert (project / "work" / "luts" / "one.cube").is_file()
    o = cut.add_clicks(e, f, paths.out / "t_v1_clicks.mp4")
    assert cut.has_audio(o) and duration(o) == pytest.approx(4.0, abs=0.15)


def test_render_refuses_unknown_enh_and_missing_time(project):
    e = json.loads((project / "work" / "edit.json").read_text())
    paths = cut.Paths(footage=project / "broll", work=project / "work", out=project / "out")
    e["segments"][1]["enh"] = ["glitch"]  # rejected on dayinlife (v8): not in the toolkit
    with pytest.raises(cut.CutError, match="unknown enh"):
        cut.render(e, paths, progress=lambda m: None)
    e["segments"][0]["time"] = ""
    with pytest.raises(cut.CutError, match="no time"):
        cut.render(e, paths, progress=lambda m: None)


def test_match_exposure_writes_gamma(project):
    e = json.loads((project / "work" / "edit.json").read_text())
    paths = cut.Paths(footage=project / "broll", work=project / "work", out=project / "out")
    cut.match_exposure(e, paths, keep=(2,))
    assert 0.85 <= e["segments"][0]["shots"][0]["gamma"] <= 1.4
    assert e["segments"][1]["shots"][0]["gamma"] == 1.2  # kept


def test_scan_walks_nested_folders_and_skips_outputs(project):
    (project / "broll" / "outputs" / "v1").mkdir(parents=True)
    shutil.copy(project / "broll" / "20261203_093245.mp4", project / "broll" / "outputs" / "v1" / "render.mp4")
    res = fs.scan(project / "broll", progress=lambda m: None)
    assert list(res["clips"]) == ["20261203_093245.mp4", "day2/PXL_20261204_144829679.mp4"]
    a, b = res["clips"].values()
    assert a["start_local"] == "2026-12-03T09:32:45-05:00"  # Samsung name: local start
    assert b["start_local"].startswith("2026-12-04T09:48:29") and b["folder"] == "day2"  # Pixel name: UTC
    assert a["measure"]["samples"] >= 5 and a["measure"]["change"] >= 0
    # cached: unchanged files are not measured again
    calls = []
    orig = fs.measure
    try:
        fs.measure = lambda p, i: calls.append(p) or orig(p, i)
        again = fs.scan(project / "broll", res, progress=lambda m: None)
    finally:
        fs.measure = orig
    assert calls == [] and again["clips"] == res["clips"]
    assert "2 videos" in fs.table(res)


def test_needs_report_routes_film_and_visual_requests():
    e = edit_of([])
    e["needs"] = [
        {"id": "hook", "want": "a face reacting to the alarm", "kind": "film", "framing": "close-up, phone above the bed",
         "seconds": 2, "why": "give the first half second a person", "card": 1},
        {"id": "dash", "want": "an agent dashboard with tasks moving", "kind": "visual", "why": "show the work"},
        {"id": "walk", "want": "walking in the snow", "kind": "film", "why": "open the commute"},
    ]
    found = {"walking in the snow": [(0.2, "abc 1.0-3.0s")]}
    md = cut.needs_report(e, lambda q, k: found.get(q, [(0.05, "x")]))
    assert "**walk** walking in the snow: abc 1.0-3.0s (0.20)" in md
    assert ("If you could add 1 clip of a face reacting to the alarm, framed close-up, phone above the bed, "
            "about 2 s, it would give the first half second a person.") in md
    assert "Where could we get an agent dashboard" in md
    assert "not searched" in cut.needs_report(e)


def test_hud_layout_keeps_words_in_the_corners():
    st = {**STYLE, "layout": "hud", "brand": "day in my life", "brand_sub": "intern", "size_time": 46,
          "size_caption": 42, "hud_y": 330, "hud_left": 64, "hud_right": 850}
    img = cut.hud_layer("10:47am", ["Agent factory"], st, cut.FONTS)
    a = img.split()[3].point(lambda v: 255 if v > 128 else 0)
    x0, y0, x1, y1 = a.getbbox()
    assert x0 >= 60 and x1 <= 852  # left margin and the IG button strip (80% of 1080 = 864) are clear
    assert y1 + cut.BAND_Y < 560  # the block stays at the top; the middle of the frame is the picture's


def test_pace_gate_follows_the_layout():
    cards = [{"n": 1, "time": "9am", "caption": "Get ready now please",
              "shots": [{"src": "a", "in": 0, "out": 1}] * 4}]
    e = edit_of(cards)
    assert cut.pace(e)[0][0]["ok"] is False  # centred: 4 shots under one caption is too many
    e["style"]["layout"] = "hud"
    row = cut.pace(e)[0][0]
    assert row["ok"] is False and row["words"] == 4  # hud: labels are 1-3 words
    e["segments"][0]["caption"] = "Get ready"
    assert cut.pace(e)[0][0]["ok"] is True  # 4 shots cut under a 2-word label that stays put


def test_render_works_from_relative_paths(project, monkeypatch):
    monkeypatch.chdir(project)
    e = json.loads((project / "work" / "edit.json").read_text())
    f = cut.render(e, cut.Paths(footage=Path("broll"), work=Path("work"), out=Path("outputs/v1")),
                   progress=lambda m: None)
    assert duration(project / f) == pytest.approx(4.0, abs=0.1)


@pytest.fixture()
def pumping_clip(tmp_path):
    """A busy test pattern whose exposure pumps up and down twice a second, like a phone re-metering."""
    out = tmp_path / "pump.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=6",
                    "-vf", "format=yuv420p,eq=gamma='1+0.35*sin(2*PI*0.7*t)':eval=frame",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def test_steady_exposure_damps_fast_swings(pumping_clip, tmp_path):
    r = cut.steady_exposure(pumping_clip, tmp_path / "steady.mp4")
    assert r["frames"] == 180 and r["swing_before"] > 0.1
    assert r["swing_after"] < 0.5 * r["swing_before"]  # most of the swing is gone, measured on the output
    assert duration(tmp_path / "steady.mp4") == pytest.approx(6.0, abs=0.1)


def test_steady_keeps_slow_light_changes():
    import numpy as np
    fps = 30
    slow = np.linspace(0, 0.6, 300)  # 10 s walking from a dark room into light: real, keep it
    assert np.abs(cut.exposure_correction(slow, fps)).max() < 0.06
    pump = 0.2 * np.sin(2 * np.pi * 1.0 * np.arange(300) / fps)  # 1 Hz re-metering: remove most of it
    corrected = pump + cut.exposure_correction(pump, fps)
    assert np.ptp(corrected[60:240]) < 0.3 * np.ptp(pump[60:240])


def test_scan_flags_exposure_pumping(pumping_clip, tmp_path):
    root = tmp_path / "f"
    root.mkdir()
    shutil.copy(pumping_clip, root / "20261203_120000.mp4")
    rec = fs.scan(root, progress=lambda m: None)["clips"]["20261203_120000.mp4"]
    assert rec["measure"]["exposure_swing"] > 0.12 and any("exposure pumps" in f for f in rec["flags"])
