"""design: DESIGN.md "Techniques, primitives, methods" (wonhee/fx), technique `vertical_reframe`. The planner is
tested on numbers, the render on a synthetic landscape clip. No model, no network, no GPU."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from wonhee.fx import reframe as rf
from wonhee.fx import run as fxrun
from wonhee.fx import techniques as tq

W, H, FPS = 1920, 1080, 30
CW = rf.crop_window(W, H)


def box(cx, w=120, h=300):
    return (cx - w / 2, 300.0, cx + w / 2, 300.0 + h)


def plan(xs, cuts=(), **kw):
    focus = rf.focus_path([[None if x is None else box(x) for x in xs]], CW)
    return rf.plan_crop(focus, W, CW, list(cuts), fps=FPS, **kw)


def test_crop_window_is_full_height_nine_by_sixteen():
    assert CW == 608
    assert abs(CW / H - 9 / 16) < 0.002


def test_subject_crossing_the_frame_stays_in_the_middle_60_percent_of_the_crop():
    xs = [150 + (W - 300) * i / 149 for i in range(150)]          # 5 s edge to edge, 12 px a frame
    c = plan(xs)
    inside = sum(abs(x - cx) <= 0.3 * CW for x, cx in zip(xs, c))
    assert inside / len(xs) >= 0.95
    assert c[0] >= CW / 2 and c[-1] <= W - CW / 2


def test_still_subject_with_5px_tracking_noise_moves_the_crop_at_most_1px_per_frame():
    rng = np.random.default_rng(3)
    xs = [900 + float(rng.uniform(-5, 5)) for _ in range(150)]
    c = plan(xs)
    assert max(abs(b - a) for a, b in zip(c, c[1:])) <= 1.0
    assert max(c) - min(c) <= 1.0


def test_subject_hidden_for_a_second_does_not_make_the_crop_jump_when_it_returns():
    xs = [400.0] * 45 + [None] * 30 + [1500.0] * 60               # comes back 1100 px away
    c = plan(xs)
    assert max(abs(b - a) for a, b in zip(c, c[1:])) <= 0.02 * W
    assert max(abs(b - a) for a, b in zip(c[45:74], c[46:75])) < 0.5          # held still while lost
    assert abs(c[-1] - 1500) <= 0.3 * CW                                       # and does get there


def test_hard_cut_resets_the_crop_on_the_exact_cut_frame():
    xs = [700.0] * 60 + [1400.0] * 60
    c = plan(xs, cuts=[60])
    assert abs(c[59] - 700) < 1 and abs(c[60] - 1400) < 1                       # no pan across the cut
    assert abs(c[60] - c[59]) > 600


def test_detect_cuts_finds_the_exact_frame_and_ignores_a_pan():
    rng = np.random.default_rng(1)
    def scene():
        return cv2.GaussianBlur(rng.integers(0, 255, (36, 64), np.uint8), (0, 0), 3) * 3
    a, b = scene(), scene()
    pan = [np.roll(a, i, axis=1) for i in range(20)]
    assert rf.detect_cuts(pan + [np.roll(b, i, axis=1) for i in range(20)]) == [20]
    assert rf.detect_cuts(pan) == []


def test_two_subjects_stay_in_when_they_fit_else_the_first_one_given_wins():
    close = rf.focus_path([[box(800)], [box(1000)]], CW)
    far = rf.focus_path([[box(300)], [box(1700)]], CW)
    assert abs(close[0] - 900) < 1                    # centre of both
    assert abs(far[0] - 300) < 1                      # the first, not the middle of nowhere
    only_second = rf.focus_path([[None], [box(1700)]], CW)
    assert abs(only_second[0] - 1700) < 1
    assert rf.focus_path([[None], [None]], CW) == [None]


def test_two_subjects_do_not_flicker_between_both_and_first_near_the_limit():
    gaps = [380 + 8 * np.sin(i / 3) for i in range(120)]                      # span hovers at ~0.8 of the crop
    f = rf.focus_path([[box(600)] * 120, [box(600 + g + 120) for g in gaps]], CW)
    flips = sum(1 for a, b in zip(f, f[1:]) if abs(b - a) > 100)
    assert flips <= 2


# ------------------------------------------------------------------------------------------ the rendered clip

def _clip(path, n=60, cut=None, audio=True):
    rng = np.random.default_rng(5)
    tex = rng.integers(0, 70, (H // 4, W // 4), np.uint8)
    tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_NEAREST)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={n / FPS:.3f}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        x = 200 + 22 * i if cut is None or i < cut else 1500 - 10 * (i - cut)
        fr = cv2.merge([tex] * 3).copy()
        if cut is not None and i >= cut:
            fr = 255 - fr
        fr[350:750, x:x + 140] = (30, 30, 220)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def _dur(path, stream):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration,start_time",
                        "-of", "json", str(path)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    return float(s["duration"]), float(s["start_time"])


def test_vertical_reframe_follows_a_given_box_keeps_sound_and_writes_the_crop_path(tmp_path):
    src = tmp_path / "wide.mp4"
    _clip(src, n=60)
    out = tmp_path / "v.mp4"
    rep = tq.vertical_reframe(src, out, None, subjects=[[200, 350, 340, 750]], out_width=270)
    assert [c["result"] for c in rep["checks"]] == ["pass", "pass"], rep["checks"]
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames",
                        "-of", "json", str(out)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    assert (s["width"], s["height"], int(s["nb_frames"])) == (270, 480, 60)
    (dv, _), (da, sa) = _dur(out, "v:0"), _dur(out, "a:0")
    assert abs(dv - da) <= 1 / FPS and abs(sa) <= 1 / FPS
    path = json.loads(out.with_suffix(".crop.json").read_text())["centre_x"]
    assert len(path) == 60 and path[-1] > path[0] + 500


def test_vertical_reframe_resets_on_a_cut_it_finds_itself(tmp_path):
    src = tmp_path / "cut.mp4"
    _clip(src, n=60, cut=30, audio=False)
    rep = tq.vertical_reframe(src, tmp_path / "v.mp4", None, subjects=[[200, 350, 340, 750]], out_width=270)
    assert rep["cuts"] == [30]


def test_vertical_reframe_runs_from_the_fx_entry_point_with_the_face_bundle_it_needs():
    assert fxrun.needs("vertical_reframe", {}) == (["face"], [])
    assert fxrun.needs("vertical_reframe", {"subjects": [[1, 2, 3, 4]]}) == ([], [])
    assert fxrun.needs("vertical_reframe", {"subjects": ["face", "dog"]}) == (["face", "matte"], ["dog"])


def test_vertical_reframe_refuses_a_clip_that_is_already_vertical(tmp_path):
    src = tmp_path / "tall.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=270x480:d=1:r=30",
                    str(src)], check=True)
    with pytest.raises(tq.FxError):
        tq.vertical_reframe(src, tmp_path / "o.mp4", None, subjects=[[10, 10, 50, 50]])
