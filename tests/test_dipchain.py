"""Dip transitions and caption swaps under the colour (gap 2 of the 2026-12-13 reference study)."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from wonhee.edit.montage.transitions import DIP_PRESETS, Dip
from wonhee.edit.timeline import caption_windows, check_caption_swaps, dip_layout, swap_frame


def test_dip_opacity_is_linear_and_never_repeats():
    d = Dip("white", 3, 2, 3)
    assert d.opacity() == [0.25, 0.5, 0.75, 1.0, 1.0, 0.75, 0.5, 0.25]
    assert d.covered() == [1, 2, 3, 4, 5, 6]


def test_dip_rejects_empty():
    with pytest.raises(ValueError):
        Dip("white", 0, 0, 0)


def test_layout_inserts_holds_and_overlays_ramps():
    clips, spans, total = dip_layout([10, 12], [Dip("white", 3, 2, 3)])
    assert clips == [(0, 10), (12, 24)]          # the hold adds 2 frames between the clips
    assert total == 24
    s = spans[0]
    assert (s.start, s.hold_start, s.hold_end, s.end) == (7, 10, 12, 15)
    assert s.covered == (8, 9, 10, 11, 12, 13)


def test_layout_refuses_a_clip_shorter_than_its_ramps():
    with pytest.raises(ValueError):
        dip_layout([4, 10], [Dip("white", 6, 1, 6)])


def test_swap_frames_sit_under_the_colour():
    _, spans, total = dip_layout([10, 12, 9], [Dip("white", 3, 2, 3), Dip("black", 2, 0, 2)])
    assert swap_frame(spans[0], "peak") == 11      # middle of the 2-frame hold (10, 11)
    assert swap_frame(spans[0], "first") == 8
    assert swap_frame(spans[1]) == spans[1].hold_start - 1   # no hold: the strongest up-ramp frame
    win = caption_windows(spans, total)
    check_caption_swaps(win, spans)
    assert win[0][0] == 0 and win[-1][1] == total


def test_check_catches_a_swap_in_plain_view():
    _, spans, total = dip_layout([10, 12], [Dip("white", 3, 2, 3)])
    with pytest.raises(ValueError):
        check_caption_swaps([(0, 5), (5, total)], spans)


def test_presets_match_the_study():
    assert DIP_PRESETS["dip_white"] == Dip("white", 7, 1, 6)
    assert DIP_PRESETS["flash_white"].hold == 6


def _clip(tmp, name, color, frames, size="64x112"):
    out = tmp / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:r=30",
                    "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "1", str(out)],
                   check=True)
    return out


def _lumas(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 112, 64)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_is_frame_exact(tmp_path):
    from wonhee.edit.montage.dipchain import Seg, render
    a, b = _clip(tmp_path, "a", "0x404040", 10), _clip(tmp_path, "b", "0x404040", 10)
    lay = render([Seg(str(a)), Seg(str(b))], [Dip("white", 3, 2, 3)], tmp_path / "out.mp4", size=(64, 112), fps=30)
    assert lay["frames"] == 22
    y = _lumas(tmp_path / "out.mp4").reshape(22, -1).mean(axis=1)
    assert len(y) == 22
    grey, white = y[0], y[10]
    assert white > 230 and grey < 80
    # up ramp on frames 7, 8, 9 at 1/4, 2/4, 3/4; hold 10, 11; down ramp 12, 13, 14 at 3/4, 2/4, 1/4
    expect = {7: .25, 8: .5, 9: .75, 10: 1, 11: 1, 12: .75, 13: .5, 14: .25, 6: 0, 15: 0}
    for f, o in expect.items():
        assert abs(y[f] - (grey + (white - grey) * o)) < 6, (f, y[f])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_captions_swap_under_the_hold(tmp_path):
    from wonhee.edit.montage.dipchain import Seg, render
    a, b = _clip(tmp_path, "a", "black", 12, "180x320"), _clip(tmp_path, "b", "black", 12, "180x320")
    lay = render([Seg(str(a)), Seg(str(b))], [Dip("black", 3, 2, 3)], tmp_path / "cap.mp4", size=(180, 320),
                 fps=30, captions=["first line here", "second line here"])
    (a0, a1), (b0, b1) = lay["captions"]
    assert a1 == b0 == 13                  # middle of the hold (12, 13)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "cap.mp4"), "-f", "rawvideo", "-pix_fmt",
                          "gray", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, 320, 180).astype(int)
    band = y[:, 70:120, :]                  # the caption sits around 30% of the height
    assert band[5].max() > 150 and band[20].max() > 150        # text on both clips
    assert np.abs(band[12] - band[13]).max() > 60               # it changed between frames 12 and 13 (under black)
    assert np.abs(band[5] - band[6]).max() < 30                 # and not in plain view


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_dip_chain_node(conn, settings, tiny_video):
    import wonhee.nodes.montage  # noqa: F401  registers the node
    from tests.fakes import fake_deps
    from tests.test_nodes_subs import out, run_chain, store_video
    from wonhee import media
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "d", "node": "dip_chain", "in": {"video": sha}, "params": {
        "segments": [{"frames": 20, "caption": "one"}, {"start_s": 1.0, "frames": 20, "caption": "two"}],
        "dips": [{"up": 3, "hold": 2, "down": 3}], "size": [180, 320]}}], fake_deps())
    assert status == "done"
    p = media.probe(media.path_for(settings.media_dir, out(conn, rid, "d", "video")))
    assert p.width == 180 and abs(p.duration_ms - 42 / 30 * 1000) < 40


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_mono_crush_in_a_box(tmp_path):
    from wonhee.edit.looks import box_filter, filter_chain
    src = _clip(tmp_path, "src", "0x806040", 3, "180x320")
    out = tmp_path / "boxed.mp4"
    vf = box_filter(180, 320, 1.28) + "," + filter_chain("mono_crush", video=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf, str(out)], check=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 320, 180, 3)[0].astype(int)
    assert f[5].max() < 20 and f[-5].max() < 20                  # black bars top and bottom
    mid = f[160]
    assert np.abs(mid[:, 0] - mid[:, 2]).max() < 6                # no colour left
    box_h = int((f.max(axis=(1, 2)) > 20).sum())
    assert abs(box_h - round(180 / 1.28)) <= 2


def test_rich_text_accent_word_and_staggered_lines():
    from wonhee.edit.text import TextSpec, render_layer
    spec = TextSpec("it's always larping\nto those who", preset="outline", size_frac=0.05, stroke_em=0.0,
                    accent=("larping",), line_x=(0.30, 0.05), width_frac=0.95)
    a = np.asarray(render_layer(spec, (600, 800))).astype(int)
    on = a[..., 3] > 200
    yellow = on & (a[..., 0] > 200) & (a[..., 2] < 80)
    white = on & (a[..., 2] > 200)
    assert yellow.sum() > 100 and white.sum() > 100
    rows = np.nonzero(on.any(axis=1))[0]
    mid = (rows[0] + rows[-1]) // 2
    first_left = np.nonzero(on[:mid].any(axis=0))[0][0]
    second_left = np.nonzero(on[mid:].any(axis=0))[0][0]
    assert abs(first_left - 180) < 12 and abs(second_left - 30) < 12


def test_ig_classic_stroke_draws_a_dark_outline():
    from wonhee.edit.montage.dipchain import ig_classic
    from wonhee.edit.text import render_layer
    plain = np.asarray(render_layer(ig_classic("cosplay con", 0.5, 0.05), (600, 800))).astype(int)
    thick = np.asarray(render_layer(ig_classic("cosplay con", 0.5, 0.05, stroke=0.1), (600, 800))).astype(int)
    dark = lambda a: int(((a[..., 3] > 200) & (a[..., :3].max(axis=2) < 60)).sum())  # noqa: E731
    assert dark(thick) > 3 * max(dark(plain), 50)
