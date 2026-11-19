"""picmerge: engine, bot, series, video, service. Plan: docs/plans/2026-11-19-picmerge.md."""
from __future__ import annotations

import numpy as np
import pytest

from wonhee.edit.picmerge.engine import alive, move, new_board, spawn, top


def _row_board(*row):
    return np.array([list(row)] + [[-1] * 4] * 3, np.int8)


def test_merge_leading_pair_only():
    nb, slides, merges = move(_row_board(0, 0, 0, -1), 3)
    assert nb[0].tolist() == [1, 0, -1, -1] and merges == 1


def test_no_double_merge_in_one_move():
    assert move(_row_board(0, 0, 1, -1), 3)[0][0].tolist() == [1, 1, -1, -1]


def test_noop_move_returns_same_board():
    b = _row_board(0, 1, 2, 3)
    nb, slides, merges = move(b, 3)
    assert nb is b and slides == [] and merges == 0


def test_alive_false_on_full_checkerboard():
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    assert not alive(b)


def test_directions_are_rotations_of_left():
    rng = np.random.default_rng(3)
    # np.rot90(b, k) turns the board k quarter turns counter-clockwise: a left move there is direction
    # (k=1 -> up=0, k=2 -> right=1, k=3 -> down=2) on the original board.
    for _ in range(50):
        b = rng.integers(-1, 4, (4, 4)).astype(np.int8)
        for k, d in ((1, 0), (2, 1), (3, 2)):
            want = np.rot90(move(np.rot90(b, k).copy(), 3)[0], -k)
            assert np.array_equal(move(b, d)[0], want)


def test_slides_cover_every_tile_and_land_on_result():
    rng = np.random.default_rng(5)
    for _ in range(50):
        b = rng.integers(-1, 4, (4, 4)).astype(np.int8)
        for d in range(4):
            nb, slides, merges = move(b, d)
            if nb is b:
                continue
            assert len(slides) == int((b >= 0).sum())
            for r0, c0, r1, c1, lv, mg in slides:
                assert b[r0, c0] == lv and nb[r1, c1] >= lv
            assert sum(1 for s in slides if s[5]) == 2 * merges


def test_spawn_and_new_board():
    rng = np.random.default_rng(0)
    b = new_board(4, rng)
    assert int((b >= 0).sum()) == 2 and top(b) in (0, 1)
    nb, (r, c, lv) = spawn(b, rng)
    assert b[r, c] == -1 and nb[r, c] == lv and int((nb >= 0).sum()) == 3


# ---- policy ------------------------------------------------------------------------------------------------------
from wonhee.edit.picmerge import play  # noqa: E402


def test_play_is_deterministic():
    a, b = play(seed=1, levels=6), play(seed=1, levels=6)
    assert a.moves == b.moves and a.reached == b.reached


def test_play_reaches_small_target_and_stops_there():
    g = play(seed=0, levels=7)                    # level 6 = "64"
    assert g.reached and g.steps == len(g.moves) < 400


def test_no_noop_moves_in_log():
    g = play(seed=2, levels=6)
    b = g.start
    for d, s in zip(g.moves, g.spawns):
        nb, *_ = move(b, d)
        assert nb is not b
        b = nb.copy()
        b[s[0], s[1]] = s[2]


def test_dead_board_reports_not_reached():
    g = play(seed=0, n=2, levels=12, max_steps=50, tries=1)
    assert not g.reached and g.steps <= 50


def test_orientation_varies_with_seed():
    firsts = {tuple(play(seed=s, levels=6).moves[:12]) for s in range(4)}
    assert len(firsts) > 1


# ---- series ------------------------------------------------------------------------------------------------------
from wonhee.edit.picmerge.series import from_dir, smiley  # noqa: E402


def test_smiley_levels_distinct_and_growing():
    s = smiley(levels=8, size=64)
    assert len(s) == 8 and all(i.shape == (64, 64, 3) for i in s.images)
    d = [np.abs(s[i + 1].astype(int) - s[i]).mean() for i in range(7)]
    assert min(d) > 0.5                                  # no two neighbouring levels look the same
    mouth = [(im[40:56].sum(axis=2) < 200).sum() for im in s.images]
    assert mouth[-1] != mouth[0]


def test_from_dir_too_few_images_raises(tmp_path):
    with pytest.raises(ValueError, match="need 5"):
        from_dir(str(tmp_path), levels=5)


def test_from_dir_squares_mixed_sizes(tmp_path):
    from PIL import Image
    for i, wh in enumerate([(30, 50), (80, 40), (64, 64)]):
        Image.new("RGB", wh, (i * 60, 10, 10)).save(tmp_path / f"{i}.png")
    s = from_dir(str(tmp_path), levels=3, size=32)
    assert len(s) == 3 and all(im.shape == (32, 32, 3) for im in s.images)


# ---- video -------------------------------------------------------------------------------------------------------
import shutil  # noqa: E402
import subprocess  # noqa: E402

from wonhee.edit.picmerge.video import frame_plan, render  # noqa: E402


def test_frame_plan_clamps_to_one():
    assert frame_plan(steps=900, fps=30, seconds=7)[0] == 1


def test_frame_plan_scales_with_length():
    assert frame_plan(steps=30, fps=30, seconds=7)[0] > frame_plan(steps=120, fps=30, seconds=7)[0]


def _duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_writes_playable_video(tmp_path):
    g = play(seed=0, levels=5)
    out = tmp_path / "g.mp4"
    info = render(g, smiley(5, 64), str(out), seconds=3, size=(270, 480))
    assert out.stat().st_size > 1000 and info["frames"] > 0
    assert abs(_duration(out) - 3) < 0.5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_long_game_still_fits_target_length(tmp_path):
    g = play(seed=0, levels=8)                    # ~150 moves: more than 7 s can animate
    out = tmp_path / "g.mp4"
    render(g, smiley(8, 48), str(out), seconds=3, size=(180, 320))
    assert abs(_duration(out) - 3) < 0.5


def test_render_rejects_short_series(tmp_path):
    g = play(seed=0, levels=5)
    with pytest.raises(ValueError, match="levels"):
        render(g, smiley(4, 32), str(tmp_path / "x.mp4"), seconds=2, size=(90, 160))


# ---- service -----------------------------------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_service_picmerge_writes_video_and_log(settings, tmp_path):
    import json

    from wonhee import service
    ok, text = service.picmerge(settings, levels=5, seconds=2, out=str(tmp_path / "o"))
    assert ok and text.startswith("reached=True")
    game = json.loads((tmp_path / "o" / "game.json").read_text())
    assert game["reached"] and len(game["moves"]) == game["steps"]
    assert (tmp_path / "o" / f"picmerge-{game['seed']}.mp4").stat().st_size > 1000


def test_service_picmerge_folder_with_too_few_images_fails_early(settings, tmp_path):
    from wonhee import service
    with pytest.raises(ValueError, match="need 5"):
        service.picmerge(settings, series=str(tmp_path), levels=5, out=str(tmp_path / "o"))
