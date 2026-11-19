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
