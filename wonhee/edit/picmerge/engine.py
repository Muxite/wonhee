"""picmerge engine: a 2048 board of levels (pictures), moves and merges, with no pictures and no DB.

Why levels instead of numbers: the game only needs "two of level k make one of level k+1"; a Series (series.py) maps
levels to images. Every direction is turned into a move to the left (flip or transpose), and a left move of one row is
looked up in a cache, because the bot calls `move` thousands of times per game."""
from __future__ import annotations

import numpy as np

Board = np.ndarray            # int8, shape (n, n), -1 = empty, else level >= 0
Slide = tuple                 # (r0, c0, r1, c1, level, merged): level is the tile's level before the move
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
_ROWS: dict[bytes, tuple] = {}


def _row(row: np.ndarray) -> tuple:
    """Left-move one row. Returns (new_row_bytes, merges, [(c0, c1, level, merged)])."""
    key = row.tobytes()
    hit = _ROWS.get(key)
    if hit is not None:
        return hit
    tiles = [(c, int(v)) for c, v in enumerate(row) if v >= 0]
    out, slides, i, dst = [], [], 0, 0
    merges = 0
    while i < len(tiles):
        c, v = tiles[i]
        if i + 1 < len(tiles) and tiles[i + 1][1] == v:        # leading pair only; the result never merges again
            slides += [(c, dst, v, True), (tiles[i + 1][0], dst, v, True)]
            out.append(v + 1)
            merges += 1
            i += 2
        else:
            slides.append((c, dst, v, False))
            out.append(v)
            i += 1
        dst += 1
    new = np.full(len(row), -1, np.int8)
    new[:len(out)] = out
    hit = (new.tobytes(), merges, tuple(slides))
    _ROWS[key] = hit
    return hit


def _to_work(b: Board, d: int) -> Board:
    """The board as seen by a left move for direction d."""
    if d == LEFT:
        return b
    if d == RIGHT:
        return b[:, ::-1]
    if d == UP:
        return b.T
    return b.T[:, ::-1]                                          # DOWN


def _from_work(r: int, c: int, d: int, n: int) -> tuple[int, int]:
    """Working-board cell back to board cell."""
    if d == LEFT:
        return r, c
    if d == RIGHT:
        return r, n - 1 - c
    if d == UP:
        return c, r
    return n - 1 - c, r                                          # DOWN


def move(b: Board, d: int) -> tuple[Board, list[Slide], int]:
    """Slide and merge in direction d (0..3 = up/right/down/left). An unchanged board comes back as the same object."""
    n = b.shape[0]
    w = _to_work(b, d)
    rows, slides, merges = [], [], 0
    for r in range(n):
        new, m, sl = _row(np.ascontiguousarray(w[r]))
        rows.append(np.frombuffer(new, np.int8))
        merges += m
        for c0, c1, lv, mg in sl:
            slides.append((r, c0, r, c1, lv, mg))
    nw = np.stack(rows)
    if np.array_equal(nw, w):
        return b, [], 0
    out = np.ascontiguousarray({LEFT: nw, RIGHT: nw[:, ::-1], UP: nw.T, DOWN: nw[:, ::-1].T}[d])
    mapped = []
    for r0, c0, r1, c1, lv, mg in slides:
        a, bb = _from_work(r0, c0, d, n)
        c, dd = _from_work(r1, c1, d, n)
        mapped.append((a, bb, c, dd, lv, mg))
    return out, mapped, merges


def spawn(b: Board, rng: np.random.Generator, p_high: float = 0.1) -> tuple[Board, tuple[int, int, int]]:
    """Put level 0 (level 1 with probability p_high) in a random empty cell. Returns a new board and (r, c, level)."""
    empty = np.argwhere(b < 0)
    r, c = empty[int(rng.integers(len(empty)))]
    lv = 1 if rng.random() < p_high else 0
    nb = b.copy()
    nb[r, c] = lv
    return nb, (int(r), int(c), lv)


def new_board(n: int, rng: np.random.Generator) -> Board:
    b = np.full((n, n), -1, np.int8)
    for _ in range(2):
        b, _s = spawn(b, rng)
    return b


def alive(b: Board) -> bool:
    """Any empty cell or two equal neighbours."""
    if (b < 0).any():
        return True
    return bool((b[:, 1:] == b[:, :-1]).any() or (b[1:] == b[:-1]).any())


def top(b: Board) -> int:
    return int(b.max())
