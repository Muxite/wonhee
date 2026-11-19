"""picmerge bot: picks swipes with a shallow expectimax, no human input, and plays whole games to a target level.

Why a seeded corner and tie noise: a plain corner strategy always swipes the same two directions, which makes a dull
video. The corner the bot hoards in comes from `seed % 4` and near-ties are broken by the seeded rng, so different seeds
swipe differently but each game is still goal-directed. A game is a pure function of (seed, n, levels, depth); there is
no wall clock and no global RNG, so the video can be a replay of the recorded log.

Measured on this box (CPU, n=4, 11 levels, seeds 0-9, 2026-11-19):
- depth 3: 7/10 seeds reach level 10 on the first try; play() with tries=20 reached on 10/10 (seeds 0-9 ended
  on seeds 0,2,2,3,4,5,8,8,8,9). A game is 940-1070 steps; one play() call took 9.6-28 s (median 11 s), about 11 ms per
  step, and one try is about 10 s.
- depth 2 (default, faster overall with retries, ~5 s vs ~16 s expected): about 1.4 s per try but only 3/10 first-try, because the lookahead is too short.
- depth 3 with every empty cell sampled (_SAMPLES=16) took 16-22 s per try and did not win more (4/10), so not kept.
- levels=7 (a 64) is about 140 steps and well under 1 s."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import Board, move, new_board, spawn, top

_SAMPLES = 4                      # empty cells tried per chance node (spread evenly, so the search stays deterministic)
_MEMO: dict[tuple, float] = {}
_ROW_SCORE: dict[bytes, float] = {}
_CORNER_WEIGHT = 20.0


def _row_score(row: np.ndarray) -> float:
    """Heuristic of one line (cached): empties and merges are good; unsorted and large-sum lines are bad."""
    key = row.tobytes()
    hit = _ROW_SCORE.get(key)
    if hit is None:
        rank = [int(v) + 1 if v >= 0 else 0 for v in row]
        empty = rank.count(0)
        merges, prev, run = 0, 0, 0
        for r in rank:
            if r:
                if r == prev:
                    run += 1
                else:
                    if run:
                        merges += 1 + run
                    run = 0
                prev = r
        if run:
            merges += 1 + run
        mono_l = sum(rank[i + 1] ** 4 - rank[i] ** 4 for i in range(len(rank) - 1) if rank[i] < rank[i + 1])
        mono_r = sum(rank[i] ** 4 - rank[i + 1] ** 4 for i in range(len(rank) - 1) if rank[i] > rank[i + 1])
        hit = (270.0 * empty + 700.0 * merges - 47.0 * min(mono_l, mono_r)
               - 11.0 * sum(r ** 3.5 for r in rank))
        _ROW_SCORE[key] = hit
    return hit


def _score(b: Board, corner: int) -> float:
    """Higher is better: the usual 2048 line heuristic (empties, merges, monotonicity) over rows and columns, plus a
    bonus for the biggest tile sitting in the seeded corner. This is what makes the swipe orientation seed-dependent."""
    n = b.shape[0]
    tot = 0.0
    for i in range(n):
        tot += _row_score(np.ascontiguousarray(b[i])) + _row_score(np.ascontiguousarray(b[:, i]))
    r, c = ((0, 0), (0, n - 1), (n - 1, n - 1), (n - 1, 0))[corner]
    return tot + _CORNER_WEIGHT * (int(b[r, c]) + 1) ** 2


def _chance(b: Board, depth: int, corner: int) -> float:
    """Average over some spawn cells (level 0) of the best follow-up."""
    empty = np.argwhere(b < 0)
    if len(empty) == 0:
        return _score(b, corner)
    step = max(1, len(empty) // _SAMPLES)
    picks = empty[::step][:_SAMPLES]
    tot = 0.0
    for r, c in picks:
        nb = b.copy()
        nb[r, c] = 0
        tot += _best(nb, depth, corner)
    return tot / len(picks)


def _best(b: Board, depth: int, corner: int) -> float:
    if depth <= 0:
        return _score(b, corner)
    key = (b.tobytes(), depth, corner)                # the same position recurs through different move orders
    hit = _MEMO.get(key)
    if hit is not None:
        return hit
    best = None
    for d in range(4):
        nb, _s, _m = move(b, d)
        if nb is b:
            continue
        v = _chance(nb, depth - 1, corner) if depth > 1 else _score(nb, corner)
        if best is None or v > best:
            best = v
    best = best if best is not None else -1e9
    _MEMO[key] = best
    return best                                  # no move: a dead end


def choose(b: Board, rng: np.random.Generator, corner: int, depth: int = 2, noise: float = 0.05) -> int | None:
    """The swipe to play, or None when no swipe changes the board. Never returns a no-op move."""
    best, best_d = None, None
    if len(_MEMO) > 200_000:
        _MEMO.clear()
    for d in range(4):
        nb, _s, _m = move(b, d)
        if nb is b:
            continue
        v = _chance(nb, depth - 1, corner) if depth > 1 else _score(nb, corner)
        v += noise * 200.0 * rng.random()         # about a tenth of one empty cell: only near-ties flip
        if best is None or v > best:
            best, best_d = v, d
    return best_d


@dataclass
class Game:
    seed: int
    n: int
    levels: int
    moves: list[int]
    spawns: list[tuple[int, int, int]]
    start: Board
    reached: bool
    steps: int


def _play_once(seed: int, n: int, levels: int, max_steps: int, depth: int) -> Game:
    rng = np.random.default_rng(seed)
    b = new_board(n, rng)
    start, corner = b.copy(), seed % 4
    moves: list[int] = []
    spawns: list[tuple[int, int, int]] = []
    while top(b) < levels - 1 and len(moves) < max_steps:
        d = choose(b, rng, corner, depth)
        if d is None:
            break
        b, _s, _m = move(b, d)
        b, sp = spawn(b, rng)                         # a merge always frees a cell, so this never fails on the last move
        moves.append(d)
        spawns.append(sp)
    return Game(seed, n, levels, moves, spawns, start, top(b) >= levels - 1, len(moves))


def play(*, seed: int, n: int = 4, levels: int = 11, max_steps: int = 5000, tries: int = 20, depth: int = 2) -> Game:
    """Play to the top level. On failure retry seed+1, ... up to `tries`; return the best game, `reached` set honestly."""
    best: Game | None = None
    for t in range(max(1, tries)):
        g = _play_once(seed + t, n, levels, max_steps, depth)
        if g.reached:
            return g
        if best is None or _peak(g) > _peak(best):
            best = g
    return best


def _peak(g: Game) -> int:
    b = g.start.copy()
    for d, s in zip(g.moves, g.spawns):
        b, _sl, _m = move(b, d)
        b = b.copy()
        b[s[0], s[1]] = s[2]
    return top(b)
