"""proj-wordle-blocks: compact sibling of proj-wordle-duel. Same real simulated Wordle games
(and optional real game from ctx.data {"games": [[guess,...,target]]}), but each tile is one
large rounded block in green / gold / grey by the true feedback rule, no letters.
Few big boards (about 5 to 6 across) so every cell reads at thumbnail size."""
from __future__ import annotations

import numpy as np

from .. import dotkit as dk
from ..palette import oklch_to_rgb
from ..registry import effect
from .proj_wordle_duel import play, real_game


@effect("proj-wordle-blocks", family="dots", tags=["dots", "wordle", "tiles", "project", "all-over"],
        params={"tile": (0.03, "tile pitch, fraction of width (6 tiles per board)"), "hue": (135, "green hue"),
                "rows": (6, "guesses per board")})
def proj_wordle_blocks(ctx):
    W, H = ctx.size
    P = ctx.palette
    hue = float(ctx.p("hue")); nrows = int(ctx.p("rows"))
    p = float(ctx.p("tile")) * W
    cols_c = {2: oklch_to_rgb(0.64, 0.18, hue), 1: oklch_to_rgb(0.82, 0.15, 92), 0: oklch_to_rgb(0.36, 0.03, hue)}
    empty = P.canvas + (P.structure - P.canvas) * 0.16
    cv = dk.new_canvas(ctx.size, P.canvas)
    BW, BH = 6, nrows + 1
    real = ctx.data.get("games") if isinstance(ctx.data, dict) else None
    boards = {}
    xs, ys, rs, cs = [], [], [], []
    nTc, nTr = int(W / p) + 8, int(H / p) + 2 * BH
    ox, oy = -0.5 * p, -0.5 * p
    for tr in range(nTr):
        for tc in range(nTc):
            bi = tc // BW
            trs = tr + (BH // 2 if bi % 2 else 0)
            bj = trs // BH
            lc, lr = tc % BW, trs % BH
            if lc == 5 or lr == nrows:
                continue
            key = (bi, bj)
            if key not in boards:
                sub = np.random.default_rng(ctx.seed * 7919 + bi * 131 + bj * 17)
                boards[key] = (real_game(real[(bi + bj) // 2 % len(real)]) if real and (bi + bj) % 2 == 0 else play(sub, nrows))
            game = boards[key]
            x, y = ox + (tc + 0.5) * p, oy + (tr + 0.5) * p
            if x < -p or y < -p or x > W + p or y > H + p:
                continue
            col = cols_c[game[lr][1][lc]] if lr < len(game) else empty
            xs.append(x); ys.append(y); rs.append(p * 0.44); cs.append(col)
    dk.draw_dots(cv, np.array(xs), np.array(ys), np.array(rs), np.array(cs), 1.0, "square")
    return cv
