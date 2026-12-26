"""dots-title: one line of text as dots that fill the frame (minus a margin) on the side that limits it.
A thin wrapper over wonhee/edit/dottitle.py, the same engine as the `dottitle` compose layer and
`wonhee dottitle`; the dots are equal in size and spacing across the word."""
from __future__ import annotations

import numpy as np

from wonhee.edit.dottitle import render_dot_title
from ..registry import effect


def _rgb(c) -> tuple[int, int, int]:
    a = np.asarray(c, np.float32).ravel()[:3]
    return tuple(int(round(float(x) * 255)) for x in a)


@effect("dots-title", family="dots", tags=["dots", "text", "title", "led", "lettering"],
        params={"text": ("WONHEE", "the line to set (or ctx.data str)"),
                "margin": (0.04, "0..0.4 margin around the ink, as a fraction of the frame's short side"),
                "dot": (0.8, "dot diameter as a fraction of the dot pitch (0.2..1)"),
                "letter_spacing": (1, "blank dot columns between letters"), "word_gap": (3, "blank dot columns for a space"),
                "shape": ("round", "round | square"), "align": ("center", "left | center | right"),
                "ink": ("accent", "accent | structure | #hex")})
def dots_title(ctx):
    W, H = ctx.size
    P = ctx.palette
    m = int(round(float(ctx.p("margin")) * min(W, H)))
    bw, bh = max(1, W - 2 * m), max(1, H - 2 * m)
    ink = str(ctx.p("ink"))
    rgb = _rgb(P.accent) if ink == "accent" else _rgb(P.structure) if ink == "structure" else ink
    t = render_dot_title(str(ctx.data) if isinstance(ctx.data, str) else str(ctx.p("text")), (bw, bh), colour=rgb,
                         dot=float(ctx.p("dot")), letter_spacing=int(ctx.p("letter_spacing")),
                         word_gap=int(ctx.p("word_gap")), align=str(ctx.p("align")), shape=str(ctx.p("shape")))
    ctx.meta["ink_box"] = [t.ink[0] + m, t.ink[1] + m, t.ink[2] + m, t.ink[3] + m]
    ctx.meta["limit"] = t.limit
    bg = np.asarray(P.canvas, np.float32).ravel()[:3] * np.ones(3, np.float32)
    a = np.asarray(t.image, np.float32)
    out = np.empty((H, W, 3), np.float32)
    out[:] = bg
    fg = a[..., :3] / 255
    al = a[..., 3:4] / 255
    out[m:m + bh, m:m + bw] = out[m:m + bh, m:m + bw] * (1 - al) + fg * al
    return out
