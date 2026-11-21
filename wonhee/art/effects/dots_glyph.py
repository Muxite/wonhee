"""dots-glyph: a picture drawn as a grid of text glyphs (+ * x X 8 and solid blocks), with an optional motion smear.

Dim cells are small `+`/`*`, mid cells `x`/`X`/`8`, the brightest few become solid squares; a one-sided directional
smear (`trail_*`) sits behind the subject like a swimming streak. Palette-driven: dim to bright follows the palette
ramp, so `ember` gives the red-on-black terminal look. A subject on black is fine here: this is a stylised single
subject, the same exception the photo effects take.

ctx.source (optional): the picture. Without one it renders the synthetic stand-in, so previews still show the look.
Video: python -m wonhee.art.glyphvideo (same params, per frame)."""
from __future__ import annotations

import numpy as np

from .. import features as F
from .. import glyphkit as gk
from ..registry import effect


@effect("dots-glyph", family="dots", tags=["dots", "glyph", "ascii", "terminal", "source", "video-ready", "motion"],
        params={"cell": (0, "glyph cell in px (0 = width / 90)"),
                "floor": (0.05, "normalised brightness below this stays empty (black)"),
                "gamma": (1.25, "tone curve on cell brightness; higher keeps blocks and 8s rare"),
                "block": (0.93, "normalised brightness at which a cell becomes a solid square"),
                "trail_len": (0.2, "motion smear length as a fraction of width (0 = off)"),
                "trail_angle": (0.0, "direction the smear extends, degrees: 0 = to the right of the subject, 90 = below"),
                "trail_amount": (0.6, "smear strength"),
                "tint": (0.0, "0..1 pull glyph colour toward the picture's own colour"),
                "glow": (0.3, "bloom on the glyph layer"),
                "gain": (1.0, "exposure on the picture before glyph choice"),
                "local": (0.0, "0..1 local contrast (CLAHE) on the cell grid; use ~0.8 for dark or busy photos"),
                "isolate": (False, "any ground colour: draw what differs from the picture's border colour (dark subject on white, etc.)")})
def dots_glyph(ctx):
    W, H = ctx.size
    src = ctx.source if ctx.source is not None else F.synthetic_source((W, H), ctx.seed)
    rgb = F.fit_cover(np.asarray(src, np.float32)[..., :3], (W, H), "center")
    return gk.render(rgb, (W, H), ctx.palette, seed=ctx.seed, cell=int(ctx.p("cell")), floor=float(ctx.p("floor")),
                     gamma=float(ctx.p("gamma")), block=float(ctx.p("block")), trail_len=float(ctx.p("trail_len")),
                     trail_angle=float(ctx.p("trail_angle")), trail_amount=float(ctx.p("trail_amount")),
                     tint=float(ctx.p("tint")), glow=float(ctx.p("glow")), gain=float(ctx.p("gain")), isolate=bool(ctx.p("isolate")), local=float(ctx.p("local")))
