"""text_behind node: draw a title behind the person in a video (the person walks in front of the letters).

Spec: docs/DESIGN.md, "Text behind the subject". The engine is edit/textbehind.py; this validates params, flags what a
reviewer should see and stores the result. No GPU: the person mask is the CPU u2net model, as in `chroma_key`.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wonhee import media
from wonhee.db import repo
from wonhee.edit import textbehind
from wonhee.edit.text import TextSpec
from wonhee.nodes import registry
from wonhee.nodes.base import Node
from wonhee.nodes.subtitles import save_text

_FLAGS = {
    "PERSON_NOT_FOUND": "the person mask covers under 2% of the frame: nobody was found, so nothing hides the text",
    "TEXT_NOT_OCCLUDED": "the person never covers the text: move it (position / at) so they cross it, or the effect "
                         "will not read",
}


class TextBehindParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, description="the title; \\n starts a new line")
    preset: Literal["outline", "band", "script", "sticker"] = "outline"
    position: Literal["upper", "center", "lower"] = "center"
    at: list[float] | None = Field(default=None, min_length=2, max_length=2,
                                   description="exact centre as [x, y] fractions of the frame; overrides position")
    size_frac: float = Field(default=0.12, gt=0, le=0.4, description="glyph height as a fraction of frame height")
    width_frac: float = Field(default=0.9, gt=0, le=1)
    colour: str = "#ffffff"
    stroke: str | None = Field(default=None, description="outline colour; none = the preset's own")
    start: float = Field(default=0.0, ge=0, description="seconds: when the text appears")
    front_until: float | None = Field(default=None, ge=0, description="seconds: text is drawn OVER the person until "
                                      "then, then goes behind (the reveal). none = behind from the start")
    end: float | None = Field(default=None, gt=0, description="seconds: when the text disappears; none = clip end")
    every: int = Field(default=3, ge=1, le=12, description="run the person mask every Nth frame, blend between")
    sharpen: bool = True
    matte: Literal["keyframes", "u2net", "birefnet", "sam2-track"] = Field(
        default="keyframes", description="keyframes = the CPU person model every Nth frame (v1 behaviour); else the "
        "clip bundle's matte by that method (wonhee/fx; sam2-track uses the GPU)")


def text_behind_fn(ctx, inputs, p: TextBehindParams) -> dict[str, str]:
    d = ctx.settings.media_dir
    colours = (p.colour,) if p.stroke is None else (p.colour, p.stroke)
    spec = TextSpec(content=p.text.replace("\\n", "\n"), preset=p.preset, position=p.position,
                    size_frac=p.size_frac, width_frac=p.width_frac, colours=colours,
                    at=tuple(p.at) if p.at else None)
    src = media.path_for(d, inputs["video"])
    b = None
    if p.matte != "keyframes":
        from wonhee.service import bundle as make_bundle
        from wonhee.fx import bundle as bd
        make_bundle(ctx.settings, src, ["matte"], methods={"matte": p.matte})
        b = bd.open_bundle(src, ctx.settings.home / "bundle")
    with tempfile.TemporaryDirectory(prefix="wonhee-textbehind-") as tmp:
        out = Path(tmp) / "text_behind.mp4"
        rep = textbehind.text_behind(src, out, spec, start=p.start,
                                     front_until=p.front_until, end=p.end, every=p.every,
                                     models_dir=ctx.settings.home / "models", sharpen=p.sharpen, bundle=b)
        for code in rep["flags"]:
            ctx.flag(code, _FLAGS[code])
        sha = repo.save_file(ctx.conn, d, out, "video", "video/mp4")
    return {"video": sha, "report": save_text(ctx.conn, d, json.dumps(rep, indent=2, sort_keys=True))}


registry.register(Node("text_behind", 1, {"video": "video"}, {"video": "video", "report": "text"},
                       TextBehindParams, text_behind_fn,
                       "Draw a title between the background and the person so the person walks in front of it "
                       "(person mask on CPU, blended between key frames). front_until draws it over them first, "
                       "then switches behind.",
                       salt=lambda s: {"mask": "u2net-onnx"}))
