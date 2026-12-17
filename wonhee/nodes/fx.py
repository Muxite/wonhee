"""fx_technique node: one hook/clarity technique from wonhee/fx on a video (text behind with occluders, freeze
cutout, spotlight, loupe, callout, punch-in, screen insert). The engine is wonhee/fx/techniques.py via fx/run.py;
primitives (mattes, faces, words) come from the clip bundle, cached by content. Spec: docs/DESIGN.md "Techniques,
primitives, methods"; usage: docs/production/techniques.md.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wonhee import media
from wonhee.db import repo
from wonhee.nodes import registry
from wonhee.nodes.base import Node
from wonhee.nodes.subtitles import save_text


class FxParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    technique: Literal["text_behind", "freeze_cutout", "spotlight", "loupe", "callout", "punch_in", "screen_insert"]
    params: dict = Field(default_factory=dict, description="the technique's own arguments, as `wonhee fx run --params`")
    matte: Literal["sam2-track", "birefnet", "u2net"] | None = Field(
        default=None, description="matte method; none = the catalog default (sam2-track, GPU)")


def fx_fn(ctx, inputs, p: FxParams) -> dict[str, str]:
    from wonhee.fx import run as fxrun
    from wonhee.service import _gpu_lock, _gpu_release

    d = ctx.settings.media_dir
    with tempfile.TemporaryDirectory(prefix="wonhee-fx-") as tmp:
        out = Path(tmp) / f"{p.technique}.mp4"
        rep = fxrun.run(p.technique, media.path_for(d, inputs["video"]), out, dict(p.params),
                        home=ctx.settings.home, matte=p.matte, lock=(_gpu_lock, _gpu_release))
        for c in rep.get("checks", []):
            if c["result"] == "fail":
                ctx.flag("FX_CHECK_FAILED", f"{p.technique}: {c['check']}: {c['detail']}")
        for f in rep.get("flags", []):
            ctx.flag("FX_CHECK_FAILED", f"{p.technique}: {f}")
        sha = repo.save_file(ctx.conn, d, out, "video", "video/mp4")
    return {"video": sha, "report": save_text(ctx.conn, d, json.dumps(rep, indent=2, sort_keys=True))}


registry.register(Node("fx_technique", 1, {"video": "video"}, {"video": "video", "report": "text"}, FxParams, fx_fn,
                       "A hook/clarity technique (text_behind, freeze_cutout, spotlight, loupe, callout, punch_in, "
                       "screen_insert) on primitives from the clip bundle; the report carries pass/fail checks.",
                       salt=lambda s: {"bundle": "v1"}, lane="cuda"))
