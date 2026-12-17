"""photobash_scene node: the realistic photobash (edit/composite/) as a chain step.

images -> image + report. The scene spec is the `scene` param (docs/production/photobash.md, "Realistic scenes");
its `plate` and each layer's `image` are indexes into the `images` input (0 = first). Every layer is checked as it
lands; a failed check flags PHOTOBASH_FAIL, a near miss PHOTOBASH_WARN, and the report carries the numbers.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
from pydantic import BaseModel, ConfigDict, Field

from wonhee.db import repo
from wonhee.media import path_for
from wonhee.nodes import registry
from wonhee.nodes.base import Node
from wonhee.nodes.images import load_images
from wonhee.nodes.subtitles import save_text


class SceneParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene: dict = Field(description="a photobash scene spec; plate / layer image are indexes into `images`")


def scene_fn(ctx, inputs, p: SceneParams) -> dict[str, str]:
    from wonhee.edit.composite import check as K, scene as S
    from wonhee.service import _composite_env
    imgs = load_images(ctx.settings.media_dir, inputs["images"])
    files = [path_for(ctx.settings.media_dir, it.sha) for it in imgs.items]
    sc = S.Scene.model_validate(p.scene)
    r = S.render(sc, Path("."), _composite_env(ctx.settings), images=files)
    for i, l in enumerate(r.layers):
        res = l["check"].get("result")
        if res in ("fail", "warn"):
            bad = [k for k, g in l["check"]["grades"].items() if g == res]
            ctx.flag("PHOTOBASH_FAIL" if res == "fail" else "PHOTOBASH_WARN", f"layer {i}: {', '.join(bad)}")
    with tempfile.TemporaryDirectory(prefix="wonhee-photobash-") as tmp:
        dest = Path(tmp) / "out.png"
        cv2.imwrite(str(dest), r.image)
        ref = repo.save_file(ctx.conn, ctx.settings.media_dir, dest, "image", "image/png")
    report = K.summary([l["check"] for l in r.layers]) + "\n\n" + json.dumps(
        {"layers": r.layers, "timings": r.timings}, indent=1, default=str)
    return {"image": ref, "report": save_text(ctx.conn, ctx.settings.media_dir, report)}


registry.register(Node("photobash_scene", 1, {"images": "images"}, {"image": "image", "report": "text"}, SceneParams,
                       scene_fn, "Realistic photobash: cut elements out, place them on the plate (ground plane or "
                       "corners), match light, grain and blur, add contact and cast shadows; checked numerically.",
                       salt=lambda s: {"matte": "birefnet-onnx", "depth": "depth-anything-v2-small"}))
