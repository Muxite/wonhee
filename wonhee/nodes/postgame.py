"""postgame_read node: Instagram "Reel insights" screenshots -> the numbers on them (a `Reading`, JSON).

Why a node and not a bare model call: the screenshots are stored once, the reading is cached by their content (reading the
same nine again costs nothing), the call is on the cost ledger and capped, and a failed read shows up in `wonhee show run`.
It only reads. Checking the numbers against each other and writing the PGA are plain code in wonhee/postgame.py.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2

from wonhee import postgame
from wonhee.media import path_for
from wonhee.nodes import registry
from wonhee.nodes.base import Node
from wonhee.nodes.carousel import NoParams
from wonhee.nodes.images import load_images
from wonhee.nodes.subtitles import save_text

MAX_SIDE = 1600   # screenshots are phone-sized; small text in the graphs has to stay legible


def _jpegs(paths: list[Path], tmp: Path) -> list[Path]:
    """Stored blobs have no extension, so re-encode each to a plain JPEG the vision backend can take."""
    out = []
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"{p.name}: not a readable image")
        k = MAX_SIDE / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        dest = tmp / f"s{i:02d}.jpg"
        cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out.append(dest)
    return out


def read_fn(ctx, inputs, p: NoParams) -> dict[str, str]:
    d = ctx.settings.media_dir
    shas = [s.sha for s in load_images(d, inputs["images"]).items]
    with tempfile.TemporaryDirectory() as tmp:
        paths = _jpegs([path_for(d, s) for s in shas], Path(tmp))
        reading = ctx.llm(postgame.Reading, schema_name="PostgameReading", system=postgame.READ_SYSTEM,
                          prompt=f"Read these {len(paths)} screenshots, in the order given.", images=paths, max_tokens=4000)
    return {"reading": save_text(ctx.conn, d, reading.model_dump_json(indent=1))}


registry.register(Node("postgame_read", 1, {"images": "images"}, {"reading": "text"}, NoParams, read_fn,
                       "Read Instagram Reel insights screenshots into JSON numbers (views, rates, audience, curves). "
                       "Does not check or write them: see `wonhee postgame`.",
                       salt=lambda s: {"llm_model": s.llm_model, "prompt": hashlib.sha256(postgame.READ_SYSTEM.encode()).hexdigest()[:12]}))
