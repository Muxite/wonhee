"""caption_loop: one clip, one static caption, a grade, optionally forward-then-back. The work is in
wonhee/edit/captionloop.py; this is the `wonhee make caption_loop spec.json` entry."""
from __future__ import annotations

from pathlib import Path

from wonhee.edit import captionloop


def make(spec: dict, out_dir: Path, draft: bool = True) -> str:
    r = captionloop.render(spec, out_dir, draft=draft)
    return f"{r['preview']}\n{r['blank']} ({r['length']:.2f} s, loop {r['loop']})"
