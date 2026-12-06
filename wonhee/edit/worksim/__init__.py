"""Work-simulation renders for POV reels: a believable screen recording of a person doing the work the caption is
about, in the tool a real person would use for that subject (draw.io for ER/UML diagrams, an orchestration dashboard
for juggling agents, ...), plus keystroke audio locked to it. A spec's "scene" picks the module; every scene module
exposes timeline / sim_time / video_time / still / render and the Tl fields keys.py reads (press, keys, types).
See docs/playbooks/codesweat.md (subject -> scene table)."""
from __future__ import annotations

import importlib

SCENES = {"drawio": "wonhee.edit.worksim.drawio", "agents": "wonhee.edit.worksim.agents",
          "profiler": "wonhee.edit.worksim.profiler", "devtools": "wonhee.edit.worksim.devtools",
          "bench": "wonhee.edit.worksim.bench",
          "contentbrowser": "wonhee.edit.worksim.contentbrowser",
          "rustide": "wonhee.edit.worksim.rustide",
          "tmux": "wonhee.edit.worksim.tmux",
          "termbench": "wonhee.edit.worksim.termbench"}


def scene(spec: dict):
    name = spec.get("scene", "drawio")
    if name not in SCENES:
        raise ValueError(f"unknown worksim scene {name!r}; have {sorted(SCENES)}")
    return importlib.import_module(SCENES[name])
