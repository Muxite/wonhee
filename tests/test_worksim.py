"""The POV work-sim engine: timeline sanity, time warp round trip, a still and a short render with keys."""
import json
import subprocess
from pathlib import Path

from wonhee.edit.worksim import drawio, keys

EX = Path(__file__).resolve().parent.parent / "wonhee" / "edit" / "worksim" / "examples"


def _small():
    sp = json.loads((EX / "chen_c.json").read_text())
    keep = {e["id"] for e in sp["entities"][:5]}
    sp["entities"] = [e for e in sp["entities"] if e["id"] in keep]
    sp["edges"] = [e for e in sp["edges"] if e["a"] in keep and e["b"] in keep]
    sp.pop("order", None)
    sp["pre"] = [i for i in sp.get("pre", []) if i in keep]
    return sp


def test_examples_build_and_warp_round_trips():
    for name in ("chen_c.json", "spy26c.json", "uml.json"):
        tl = drawio.timeline(json.loads((EX / name).read_text()))
        assert tl.total > 60 and tl.curs and tl.types
        for v in (0.0, 3.3, 11.9, 13.5):
            s = drawio.sim_time(tl, v, 14, 0, 1.8)
            assert abs(drawio.video_time(tl, s, 14, 0, 1.8) - v) < 1e-6


def test_still_and_render_with_keys(tmp_path):
    sp = _small()
    png = tmp_path / "f.png"
    drawio.still(sp, 0.5, str(png))
    assert png.stat().st_size > 10_000
    out, wav = tmp_path / "v.mp4", tmp_path / "k.wav"
    drawio.render(sp, str(out), secs=1.0)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                         "csv=p=0", str(out)]).decode())
    assert 0.9 < dur < 1.2
    assert "events" in keys.render_keys(sp, str(wav), secs=1.0)
    assert wav.stat().st_size > 1000


def test_agents_scene_still_and_keys(tmp_path):
    from wonhee.edit.worksim import agents, scene
    sp = json.loads((EX / "agents_osi.json").read_text())
    assert scene(sp) is agents
    tl = agents.timeline(sp)
    assert sum(len(a["subs"]) for a in tl.agents) >= 24      # dozens of subagents
    assert all(tl.usage(i, tl.total * 0.95) >= 100 for i in range(len(tl.agents)))   # every meter maxes out
    png = tmp_path / "a.png"
    agents.still(sp, 0.5, str(png))
    assert png.stat().st_size > 10_000
    assert "events" in keys.render_keys(sp, str(tmp_path / "k.wav"), secs=1.0)
