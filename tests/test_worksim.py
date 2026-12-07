"""The codesweat engine: timeline sanity, time warp round trip, a still and a short render with keys."""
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


def test_profiler_scene_still_and_keys(tmp_path):
    from wonhee.edit.worksim import profiler, scene
    sp = json.loads((EX / "profiler_leak.json").read_text())
    assert scene(sp) is profiler
    tl = profiler.timeline(sp)
    assert len(tl.snaps) >= 10 and len(tl.types) >= 3        # operated: snapshots taken, filters and config typed
    assert tl.cfg_saved is not None and tl.gc_t is not None  # budget config saved, GC forced
    end = tl.total - 1.0                                     # in the zoom-out tail
    assert round(100 * tl.used(end) / sp["budget_mb"]) == 98   # "98% of leak budget used"
    assert tl.heap(end) < sp["budget_mb"]                    # and the heap never crosses the budget
    png = tmp_path / "p.png"
    profiler.still(sp, 0.5, str(png))


def test_bench_scene_still_keys_and_arc(tmp_path):
    from wonhee.edit.worksim import bench, scene
    sp = json.loads((EX / "bench_electron.json").read_text())
    assert scene(sp) is bench
    tl = bench.timeline(sp)
    assert len(tl.runs) == 4 and sum(sum(f is not None for f in r["fill"]) for r in tl.runs) == 2000
    assert tl.runs[0]["warn_t"] is not None and all(r["warn_t"] is None for r in tl.runs[1:])  # the scare, then clean
    assert tl.edit["save"] > tl.runs[0]["t1"] and tl.runs[1]["t0"] > tl.edit["save"]           # flag flipped before the re-run
    assert tl.types and tl.keys and tl.press and tl.final_t > tl.total - bench.TAIL_S
    for v in (0.0, 5.5, 12.2, 13.5):
        s = bench.sim_time(tl, v, 14, 0, 1.8)
        assert abs(bench.video_time(tl, s, 14, 0, 1.8) - v) < 1e-6
    png = tmp_path / "f.png"
    bench.still(sp, 0.98, str(png))
    assert png.stat().st_size > 10_000
    assert "events" in keys.render_keys(sp, str(tmp_path / "k.wav"), secs=1.0)


def test_contentbrowser_scene_still_and_keys(tmp_path):
    from wonhee.edit.worksim import contentbrowser, scene
    sp = json.loads((EX / "texture_dupes.json").read_text())
    assert scene(sp) is contentbrowser
    tl = contentbrowser.timeline(sp)
    assert tl.n == sp["final_n"] and len(tl.types) >= 4         # operated: copies renamed by typing
    assert tl.met_t is not None and tl.met_t < tl.total - 7     # crosses the AAA line before the zoom-out
    assert round(tl.gb(tl.total), 1) == sp["final_gb"]
    assert contentbrowser.capacity(contentbrowser.S_MIN) >= sp["final_n"]
    png = tmp_path / "c.png"
    contentbrowser.still(sp, 0.5, str(png))

def test_rustide_scene_still_and_keys(tmp_path):
    from wonhee.edit.worksim import rustide, scene
    sp = json.loads((EX / "rust_throttle.json").read_text())
    assert scene(sp) is rustide
    tl = rustide.timeline(sp)
    assert tl.types[0][0] < 0 < tl.types[0][1]                 # hook: already mid-keystroke at t = 0
    assert tl.flame["open_t"] and tl.flame["enter"]             # flamegraph opened and searched
    boxes = rustide.flame_tree(sp)
    sleep = [b for b in boxes if b[3] == "std::thread::sleep"]
    assert len(sleep) == 1 and sleep[0][2] - sleep[0][1] > 0.95   # one giant sleep bar
    last = [x for x in tl.term_lines(tl.total) if x[2] is False][-1][0]
    assert "enterprise-grade" in last
    png = tmp_path / "r.png"
    rustide.still(sp, 0.98, str(png))
    assert png.stat().st_size > 10_000
    assert "events" in keys.render_keys(sp, str(tmp_path / "k.wav"), secs=1.0)


def test_tmux_scene_is_keyboard_only_and_ends_done(tmp_path):
    from wonhee.edit.worksim import scene, tmux
    sp = json.loads((EX / "tmux_osi.json").read_text())
    assert scene(sp) is tmux
    tl = tmux.timeline(sp)
    assert len(tl.agents) == 9 and not tl.press                  # orchestrator + 8 fable agents, no mouse
    assert sum(tl.subs(i, tl.total) for i in range(9)) >= 24       # dozens of subagents
    assert tl.cost(0) == 1028.0 and tl.cost(tl.total) > 2000        # cost tracker starts at 1028, climbs in bursts
    assert len(tl.bursts) >= 10
    assert len(tl.mon) >= 2 and all(b <= tl.total - 7 for _a, b in tl.mon)   # flips to the chart window, back for the end
    assert tmux.in_monitor(tl, tl.mon[0][0] + 1) and not tmux.in_monitor(tl, tl.total)
    assert all(tl.total - 7 >= a["done"] - 1e-6 for a in tl.agents)  # every pane done before the hold
    png = tmp_path / "t.png"
    tmux.still(sp, 0.5, str(png))
    assert png.stat().st_size > 10_000
    assert "events" in keys.render_keys(sp, str(tmp_path / "k.wav"), secs=1.0)


def test_termbench_scene_is_keyboard_only_and_ends_clean(tmp_path):
    from wonhee.edit.worksim import scene, termbench
    sp = json.loads((EX / "termbench_electron.json").read_text())
    assert scene(sp) is termbench
    tl = termbench.timeline(sp)
    assert tl.press == [] and tl.types and tl.total > 100
    png = tmp_path / "s.png"
    termbench.still(sp, 0.99, str(png))
    assert png.stat().st_size > 5000

def test_devtools_scene_fixed_screen_and_budget_logs(tmp_path):
    from wonhee.edit.worksim import devtools, scene
    sp = json.loads((EX / "devtools_leak.json").read_text())
    assert scene(sp) is devtools
    tl = devtools.timeline(sp)
    assert len(tl.snaps) >= 10 and len(tl.types) >= 3
    assert all(c[2] == c[3] for c in tl.cams)                  # no camera: DevTools has no canvas zoom
    assert tl.budget_t is not None and tl.gc_t is not None
    end = tl.total - 1.0
    assert round(100 * tl.used(end) / sp["budget_mb"]) == 98
    big = [lg for lg in tl.logs if lg[4]]
    assert len(big) == 1 and big[0][2].startswith("98% of leak budget used")
    png = tmp_path / "d.png"
    devtools.still(sp, 0.5, str(png))
    assert png.stat().st_size > 10_000


def test_contentbrowser_fixed_camera_never_moves():
    import json
    from wonhee.edit.worksim import contentbrowser
    sp = json.load(open("wonhee/edit/worksim/examples/texture_dupes_fixed.json"))
    tl = contentbrowser.timeline(sp)
    assert len(tl.cams) == 1 and tl.cam_at(0) == tl.cam_at(tl.total)


def test_stack_face_crop_is_x_y_w_h(monkeypatch):
    """Crops are [x, y, w, h] (reading them as x2,y2 once zoomed the face 1.45x). The default is mirrored and wider
    than G1 so the face clears Instagram's like/share rail (Muk, 2026-12-07)."""
    from wonhee.edit.worksim import stack as stk
    calls = []
    monkeypatch.setattr(stk.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    stk.stack("top.mp4", "out.mp4", bed=None)
    fc = calls[0][calls[0].index("-filter_complex") + 1]
    assert "crop=1394:960:194:0,hflip" in fc


def test_topfx_leaves_frames_before_start_and_changes_after(tmp_path):
    """spec "fx" (AUT-155): the art effect only touches frames from fx.start on."""
    import subprocess
    import cv2
    from wonhee.edit.worksim import topfx
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=2", "-pix_fmt", "yuv420p",
                    "-crf", "10", str(src)], check=True)
    out = tmp_path / "out.mp4"
    topfx.apply(str(src), str(out), {"start": 1.0, "fps": 5, "clean": 0})

    def frame(p, i):
        c = cv2.VideoCapture(str(p)); c.set(cv2.CAP_PROP_POS_FRAMES, i); return c.read()[1].astype(int)
    assert abs(frame(src, 2) - frame(out, 2)).mean() < 3        # before start: only re-encode noise
    assert abs(frame(src, 15) - frame(out, 15)).mean() > 8      # after: the effect is mixed in
