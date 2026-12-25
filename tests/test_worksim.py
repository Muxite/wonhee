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


def test_topfx_spike_timing():
    """AUT-173: a spike is the first `len` s of every `every`-s cycle counted from fx.start; none by default."""
    from wonhee.edit.worksim.topfx import in_spike
    sp = {"every": 4.0, "len": 0.8, "mix": 0.85}
    assert not in_spike(3.5, 3.0, None)                 # default: no spikes, v10 look
    assert not in_spike(2.9, 3.0, sp)                   # before start
    assert in_spike(3.0, 3.0, sp) and in_spike(3.79, 3.0, sp)
    assert not in_spike(3.81, 3.0, sp) and not in_spike(6.9, 3.0, sp)
    assert in_spike(7.0, 3.0, sp) and in_spike(11.5, 3.0, sp)


def test_topfx_spike_raises_mix(tmp_path):
    """Inside a spike the effect is stronger than outside it (same seed, mix range pinned low)."""
    import subprocess
    import cv2
    from wonhee.edit.worksim import topfx
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=4", "-pix_fmt", "yuv420p",
                    "-crf", "10", str(src)], check=True)
    out = tmp_path / "out.mp4"
    topfx.apply(str(src), str(out), {"start": 0.0, "ramp": 0.01, "fps": 5, "clean": 0, "mix": [0.2, 0.2],
                                     "spike": {"every": 2.0, "len": 1.0, "mix": 0.9}})

    def diff(i):
        a, b = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(out))
        for c in (a, b):
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
        return abs(a.read()[1].astype(int) - b.read()[1].astype(int)).mean()
    assert diff(2) > diff(15) + 5 or diff(22) > diff(15) + 5       # spike frames (0-1s, 2-3s) vs calm (1.5s)


def test_topfx_irregular_schedule():
    """AUT-176: schedule is seeded, starts at `first`, gaps in range, minor and major both occur over 14 s."""
    from wonhee.edit.worksim.topfx import IRREGULAR, schedule
    a = schedule({"irregular": True}, 14.0)
    assert a == schedule({"irregular": True}, 14.0)
    assert a != schedule({"irregular": True, "seed": 12}, 14.0)
    assert a[0]["start"] == 2.0
    for p, n in zip(a, a[1:]):
        assert 1.0 - 1e-2 <= n["start"] - (p["start"] + p["len"]) <= 4.0 + 1e-2
    assert {b["kind"] for b in a} == {"minor", "major"}
    for b in a:
        k = IRREGULAR[b["kind"]]
        assert k["len"][0] - 1e-3 <= b["len"] <= k["len"][1] + 1e-3 and k["mix"][0] - 1e-3 <= b["mix"] <= k["mix"][1] + 1e-3


def test_topfx_irregular_writes_spikes_json(tmp_path):
    """The schedule lands in spikes.json beside the output, and bursts raise the mix; periodic mode writes none."""
    import json
    import subprocess
    import cv2
    from wonhee.edit.worksim import topfx
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=6", "-pix_fmt", "yuv420p",
                    "-crf", "10", str(src)], check=True)
    out = tmp_path / "o" / "out.mp4"; out.parent.mkdir()
    base = {"start": 0.0, "ramp": 0.01, "fps": 5, "clean": 0, "mix": [0.05, 0.05]}
    topfx.apply(str(src), str(out), {**base, "spike": {"irregular": True, "first": 2.0, "gap": [1.0, 1.5]}})
    sched = json.loads((out.parent / "spikes.json").read_text())
    assert sched[0]["start"] == 2.0 and sched == topfx.schedule({"irregular": True, "first": 2.0, "gap": [1.0, 1.5]}, 6.0)

    def frame(p, i):
        c = cv2.VideoCapture(str(p)); c.set(cv2.CAP_PROP_POS_FRAMES, i); return c.read()[1].astype(int)
    d = lambda i: abs(frame(src, i) - frame(out, i)).mean()
    assert d(21) > d(5) + 5                                  # inside the first burst vs calm at 0.5 s
    out2 = tmp_path / "o2"; out2.mkdir()
    topfx.apply(str(src), str(out2 / "x.mp4"), {**base, "spike": {"every": 2.0, "len": 1.0, "mix": 0.9}})
    assert not (out2 / "spikes.json").exists()


def test_worksim_fx_target_routing(tmp_path, monkeypatch):
    """AUT-173: target top (default) touches only the top, face only the face strip, both does both; bad value raises."""
    import json
    from wonhee import service
    from wonhee.edit.worksim import keys, stack as stk, topfx
    calls = []
    scene = type("S", (), {"render": staticmethod(lambda sp, out, *a: (open(out, "wb").close(), "r")[1])})
    monkeypatch.setattr("wonhee.edit.worksim.scene", lambda sp: scene)
    monkeypatch.setattr(topfx, "apply", lambda src, out, fx: (calls.append(("fx", out.rsplit("/", 1)[1], fx.get("seed"))), "x")[1])
    monkeypatch.setattr(keys, "render_keys", lambda *a, **k: "k")
    monkeypatch.setattr(stk, "stack", lambda top, out, **kw: (calls.append(("stack", kw["face_flip"])), "s")[1])
    monkeypatch.setattr(stk, "face_strip", lambda out, secs, **kw: out)

    def run(fx):
        calls.clear()
        sp = tmp_path / "s.json"; sp.write_text(json.dumps({"fx": fx} if fx else {}))
        service.worksim("reel", str(sp), str(tmp_path / "o"), rec=None)
        return [c for c in calls if c[0] == "fx"]
    assert [c[1] for c in run({"seed": 7})] == ["top.mp4"]
    assert [c[1] for c in run({"target": "top"})] == ["top.mp4"]
    assert run({"target": "face", "seed": 7}) == [("fx", "face_fx.mp4", 8)]
    assert [c[1] for c in run({"target": "both"})] == ["top.mp4", "face_fx.mp4"]
    assert run(None) == []
    import pytest
    with pytest.raises(ValueError):
        run({"target": "nope"})


def test_topfx_localized_schedule():
    """AUT-178: localized bursts carry a rect (fractions, inside the frame), start at `first`; rects differ per rect_seed."""
    from wonhee.edit.worksim.topfx import schedule
    sp = {"irregular": True, "localized": True}
    a = schedule(sp, 14.0)
    assert a == schedule(sp, 14.0) and a[0]["start"] == 2.0
    assert all(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 for x0, y0, x1, y1 in (b["rect"] for b in a))
    b = schedule(sp, 14.0, rect_seed=1)
    assert [x["start"] for x in a] == [x["start"] for x in b] and [x["rect"] for x in a] != [x["rect"] for x in b]


def test_tmux_yolo_shell_prompt_and_prompts_left_drain_to_zero():
    from wonhee.edit.worksim import tmux
    sp = json.loads((EX / "tmux_yolo.json").read_text())
    tl = tmux.timeline(sp)
    assert tl.inputs[0][4] == "$ " and tl.inputs[0][3].startswith("claude --dangerously")
    assert tl.prompts_left(0.0) == sp["prompts_left"]["total"] and tl.prompts_left(tl.total) == 0


def test_drawio_lint_finds_hidden_and_stacked_connectors():
    from wonhee.edit.worksim import drawio
    ent = lambda i, x, y: {"id": i, "title": i, "x": x, "y": y, "fields": [["id", "int", "PK"]]}  # noqa: E731
    clean = {"entities": [ent("a", 0, 0), ent("b", 600, 0)], "edges": [{"a": "a", "b": "b"}]}
    assert drawio.lint(clean) == []
    # c sits on the straight line from a to b; a second edge a-b shares both end points
    bad = {"entities": [ent("a", 0, 0), ent("c", 300, 0), ent("b", 700, 0)],
           "edges": [{"a": "a", "b": "b"}, {"a": "a", "b": "b"}]}
    w = drawio.lint(bad)
    assert any("behind c" in x for x in w) and any("share" in x for x in w)


def _grid_spec(n=10, seed=1, connect="chain"):
    ents = [{"id": f"e{i}", "title": f"Box{i}", "split": 1, "fields": [[f"f{i}", "int", "-"]]} for i in range(n)]
    if connect == "chain":
        edges = [{"a": f"e{i}", "b": f"e{i + 1}", "ca": "none", "cb": "one"} for i in range(n - 1)]
    else:
        edges = [{"a": "e0", "b": f"e{i}", "ca": "none", "cb": "one"} for i in range(1, n)]
    return {"seed": seed, "layout": "split", "style": "uml", "entities": ents, "edges": edges}


def test_place_has_no_overlaps_or_near_pairs():
    sp = drawio.place(_grid_spec(16, seed=3, connect="star"))
    m = drawio.measure(sp)
    assert m["overlaps"] == 0 and m["pairs_under_20px"] == 0 and m["fits_world"]


def test_place_is_deterministic_per_seed():
    a = drawio.place(_grid_spec(12, seed=7))
    b = drawio.place(_grid_spec(12, seed=7))
    assert [(e["x"], e["y"]) for e in a["entities"]] == [(e["x"], e["y"]) for e in b["entities"]]
    c = drawio.place(_grid_spec(12, seed=8))
    assert [(e["x"], e["y"]) for e in a["entities"]] != [(e["x"], e["y"]) for e in c["entities"]]


def test_place_matches_or_beats_reference_specs():
    """The five codesweat specs the layout block was copied into: lossless means no worse than the original on
    every row the hand-off is measured on."""
    refs = {
        "electron-bench/v2/spec.json": {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 8,
                                         "line_px": 11420},
        "leak-budget/spec.json": {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 3, "line_px": 10067},
        "osi-layer/spec.json": {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 10, "line_px": 14000},
        "rust-throttle/spec_v2.json": {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 1,
                                        "line_px": 10767},
        "texture-dupes/v2/spec.json": {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 20,
                                        "line_px": 15368},
    }
    base = Path(__file__).resolve().parent.parent / "data" / "projects"
    for rel, old in refs.items():
        folder = "2026-12-05-codesweat-" + rel.split("/")[0]
        f = base / folder / "/".join(rel.split("/")[1:])
        if not f.exists():
            continue   # content data, not in the public repo; measured once and pinned above
        sp = json.loads(f.read_text())
        m = drawio.measure(drawio.place(sp))
        assert m["overlaps"] == 0 and m["pairs_under_20px"] == 0
        assert m["lines_through_boxes"] <= old["lines_through_boxes"]
        assert m["line_px"] <= old["line_px"] * 1.05
        assert m["fits_world"]


def test_layout_report_names_rows_outside_tolerance():
    old = {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 0, "line_px": 100, "area": "10x10"}
    new_ok = {"overlaps": 0, "pairs_under_20px": 0, "lines_through_boxes": 0, "line_px": 100, "area": "10x10",
              "fits_world": True}
    assert drawio.layout_report(old, new_ok).startswith("ALL ROWS IN TOLERANCE")
    new_bad = {**new_ok, "overlaps": 2, "line_px": 200}
    rep = drawio.layout_report(old, new_bad)
    assert rep.startswith("OUTSIDE TOLERANCE:") and "overlaps" in rep.split("\n")[0] and "line length px" in rep.split("\n")[0]


def test_worksim_layout_action_cli_and_service(tmp_path):
    from wonhee import service
    sp = _grid_spec(8, seed=2)
    spec_path = tmp_path / "spec.json"; spec_path.write_text(json.dumps(sp))
    out_path = tmp_path / "placed.json"
    msg = service.worksim("layout", str(spec_path), str(out_path))
    assert "same seed, same layout: yes" in msg
    placed = json.loads(out_path.read_text())
    assert all("x" in e and "y" in e for e in placed["entities"])


def test_place_dense_spec_degrades_instead_of_raising():
    sp = drawio.place(_grid_spec(400, seed=2), world=(900, 900))
    assert len(sp["entities"]) == 400 and all("x" in e and "y" in e for e in sp["entities"])
    assert sp["placement_degraded"]
    m = drawio.measure(sp, world=(900, 900))
    assert m["degraded"] == sp["placement_degraded"]
    assert drawio.layout_report(None, m).startswith("OUTSIDE TOLERANCE") and "degraded placement" in drawio.layout_report(None, m)
