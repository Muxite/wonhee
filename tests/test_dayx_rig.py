import json
import shutil

import pytest

from wonhee.edit import rig

T0 = 1797756587.75


def _session(folder, casts, verdict="clean", residual=None, canary="PASS", sync=None):
    folder.mkdir(parents=True, exist_ok=True)
    sync = sync if sync is not None else {n: {"n": 2, "start": T0 + 0.852, "max_err_s": 0.001} for n in casts}
    (folder / "session.json").write_text(json.dumps({
        "name": "day-00-test", "day": 0, "started_at": T0, "stopped_at": T0 + 60,
        "board": {"fps": 10, "frames": 600}, "sync": {"casts": sync}}))
    (folder / "redaction.json").write_text(json.dumps({
        "verdict": verdict, "artifacts": {n: {} for n in casts}, "residual": residual if residual is not None else {n: {} for n in casts}}))
    if canary:
        (folder / "canary-test.json").write_text(json.dumps({"verdict": canary}))
    for name, events in casts.items():
        lines = [json.dumps({"version": 2, "width": 80, "height": 10, "timestamp": int(T0)})]
        lines += [json.dumps(e) for e in events]
        (folder / name).write_text("\n".join(lines) + "\n")
    tel = [{"v": 1, "t": T0 + 5.0, "type": "cmd", "cmd": "ask \"what is spec decoding?\"", "at": T0 + 5.0},
           {"v": 1, "t": T0 + 1.0, "type": "scoreboard", "set": "SimpleQA-50", "metric": "s per correct answer",
            "value": 38.8, "pct": 90, "agent_hours": 8.8, "mode": "static", "row": 33}]
    (folder / "telemetry.jsonl").write_text("\n".join(json.dumps(e) for e in tel) + "\n")
    return folder


def _typed(cmd, enter_at_cast_t):
    """Events that type cmd and press Enter at cast time enter_at_cast_t (cast t=0 is T0 + 0.852)."""
    evs = [[0.01, "o", "$ "]]
    t = enter_at_cast_t - 0.05 * len(cmd)
    for ch in cmd:
        evs.append([round(t, 3), "o", ch])
        t += 0.05
    evs.append([round(enter_at_cast_t, 3), "o", "\r\n"])
    evs.append([round(enter_at_cast_t + 0.5, 3), "o", "answer: 42\r\n$ "])
    return evs


def test_cast_on_session_clock_within_half_a_second(tmp_path):
    cmd = 'ask "what is spec decoding?"'
    enter = (T0 + 5.0) - (T0 + 0.852)          # the preexec time, on the cast's own clock
    f = _session(tmp_path / "day", {"term1.cast": _typed(cmd, enter)})
    s = rig.load(f)
    c = s.casts["term1.cast"]
    assert not c.refused
    errs, _missing = rig.cmd_sync(s, c)
    assert errs and max(errs) <= rig.MAX_SYNC_ERR_S
    # the screen at the logged command time shows the command; 0.6 s later, the answer
    assert cmd in rig.screen_at(c, T0 + 5.0).text()
    assert "answer: 42" not in rig.screen_at(c, T0 + 5.0).text()
    assert "answer: 42" in rig.screen_at(c, T0 + 5.6).text()
    # board frame i shows t0 + i/fps
    assert rig.board_frame(s, T0 + 3.0) == 30
    assert abs(rig.board_frame(s, T0 + 3.04) / 10 - 3.04) <= 1 / 10


def test_canary_secret_cast_is_refused_even_if_redaction_says_clean(tmp_path):
    leak = _typed("export X=1; echo CANARY-a1b2c3d4e5f6", 4.148)
    f = _session(tmp_path / "day", {"term1.cast": leak, "term2.cast": _typed("ls", 4.148)})
    s = rig.load(f)
    assert s.casts["term1.cast"].refused.startswith("own scan")
    assert not s.casts["term2.cast"].refused
    ok, msg = rig.run(f, render_video=False)
    assert ok and "term1.cast: REFUSED" in msg


@pytest.mark.parametrize("kw,expect", [
    ({"verdict": "LEAK"}, "redaction verdict"),
    ({"canary": "FAIL"}, "canary test"),
    ({"residual": {"term1.cast": {"canary": 1}}}, "residual"),
    ({"sync": {}}, "no measured sync"),
    ({"sync": {"term1.cast": {"start": T0, "max_err_s": 0.9}}}, "over 0.5 s"),
    ({"sync": {"term1.cast": {"start": T0, "max_err_s": float("nan")}}}, "invalid"),
    ({"sync": {"term1.cast": {"start": T0, "max_err_s": -1.0}}}, "invalid"),
    ({"residual": {}}, "not re-scanned"),
])
def test_unclean_or_unsynced_cast_is_refused(tmp_path, kw, expect):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)}, **kw)
    s = rig.load(f)
    assert expect in s.casts["term1.cast"].refused
    ok, msg = rig.run(f, render_video=False)
    assert not ok and "nothing rendered" in msg


def test_masked_secrets_do_not_trip_the_scan():
    header = {"width": 80, "height": 5}
    evs = [[0.1, "o", "git remote add b https://bot:*************@x\r\nTOKEN=**********\r\n"]]
    assert rig.scan_cast(header, evs) == []


def test_plan_follows_series_beats_and_scoreboard_comes_from_logged_rows(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    s = rig.load(f)
    plan = rig.default_plan(s, hook="I'M 19.")
    assert [b["beat"] for b in plan["beats"]] == ["hook", "intro", "concept", "receipt", "tonight"]
    assert plan["beats"][0]["caption"] == "I'M 19." and plan["beats"][-1]["end"] == 40.0
    assert {b.get("insert") for b in plan["beats"] if b["lane"] == "board"} <= set(rig.INSERTS)
    assert rig.scoreboard_at(s, T0 + 0.5) is None                     # before any row: chip says receipt needed
    assert rig.scoreboard_at(s, T0 + 2)["value"] == 38.8
    assert plan["beats"][-1]["chip"][0] == {"value": 38.8, "per": "correct answer", "pct": 90, "word": "correct",
                                            "noun": "answer", "set": "SimpleQA-50", "row": 33}
    im = rig.chrome(rig.Image.new("RGB", (rig.W, rig.H)), 0, None, "x")
    assert im.size == (1080, 1920)


def test_outputs_never_overwrite(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    rig.run(f, render_video=False)
    rig.run(f, render_video=False)
    assert sorted(p.name for p in f.glob("dayx_rig_plan_v*.json")) == ["dayx_rig_plan_v1.json",
                                                                       "dayx_rig_plan_v2.json"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_render_writes_a_9x16_preview(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed('ask "what is spec decoding?"', 4.0)})
    s = rig.load(f)
    plan = rig.default_plan(s)
    for b in plan["beats"]:                       # no board.mp4 in the fixture: terminal lane only
        b["lane"] = "term"
        b["end"] = b["start"] + min(0.5, b["end"] - b["start"])
    plan["beats"] = [dict(b, start=i * 0.5, end=i * 0.5 + 0.5) for i, b in enumerate(plan["beats"])]
    out = rig.render(s, plan, f / "dayx_rig_preview_v1.mp4")
    import subprocess
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    assert probe.stdout.strip() == "1080,1920"


def test_board_sections_found_on_lossy_frames():
    im = rig.Image.new("RGB", (1080, 1920), (11, 9, 12))
    d = rig.ImageDraw.Draw(im)
    for y in (184, 692, 1074, 1356, 1662):
        d.line([(20, y), (1060, y)], fill=(44, 37, 42), width=2)   # what h264 makes of (40, 40, 40)
    b = rig.board_sections(im)
    assert b["agents"][1] < 184 < b["agents"][3] < 692
    assert b["waterfall"][1] < 1074 < b["waterfall"][3] < 1356


@pytest.mark.parametrize("secret", ["github_pat_" + "a" * 30, 'API_KEY="abcdefghijk"', "CANARY-a1b2c3d4",
                                    "password: hunter22xx"])
def test_scan_catches_common_secret_shapes(secret):
    assert rig.scan_cast({"width": 80, "height": 5}, [[0.0, "o", secret]])


def test_captions_from_telemetry_never_carry_a_secret(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    tel = (f / "telemetry.jsonl").read_text() + json.dumps(
        {"v": 1, "t": T0 + 9, "type": "cmd", "cmd": "ask CANARY-a1b2c3d4", "at": T0 + 9}) + "\n"
    (f / "telemetry.jsonl").write_text(tel.replace('ask \\"what is spec decoding?\\"', "ask CANARY-zz99yy88"))
    s = rig.load(f)
    plan = rig.default_plan(s, hook="echo ghp_" + "b" * 30)
    text = json.dumps(plan)
    assert "CANARY-" not in text and "ghp_" not in text
    assert plan["beats"][0]["caption"].startswith("receipt needed")


def test_board_refused_when_board_text_holds_a_secret(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    (f / "board-text.txt").write_text("muk > export TOKEN=abcdef123456\n")
    red = json.loads((f / "redaction.json").read_text())
    red["residual"]["board-text.txt"] = {}
    (f / "redaction.json").write_text(json.dumps(red))
    s = rig.load(f)
    assert s.board_refused.startswith("own scan")


def test_scoreboard_insert_is_drawn_from_logged_rows_only():
    blank = rig.compose_chip(None)
    full = rig.compose_chip({"set": "SimpleQA-50", "metric": "s per correct answer", "value": 38.8, "pct": 90})
    old = rig.compose_chip({"s_per_answer": 78, "grounded_pct": 49, "agent_hours": 8.8})   # names no set
    assert blank.tobytes() != full.tobytes() and old.tobytes() == blank.tobytes()
    assert rig.chip_view({"set": "x", "metric": "s per y", "value": float("nan")}) is None


def test_tonight_and_tomorrow_come_from_studio_notes(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    tel = (f / "telemetry.jsonl").read_text()
    tel += json.dumps({"v": 1, "t": T0 + 6, "type": "overnight", "what": "bench 50 questions", "started": T0 + 6,
                       "expected_end": T0 + 9e3, "measures": "s per correct answer"}) + "\n"
    tel += json.dumps({"v": 1, "t": T0 + 7, "type": "tomorrow", "line": "I halve the web lane"}) + "\n"
    (f / "telemetry.jsonl").write_text(tel)
    beats = rig.default_plan(rig.load(f))["beats"]
    assert [b["beat"] for b in beats][-2:] == ["tonight", "tomorrow"]
    assert beats[-2]["caption"] == "tonight: bench 50 questions" and beats[-1]["caption"] == "tomorrow: I halve the web lane"
    assert beats[-2]["end"] == beats[-1]["start"] == 36.0


def test_next_free_reserves_names_exclusively(tmp_path):
    a = rig.next_free(tmp_path, "dayx_rig_preview", ".mp4")
    b = rig.next_free(tmp_path, "dayx_rig_preview", ".mp4")
    assert a.name == "dayx_rig_preview_v1.mp4" and b.name == "dayx_rig_preview_v2.mp4"


@pytest.mark.parametrize("cmd", ["ask --api-key abcdefghijkl", "ask API_KEY=$'abcdefghijk'",
                                 "ask --api-key 'abcd efghijkl'", "x --token=\"q1w2e3\"",
                                 "x --password ' correct horse battery staple'"])
def test_flag_and_ansi_quoted_secrets_are_held(cmd):
    assert rig.safe_caption(cmd) == rig.HELD


def test_command_caption_must_be_on_the_checked_screen():
    assert rig.safe_caption('ask "x"', seen='$ ask "x" plan') == 'ask "x"'
    assert rig.safe_caption('ask "y"', seen='$ ask "x"').startswith("receipt needed")


def test_board_refused_without_rescanned_board_text(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    assert rig.load(f).board_refused.startswith("board-text.txt missing")


def test_measured_command_sync_over_half_a_second_refuses_the_cast(tmp_path):
    cmd = 'ask "what is spec decoding?"'
    late = (T0 + 5.0) - (T0 + 0.852) + 2.0       # the Enter lands 2 s after the preexec time
    f = _session(tmp_path / "day", {"term1.cast": _typed(cmd, late)})
    ok, msg = rig.run(f, render_video=False)
    assert not ok and "measured command sync" in msg


@pytest.mark.parametrize("tc,ok", [({"frames": 600, "undecodable": 0, "max_err_ms": 0.0}, True),
                                   ({"frames": 600, "undecodable": 0, "max_err_ms": 2000.0}, False), (None, False)])
def test_board_footage_needs_measured_timecode_within_half_a_second(tmp_path, tc, ok):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    meta = json.loads((f / "session.json").read_text())
    if tc:
        meta["sync"]["board_video_timecode"] = tc
    (f / "session.json").write_text(json.dumps(meta))
    (f / "board-text.txt").write_text("AGENTS\n")
    red = json.loads((f / "redaction.json").read_text())
    red["residual"]["board-text.txt"] = {}
    (f / "redaction.json").write_text(json.dumps(red))
    assert (rig.load(f).board_refused == "") is ok


def test_an_unrelated_newline_does_not_count_as_the_commands_enter(tmp_path):
    cmd = 'ask "what is spec decoding?"'
    enter = (T0 + 5.0) - (T0 + 0.852)
    evs = [[0.01, "o", "$ "], [round(enter, 3), "o", "noise\r\n$ "]] + _typed(cmd, enter + 2.0)[1:]
    f = _session(tmp_path / "day", {"term1.cast": evs})
    s = rig.load(f)
    errs, _ = rig.cmd_sync(s, s.casts["term1.cast"])
    assert errs and max(errs) > 1.5


@pytest.mark.parametrize("err", [float("nan"), float("-inf")])
def test_board_timecode_nan_or_negative_is_refused(tmp_path, err):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    meta = json.loads((f / "session.json").read_text())
    meta["sync"]["board_video_timecode"] = {"frames": 600, "undecodable": 0, "max_err_ms": err}
    (f / "session.json").write_text(json.dumps(meta))
    (f / "board-text.txt").write_text("AGENTS\n")
    red = json.loads((f / "redaction.json").read_text())
    red["residual"]["board-text.txt"] = {}
    (f / "redaction.json").write_text(json.dumps(red))
    assert rig.load(f).board_refused


def test_session_name_and_day_are_sanitised(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    meta = json.loads((f / "session.json").read_text())
    meta.update(name="CANARY-abcdef12", day="CANARY-x1y2z3")
    (f / "session.json").write_text(json.dumps(meta))
    s = rig.load(f)
    assert s.name == "held" and s.day == "?"
    assert "CANARY" not in json.dumps(rig.default_plan(s))


def test_newline_before_the_command_in_the_same_event_is_not_its_enter(tmp_path):
    enter = (T0 + 5.0) - (T0 + 0.852)
    evs = [[0.01, "o", "$ "], [round(enter, 3), "o", "\r\n$ ask x "], [round(enter + 2.0, 3), "o", "\r\n"]]
    f = _session(tmp_path / "day", {"term1.cast": evs})
    meta = json.loads((f / "telemetry.jsonl").read_text().splitlines()[0])
    (f / "telemetry.jsonl").write_text(json.dumps(dict(meta, cmd="ask x")) + "\n")
    s = rig.load(f)
    errs, _ = rig.cmd_sync(s, s.casts["term1.cast"])
    assert errs and max(errs) > 1.5


def test_refusal_reasons_never_carry_residual_details(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)},
                 residual={"term1.cast": {"CANARY-abcdefgh": 1}})
    s = rig.load(f)
    assert "CANARY" not in s.casts["term1.cast"].refused


def test_odd_cast_names_never_reach_the_plan(tmp_path):
    f = _session(tmp_path / "day", {"term1.cast": _typed("ls", 4.148)})
    shutil.copy(f / "term1.cast", f / "termCANARY-LEAK1234.cast")
    s = rig.load(f)
    assert "CANARY" not in json.dumps(rig.default_plan(s)) and list(s.casts) == ["term1.cast"]
