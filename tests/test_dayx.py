"""dayx pipeline (wonhee/edit/dayx.py, wonhee/analyze/session.py, service.dayx): ingest, lines, plan, retakes,
angle, and one tiny end-to-end run with a fake transcriber and a fake editor model."""
import json
import subprocess

import numpy as np
import pytest

from wonhee.analyze import session as sess
from wonhee.analyze import speech
from wonhee.edit import dayx as dx


def W(s, e, w):
    return {"s": s, "e": e, "w": w}


def words(text, start=0.0, step=0.3, pause_at=()):
    out, t = [], start
    for i, w in enumerate(text.split()):
        if i in pause_at:
            t += 1.0
        out.append(W(round(t, 2), round(t + step - 0.05, 2), w))
        t += step
    return out


# ---------------------------------------------------------------- names and guesses

@pytest.mark.parametrize("name,want", [
    ("voice.m4a", ("voice", None, None)), ("iPad-2.mov", ("ipad", 2, None)), ("face_3.mp4", ("face", 3, None)),
    ("Laptop.mp4", ("laptop", None, None)), ("retake-2-face.mp4", ("face", None, 2)), ("IMG_0042.MOV", (None, None, None)),
    ("mic.wav", ("voice", None, None)), ("webcam.mp4", ("face", None, None))])
def test_roles_from_file_names(name, want):
    assert sess.from_name(name) == want


def test_guess_role_by_stream_and_shape():
    assert sess.guess_role({"has_video": False}, None)[0] == "voice"
    assert sess.guess_role({"has_video": True, "w": 1920, "h": 1080}, 0.9)[0] == "laptop"
    assert sess.guess_role({"has_video": True, "w": 1668, "h": 2224}, 0.8)[0] == "ipad"
    assert sess.guess_role({"has_video": True, "w": 1280, "h": 720}, 0.02)[0] == "face"


def test_folder_names_give_series_and_day(tmp_path):
    d = tmp_path / "making-a-synth" / "day-07"
    assert sess.parse_folder(d) == {"day": 7, "making": "a synth"}


# ---------------------------------------------------------------- lines

def test_lines_flag_fillers_restarts_slates_and_glue_dangling_words():
    t = {"takes": {"1": {"words": [
        *words("day three take one", 0.5),
        *words("so today I um wanted to", 4.0),
        *words("so today I finished the oscillator.", 7.0),
        *words("it was hard but I", 11.0),
        *words("think it works now.", 14.5)]}}}
    lines = dx.lines_of(t)
    by = {ln.text: ln for ln in lines}
    assert "slate" in by["day three take one"].flags
    assert any(f.startswith("fillers") for f in lines[1].flags) and "restart" in lines[1].flags
    assert "it was hard" in by  # "but I" moved to the next line, where the sentence goes on
    assert "but I think it works now." in by


def test_retake_slate_is_parsed():
    t = {"takes": {"2": {"words": [*words("day three retake two", 0.3), *words("the hook line.", 3.0)]}}}
    ln = dx.lines_of(t)[0]
    assert "slate" in ln.flags and ln.retake_of == 2


def test_pieces_drop_fillers_and_close_long_pauses():
    ln = dx.Line("1.01", "1", [W(0.0, 0.3, "this"), W(0.3, 0.5, "um"), W(0.6, 0.9, "is"), W(2.0, 2.3, "it.")])
    ps = dx.pieces_of(ln)
    assert len(ps) == 3  # "this" | (um cut) "is" | (1.1 s pause closed) "it."
    assert all(p["t1"] > p["t0"] for p in ps)


# ---------------------------------------------------------------- plan + retakes

def _lines():
    t = {"takes": {"1": {"words": [*words("day one take one", 0.3), *words("I am building a synth.", 3.0),
                                   *words("today the filter finally works.", 6.0),
                                   *words("tomorrow I wire the keys.", 9.0)]}}}
    return dx.lines_of(t)


SESSION = {"day": 1, "making": "a synth", "files": [{"file": "voice.wav", "role": "voice"}]}


def test_build_plan_maps_lines_beats_and_retakes():
    raw = {"title": "t", "beats": [
        {"beat": "hook", "lines": ["1.03"], "caption": "The filter works"},
        {"beat": "what", "lines": ["nope"], "caption": "x"},  # dropped: unknown id, beats renumber
        {"beat": "next", "lines": ["1.04"], "caption": "Keys tomorrow", "broll": ["synth keys close up"]}],
        "retakes": [{"beat": 3, "why": "mumbled", "say": "Tomorrow I wire the keys.", "devices": ["face"]},
                    {"for_beat": "what", "after": 1, "why": "no what", "say": "I'm building a synth.",
                     "caption": "Building a synth"}]}
    p = dx.build_plan(raw, _lines(), SESSION)
    assert [b["n"] for b in p["beats"]] == [1, 2]
    assert p["retakes"][0]["beat"] == 2 and p["retakes"][0]["devices"][0] == "voice"
    assert p["retakes"][1]["beat_n"] == 1 and p["retakes"][1]["beat"] is None
    assert p["notes"] and p["seconds"] > 0


def test_recorded_retakes_slot_in():
    raw = {"title": "t", "beats": [{"beat": "hook", "lines": ["1.03"], "caption": "c"},
                                   {"beat": "next", "lines": ["1.04"], "caption": "n"}],
           "retakes": [{"beat": 2, "why": "w", "say": "s"},
                       {"for_beat": "what", "after": 1, "why": "w", "say": "I'm making a synth.", "caption": "A synth"}]}
    p = dx.build_plan(raw, _lines(), SESSION)
    t = {"takes": {"1": {"words": [*words("day one take one", 0.3), *words("I am building a synth.", 3.0),
                                   *words("today the filter finally works.", 6.0),
                                   *words("tomorrow I wire the keys.", 9.0)]},
                   "r1": {"words": [*words("day one retake one", 0.4), *words("tomorrow the keys.", 3.0)]},
                   "r2": {"words": [*words("day one retake two", 0.4), *words("I'm making a synth.", 3.0)]}}}
    msgs = dx.apply_retakes(p, dx.lines_of(t))
    assert len(msgs) == 2
    assert [b["text"] for b in p["beats"]] == ["today the filter finally works.", "I'm making a synth.",
                                               "tomorrow the keys."]
    assert all(r["status"] == "recorded" for r in p["retakes"])
    assert dx.apply_retakes(p, dx.lines_of(t)) == []  # idempotent


def test_heuristic_plan_without_a_model():
    p = dx.build_plan(dx.heuristic_plan(_lines(), SESSION), _lines(), SESSION)
    assert p["beats"][0]["beat"] == "hook" and len(p["beats"]) == 3  # slate dropped
    assert p["source"] == "heuristic"


def test_retakes_sheet_says_what_to_say_where_and_how_to_slate(tmp_path):
    p = dx.build_plan({"title": "t", "beats": [{"beat": "progress", "lines": ["1.03"], "caption": "c"}]},
                      _lines(), SESSION)
    for b in p["beats"]:
        b["layout"] = "stack:ipad"
    msg = dx.retakes(tmp_path, SESSION, p)
    md = (tmp_path / dx.RETAKES).read_text()
    assert "missing" in md and "a one-line hook" in md  # no hook, no what, no payoff
    assert 'day 1, retake 1' in md and "retake-<number>-voice.m4a" in md
    assert "If you could add 1 clip of you saying" in md
    assert "open retake" in msg


# ---------------------------------------------------------------- angle

def _act(folder, f, motion, face=None):
    n = len(motion)
    (folder / dx.CACHE).mkdir(exist_ok=True)
    (folder / dx.CACHE / f"act_{f['file']}.json").write_text(json.dumps(
        {"sig": f["sig"], "fps": 2.0, "motion": motion, "luma": [120] * n, "face": face}))


def test_angle_follows_cue_words_and_screen_activity(tmp_path):
    def f(name, role, dur=60.0):
        return {"file": name, "role": role, "take": 1, "sig": [1, 1], "has_video": role != "voice",
                "duration": dur, "w": 1920, "h": 1080,
                "sync": {"offset": 0.0, "rate": 1.0, "confidence": 1.0}}
    s = {"files": [f("voice.wav", "voice"), f("face.mp4", "face"), f("ipad.mp4", "ipad"), f("laptop.mp4", "laptop")]}
    _act(tmp_path, s["files"][1], [3.0] * 120, [1] * 120)
    _act(tmp_path, s["files"][2], [0.2] * 60 + [6.0] * 60)  # the iPad gets busy in the second half
    _act(tmp_path, s["files"][3], [0.1] * 120)
    plan = {"beats": [
        {"n": 1, "beat": "hook", "text": "this is wild", "look_at": "auto", "pieces": [{"take": "1", "t0": 1, "t1": 3}]},
        {"n": 2, "beat": "progress", "text": "then I fixed the bug in the code", "look_at": "auto",
         "pieces": [{"take": "1", "t0": 5, "t1": 9}]},
        {"n": 3, "beat": "progress", "text": "and here it is", "look_at": "auto",
         "pieces": [{"take": "1", "t0": 40, "t1": 44}]},
        {"n": 4, "beat": "problem", "text": "it stalls", "look_at": "auto", "pieces": [{"take": "1", "t0": 58, "t1": 70}]}]}
    dx.angle(tmp_path, s, plan)
    lay = [b["layout"] for b in plan["beats"]]
    assert lay[0] == "face"
    assert lay[1] == "stack:laptop"  # cue words
    assert lay[2] == "stack:ipad"  # busy screen
    assert lay[3] is None  # nothing covers 58-70 s: asks for a picture


# ---------------------------------------------------------------- tiny end to end

SR = 48000


def _clap(x, t, seed):
    rng = np.random.default_rng(seed)
    i, k = int(t * SR), int(0.06 * SR)
    x[i:i + k] += rng.standard_normal(k) * np.exp(-np.arange(k) / (0.007 * SR)) * 0.8


def _wav(p, x):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", str(p)],
                   input=np.clip(x, -1, 1).astype("<f4").tobytes(), check=True)


def _video(p, audio, w, h, src):
    a = p.with_suffix(".wav")
    _wav(a, audio)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}=s={w}x{h}:r=30", "-i", str(a),
                    "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(p)], check=True)
    a.unlink()


@pytest.fixture
def tiny_session(tmp_path):
    if not __import__("shutil").which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    rng = np.random.default_rng(1)
    total = 14.0
    room = 0.004 * rng.standard_normal(int(total * SR))
    t = np.arange(len(room)) / SR
    talk = (t > 5) & (t < 12)
    room += talk * 0.15 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 3 * t) > 0)
    for k, c in enumerate((1.5, 2.45, 3.4)):
        _clap(room, c, k)
    folder = tmp_path / "making-a-synth" / "day-02"
    folder.mkdir(parents=True)
    starts = {"voice": 0.5, "face": 0.9, "laptop": 0.2}
    _wav(folder / "voice.wav", room[int(0.5 * SR):])
    _video(folder / "face.mp4", room[int(0.9 * SR):] * 0.6, 320, 568, "testsrc2")
    _video(folder / "laptop.mp4", room[int(0.2 * SR):] * 0.5, 640, 360, "smptebars")
    return folder, {k: round(starts["voice"] - v, 3) for k, v in starts.items()}


class FakeWhisper:
    def __init__(self, *a):
        pass

    def transcribe(self, path):
        ws = [speech.SpokenWord(int(w["s"] * 1000), int(w["e"] * 1000), w["w"]) for w in
              [*words("day two take one", 3.6, 0.25), *words("I fixed the um filter today.", 4.6, 0.3),
               *words("the code finally runs.", 7.5, 0.3)]]
        return speech.Transcript("en", [speech.Segment(ws[0].start_ms, ws[-1].end_ms, "x", ws)])


def test_dayx_run_end_to_end(tiny_session, conn, settings, fake_llm, monkeypatch):
    from wonhee import service

    folder, truth = tiny_session
    monkeypatch.setattr(speech, "WhisperTranscriber", FakeWhisper)
    settings = settings.model_copy(update={"whisper_device": "cpu"})
    fake_llm.queue(dayx_plan=[{"title": "day 2", "beats": [
        {"beat": "progress", "lines": ["1.02"], "caption": "The filter works", "look_at": "face"},
        {"beat": "payoff", "lines": ["1.03"], "caption": "It finally runs", "look_at": "laptop",
         "broll": ["oscilloscope close up"]}], "retakes": []}])
    ok, text = service.dayx(conn, settings, "run", str(folder))
    assert ok, text
    s = json.loads((folder / dx.SESSION).read_text())
    for f in s["files"]:
        role = f["file"].split(".")[0]
        assert abs(f["sync"]["offset"] - truth[role]) < 1 / 30, (role, f["sync"])  # within a frame
    plan = json.loads((folder / dx.PLAN).read_text())
    assert [b["layout"] for b in plan["beats"]] == ["face", "stack:laptop"]
    assert plan["beats"][0]["flags"] == ["fillers 1"]
    for name in ("dayx_day02_v1.mp4", "dayx_day02_v1_preview.mp4", "dayx_sync_take1.mp4", dx.RETAKES, dx.BROLL):
        assert (folder / name).is_file(), name
    md = (folder / dx.RETAKES).read_text()
    assert "a one-line hook" in md and "stumbles" in md
    assert "oscilloscope" in (folder / dx.BROLL).read_text()
    # a second run keeps the plan and the costs nothing (no LLM reply is queued)
    ok, text = service.dayx(conn, settings, "run", str(folder))
    assert ok, text
