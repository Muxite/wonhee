"""Timeline renderer (edit/edl.py) and the first two formats, on synthetic audio and the tiny test video."""
import json
import subprocess
import wave

import numpy as np
import pytest

from tests.test_beat_map import _track
from wonhee.analyze.beats import SR
from wonhee.edit import edl


def _wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


@pytest.fixture
def song(tmp_path):
    return _wav(tmp_path / "song.wav", _track(bpm=120, dur=9.0, gap=(4.0, 4.5)))


def _dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True).stdout)


def test_resolve_references(song):
    assert edl.resolve(1.5) == 1.5
    assert edl.resolve("beat:3", str(song)) == pytest.approx(1.25, abs=0.05)
    assert edl.resolve("beat:3+0.5", str(song)) == pytest.approx(1.75, abs=0.05)
    assert edl.resolve("drop", str(song)) == pytest.approx(4.5, abs=0.1)
    assert edl.resolve("gap:1.end", str(song)) == pytest.approx(4.5, abs=0.1)
    assert edl.resolve("end-1", None, 8.0) == 7.0
    with pytest.raises(ValueError):
        edl.resolve("beat:3")  # no clock


def test_render_two_clips_text_and_audio(tiny_video, tmp_path, song):
    spec = {"duration": 2.0, "bg": "#112233",
            "video": [{"src": str(tiny_video), "at": 0, "until": 1.0, "box": [0, 700, 1080, 962]},
                      {"src": str(tiny_video), "in": 0.2, "at": 1.0, "until": 2.0, "box": [0, 700, 1080, 962]}],
            "audio": [{"src": str(song), "at": 0, "slices": [[1.0, 1.5], [1.0, 1.5]]}],
            "text": [{"text": "it's going well", "y": 0.2}]}
    out = tmp_path / "r.mp4"
    res = edl.render(spec, out, silent_copy=True)
    assert _dur(out) == pytest.approx(2.0, abs=0.1)
    assert res["video"][1]["in"] == 0.2 and (tmp_path / "r.resolved.json").exists()
    assert (tmp_path / "r.silent.mp4").exists()


def test_switch_cut_placeholder(tiny_video, tmp_path):
    from wonhee import formats
    msg = formats.run("switch_cut", {"meme": str(tiny_video), "meme_in": 0, "meme_out": 1.0, "cut": 0.8,
                                     "caption": "me tryna remember"}, tmp_path)
    assert "placeholder" in msg
    assert _dur(tmp_path / "switch_cut.draft.mp4") == pytest.approx(1.8, abs=0.1)
    tl = json.loads((tmp_path / "switch_cut.json").read_text())
    assert tl["text"][0]["y"] * 1920 < 700  # caption band above the footage window


def test_list_loop_static_never_reaches_the_drop(tmp_path, song):
    from wonhee import formats
    from wonhee.analyze.beats import analyze_beats
    items = [f"model {i}" for i in range(6)]
    formats.run("list_loop", {"sound": str(song), "items": items}, tmp_path)
    tl = json.loads((tmp_path / "list_loop.json").read_text())
    assert [t["text"] for t in tl["text"]] == items
    assert all(s[1] <= 4.05 for s in tl["audio"][0]["slices"])  # every slice ends before the gap at 4.0
    assert not analyze_beats(tmp_path / "list_loop.draft.mp4").inner_gaps  # the loop never plays the gap


def test_list_loop_payoff_lands_on_the_drop(tmp_path, song, tiny_video):
    from wonhee import formats
    formats.run("list_loop", {"sound": str(song), "items": ["a", "b", "c", "X"], "variant": "payoff",
                              "payoff": str(tiny_video), "after_drop": 2.0}, tmp_path)
    tl = json.loads((tmp_path / "list_loop.json").read_text())
    drop = tl["_measured"]["drop"]
    start = tl["audio"][0]["in"]
    pay = [v for v in tl["video"] if v["src"] == str(tiny_video)][0]
    assert pay["at"] == pytest.approx(drop - start, abs=0.02)
    assert tl["text"][-1]["text"] == "X"


def test_make_service_lists_and_describes():
    from wonhee import service
    assert "switch_cut" in service.make("list") and "list_loop" in service.make("list")
    assert "Joke shape" in service.make("switch_cut")


def test_timeline_text_scale_and_band_centre(tiny_video, tmp_path):
    """A pinched caption is smaller; cy centres the block on a band line; the log says how it wrapped."""
    spec = {"duration": 0.5, "video": [{"src": str(tiny_video), "at": 0, "until": 0.5}],
            "text": [{"text": "POV: designing database\nfor app with 2 users", "cy": 0.5},
                     {"text": "POV: designing database\nfor app with 2 users", "cy": 0.5, "scale": 0.78}]}
    r = edl.render(spec, tmp_path / "t.mp4", draft=True)
    big, small = r["text"]
    assert len(big["lines"]) == 3 and len(small["lines"]) == 2   # default size wraps the long first line
    for t in (big, small):
        x, y, w, h = t["box"]
        assert abs(y + h / 2 - 960) <= 4


def test_make_timeline_renders_a_raw_spec(tiny_video, tmp_path):
    from wonhee import service
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"duration": 0.5, "video": [{"src": str(tiny_video), "at": 0, "until": 0.5}]}))
    msg = service.make("timeline", p, out_dir=tmp_path / "o")
    assert "timeline.draft.mp4" in msg and (tmp_path / "o" / "timeline.draft.mp4").exists()


def test_timeline_master_loudness(tmp_path):
    noise = tmp_path / "n.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=3:a=0.1:c=pink", str(noise)],
                   check=True)
    spec = {"duration": 3.0, "loudness": {"lufs": -10, "tp": -1}, "audio": [{"src": str(noise), "at": 0}]}
    r = edl.render(spec, tmp_path / "l.mp4", draft=True)
    lo = r["loudness"]
    assert lo["before"] < -25 and lo["after"] > lo["before"] + 15 and lo["true_peak"] <= -0.95


def test_audio_track_without_sound_names_the_file(tmp_path):
    silent = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", str(silent)],
                   check=True)
    with pytest.raises(ValueError, match="no audio stream"):
        edl.render({"duration": 1.0, "audio": [{"src": str(silent)}]}, tmp_path / "o.mp4")


def test_plan_resolves_without_rendering(tiny_video, tmp_path):
    r = edl.render({"duration": 0.5, "video": [{"src": str(tiny_video), "at": 0, "until": 0.5}]},
                   tmp_path / "p.mp4", plan=True)
    assert "filter_complex" in r["ffmpeg"] and not (tmp_path / "p.mp4").exists()
