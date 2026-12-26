"""Tests for wonhee/analyze/moments.py (good moments in a folder of raw footage).

Real ffmpeg and the (small, checked-out-once) YuNet face model run in every test here; CLIP is faked
(`fake_clip`, in the style of `tests/test_shots.py`'s `fake_embed`) so the tests stay fast and need no network."""
import json

import numpy as np
import pytest

from wonhee.analyze import footage, moments

MODELS = footage.Path(__file__).resolve().parents[1] / "data" / "models"


@pytest.fixture
def fake_clip(monkeypatch):
    """Image vector = normalised mean RGB (so motion/content differences are visible, same 3-D space `_series`
    below uses); text vector = a fixed RGB-ish basis cycled per label index, so the two sides line up in shape
    without a real CLIP model."""

    class Fake:
        def images(self, ims):
            v = np.stack([np.asarray(im, np.float32).reshape(-1, 3).mean(0) + 1e-3 for im in ims])
            return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)

        def text(self, labels):
            basis = np.eye(3, dtype=np.float32)
            v = np.stack([basis[i % 3] for i in range(len(labels))])
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    monkeypatch.setattr(moments, "_Clip", Fake)
    return Fake()


# --- read_labels -----------------------------------------------------------------------------------------------

def test_read_labels_default_has_at_least_two():
    labels = moments.read_labels(None)
    assert len(labels) >= 2
    assert all(isinstance(w, float) for _, w in labels)


def test_read_labels_text_file_with_weights(tmp_path):
    f = tmp_path / "labels.txt"
    f.write_text("a dog | 1\na cat\n# a comment\n\n")
    assert moments.read_labels(f) == [("a dog", 1.0), ("a cat", 0.0)]


def test_read_labels_json_list_of_strings_and_pairs(tmp_path):
    f = tmp_path / "labels.json"
    f.write_text(json.dumps(["a dog", ["a cat", -1]]))
    assert moments.read_labels(f) == [("a dog", 0.0), ("a cat", -1.0)]


def test_read_labels_rejects_a_single_label(tmp_path):
    f = tmp_path / "labels.txt"
    f.write_text("only one\n")
    with pytest.raises(ValueError, match="at least two"):
        moments.read_labels(f)


# --- plan_samples / keyframe_times -----------------------------------------------------------------------------

def test_plan_samples_short_clip_decodes_full_at_fps():
    flags, times, rate = moments.plan_samples(footage.Path("x.mp4"), moments.SHORT - 1)
    assert flags == [] and times is None and rate == moments.FPS


def test_plan_samples_long_clip_with_dense_keyframes_uses_them(monkeypatch):
    dur = 100.0
    monkeypatch.setattr(moments, "keyframe_times", lambda p: [float(i) for i in range(60)])
    flags, times, rate = moments.plan_samples(footage.Path("x.mp4"), dur)
    assert flags == ["-skip_frame", "nokey"] and times == [float(i) for i in range(60)] and rate == 0.0


def test_plan_samples_long_clip_with_sparse_keyframes_falls_back_to_1fps(monkeypatch):
    dur = 100.0
    monkeypatch.setattr(moments, "keyframe_times", lambda p: [0.0, 50.0])  # far fewer than dur/2
    flags, times, rate = moments.plan_samples(footage.Path("x.mp4"), dur)
    assert flags == [] and times is None and rate == 1.0


# --- scoring on synthetic series (no decode) -------------------------------------------------------------------

def _series(n, dur, motion=None, fsize=None, jump=None, label_boost=None):
    """A minimal series dict, as `_measure` + `audio_series` would produce, for `n` samples over `dur` seconds.
    The CLIP vector is constant (no picture-step noise) unless `label_boost` names a sample to turn toward label 0,
    so a test can isolate the one signal it is checking."""
    vec = np.tile(np.eye(8, dtype=np.float32)[1], (n, 1))
    if label_boost is not None:
        vec[label_boost] = np.eye(8, dtype=np.float32)[0]
    return {
        "t": np.linspace(0, dur, n, endpoint=False, dtype=np.float64),
        "motion": np.zeros(n, np.float32) if motion is None else np.asarray(motion, np.float32),
        "change": np.zeros(n, np.float32),
        "nface": np.zeros(n, np.int8),
        "fsize": np.zeros(n, np.float32) if fsize is None else np.asarray(fsize, np.float32),
        "fx": np.full(n, 0.5, np.float32), "fy": np.full(n, 0.5, np.float32),
        "fscore": np.zeros(n, np.float32), "pose": np.zeros((n, 4), np.float32),
        "vec": vec, "jump": np.zeros(0, np.float32) if jump is None else np.asarray(jump, np.float32),
        "dur": dur,
    }


def test_rank_picks_the_motion_spike_over_a_flat_stretch():
    n = 40
    motion = np.full(n, 1.0)
    motion[20] = 50.0  # one clear spike
    s = _series(n, dur=10.0, motion=motion)
    labels = [("a thing", 0.0), ("another thing", 0.0)]
    text = np.eye(2, 8, dtype=np.float32)
    got = moments.rank({"clip.mp4": s}, labels, text, top=1)
    assert len(got) == 1
    m = got[0]
    assert m["src"] == "clip.mp4"
    assert m["in"] <= 20 / 4 <= m["out"]  # the spike sits inside the returned span
    assert m["why"]  # names at least one signal


def test_rank_keeps_picks_from_the_same_clip_at_least_gap_apart():
    n = 80
    motion = np.full(n, 1.0)
    motion[10], motion[12] = 50.0, 48.0  # two spikes closer than GAP
    s = _series(n, dur=20.0, motion=motion)
    labels = [("x", 0.0), ("y", 0.0)]
    text = np.eye(2, 8, dtype=np.float32)
    got = moments.rank({"clip.mp4": s}, labels, text, top=5, gap=4.0)
    stills = sorted(m["still"] for m in got)
    assert all(b - a >= 4.0 - 1e-6 for a, b in zip(stills, stills[1:]))


def test_rank_quotas_a_longer_busy_clip_without_starving_a_short_one():
    short = _series(20, dur=5.0, motion=np.full(20, 1.0))
    long_motion = np.full(200, 1.0)
    long_motion[::5] = 40.0  # busy throughout
    long = _series(200, dur=50.0, motion=long_motion)
    short["motion"][10] = 40.0
    labels = [("x", 0.0), ("y", 0.0)]
    text = np.eye(2, 8, dtype=np.float32)
    got = moments.rank({"short.mp4": short, "long.mp4": long}, labels, text, top=10)
    assert any(m["src"] == "short.mp4" for m in got)  # the one clear moment in the short clip still gets in


def test_rank_empty_series_returns_empty_list():
    assert moments.rank({}, [("x", 0.0), ("y", 0.0)], np.eye(2, 8, dtype=np.float32), top=5) == []


def test_table_has_one_row_per_moment():
    rows = moments.table([{"src": "a.mp4", "in": 0.0, "out": 1.0, "still": 0.5, "energy": 3, "why": "big motion"}])
    assert rows.count("\n") == 3  # header, separator, one data row, trailing newline


# --- end to end on a real (tiny, synthetic) clip ----------------------------------------------------------------

def test_extract_and_find_on_tiny_video(tmp_path, tiny_video, fake_clip):
    out, src = tmp_path / "out", tmp_path / "src" / tiny_video.name  # own folder: other tests write next to tiny_video
    src.parent.mkdir()
    src.write_bytes(tiny_video.read_bytes())
    res = moments.find(src.parent, out, MODELS, top=3, progress=lambda m: None)
    assert res["out"] == out
    assert 1 <= len(res["moments"]) <= 3
    for m in res["moments"]:
        assert m["src"] == str(src)
        assert 0 <= m["in"] < m["out"]
        assert 1 <= m["energy"] <= 5
    data = json.loads((out / "moments.json").read_text())
    assert data["moments"] == res["moments"]
    assert json.loads((out / "shots.json").read_text()) == [
        {"src": m["src"], "in": m["in"], "out": m["out"]} for m in res["moments"]]
    assert (out / "moments.md").is_file()
    assert len(res["sheets"]) == 1 and res["sheets"][0].is_file()


def test_find_refuses_to_overwrite_a_nonempty_folder(tmp_path, tiny_video, fake_clip):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stray.txt").write_text("x")
    with pytest.raises(FileExistsError):
        moments.find(tiny_video.parent, out, MODELS, top=3)


def test_find_raises_on_a_folder_with_no_video(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no video"):
        moments.find(empty, tmp_path / "out", MODELS, top=3)


def test_contact_sheets_are_not_all_black(tmp_path, tiny_video, fake_clip):
    """Regression: scale+pad with force_original_aspect_ratio=decrease can round to a frame 1 px too big for the
    pad target on a portrait source, which ffmpeg then fails silently on (caught as `im is None`, filled black)."""
    import cv2
    out = tmp_path / "out"
    res = moments.find(tiny_video.parent, out, MODELS, top=2, progress=lambda m: None)
    sheet = cv2.imread(str(res["sheets"][0]))
    assert sheet is not None and sheet[20:, :, :].std() > 5  # below the caption band, real picture content
