"""Beat map on synthetic audio: a known tempo, a pre-drop gap and a louder drop must come back where they were put."""
import numpy as np
import pytest

from wonhee.analyze.beats import SR, analyze_beats, strip_png


def _track(bpm=120.0, dur=9.0, gap=(4.0, 4.5), seed=0):
    """Kick + hat on every beat, quiet build before the gap, loud drop with a bass bed after it."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(dur * SR), np.float32)
    t = np.arange(int(0.12 * SR)) / SR
    kick = (np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)).astype(np.float32)
    hat = (rng.standard_normal(int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / 200)).astype(np.float32)
    period = 60 / bpm
    for b in np.arange(0.25, dur, period):
        if gap[0] - 0.05 <= b < gap[1]:
            continue
        gain = 0.25 if b < gap[0] else 0.9
        i = int(b * SR)
        y[i:i + kick.size] += gain * kick[: y.size - i]
        y[i:i + hat.size] += 0.3 * gain * hat[: y.size - i]
    a = int(gap[1] * SR)
    tt = np.arange(y.size - a) / SR
    y[a:] += 0.25 * np.sin(2 * np.pi * 55 * tt).astype(np.float32)  # the drop's bass bed
    return y + 1e-4 * rng.standard_normal(y.size).astype(np.float32)


def test_tempo_gap_and_drop():
    bm = analyze_beats(y=_track())
    assert bm.bpm == pytest.approx(120, abs=3)
    assert bm.period == pytest.approx(0.5, abs=0.02)
    assert any(a <= 4.1 and b >= 4.4 for a, b in bm.gaps), bm.gaps
    assert any(abs(t - 4.5) <= 0.1 for t, _ in bm.drops), bm.drops
    assert bm.snap(2.27) == pytest.approx(2.25, abs=0.05)


def test_bpm_hint_fixes_tempo():
    bm = analyze_beats(y=_track(bpm=130), bpm_hint=130)
    assert bm.bpm == pytest.approx(130, abs=0.5)


def test_window_and_trailing_silence_trimmed():
    y = np.concatenate([_track(dur=8.0), np.zeros(int(2.5 * SR), np.float32)])
    bm = analyze_beats(y=y)
    assert bm.body[1] == pytest.approx(8.0, abs=0.2)
    assert max(bm.beats) < 8.1


def test_strip_png(tmp_path):
    y = _track()
    out = strip_png(analyze_beats(y=y), y, tmp_path / "s.png")
    from PIL import Image
    assert Image.open(out).size == (1800, 360)


def test_main_drop_is_the_first_strong_one_not_the_loudest():
    from wonhee.analyze.beats import BeatMap
    bm = BeatMap(duration=12, bpm=130, drops=[(9.24, 1.98), (9.06, 1.37), (4.66, 1.2), (2.0, 0.4)])
    assert bm.main_drop == 4.66 and bm.strong_drops == [4.66, 9.06, 9.24]   # 2.0 is under half the best


def test_trndsttr_like_two_drops_resolve_to_the_first(tmp_path):
    y1 = _track(dur=9.0, gap=(4.0, 4.5))
    y2 = _track(dur=6.0, gap=(2.5, 3.0), seed=1) * 1.6           # a later, louder second drop at 9 + 3.0 = 12.0
    bm = analyze_beats(y=np.concatenate([y1, y2]))
    assert bm.main_drop == pytest.approx(4.5, abs=0.12), bm.drops
