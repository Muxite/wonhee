"""Sync engine (wonhee/analyze/sync.py): claps, GCC-PHAT, drift, on synthetic rooms with known offsets."""
import numpy as np
import pytest

from wonhee.analyze import sync

SR = sync.SR


def talk(seconds: float, seed: int) -> np.ndarray:
    """Speech-like noise: low-passed noise under a 4 Hz syllable envelope with pauses."""
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = sosfilt(butter(4, 2500, "lowpass", fs=SR, output="sos"), rng.standard_normal(n))
    t = np.arange(n) / SR
    env = np.clip(np.sin(2 * np.pi * 4.1 * t + rng.uniform(0, 6)), 0, None) ** 2
    env *= (np.sin(2 * np.pi * 0.23 * t) > -0.5)
    return (0.2 * x * env + 0.002 * rng.standard_normal(n)).astype(np.float32)


def clap(x: np.ndarray, t: float, amp: float = 0.9, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    i = int(t * SR)
    k = int(0.06 * SR)
    burst = rng.standard_normal(k) * np.exp(-np.arange(k) / (0.008 * SR)) * amp
    x[i:i + k] += burst[: len(x) - i]


def room(seconds=60.0, claps=(2.0, 2.9, 3.85), end=None, seed=1):
    x = talk(seconds, seed)
    for j, t in enumerate(claps):
        clap(x, t, seed=j)
    for j, t in enumerate(end or ()):
        clap(x, t, seed=10 + j)
    return x


def device(src: np.ndarray, lead: float, rate: float = 1.0, noise: float = 0.01, seed: int = 5) -> np.ndarray:
    """What another device hears: started `lead` s earlier (its clock = src clock + lead), clock rate `rate`,
    coloured by a different mic and its own noise floor."""
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(seed)
    n_out = int((len(src) / SR * rate + lead) * SR)
    t_dev = np.arange(n_out) / SR
    t_src = (t_dev - lead) / rate
    y = np.interp(t_src, np.arange(len(src)) / SR, src, left=0, right=0)
    y = sosfilt(butter(2, [200, 6000], "bandpass", fs=SR, output="sos"), y) * 0.6
    return (y + noise * rng.standard_normal(n_out)).astype(np.float32)


def test_onsets_find_the_three_claps():
    x = room()
    c = sync.find_claps(x)
    assert c["start"] is not None
    assert c["start"].times == pytest.approx((2.0, 2.9, 3.85), abs=0.01)


def test_talk_alone_has_no_clap_triplet():
    assert sync.find_claps(talk(40, 3))["start"] is None


@pytest.mark.parametrize("lead", [0.0, 1.234567, 7.5, 23.0417])
def test_offset_within_a_millisecond(lead):
    ref = room()
    dev = device(ref, lead)
    r = sync.sync_pair(ref, dev)
    assert r.method == "clap+gcc"
    assert r.offset == pytest.approx(lead, abs=0.001)
    assert r.confidence >= 0.75


def test_device_started_after_the_reference():
    ref = room(claps=(12.0, 12.95, 13.9))
    dev = device(ref, 0)[int(5.3 * SR):]  # device started 5.3 s late: its t=0 is ref t=5.3
    r = sync.sync_pair(ref, dev)
    assert r.offset == pytest.approx(-5.3, abs=0.001)


def test_no_clap_falls_back_to_whole_track():
    ref = talk(60, 7)
    dev = device(ref, 3.21)
    r = sync.sync_pair(ref, dev)
    assert r.method == "gcc-whole"
    assert r.offset == pytest.approx(3.21, abs=0.002)
    assert any("no 3-clap" in n for n in r.notes)


def test_drift_from_end_clap():
    ref = room(seconds=300, end=(290.0, 290.9, 291.8))
    rate = 1.00015  # 150 ppm, a cheap recorder: 44 ms over five minutes, more than a frame
    dev = device(ref, 2.0, rate=rate)
    r = sync.sync_pair(ref, dev)
    assert r.end_method == "end-clap"
    assert r.rate == pytest.approx(rate, abs=2e-5)
    for t in (5.0, 150.0, 295.0):
        assert r.dev_time(t) == pytest.approx(2.0 + rate * t, abs=0.002)


def test_drift_from_window_without_end_clap():
    ref = room(seconds=300)
    rate = 0.99985
    dev = device(ref, 1.0, rate=rate)
    r = sync.sync_pair(ref, dev)
    assert r.end_method == "gcc-window"
    assert r.dev_time(280.0) == pytest.approx(1.0 + rate * 280.0, abs=0.003)
