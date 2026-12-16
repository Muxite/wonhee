"""Beat grid (wonhee/analyze/beatgrid.py): tempo, phase and factor on synthetic drums, the cut check, and the beats
spec's "beat": "auto"."""
import json
import subprocess

import numpy as np
import pytest

from wonhee.analyze import beatgrid as bg
from wonhee.edit import beats

SR = bg.SR


def drums(bpm, t0, dur=24.0, hats=True, half_time=False, noise=0.02, seed=0):
    """Kick on every beat (or kick 1 / snare 3 when half_time), hats on the off-beats, white noise under it."""
    r = np.random.default_rng(seed)
    y = np.zeros(int(dur * SR))
    T = 60 / bpm
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
    snare = r.normal(size=len(t)) * np.exp(-t * 25) * 0.6 + np.sin(2 * np.pi * 200 * t) * np.exp(-t * 20) * 0.5
    hat = np.diff(r.normal(size=int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / SR * 150), prepend=0)
    for i, b in enumerate(np.arange(t0, dur - 0.3, T)):
        s = int(b * SR)
        hit = (kick if i % 4 == 0 else snare if i % 4 == 2 else None) if half_time else kick * (1 if i % 4 == 0 else .7)
        if hit is not None:
            y[s:s + len(hit)] += hit
        if hats:
            o = int((b + T / 2) * SR)
            y[o:o + len(hat)] += 0.5 * hat
    return y + noise * r.normal(size=len(y))


@pytest.mark.parametrize("bpm,t0", [(128, 0.30), (70, 0.12), (174, 0.05), (95, 0.40), (65, 0.07)])
def test_tempo_and_phase(bpm, t0):
    g = bg.measure(None, y=drums(bpm, t0)).grid
    assert g.bpm == pytest.approx(bpm, abs=0.2)
    assert g.t0 == pytest.approx(t0, abs=0.006)   # within a sixth of a frame at 30 fps
    assert g.match > 0.9 and g.first_beat_hits


def test_offbeat_hats_do_not_double_the_tempo():
    r = bg.measure(None, y=drums(100, 0.2))
    assert r.grid.bpm == pytest.approx(100, abs=0.2)
    two = next(c for c in r.candidates if c.factor == 2.0 and c is not r.grid)
    assert two.score < r.grid.score


def test_half_time_groove_and_hit_kinds():
    r = bg.measure(None, y=drums(90, 0.1, half_time=True, hats=False))
    assert 60 / r.grid.period in (pytest.approx(90, abs=0.3), pytest.approx(45, abs=0.2))
    kinds = {h.kind for h in r.hits}
    assert {"kick", "snare"} <= kinds
    assert 1 <= len(r.slams) <= bg.MAX_SLAMS
    assert all(h.kind == "kick" for h in r.slams)


def test_no_pulse_warns():
    r = np.random.default_rng(1)
    y = 0.02 * r.normal(size=20 * SR)
    for t in r.uniform(0.2, 19.5, 30):   # hits at random times
        s = int(t * SR)
        y[s:s + 2000] += r.normal(size=2000) * np.exp(-np.arange(2000) / 300)
    res = bg.measure(None, y=y)
    assert res.warnings


def test_too_short():
    with pytest.raises(ValueError):
        bg.measure(None, y=np.zeros(2 * SR))


def test_cut_errors():
    r = bg.measure(None, y=drums(120, 0.0))
    assert r.grid.first_beat_hits and abs(r.grid.t0) < 0.006     # a kick at 0 s is found
    rows = bg.cut_errors(r, [1.0, 1.25, 2.12], fps=30)
    assert rows[0]["on_beat"] and abs(rows[0]["grid_err_frames"]) < 0.5
    assert rows[1]["beat"] == 2.5 and rows[1]["on_beat"]          # half beats count
    assert not rows[2]["on_beat"] and rows[2]["grid_err_frames"] == pytest.approx(3.6, abs=0.3)


def _wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", str(path)],
                   input=pcm, check=True)


def test_beats_spec_auto(tmp_path):
    _wav(tmp_path / "bed.wav", drums(120, 0.0, dur=10))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=3:r=30",
                    str(tmp_path / "a.mp4")], check=True)
    spec = {"size": [144, 256], "fps": 30, "beat": "auto", "audio": {"src": "bed.wav", "in": 0.0},
            "shots": [{"src": "a.mp4", "beats": 2}, {"src": "a.mp4", "in": 0.5, "beats": 1.5}]}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    sp = beats.load(p)
    with pytest.raises(beats.BeatsError):
        beats.plan(sp)                       # auto must be resolved first
    grid = beats.measure_grid(sp)
    assert sp["beat"] == pytest.approx(0.5, abs=0.002)
    spans = beats.plan(sp)
    assert spans[1][0] == 30                 # 2 beats at 120 BPM = 1 s = frame 30
    rep = beats.grid_report(grid, spans, 30)
    assert rep["on_beat"][0]["on_beat"] and rep["grid"]["bpm"] == pytest.approx(120, abs=0.3)


def test_beats_spec_bad_beat(tmp_path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=1:r=30",
                    str(tmp_path / "a.mp4")], check=True)
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({"beat": "auto", "shots": [{"src": "a.mp4", "beats": 1}]}))
    with pytest.raises(beats.BeatsError, match="give audio"):
        beats.load(p)
