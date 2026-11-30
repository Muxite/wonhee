"""Atlas: cuts against the local median, still/busy spans, caching by content, and the service summary."""
import subprocess

import numpy as np

from wonhee.analyze import atlas as at


def test_cut_is_a_spike_over_its_neighbourhood_not_a_fixed_level():
    shaky = np.full(60, 0.06)                     # a handheld take: busy but no cuts
    shaky[30] = 0.5                               # one hard cut
    assert at.cuts(shaky) == [3.1]
    dark = np.full(60, 0.003); dark[20] = 0.12    # a dark clip still shows its cut
    assert at.cuts(dark) == [2.1]


def test_spans_find_still_and_busy():
    m = np.r_[np.full(30, 0.2), np.full(30, 0.01), np.full(30, 0.5)]
    still, busy = at.spans(m, 10.0)
    assert 3.0 <= still[0] <= 4.5 and busy[0] >= 6.0


def _two_shots(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x568:r=30:d=2",
                    "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=2", "-f", "lavfi", "-i", "sine=f=220:d=4",
                    "-filter_complex", "[0][1]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True)
    return path


def test_measure_and_cache(tmp_path):
    v = _two_shots(tmp_path / "s.mp4")
    a, hit = at.cached(v, tmp_path / "cache")
    assert not hit and a["video"]["cuts"] and abs(a["video"]["cuts"][0] - 2.0) < 0.2
    assert a["audio"] is not None and a["video"]["end_vs_start"] > 0.05
    _, hit2 = at.cached(v, tmp_path / "cache")
    assert hit2


def test_atlas_service_writes_json(tmp_path):
    from wonhee import service
    v = _two_shots(tmp_path / "t.mp4")
    msg = service.atlas(v, cache_dir=tmp_path / "c")
    assert "1 cut(s) at 2" in msg and (tmp_path / "t.atlas.json").exists()
