"""Loop finder on synthetic takes."""
import numpy as np

from wonhee.analyze.loops import find_loop


def test_finds_the_window_whose_ends_match():
    fps, n = 10, 200
    t = np.arange(n) / fps
    # brightness drifts; frames at 5.0 s and 15.0 s are identical, nothing else 10 s apart is
    level = np.where(t < 5, 0.2, np.where(t < 15, 0.2 + 0.05 * (t - 5), 0.2 + 0.05 * (25 - t)))
    level[50:151] = np.r_[np.linspace(0.3, 0.8, 50), np.linspace(0.8, 0.3, 51)]
    frames = np.repeat(level[:, None, None], 8, 1).repeat(8, 2).astype(np.float32)
    frames[50] = frames[150] = 0.3
    lp = find_loop(frames, fps, 10.0, still_weight=0.0)
    assert abs(lp.start - 5.0) < 0.15 and lp.seam < 1e-3


def test_rejects_a_take_shorter_than_the_loop():
    import pytest
    with pytest.raises(ValueError):
        find_loop(np.zeros((20, 8, 8), np.float32), 10, 3.0)


def test_loop_service_on_a_real_file(tiny_video):
    from wonhee import service
    assert "loop " in service.loop(tiny_video, 0.5)
