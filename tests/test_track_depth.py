"""track (SAM 2.1 video) and depth (Depth Anything V2 Small): service plumbing without a GPU, real models under -m gpu."""
import cv2
import numpy as np
import pytest

from wonhee import service


def test_depth_writes_map_and_lens_blur(settings, tmp_path, monkeypatch):
    from wonhee.analyze import depth as dp
    img = np.full((60, 80, 3), 128, np.uint8)
    img[:, :40] = 30
    src = tmp_path / "p.jpg"
    cv2.imwrite(str(src), img)
    monkeypatch.setattr(service, "_gpu_lock", lambda what: None)
    monkeypatch.setattr(dp, "depth", lambda im: np.tile(np.linspace(0, 1, im.shape[1], dtype=np.float32),
                                                       (im.shape[0], 1)))
    text = service.depth(settings, src, blur=1.0)
    d = cv2.imread(str(tmp_path / "p.depth.png"), cv2.IMREAD_UNCHANGED)
    assert d.dtype == np.uint16 and d.shape == (60, 80) and d[0, -1] > d[0, 0]
    assert (tmp_path / "p.lens.jpg").is_file() and "lens blur" in text


def test_lens_blur_keeps_the_focus_plane_sharp():
    from wonhee.analyze.depth import lens_blur
    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (100, 200, 3), np.uint8)
    d = np.zeros((100, 200), np.float32)
    d[:, :100] = 1.0  # left near (in focus), right far
    out = lens_blur(im, d, focus=1.0, strength=2.0)
    assert np.array_equal(out[:, :90], im[:, :90])  # untouched where depth == focus
    assert out[:, 120:].std() < im[:, 120:].std() * 0.7  # far side blurred


def test_track_needs_a_target(settings, tiny_video):
    with pytest.raises(ValueError):
        service.track(settings, tiny_video)


@pytest.mark.gpu
def test_track_follows_a_box_on_the_gpu(settings, tiny_video, tmp_path):
    from wonhee.edit.track import track
    r = track(tiny_video, tmp_path / "t", box=[60, 100, 260, 460], dur=1.0)
    assert r.frames >= 25 and r.mask_video.is_file()


@pytest.mark.gpu
def test_depth_runs_on_the_gpu():
    from wonhee.analyze.depth import depth
    im = np.zeros((240, 320, 3), np.uint8)
    im[120:] = 200
    d = depth(im)
    assert d.shape == (240, 320) and 0 <= d.min() <= d.max() <= 1
