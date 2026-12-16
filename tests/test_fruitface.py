"""fruitface engine: smoothing matches the reference filter, object tracking recovers a known motion, masks and
placements land where the params say. No MediaPipe needed (face tracks are synthetic)."""
import random

import cv2
import numpy as np
import pytest

from wonhee.edit import fruitface as ff
from tests import oneeuro_ref


def test_one_euro_matches_reference():
    random.seed(0)
    xs = [random.gauss(0, 1) + i * 0.05 for i in range(200)]
    ref = oneeuro_ref.smooth_series(xs, 30, min_cutoff=0.7, beta=0.3)
    got = ff.one_euro(np.array(xs), 30, min_cutoff=0.7, beta=0.3)
    assert np.allclose(got, ref, atol=1e-9)


def test_one_euro_gap_matches_reference():
    xs = [0.0, 1.0, None, None, 3.0, 2.5, 2.0]
    ref = oneeuro_ref.smooth_series(xs, 10, beta=0.1)
    valid = np.array([x is not None for x in xs])
    got = ff.one_euro(np.array([x or 0.0 for x in xs]), 10, beta=0.1, valid=valid)
    assert np.allclose(got[valid], [r for r in ref if r is not None], atol=1e-9)


def test_zero_phase_has_no_lag():
    t = np.arange(120) / 30
    x = np.sin(2 * np.pi * 0.5 * t)
    fwd = ff.one_euro(x, 30, min_cutoff=0.5)
    zp = ff.zero_phase(x, 30, min_cutoff=0.5)
    lag = lambda y: np.argmax(np.correlate(y - y.mean(), x - x.mean(), "full")) - (len(x) - 1)
    assert lag(fwd) > 0 and abs(lag(zp)) <= 1


def _textured(h=360, w=240, seed=1):
    rng = np.random.default_rng(seed)
    im = (rng.random((h // 6, w // 6, 3)) * 255).astype(np.uint8)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)


def test_object_track_recovers_shift():
    base = _textured()
    objs = []
    for t in range(20):
        M = np.float32([[1, 0, t * 1.5], [0, 1, t * 0.5]])
        objs.append(cv2.warpAffine(base, M, (240, 360), borderMode=cv2.BORDER_REFLECT))
    box = (60, 80, 180, 280)
    mask = np.zeros((360, 240), np.float32)
    mask[80:280, 60:180] = 1
    ot = ff.object_track(objs, 0, box, 30, mask_ref=mask, work=1.0)
    c = cv2.perspectiveTransform(np.float32([[[120, 180]]]), ot.H[19])[0, 0]
    assert np.allclose(c, [120 + 28.5, 180 + 9.5], atol=1.5)
    assert ot.method.count("hold") == 0
    assert ot.jump.max() < 3


def test_placements_put_eyes_on_anchors():
    canon = np.zeros((478, 2))
    for idx, cx in ((ff.EYE_R, 100.0), (ff.EYE_L, 200.0)):
        canon[idx] = [cx, 150.0]
    canon[ff.LIPS] = [150.0, 260.0]
    p = ff.Params(eye_y=0.40, eye_gap=0.40, mouth_y=0.66, dx=0.0, dy=0.0)
    box = (0, 0, 500, 500)
    P = ff.placements(canon, box, p)
    er = P["eye_r"] @ [100, 150, 1]
    el = P["eye_l"] @ [200, 150, 1]
    mo = P["mouth"] @ [150, 260, 1]
    assert np.allclose(er[:2], [250 - 100, 200], atol=1e-6)
    assert np.allclose(el[:2], [250 + 100, 200], atol=1e-6)
    assert np.allclose(mo[:2], [250, 330], atol=1e-6)


def test_ellipse_mask_is_soft_and_inside():
    m = ff._ellipse_mask((200, 200), np.eye(3), (100, 100), (40, 20), 0.25)
    assert m[100, 100] > 0.95
    assert m[100, 150] < 0.05 and m[140, 100] < 0.05
    assert 0.05 < m[100, 135] < 0.95  # a soft edge, not a cut


def test_face_to_canonical_removes_head_drift():
    rng = np.random.default_rng(0)
    base = rng.random((478, 2)) * 400
    T = 10
    pts = np.array([base + [t * 3.0, -t * 2.0] for t in range(T)])
    ft = ff.FaceTrack(pts, np.ones(T, bool), np.zeros(T), np.zeros(T), 30.0, (400, 400))
    S, err, canon = ff.face_to_canonical(ft)
    for t in (0, 5, 9):
        q = cv2.transform(pts[t, ff.RIGID][None].astype(np.float32), S[t, :2])[0]
        assert np.abs(q - canon[ff.RIGID]).max() < 2.5


@pytest.mark.parametrize("ok", [False])
def test_face_to_canonical_needs_a_face(ok):
    ft = ff.FaceTrack(np.full((3, 478, 2), np.nan), np.zeros(3, bool), np.zeros(3), np.zeros(3), 30.0, (10, 10))
    with pytest.raises(ValueError):
        ff.face_to_canonical(ft)


def test_sequence_pingpong():
    assert ff._sequence(5, 3, False) == [0, 1, 2]
    assert ff._sequence(3, 5, False) is None
    assert ff._sequence(3, 7, True) == [0, 1, 2, 1, 0, 1, 2]


def test_jpeg_frames_view():
    fr = ff.JpegFrames(iter([np.full((8, 8, 3), v, np.uint8) for v in (10, 200)]))
    v = fr.view([1, 0, 1])
    assert len(v) == 3 and abs(int(v[0][0, 0, 0]) - 200) <= 2 and abs(int(v[1][0, 0, 0]) - 10) <= 2


def test_wrap_maps_squeeze_toward_edges():
    p = ff.Params(wrap="cylinder", wrap_r=0.5)
    mx, my = ff._wrap_maps((0, 0, 200, 100), p, (100, 200))
    assert abs(mx[50, 100] - 100) < 1e-3 and np.allclose(my[:, 0], np.arange(100))
    # near the edge one screen pixel spans more of the flat surface than at the centre
    assert (mx[50, 195] - mx[50, 194]) > 2 * (mx[50, 101] - mx[50, 100])
    assert ff._wrap_maps((0, 0, 200, 100), ff.Params(wrap="flat"), (100, 200)) is None
    with pytest.raises(ValueError):
        ff._wrap_maps((0, 0, 200, 100), ff.Params(wrap="cone"), (100, 200))


def test_yaw_sign_and_frontal():
    pts = np.zeros((2, 478, 2))
    pts[:, 33, 0], pts[:, 263, 0] = 100, 300
    pts[0, 1, 0], pts[1, 1, 0] = 200, 280  # frontal, then nose swung toward one eye
    ft = ff.FaceTrack(pts, np.ones(2, bool), np.zeros(2), np.zeros(2), 30.0, (400, 400))
    y = ff.yaw(ft)
    assert abs(y[0]) < 1e-9 and y[1] > 0.7


def test_tint_target_light_ignores_dark_print():
    paper, ink = [240.0, 128.0, 130.0], [30.0, 128.0, 128.0]
    lab = np.array([paper] * 55 + [ink] * 45, np.float32)
    assert ff.tint_target(lab, "light")[0] == 240.0
    mostly_ink = np.array([paper] * 30 + [ink] * 70, np.float32)
    assert ff.tint_target(mostly_ink, "median")[0] == 30.0
    assert ff.tint_target(mostly_ink, "light")[0] == 240.0
    with pytest.raises(ValueError):
        ff.tint_target(lab, "mean")


def test_motion_kernel_streak():
    assert ff.motion_kernel(0.5, 0.5) is None
    k = ff.motion_kernel(8.0, 0.0)
    assert abs(k.sum() - 1) < 1e-6 and k.shape == (9, 9)
    assert (k[4] > 0).sum() == 9 and k.sum(axis=1)[4] == pytest.approx(1.0)
    kd = ff.motion_kernel(0.0, -6.0)
    assert (kd[:, 3] > 0).sum() == 7


def _ffmpeg_has(filt: str) -> bool:
    import subprocess
    r = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return f" {filt} " in r.stdout


@pytest.mark.skipif(not _ffmpeg_has("rubberband"), reason="ffmpeg built without librubberband")
def test_voice_filter_raises_pitch_keeps_timing_and_peak(tmp_path):
    import subprocess
    import wave
    sr = 48000
    t = np.arange(int(1.5 * sr)) / sr
    y = np.where(t >= 0.5, 0.98 * np.sin(2 * np.pi * 220 * t), 0.0)  # silence, then a loud 220 Hz note at 0.5 s
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((y * 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ff.voice_filter(12), str(dst)], check=True)
    with wave.open(str(dst)) as w:
        z = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32767
    assert abs(len(z) - len(y)) < sr * 0.02                     # same length: timing kept
    onset = np.argmax(np.abs(z) > 0.1) / sr
    assert abs(onset - 0.5) < 0.03                              # the note still starts at 0.5 s (lip sync)
    seg = z[int(0.8 * sr):int(1.3 * sr)]
    f = np.fft.rfftfreq(len(seg), 1 / sr)[np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg)))))]
    assert abs(f - 440) < 13      # +12 semitones = one octave up (rubberband lands a pure sine ~1.4% flat: 434 Hz)
    assert np.abs(z).max() <= 0.90                              # held under -1 dBFS


@pytest.mark.skipif(not _ffmpeg_has("rubberband"), reason="ffmpeg built without librubberband")
def test_voice_filter_lufs_lifts_a_quiet_voice(tmp_path):
    import subprocess
    src, dst = tmp_path / "q.wav", tmp_path / "l.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=180:d=3:sample_rate=48000",
                    "-af", "volume=-36dB", str(src)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ff.voice_filter(10, lufs=-16), str(dst)],
                   check=True)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(dst), "-af", "ebur128=peak=true", "-f",
                        "null", "-"], capture_output=True, text=True).stderr
    i = float(r.rsplit("I:", 1)[1].split("LUFS")[0])
    peak = float(r.rsplit("Peak:", 1)[1].split("dBFS")[0])
    assert -19 < i < -13 and peak <= -0.9


def test_voice_filter_args():
    assert ff.voice_filter(0) is None
    lo = ff.voice_filter(0, lufs=-16)
    assert "loudnorm=I=-16" in lo and "rubberband" not in lo
    with pytest.raises(ValueError):
        ff.voice_filter(9, lufs=0)
    assert "formant=shifted" in ff.voice_filter(9, "shifted")
    with pytest.raises(ValueError):
        ff.voice_filter(9, "helium")
    with pytest.raises(ValueError):
        ff.voice_filter(40)
