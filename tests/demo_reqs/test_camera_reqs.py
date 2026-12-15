import math

import pytest

from wonhee.demo.camera import CameraPath, Focus, plan_camera

W, H = 1920, 1080


def inside(inner, outer, eps=1e-6):
    x, y, w, h = inner
    X, Y, Wo, Ho = outer
    return x >= X - eps and y >= Y - eps and x + w <= X + Wo + eps and y + h <= Y + Ho + eps


SCENES = [
    [Focus(3.0, (1500, 800, 200, 60)), Focus(6.5, (100, 120, 300, 40)), Focus(10.0, (900, 500, 120, 120))],
    [Focus(3.2, (40, 1000, 80, 40)), Focus(7.0, (1800, 40, 100, 30), zoom=2.0), Focus(11.0, (600, 300, 700, 400))],
    [Focus(4.0, (960, 540, 60, 30)), Focus(8.0, (1700, 980, 160, 70)), Focus(12.0, (200, 900, 40, 40), zoom=1.3)],
]
DUR = 15.0


def samples(cam, dur=DUR, fps=60):
    return [(i / fps, *cam.at(i / fps)) for i in range(int(dur * fps) + 1)]


def test_C1_start_and_static():
    cam = plan_camera([], size=(W, H), duration=5, min_zoom=1.2)
    for t in (0, 1, 4.99):
        assert cam.at(t) == pytest.approx((W / 2, H / 2, 1.2))
    cam = plan_camera([Focus(3.0, (100, 100, 50, 50))], size=(W, H), duration=6)
    assert cam.at(0) == pytest.approx((W / 2, H / 2, 1.0))


def test_C2_bounds_everywhere():
    for sc in SCENES:
        for mz in (1.0, 1.5):
            cam = plan_camera(sc, size=(W, H), duration=DUR, min_zoom=mz, max_zoom=3.0)
            for t, cx, cy, z in samples(cam):
                assert mz - 1e-9 <= z <= 3.0 + 1e-9
                assert inside(cam.view_rect(t), (0, 0, W, H)), t
                x, y, w, h = cam.view_rect(t)
                assert w == pytest.approx(W / z) and h == pytest.approx(H / z)
                assert x + w / 2 == pytest.approx(cx) and y + h / 2 == pytest.approx(cy)


def test_C3_framing_auto_zoom():
    f = Focus(3.0, (900, 500, 120, 60))
    cam = plan_camera([f], size=(W, H), duration=6, max_zoom=2.5, margin=0.15)
    pad = 0.15 * 120
    pw, ph = 120 + 2 * pad, 60 + 2 * pad
    want = min(2.5, W / pw, H / ph)
    cx, cy, z = cam.at(3.0)
    assert z == pytest.approx(want, rel=0.02)
    assert cx == pytest.approx(960, abs=0.02 * W) and cy == pytest.approx(530, abs=0.02 * H)


def test_C3_framing_given_zoom_and_clamp():
    cam = plan_camera([Focus(3.0, (1850, 1040, 40, 30), zoom=2.0)], size=(W, H), duration=6)
    cx, cy, z = cam.at(3.2)
    assert z == pytest.approx(2.0, rel=0.02)
    assert cx == pytest.approx(W - W / 4, abs=2) and cy == pytest.approx(H - H / 4, abs=2)
    cam = plan_camera([Focus(3.0, (900, 500, 40, 30), zoom=9.0)], size=(W, H), duration=6, max_zoom=2.5)
    assert cam.at(3.2)[2] == pytest.approx(2.5, rel=0.02)
    big = plan_camera([Focus(3.0, (100, 100, 1700, 900))], size=(W, H), duration=6)
    assert big.at(3.2)[2] == pytest.approx(1.0, abs=0.02)


def test_C4_coverage_and_hold():
    for sc in SCENES:
        cam = plan_camera(sc, size=(W, H), duration=DUR)
        for i, f in enumerate(sc):
            for t in (f.t, f.t + 0.5):
                assert inside(f.rect, cam.view_rect(t)), (f, t)
            # no move toward the next focus before f.t + 0.5
            a, b = cam.at(f.t), cam.at(f.t + 0.5)
            assert a == pytest.approx(b, abs=1e-6)


def test_C5_lead():
    for sc in SCENES:
        cam = plan_camera(sc, size=(W, H), duration=DUR, lead=0.4)
        for f in sc:
            a, b = cam.at(f.t - 0.2), cam.at(f.t)
            assert abs(a[0] - b[0]) <= 0.02 * W and abs(a[1] - b[1]) <= 0.02 * H and abs(a[2] - b[2]) <= 0.02 * b[2], f


def test_C6_caps_and_continuity():
    for sc in SCENES:
        for ps, zs in ((0.9, 1.5), (0.4, 0.5)):
            cam = plan_camera(sc, size=(W, H), duration=DUR, max_pan_speed=ps, max_zoom_speed=zs)
            S = samples(cam, fps=120)
            for (t0, x0, y0, z0), (t1, x1, y1, z1) in zip(S, S[1:]):
                dt = t1 - t0
                assert math.hypot(x1 - x0, y1 - y0) / dt <= ps * W * 1.05 + 1e-6, (t0, ps)
                assert abs(z1 - z0) / dt <= zs * 1.05 + 1e-9, (t0, zs)


def test_C6_eased_moves():
    for sc in SCENES:
        cam = plan_camera(sc, size=(W, H), duration=DUR)
        kf = cam.keyframes
        for (ta, *sa), (tb, *sb) in zip(kf, kf[1:]):
            if tb - ta < 0.05 or max(abs(p - q) for p, q in zip(sa, sb)) < 1e-6:
                continue
            n = 200
            ts = [ta + (tb - ta) * i / n for i in range(n + 1)]
            pts = [cam.at(t) for t in ts]
            sp = [math.hypot(b[0] - a[0], b[1] - a[1]) + abs(b[2] - a[2]) * W for a, b in zip(pts, pts[1:])]
            peak = max(sp)
            if peak < 1e-6:
                continue
            for i, v in enumerate(sp):
                if i < 0.05 * n or i >= 0.95 * n:
                    assert v < 0.10 * peak, (ta, tb, i, v / peak)


def test_C7_deadzone_no_twitch():
    f1 = Focus(3.0, (860, 500, 200, 80))
    f2 = Focus(7.0, (900, 520, 80, 40))           # inside the central part of f1's view
    cam = plan_camera([f1, f2], size=(W, H), duration=10, margin=0.15, deadzone=0.6)
    s = cam.at(3.0)
    for i in range(0, 61):
        assert cam.at(3.0 + i * 0.1) == pytest.approx(s, abs=1e-9)
    f3 = Focus(7.0, (900, 520, 80, 40), zoom=s[2] * 1.5)  # wants a clearly different zoom: may move
    cam2 = plan_camera([f1, f3], size=(W, H), duration=10)
    assert cam2.at(7.0)[2] == pytest.approx(min(2.5, s[2] * 1.5), rel=0.02)


def test_C7_far_focus_moves():
    cam = plan_camera([Focus(3.0, (100, 100, 100, 40)), Focus(7.0, (1700, 900, 100, 40))], size=(W, H), duration=10)
    assert cam.at(3.0)[0] < W / 2 < cam.at(7.0)[0]


def test_C8_merging():
    fs = [Focus(3.0, (100, 100, 50, 50)), Focus(3.3, (400, 300, 60, 60)), Focus(3.5, (200, 500, 40, 40))]
    cam = plan_camera(fs, size=(W, H), duration=8)
    for f in fs:
        assert inside(f.rect, cam.view_rect(3.6)), f
    assert len(cam.keyframes) <= 2 * len(fs) + 2


def test_C9_economy_and_order():
    for sc in SCENES:
        cam = plan_camera(sc, size=(W, H), duration=DUR)
        kf = cam.keyframes
        assert isinstance(cam, CameraPath)
        assert len(kf) <= 2 * len(sc) + 2
        ts = [k[0] for k in kf]
        assert ts == sorted(ts) and all(0 <= t <= DUR for t in ts)
        for t, cx, cy, z in kf:
            assert cam.at(t) == pytest.approx((cx, cy, z), abs=1e-6)
