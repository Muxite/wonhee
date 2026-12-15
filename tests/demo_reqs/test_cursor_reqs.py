import math

import pytest

from wonhee.demo.cursor import fitts_duration, plan_move

CASES = [((100, 100), (900, 500)), ((800, 600), (120, 90)), ((50, 700), (1800, 650)), ((400, 300), (460, 340)),
         ((1000, 200), (1000, 900)), ((300, 300), (520, 300)), ((10, 10), (350, 260)), ((1500, 900), (1350, 120))]
SEEDS = [0, 1, 7, 42]


def geom(m, fps=240):
    (sx, sy), (ex, ey) = m.start, m.end
    d = math.hypot(ex - sx, ey - sy)
    ux, uy = (ex - sx) / d, (ey - sy) / d
    pts = m.sample(fps)
    along = [(x - sx) * ux + (y - sy) * uy for _, x, y in pts]
    dev = [-(x - sx) * uy + (y - sy) * ux for _, x, y in pts]
    return d, pts, along, dev


def speeds(pts):
    return [math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(pts, pts[1:]) if b[0] - a[0] > 1e-9]


def test_M1_fitts():
    assert fitts_duration(0, 30) == pytest.approx(0.10)
    assert fitts_duration(-5, 30) == pytest.approx(0.10)
    assert fitts_duration(300, 20, a=0.2, b=0.1) == pytest.approx(0.2 + 0.1 * math.log2(16))
    with pytest.raises(ValueError):
        fitts_duration(100, 0)


def test_M2_endpoints_and_clamp():
    for s, e in CASES:
        m = plan_move(s, e, seed=5)
        assert m.at(0) == pytest.approx(s, abs=1e-9) and m.at(m.duration) == pytest.approx(e, abs=1e-9)
        assert m.at(-1) == pytest.approx(s, abs=1e-9) and m.at(m.duration + 3) == pytest.approx(e, abs=1e-9)
        assert all(isinstance(v, float) for v in m.at(m.duration / 3))


def test_M3_duration():
    for s, e in CASES:
        d = math.dist(s, e)
        for seed in SEEDS:
            m = plan_move(s, e, seed=seed, target_width=30)
            base = fitts_duration(d, 30)
            assert 0.9 * base - 1e-9 <= m.duration <= 1.1 * base + 1e-9
        assert plan_move(s, e, duration=0.77).duration == 0.77


def test_M3_trivial():
    m = plan_move((5, 5), (6.5, 5.5))
    assert m.duration == 0 and m.at(0) == pytest.approx((6.5, 5.5)) and m.at(1) == pytest.approx((6.5, 5.5))
    assert m.sample(60) == [(0.0, 6.5, 5.5)]


def test_M4_sample_grid():
    m = plan_move((0, 0), (600, 200), duration=0.5)
    s = m.sample(60)
    ts = [p[0] for p in s]
    assert ts[0] == 0 and ts[-1] == 0.5 and s[-1][1:] == pytest.approx((600, 200))
    assert all(abs(t - i / 60) < 1e-9 for i, t in enumerate(ts[:-1]))
    assert len(s) == 31   # 0..29/60 plus the end... 30/60 == 0.5 is the end itself
    m2 = plan_move((0, 0), (600, 200), duration=0.51)
    assert len(m2.sample(60)) == 32


def test_M5_curved():
    for s, e in CASES:
        for seed in SEEDS:
            m = plan_move(s, e, seed=seed, overshoot=False)
            d, _, _, dev = geom(m)
            mx = max(abs(v) for v in dev)
            assert mx <= 0.15 * d + 2
            if d >= 200:
                assert 0.02 * d <= mx <= 0.15 * d, (s, e, seed, mx / d)


def test_M6_one_bend():
    for s, e in CASES:
        for seed in SEEDS:
            for ov in (True, False):
                d, _, along, dev = geom(plan_move(s, e, seed=seed, overshoot=ov))
                signs = [1 if v > 0 else -1 for a, v in zip(along, dev) if a < d and abs(v) >= 0.5]
                changes = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
                assert changes <= 1, (s, e, seed, ov, changes)


def test_M7_no_jitter():
    for s, e in CASES:
        for seed in SEEDS:
            for ov in (True, False):
                m = plan_move(s, e, seed=seed, overshoot=ov)
                if m.duration == 0:
                    continue
                sp = speeds(m.sample(240))
                peak = max(sp)
                assert max(abs(b - a) for a, b in zip(sp, sp[1:])) <= 0.08 * peak, (s, e, seed, ov)
                maxima = [sp[i] for i in range(1, len(sp) - 1) if sp[i] > sp[i - 1] and sp[i] >= sp[i + 1] and sp[i] > 0.05 * peak]
                assert len(maxima) <= 2, (s, e, seed, ov, len(maxima))


def test_M8_slow_ends():
    for s, e in CASES:
        for seed in SEEDS:
            m = plan_move(s, e, seed=seed)
            pts = m.sample(240)
            sp = speeds(pts)
            peak = max(sp)
            T = m.duration
            for (a, b), v in zip(zip(pts, pts[1:]), sp):
                if b[0] <= 0.02 * T or a[0] >= 0.98 * T:
                    assert v < 0.15 * peak, (s, e, seed, a[0] / T, v / peak)


def test_M9_overshoot():
    for s, e in CASES:
        d = math.dist(s, e)
        for seed in SEEDS:
            _, pts, along, _ = geom(plan_move(s, e, seed=seed, overshoot=True))
            if d >= 300:
                assert d + 1 < max(along) <= d + min(0.06 * d, 30) + 1e-6, (s, e, seed, max(along) - d)
                assert pts[-1][1:] == pytest.approx(e)
            elif d < 150:
                assert max(along) <= d + 0.5
            _, _, along2, _ = geom(plan_move(s, e, seed=seed, overshoot=False))
            assert max(along2) <= d + 0.5


def test_M10_determinism():
    for s, e in CASES:
        a = plan_move(s, e, seed=3).sample(120)
        b = plan_move(s, e, seed=3).sample(120)
        assert a == b
        if math.dist(s, e) >= 200:
            m1, m2 = plan_move(s, e, seed=1, duration=0.6), plan_move(s, e, seed=2, duration=0.6)
            diff = max(math.dist(m1.at(i / 100 * 0.6), m2.at(i / 100 * 0.6)) for i in range(101))
            assert diff > 1


def test_M11_bounds():
    W, H = 1280, 720
    for s, e in [((2, 2), (1278, 3)), ((1270, 700), (5, 715)), ((3, 360), (3, 10)), ((640, 1), (1279, 719))]:
        for seed in range(6):
            m = plan_move(s, e, seed=seed, bounds=(W, H))
            for i in range(301):
                x, y = m.at(m.duration * i / 300)
                assert -1e-9 <= x <= W + 1e-9 and -1e-9 <= y <= H + 1e-9


def test_M12_arc_not_hook():
    for s, e in CASES:
        for seed in SEEDS:
            for ov in (True, False):
                d, _, along, dev = geom(plan_move(s, e, seed=seed, overshoot=ov))
                if d < 200:
                    continue
                pre = [(a, abs(v)) for a, v in zip(along, dev) if a <= d]
                a_max, v_max = max(pre, key=lambda p: p[1])
                assert 0.3 * d <= a_max <= 0.7 * d, (s, e, seed, ov, a_max / d)
                assert all(v <= 0.4 * v_max + 1e-9 for a, v in pre if a > 0.9 * d), (s, e, seed, ov)
