import math

import pytest

from wonhee.demo import ease
from wonhee.demo.ease import EASES, Track, back, cubic_bezier, get, lerp, settle_time, spring

NAMES = ("linear in_quad out_quad in_out_quad in_cubic out_cubic in_out_cubic in_quart out_quart in_out_quart in_quint "
         "out_quint in_out_quint in_sine out_sine in_out_sine in_expo out_expo in_out_expo in_circ out_circ in_out_circ "
         "in_back out_back in_out_back smoothstep smootherstep css_ease css_ease_in css_ease_out css_ease_in_out").split()
U = [i / 200 for i in range(201)]


def all_fns():
    fs = dict(EASES)
    fs["bez"] = cubic_bezier(0.3, -0.4, 0.7, 1.4)
    fs["back2"] = back(2.5)
    fs["spring_u"] = spring(120, 8, 1)
    fs["spring_c"] = spring(100, 20, 1)
    fs["get"] = get("spring(200)")
    return fs


def test_E1_endpoints_and_clamp():
    for n, f in all_fns().items():
        assert abs(f(0)) < 1e-9 and abs(f(1) - 1) < 1e-9, n
        assert f(-3) == f(0) and f(7) == f(1), n


def test_E2_names_present():
    missing = [n for n in NAMES if n not in EASES]
    assert not missing


def test_E2_reference_values():
    ref = {"in_quad": lambda u: u * u, "out_cubic": lambda u: 1 - (1 - u) ** 3, "in_sine": lambda u: 1 - math.cos(u * math.pi / 2),
           "out_circ": lambda u: math.sqrt(1 - (u - 1) ** 2), "in_out_quint": lambda u: 16 * u ** 5 if u < .5 else 1 - (-2 * u + 2) ** 5 / 2,
           "smoothstep": lambda u: 3 * u * u - 2 * u ** 3, "smootherstep": lambda u: 6 * u ** 5 - 15 * u ** 4 + 10 * u ** 3,
           "out_expo": lambda u: 1 if u == 1 else 1 - 2 ** (-10 * u)}
    for n, r in ref.items():
        for u in U:
            assert abs(EASES[n](u) - r(u)) < 1e-6, (n, u)


def test_E2_shapes():
    for n in NAMES:
        f = EASES[n]
        if n.startswith("in_out") or n in ("smoothstep", "smootherstep", "css_ease_in_out", "linear"):
            for u in U:
                assert abs(f(1 - u) - (1 - f(u))) < 1e-6, (n, u)
        elif n.startswith("in_") and n != "in_back":
            assert all(f(u) <= u + 1e-9 for u in U), n
        elif n.startswith("out_") and n != "out_back":
            assert all(f(u) >= u - 1e-9 for u in U), n
        if "back" not in n:
            vals = [f(u) for u in U]
            assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:])), n
            assert all(-1e-9 <= v <= 1 + 1e-9 for v in vals), n
    assert min(EASES["in_back"](u) for u in U) < -0.05
    assert max(EASES["out_back"](u) for u in U) > 1.05


def test_E3_bezier_known_values():
    f = EASES["css_ease"]
    assert abs(f(0.5) - 0.8024033877399112) < 1e-4
    assert abs(f(0.25) - 0.4085) < 2e-3
    g = EASES["css_ease_in_out"]
    assert abs(g(0.5) - 0.5) < 1e-6
    assert abs(EASES["css_ease_in"](0.5) - 0.3153) < 2e-3
    assert abs(cubic_bezier(0, 0, 1, 1)(0.37) - 0.37) < 1e-5


def test_E3_bezier_inverse_accuracy():
    x1, y1, x2, y2 = 0.1, 0.7, 0.9, 0.2
    f = cubic_bezier(x1, y1, x2, y2)
    for i in range(1, 50):
        s = i / 50
        x = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3
        y = 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3
        assert abs(f(x) - y) < 1e-4


def test_E3_bezier_validation_and_overshoot():
    with pytest.raises(ValueError):
        cubic_bezier(1.2, 0, 0.5, 1)
    with pytest.raises(ValueError):
        cubic_bezier(0.2, 0, -0.1, 1)
    f = cubic_bezier(0.3, 1.6, 0.6, 1.0)
    assert max(f(u) for u in U) > 1.0


def test_E4_back():
    for u in U:
        assert abs(EASES["out_back"](u) - back()(u)) < 1e-9
        assert abs(back(0)(u) - (1 - (1 - u) ** 3)) < 1e-9
    assert max(back(3)(u) for u in U) > max(back(1)(u) for u in U) > 1


def test_E5_spring_overshoot_or_not():
    assert max(spring(150, 6, 1)(u) for u in U) > 1.05
    assert max(spring(100, 20, 1)(u) for u in U) <= 1 + 1e-6      # critical: c^2 = 4km
    assert max(spring(100, 40, 1)(u) for u in U) <= 1 + 1e-6


def test_E5_spring_matches_physics():
    k, c, m = 170.0, 26.0, 1.0
    T = settle_time(k, c, m)
    f = spring(k, c, m)
    # closed form, under-damped
    w0 = math.sqrt(k / m); z = c / (2 * math.sqrt(k * m)); wd = w0 * math.sqrt(1 - z * z)
    x = lambda t: 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + z * w0 / wd * math.sin(wd * t))  # noqa: E731
    for u in [i / 40 for i in range(1, 40)]:
        assert abs(f(u) - x(u * T)) < 2e-3


def test_E6_settle_time():
    T = settle_time(170, 26, 1)
    w0 = math.sqrt(170); z = 26 / (2 * math.sqrt(170)); wd = w0 * math.sqrt(1 - z * z)
    x = lambda t: 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + z * w0 / wd * math.sin(wd * t))  # noqa: E731
    assert all(abs(x(T + i * 0.001) - 1) < 1e-3 + 1e-6 for i in range(0, 3000))
    assert any(abs(x(T - 0.01 - i * 0.001) - 1) >= 1e-3 for i in range(0, 200))
    assert settle_time(400, 26, 1) < settle_time(100, 26, 1)
    for bad in ((0, 10, 1), (100, 10, 0), (-5, 10, 1)):
        with pytest.raises(ValueError):
            settle_time(*bad)


def test_E7_get():
    assert get("in_quad") is EASES["in_quad"]
    fn = lambda u: u  # noqa: E731
    assert get(fn) is fn
    assert abs(get("cubic-bezier(.25,.1,.25,1)")(0.5) - 0.8024) < 1e-3
    assert abs(get("cubic-bezier( 0.25 , 0.1, 0.25, 1 )")(0.5) - 0.8024) < 1e-3
    assert abs(get("back(2)")(0.5) - back(2)(0.5)) < 1e-9
    assert abs(get("spring(170, 26, 1)")(0.3) - spring(170, 26, 1)(0.3)) < 1e-6
    assert abs(get("spring(170)")(0.3) - spring(170, 26.0, 1.0)(0.3)) < 1e-6
    with pytest.raises(KeyError):
        get("bouncy_nonsense")
    with pytest.raises(ValueError):
        get("cubic-bezier(1,2)")


def test_E8_lerp():
    assert lerp(2, 4, 0.25) == 2.5
    assert lerp(0, 10, 1.2) == pytest.approx(12)
    assert lerp([0, 0, 0], [1, 2, 3], 0.5) == (0.5, 1, 1.5)
    assert isinstance(lerp([0, 0], [1, 1], 0.5), tuple)
    with pytest.raises(ValueError):
        lerp((0, 1), (1, 2, 3), 0.5)


def test_E9_track_basics():
    tr = Track([(2, 10.0), (0, 0.0, "linear"), (4, 0.0, "linear")])
    assert tr.start == 0 and tr.end == 4
    assert tr.at(-5) == 0.0 and tr.at(9) == 0.0 and tr.at(2) == 10.0
    assert tr.at(1) == pytest.approx(10 * EASES["in_out_cubic"](0.5))   # default ease on the key at t=2
    assert tr.at(3) == pytest.approx(5.0)                                # linear on key t=4


def test_E9_track_ease_of_target_key():
    tr = Track([(0, 0.0), (1, 1.0, "in_quad")])
    assert tr.at(0.5) == pytest.approx(0.25)
    tr2 = Track([(0, 0.0, "in_quad"), (1, 1.0)])
    assert tr2.at(0.5) == pytest.approx(EASES["in_out_cubic"](0.5))


def test_E9_track_tuples_add_errors():
    tr = Track().add(0, (0, 0)).add(1, (10, 20), "linear").add(0.5, (100, 100), "cubic-bezier(0,0,1,1)")
    assert tr.at(0.25) == pytest.approx((50, 50))
    assert isinstance(tr.at(0.75), tuple)
    with pytest.raises(ValueError):
        Track([(1, 0), (1, 2)])
    with pytest.raises(ValueError):
        Track().at(0)
