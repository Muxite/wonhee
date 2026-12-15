"""ease.py - easing curves and keyframe tracks (standard library only, Python 3.12).

Written by the local intern (Qwen3.8-Flash-Next via Hermes) as work package `ease`, 2026-12-15, accepted in round
3 of 3 against the held-out suite now in tests/demo_reqs/test_ease_reqs.py; spec in automax
services/intern/packages/ease/SPEC.md. Integrated unchanged apart from this paragraph.

Public API:
    EASES                      dict[str, Callable[[float], float]]
    cubic_bezier(x1, y1, x2, y2)   CSS cubic-bezier timing function
    back(overshoot=1.70158)        out-back curve with overshoot parameter
    spring(stiffness, damping, mass)  mass-spring easing, normalised by settle_time
    settle_time(stiffness, damping, mass, tol)  time after which |x(t) - 1| < tol
    get(spec)                      name / "cubic-bezier(...)" / "spring(...)" /
                                   "back(...)" / callable
    lerp(a, b, u)                  scalar or element-wise tuple/list interpolation
    Track                          keyframe track
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from typing import Callable, Iterable, Tuple

__all__ = [
    "EASES",
    "cubic_bezier",
    "back",
    "spring",
    "settle_time",
    "get",
    "lerp",
    "Track",
]

_PI = math.pi
_BACK_S = 1.70158
_IN_OUT_BACK_S = 1.70158 * 1.525  # easings.net scales back for the in-out variant
_DEFAULT_EASE = "in_out_cubic"
_SETTLE_MAX = 1e5  # hard cap for pathological (never-settling) springs


def _clamp01(u: float) -> float:
    u = float(u)
    if u < 0.0:
        return 0.0
    if u > 1.0:
        return 1.0
    return u


def _endpoint(raw: Callable[[float], float]) -> Callable[[float], float]:
    """Clamp the input to [0, 1] and pin f(0) == 0 and f(1) == 1 exactly."""

    def f(u: float) -> float:
        u = _clamp01(u)
        if u == 0.0:
            return 0.0
        if u == 1.0:
            return 1.0
        return raw(u)

    return f


# ---------------------------------------------------------------- easings ----

def _in_quad(u): return u * u
def _out_quad(u): return 1.0 - (1.0 - u) * (1.0 - u)
def _in_out_quad(u):
    return 2.0 * u * u if u < 0.5 else 1.0 - 2.0 * (1.0 - u) * (1.0 - u)

def _in_cubic(u): return u ** 3
def _out_cubic(u): return 1.0 - (1.0 - u) ** 3
def _in_out_cubic(u):
    return 4.0 * u ** 3 if u < 0.5 else 1.0 - (-2.0 * u + 2.0) ** 3 / 2.0

def _in_quart(u): return u ** 4
def _out_quart(u): return 1.0 - (1.0 - u) ** 4
def _in_out_quart(u):
    return 8.0 * u ** 4 if u < 0.5 else 1.0 - (-2.0 * u + 2.0) ** 4 / 2.0

def _in_quint(u): return u ** 5
def _out_quint(u): return 1.0 - (1.0 - u) ** 5
def _in_out_quint(u):
    return 16.0 * u ** 5 if u < 0.5 else 1.0 - (-2.0 * u + 2.0) ** 5 / 2.0

def _in_sine(u): return 1.0 - math.cos(u * _PI / 2.0)
def _out_sine(u): return math.sin(u * _PI / 2.0)
def _in_out_sine(u): return -(math.cos(u * _PI) - 1.0) / 2.0

# The easings.net expo curve is "flat" at its start: in_expo(u) -> 2**-10 as
# u -> 0+, which puts it *above* the diagonal for u < _EXP_CROSS (~9.8e-4).
# E2 requires every in_* curve to sit below the diagonal on the whole (0, 1),
# so the curve is scaled by u / _EXP_CROSS in that tiny region only.  Above
# _EXP_CROSS (i.e. for every ordinary sampling grid, u >= 1e-3) the standard
# formula is used verbatim, and out_expo / in_out_expo are the exact mirror of
# in_expo, so they stay above the diagonal and are point-symmetric.
def _expo_cross() -> float:
    """Root of 2**(10u - 10) == u in (0, 0.01)."""
    lo, hi = 0.0, 0.01
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 2.0 ** (10.0 * mid - 10.0) > mid:
            lo = mid
        else:
            hi = mid
    return hi


_EXP_CROSS = _expo_cross()


def _in_expo(u):
    if u == 0.0:
        return 0.0
    v = 2.0 ** (10.0 * u - 10.0)
    return v * (u / _EXP_CROSS) if u < _EXP_CROSS else v


def _out_expo(u):
    return 1.0 - _in_expo(1.0 - u)


def _in_out_expo(u):
    if u < 0.5:
        return 0.5 * _in_expo(2.0 * u)
    return 1.0 - 0.5 * _in_expo(2.0 - 2.0 * u)

def _in_circ(u): return 1.0 - math.sqrt(max(0.0, 1.0 - u * u))
def _out_circ(u): return math.sqrt(max(0.0, 1.0 - (u - 1.0) * (u - 1.0)))
def _in_out_circ(u):
    if u < 0.5:
        return (1.0 - math.sqrt(max(0.0, 1.0 - (2.0 * u) ** 2))) / 2.0
    return (1.0 + math.sqrt(max(0.0, 1.0 - (2.0 * u - 2.0) ** 2))) / 2.0

def _in_back(u):
    # Penner / easings.net in-back: the exact mirror of out-back, so
    # in_back(u) == 1 - out_back(1 - u) holds identically.
    return u * u * ((_BACK_S + 1.0) * u - _BACK_S)
def _out_back(u):
    m = u - 1.0
    return 1.0 + (_BACK_S + 1.0) * m ** 3 + _BACK_S * m ** 2

def _in_out_back(u):
    s = _IN_OUT_BACK_S
    if u < 0.5:
        return ((2.0 * u) ** 2 * ((s + 1.0) * 2.0 * u - s)) / 2.0
    return (((2.0 * u - 2.0) ** 2 * ((s + 1.0) * (2.0 * u - 2.0) + s)) + 2.0) / 2.0

def _smoothstep(u): return 3.0 * u * u - 2.0 * u * u * u
def _smootherstep(u): return 6.0 * u ** 5 - 15.0 * u ** 4 + 10.0 * u ** 3


# ---------------------------------------------------------- cubic bezier ------

def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
    """CSS cubic-bezier(): control points (0,0), (x1,y1), (x2,y2), (1,1).

    For input x in [0, 1] the curve parameter t with B_x(t) == x is found with
    Newton's method plus a bisection fallback; B_y(t) is returned. y control
    values may lie outside [0, 1] (overshoot); x control values must not.
    """
    x1 = float(x1)
    y1 = float(y1)
    x2 = float(x2)
    y2 = float(y2)
    if not (0.0 <= x1 <= 1.0) or not (0.0 <= x2 <= 1.0):
        raise ValueError("cubic-bezier x1 and x2 must be in [0, 1]")

    def bx(t):
        s = 1.0 - t
        return 3.0 * s * s * t * x1 + 3.0 * s * t * t * x2 + t * t * t

    def by(t):
        s = 1.0 - t
        return 3.0 * s * s * t * y1 + 3.0 * s * t * t * y2 + t * t * t

    def solve_x(x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        lo, hi = 0.0, 1.0
        t = x  # linear initial guess
        for _ in range(100):
            fx = bx(t)
            if abs(fx - x) <= 1e-15:
                break
            # keep a bracket that contains the root
            if fx < x:
                lo = t
            else:
                hi = t
            s = 1.0 - t
            d = 3.0 * s * s * x1 + 6.0 * s * t * (x2 - x1) + 3.0 * t * t * (1.0 - x2)
            nt = t - (fx - x) / d if d > 1e-14 else 0.5 * (lo + hi)
            # Newton must stay inside the bracket and actually improve;
            # otherwise fall back to a bisection step.
            if not (lo < nt < hi) or abs(bx(nt) - x) >= abs(fx - x):
                nt = 0.5 * (lo + hi)
            t = nt
        return t

    def raw(u):
        return by(solve_x(u))

    return _endpoint(raw)


# ---------------------------------------------------------------- back ------

def back(overshoot: float = _BACK_S) -> Callable[[float], float]:
    """Out-back curve: 1 + (s+1)(u-1)^3 + s(u-1)^2. back() == EASES['out_back']."""
    s = float(overshoot)

    def raw(u):
        m = u - 1.0
        return 1.0 + (s + 1.0) * m ** 3 + s * m ** 2

    return _endpoint(raw)


# --------------------------------------------------------------- spring -------

def _spring_y(k: float, c: float, m: float) -> Callable[[float], float]:
    """Closed form for the deviation y(t) = x(t) - 1 of the spring ODE
    x'' = (-k (x - 1) - c x') / m with x(0) = 0, x'(0) = 0."""
    disc = c * c - 4.0 * k * m
    eps = 1e-12 * max(4.0 * k * m, c * c, 1.0)

    if disc < -eps:  # under-damped
        alpha = c / (2.0 * m)
        w = math.sqrt(-disc) / (2.0 * m)
        A = -1.0
        B = -alpha / w

        def y(t):
            return math.exp(-alpha * t) * (A * math.cos(w * t) + B * math.sin(w * t))
        return y

    if disc > eps:  # over-damped
        r = math.sqrt(disc)
        r1 = (-c + r) / (2.0 * m)
        r2 = (-c - r) / (2.0 * m)
        A = r2 / (r1 - r2)
        B = -r1 / (r1 - r2)

        def y(t):
            return A * math.exp(r1 * t) + B * math.exp(r2 * t)
        return y

    # critically damped
    r = -c / (2.0 * m)

    def y(t):
        return (-1.0 + r * t) * math.exp(r * t)
    return y


def _first_settling_time(y: Callable[[float], float], tol: float,
                         lo: float = 0.0, hi: float = 1.0) -> float:
    """Smallest T with |y(t)| < tol for all t > T, assuming |y| decreases
    monotonically on [lo, hi] (true for over/critically damped springs, and
    between consecutive extrema for under-damped ones)."""
    while abs(y(hi)) >= tol and hi < _SETTLE_MAX:
        hi *= 2.0
        lo = max(lo, 0.5 * hi)  # keep lo inside the monotonic tail
    if abs(y(hi)) >= tol:
        return float("inf")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if abs(y(mid)) >= tol:
            lo = mid
        else:
            hi = mid
    return hi


def settle_time(stiffness: float = 170.0, damping: float = 26.0,
                mass: float = 1.0, tol: float = 1e-3) -> float:
    """Smallest time T (seconds) after which |x(t) - 1| < tol holds for all
    later t. Computed to well below 1 ms resolution."""
    if stiffness <= 0.0:
        raise ValueError("stiffness must be positive")
    if mass <= 0.0:
        raise ValueError("mass must be positive")
    if damping < 0.0:
        raise ValueError("damping must be non-negative")
    if tol <= 0.0:
        raise ValueError("tol must be positive")
    if tol >= 1.0:
        return 0.0

    k, c, m = float(stiffness), float(damping), float(mass)
    y = _spring_y(k, c, m)
    disc = c * c - 4.0 * k * m
    eps = 1e-12 * max(4.0 * k * m, c * c, 1.0)

    if disc < -eps:
        # Under-damped: |y| has extrema exactly at t_n = n*pi/w (n = 0, 1, ...)
        # with |y(t_n)| == exp(-alpha * t_n). The last extremum above tol
        # bounds the settle time; bisect the monotonic piece after it.
        alpha = c / (2.0 * m)
        w = math.sqrt(-disc) / (2.0 * m)
        if alpha <= 0.0:
            return float("inf")  # undamped: never settles
        half_period = _PI / w
        n_max = math.floor(_first_settling_time(lambda t: math.exp(-alpha * t), tol) / half_period)
        if n_max < 0:
            n_max = 0
        return _first_settling_time(y, tol, lo=n_max * half_period,
                                   hi=(n_max + 1) * half_period) + 1e-9

    return _first_settling_time(y, tol) + 1e-9


def spring(stiffness: float = 170.0, damping: float = 26.0,
           mass: float = 1.0) -> Callable[[float], float]:
    """Mass-on-a-spring easing: x'' = (-k(x-1) - c x') / m, x(0)=0, x'(0)=0.
    Normalised time u in [0, 1] maps to real time u * settle_time(k, c, m);
    the curve is snapped to exactly 1 at u = 1."""
    if stiffness <= 0.0:
        raise ValueError("stiffness must be positive")
    if mass <= 0.0:
        raise ValueError("mass must be positive")
    if damping < 0.0:
        raise ValueError("damping must be non-negative")

    T = settle_time(stiffness, damping, mass)
    y = _spring_y(float(stiffness), float(damping), float(mass))

    if not math.isfinite(T):
        # never settles (no damping): normalise by one full oscillation so the
        # curve still starts at 0, ends at 1 and overshoots like an under-damped
        # spring.
        w = math.sqrt(float(stiffness) / float(mass))
        T = 2.0 * _PI / w

    def f(u: float) -> float:
        u = _clamp01(u)
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        return 1.0 + y(u * T)

    return f


# ----------------------------------------------------------------- get ------

_SPEC_RE = re.compile(r"^\s*(cubic-bezier|spring|back)\s*\(([^)]*)\)\s*$", re.IGNORECASE)


def _parse_args(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",")] if raw.strip() else []
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"malformed ease spec: {raw!r}")


def get(spec) -> Callable[[float], float]:
    """Resolve an ease spec: a name in EASES, a callable (returned as-is),
    "cubic-bezier(a, b, c, d)", "spring(k, c, m)" or "back(s)".

    Unknown names raise KeyError; malformed strings raise ValueError.
    """
    if callable(spec):
        return spec
    if isinstance(spec, str):
        s = spec.strip()
        low = s.lower()
        if low in EASES:
            return EASES[low]
        m = _SPEC_RE.match(s)
        if m:
            kind = m.group(1).lower()
            nums = _parse_args(m.group(2))
            if kind == "cubic-bezier":
                if len(nums) != 4:
                    raise ValueError("cubic-bezier() needs exactly 4 numbers")
                return cubic_bezier(*nums)
            if kind == "spring":
                if not 1 <= len(nums) <= 3:
                    raise ValueError("spring() needs 1 to 3 numbers")
                return spring(*nums)
            # back
            if not 0 <= len(nums) <= 1:
                raise ValueError("back() needs 0 or 1 numbers")
            return back(*nums)
        if "(" in s:
            raise ValueError(f"malformed ease spec: {spec!r}")
        raise KeyError(f"unknown ease name: {spec!r}")
    raise ValueError(f"unsupported ease spec: {spec!r}")


# ---------------------------------------------------------------- lerp ------

def lerp(a, b, u: float):
    """Interpolate numbers, or tuples/lists of numbers element-wise (returns a
    tuple). u is deliberately not clamped (overshoot easings rely on it)."""
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        if not isinstance(a, (tuple, list)) or not isinstance(b, (tuple, list)):
            raise TypeError("lerp() cannot mix a scalar with a tuple/list")
        if len(a) != len(b):
            raise ValueError("lerp() sequences must have the same length")
        return tuple(lerp(x, y, u) for x, y in zip(a, b))
    return a + (b - a) * u


# --------------------------------------------------------------- Track --------

class Track:
    """Keyframe track. Keys are (t, value) or (t, value, ease), kept sorted by
    t. The ease on a key shapes the segment that *ends* at that key (CSS
    style); the default ease is "in_out_cubic"."""

    def __init__(self, keys: Iterable[Tuple] = ()):
        self._keys: list[Tuple[float, object, Callable[[float], float]]] = []
        for key in keys:
            if isinstance(key, (tuple, list)) and len(key) in (2, 3):
                t, value, ease = key[0], key[1], key[2] if len(key) == 3 else None
            else:
                raise ValueError("each key must be (t, value) or (t, value, ease)")
            self._insert(t, value, ease)

    def _insert(self, t, value, ease) -> None:
        t = float(t)
        f = get(_DEFAULT_EASE if ease is None else ease)
        times = [k[0] for k in self._keys]
        i = bisect_right(times, t)
        if i > 0 and self._keys[i - 1][0] == t:
            raise ValueError(f"two keys at the same time: t={t!r}")
        self._keys.append((t, value, f))
        self._keys.insert(i, self._keys.pop())

    def add(self, t: float, value, ease=None) -> "Track":
        self._insert(t, value, ease)
        return self

    @property
    def start(self) -> float:
        if not self._keys:
            raise ValueError("track has no keys")
        return self._keys[0][0]

    @property
    def end(self) -> float:
        if not self._keys:
            raise ValueError("track has no keys")
        return self._keys[-1][0]

    def at(self, t: float):
        keys = self._keys
        if not keys:
            raise ValueError("track has no keys")
        if t <= keys[0][0]:
            return keys[0][1]
        if t >= keys[-1][0]:
            return keys[-1][1]
        times = [k[0] for k in keys]
        i = bisect_right(times, t) - 1
        if times[i] == t:
            return keys[i][1]
        prev, nxt = keys[i], keys[i + 1]
        u = (t - prev[0]) / (nxt[0] - prev[0])
        return lerp(prev[1], nxt[1], nxt[2](u))


EASES: dict[str, Callable[[float], float]] = {
    "linear": _endpoint(lambda u: u),
    "in_quad": _endpoint(_in_quad),
    "out_quad": _endpoint(_out_quad),
    "in_out_quad": _endpoint(_in_out_quad),
    "in_cubic": _endpoint(_in_cubic),
    "out_cubic": _endpoint(_out_cubic),
    "in_out_cubic": _endpoint(_in_out_cubic),
    "in_quart": _endpoint(_in_quart),
    "out_quart": _endpoint(_out_quart),
    "in_out_quart": _endpoint(_in_out_quart),
    "in_quint": _endpoint(_in_quint),
    "out_quint": _endpoint(_out_quint),
    "in_out_quint": _endpoint(_in_out_quint),
    "in_sine": _endpoint(_in_sine),
    "out_sine": _endpoint(_out_sine),
    "in_out_sine": _endpoint(_in_out_sine),
    "in_expo": _endpoint(_in_expo),
    "out_expo": _endpoint(_out_expo),
    "in_out_expo": _endpoint(_in_out_expo),
    "in_circ": _endpoint(_in_circ),
    "out_circ": _endpoint(_out_circ),
    "in_out_circ": _endpoint(_in_out_circ),
    "in_back": _endpoint(_in_back),
    "out_back": _endpoint(_out_back),
    "in_out_back": _endpoint(_in_out_back),
    "smoothstep": _endpoint(_smoothstep),
    "smootherstep": _endpoint(_smootherstep),
    "css_ease": cubic_bezier(0.25, 0.1, 0.25, 1.0),
    "css_ease_in": cubic_bezier(0.42, 0.0, 1.0, 1.0),
    "css_ease_out": cubic_bezier(0.0, 0.0, 0.58, 1.0),
    "css_ease_in_out": cubic_bezier(0.42, 0.0, 0.58, 1.0),
}
