"""cursor.py - human-looking mouse paths for a demo-video recorder.

A move is described by a smooth 2D path from ``start`` to ``end``:

  * the path bows gently to one side of the straight line between the two
    points: a single arc whose deepest point sits in the middle of the chord
    (a wrist pivot), not a hook at the end of the stroke,
  * the pointer travels that path with a minimum-jerk profile: it starts from
    rest, accelerates gently, is fastest in the middle of the stroke and
    decelerates gently to a stop,
  * long moves may fly slightly past the target, stop, and settle back.

Timing is minimum-jerk in *path length*, so the speed profile is one clean hump
(the sideways motion of the arc can never sneak in a second bump), and the bend
is a function of how far along the chord the pointer is, so the arc peaks at the
middle of the chord and is gone by the end of the stroke.

Standard library only, Python 3.12.

Written by the local intern (Qwen3.8-Flash-Next via Hermes) as work package `cursor`, 2026-12-15: passed the
held-out suite in round 1, then revised in one amendment round for M12 (the bend is a mid-stroke arc, not a curl
at the end, which the first suite allowed). Suite: tests/demo_reqs/test_cursor_reqs.py; spec in automax
services/intern/packages/cursor/SPEC.md. Integrated unchanged apart from this paragraph.
"""

from __future__ import annotations

import math
import random

__all__ = ["fitts_duration", "plan_move", "Move"]


# --------------------------------------------------------------- profiles --

def _minjerk(tau: float) -> float:
    """Normalised minimum-jerk position profile.

    J(0) = 0, J(1) = 1, J'(0) = J'(1) = 0, J''(0) = J''(1) = 0.
    J(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
    """
    return tau * tau * tau * (10.0 - 15.0 * tau + 6.0 * tau * tau)


def _arc(u: float, r1: float, r2: float) -> float:
    """One gentle arc over the chord: 0 at u=0 and u=1, deepest exactly at u=0.5.

    ``u`` is the fraction of the chord already covered.  The sine is squared
    (raised to ``2r``) so the arc leaves and rejoins the chord without a kink;
    the two halves can be rounded differently (``r1`` before the middle, ``r2``
    after it) so different seeds bend differently while the deepest point stays
    dead in the middle of the chord.
    """
    s = math.sin(math.pi * u)
    return s ** (2.0 * (r1 if u <= 0.5 else r2))


def _arc_slope(u: float, r1: float, r2: float) -> float:
    """d/du of ``_arc``."""
    s = math.sin(math.pi * u)
    c = math.cos(math.pi * u)
    r = r1 if u <= 0.5 else r2
    return 2.0 * r * math.pi * (s ** (2.0 * r - 1.0)) * c


def _warp(x: float, a: float) -> float:
    """Smooth monotone re-parametrisation of the stroke time, warp(0)=0, warp(1)=1.

    The extra term is antisymmetric about x = 0.5, so the speed profile stays
    symmetric (its peak stays exactly in the middle) while different seeds cover
    the first and second half of the stroke at slightly different rates.
    ``|a| < 1`` keeps the map increasing.
    """
    return x + a * x * (1.0 - x) * (2.0 * x - 1.0)


# ------------------------------------------------------------------ Move --

_ARC_STEPS = 1000  # Simpson panels used for the arc-length table


class Move:
    """A planned pointer move.  Use ``plan_move`` to build one."""

    __slots__ = (
        "start", "end", "duration",
        "_d", "_ux", "_uy", "_vx", "_vy",
        "_amp", "_r1", "_r2", "_a", "_ov", "_tau1",
        "_cum", "_larc", "_lstroke",
        "_bminx", "_bmaxx", "_bminy", "_bmaxy",
    )

    def __init__(self, start, end, duration, *, d, ux, uy, vx, vy,
                 amp=0.0, r1=1.0, r2=1.0, a=0.0, ov=0.0, tau1=1.0, bounds=None):
        self.start = (float(start[0]), float(start[1]))
        self.end = (float(end[0]), float(end[1]))
        self.duration = float(duration)
        self._d = float(d)
        self._ux, self._uy = ux, uy
        self._vx, self._vy = vx, vy
        self._amp = float(amp)
        self._r1 = float(r1)
        self._r2 = float(r2)
        self._a = float(a)
        self._ov = float(ov)
        self._tau1 = float(tau1)

        # Cumulative path length S(u) for u = 0 .. 1 along the arc (composite
        # Simpson).  Timing is minimum-jerk in this length, which makes the
        # speed profile a single hump by construction.
        n = _ARC_STEPS
        cum = [0.0] * (n + 1)
        if amp == 0.0:
            for i in range(n + 1):
                cum[i] = d * i / n
        else:
            h = 1.0 / n
            f = [math.hypot(d, amp * _arc_slope(i / n, r1, r2)) for i in range(n + 1)]
            # Running Simpson sum.  The odd node gets the Simpson estimate of the
            # half panel so the whole table is monotone and accurate to O(h^4).
            total = 0.0
            for i in range(0, n, 2):
                a, b, c = f[i], f[i + 1], f[i + 2]
                cum[i + 1] = total + (h / 12.0) * (5.0 * a + 8.0 * b - c)
                total += (h / 3.0) * (a + 4.0 * b + c)
                cum[i + 2] = total
            cum[n] = total
        self._cum = cum
        self._larc = cum[n]
        self._lstroke = self._larc + self._ov

        if bounds is None:
            self._bminx = self._bminy = None
            self._bmaxx = self._bmaxy = None
        else:
            w, h = bounds
            self._bminx, self._bmaxx = 0.0, float(w)
            self._bminy, self._bmaxy = 0.0, float(h)

    # ---- geometry helpers ------------------------------------------------
    def _chord_fraction(self, s: float) -> float:
        """Invert the cumulative arc length: path length s -> chord fraction u."""
        if s <= 0.0:
            return 0.0
        larc = self._larc
        if s >= larc:
            return 1.0
        cum = self._cum
        n = _ARC_STEPS
        lo, hi = 0, n
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if cum[mid] <= s:
                lo = mid
            else:
                hi = mid
        span = cum[hi] - cum[lo]
        frac = (s - cum[lo]) / span if span > 0.0 else 0.0
        return (lo + frac) / n

    def _stroke_length(self, tau: float) -> float:
        """Path length travelled at time fraction ``tau`` (out, then settling)."""
        a = self._a
        ov = self._ov
        if ov <= 0.0:
            return self._lstroke * _minjerk(_warp(tau, a))
        tau1 = self._tau1
        if tau < tau1:
            return self._lstroke * _minjerk(_warp(tau / tau1, a))
        return self._larc + ov * (1.0 - _minjerk(_warp((tau - tau1) / (1.0 - tau1), a)))

    def _along_deviation(self, s: float) -> tuple[float, float]:
        """(signed distance along the chord, signed offset from it) at length s."""
        if s <= self._larc:
            u = self._chord_fraction(s)
            return self._d * u, self._amp * _arc(u, self._r1, self._r2)
        return self._d + (s - self._larc), 0.0

    def at(self, t: float) -> tuple[float, float]:
        """Pointer position at time ``t`` seconds after the move starts."""
        if self.duration <= 0.0:
            return self.end
        if t <= 0.0:
            return self.start
        if t >= self.duration:
            return self.end

        s = self._stroke_length(t / self.duration)
        along, dev = self._along_deviation(s)
        x = self.start[0] + along * self._ux + dev * self._vx
        y = self.start[1] + along * self._uy + dev * self._vy

        # Clamp the whole path (not just the endpoints) to the given bounds.
        if self._bmaxx is not None:
            if x < 0.0:
                x = 0.0
            elif x > self._bmaxx:
                x = self._bmaxx
            if y < 0.0:
                y = 0.0
            elif y > self._bmaxy:
                y = self._bmaxy
        return (float(x), float(y))

    def sample(self, fps: float) -> list[tuple[float, float, float]]:
        """(t, x, y) samples every 1/fps s, always ending exactly at the target."""
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        if self.duration <= 0.0:
            return [(0.0, self.end[0], self.end[1])]

        dt = 1.0 / fps
        pts = []
        i = 0
        while True:
            t = i * dt
            if t > self.duration or self.duration - t < 1e-9:
                break
            x, y = self.at(t)
            pts.append((t, x, y))
            i += 1
        pts.append((self.duration, self.end[0], self.end[1]))
        return pts

    def __repr__(self) -> str:
        return (f"Move(start={self.start}, end={self.end}, "
                f"duration={self.duration:.6f})")


# ------------------------------------------------------------- public API --

def fitts_duration(distance: float, width: float,
                   a: float = 0.10, b: float = 0.12) -> float:
    """Fitts's law: time to hit a target of ``width`` at ``distance``."""
    if width <= 0:
        raise ValueError("width must be positive")
    if distance <= 0:
        return float(a)
    return float(a) + float(b) * math.log2(distance / width + 1.0)


def plan_move(start, end, *, target_width: float = 40.0, seed: int = 0,
              duration: float | None = None, overshoot: bool = True,
              bounds: tuple[float, float] | None = None) -> Move:
    """Plan a calm, human-looking pointer move from ``start`` to ``end``."""
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    d = math.hypot(dx, dy)

    rng = random.Random(seed)

    # A move of a couple of pixels is not a move at all.
    if d < 2.0:
        return Move((sx, sy), (ex, ey), 0.0, d=d, ux=0.0, uy=0.0,
                    vx=0.0, vy=0.0, bounds=bounds)

    ux, uy = dx / d, dy / d
    # Perpendicular (90 deg clockwise) unit vector.
    vx, vy = -uy, ux

    # With bounds, pick the side of the chord that has room for the bow and keep
    # the overshoot inside the frame, so clamping never flattens the arc.
    room_past = float("inf")
    if bounds is not None:
        bw, bh = float(bounds[0]), float(bounds[1])

        def _room(px, py, ax, ay):
            r = float("inf")
            if ax > 0.0:
                r = min(r, (bw - px) / ax)
            elif ax < 0.0:
                r = min(r, px / (-ax))
            if ay > 0.0:
                r = min(r, (bh - py) / ay)
            elif ay < 0.0:
                r = min(r, py / (-ay))
            return max(0.0, r)

        room_p = room_m = float("inf")
        for i in range(21):
            u = i / 20.0
            px, py = sx + u * dx, sy + u * dy
            room_p = min(room_p, _room(px, py, vx, vy))
            room_m = min(room_m, _room(px, py, -vx, -vy))
        room_past = _room(ex, ey, ux, uy)

    k = rng.uniform(0.9, 1.1)
    dur = float(duration) if duration is not None else k * fitts_duration(d, target_width)
    if dur <= 0.0:
        return Move((sx, sy), (ex, ey), 0.0, d=d, ux=ux, uy=uy,
                    vx=vx, vy=vy, bounds=bounds)

    # Optional overshoot past the target followed by a settle back.  The stroke
    # phase carries the bulk of the move, so the speed keeps one dominant hump
    # and a much smaller settle hump (requirement M7).
    if overshoot and d >= 300.0:
        cap = min(0.06 * d, 30.0)
        low = min(cap, max(4.0, 0.02 * d))
        ov = rng.uniform(low, cap)
        tau1 = rng.uniform(0.68, 0.80)
        ov = min(ov, room_past)
        if ov <= 0.5:
            ov = 0.0
            tau1 = 1.0
    else:
        ov = 0.0
        tau1 = 1.0

    # Exactly one bend: a single-signed bow of the chord, deepest at the middle
    # of the chord (M12).  The amplitude stays well below the peak stroke speed,
    # so the sideways motion never adds a second, comparable speed hump.
    sign = 1.0 if rng.random() < 0.5 else -1.0
    amp = rng.uniform(0.03, 0.13) * d
    r1 = rng.uniform(1.0, 2.4)
    r2 = rng.uniform(1.0, 2.4)
    if bounds is not None:
        room = room_p if sign > 0.0 else room_m
        if amp > room:
            other = room_m if sign > 0.0 else room_p
            if other >= amp:
                sign = -sign
            else:
                sign = 1.0 if room_p >= room_m else -1.0
                amp = max(room_p, room_m) * 0.99

    # Short moves have few samples at 240 fps, so keep the timing asymmetry
    # small there (it costs the acceleration budget of requirement M7).
    warp = rng.uniform(-0.5, 0.5) * min(1.0, dur / 0.5)

    return Move((sx, sy), (ex, ey), dur, d=d, ux=ux, uy=uy, vx=vx, vy=vy,
                amp=sign * amp, r1=r1, r2=r2, a=warp, ov=ov, tau1=tau1,
                bounds=bounds)
