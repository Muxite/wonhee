"""cursor.py - human-looking mouse paths for a demo-video recorder.

A move is described by a smooth 2D path from ``start`` to ``end``:

  * the timing is a minimum-jerk profile (slow ends, fast middle),
  * the path bows gently to one side of the chord (exactly one bend),
  * long moves may fly slightly past the target, stop, and settle back.

Standard library only, Python 3.12.

Written by the local intern (Qwen3.8-Flash-Next via Hermes) as work package `cursor`, 2026-12-15: passed the
held-out suite (now tests/demo_reqs/test_cursor_reqs.py) in round 1; spec in automax
services/intern/packages/cursor/SPEC.md. Integrated unchanged apart from this paragraph.
"""

from __future__ import annotations

import math
import random

__all__ = ["fitts_duration", "plan_move", "Move"]


# ---------------------------------------------------------------- profiles --

def _minjerk(tau: float) -> float:
    """Normalised minimum-jerk position profile.

    J(0) = 0, J(1) = 1, J'(0) = J'(1) = 0, J''(0) = J''(1) = 0.
    J(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
    """
    return tau * tau * tau * (10.0 - 15.0 * tau + 6.0 * tau * tau)


def _bump(tau: float, p: float, q: float, peak: float) -> float:
    """Single-signed smooth bump that is 0 at tau=0 and tau=1 with zero slope.

    tau**p * (1-tau)**q, normalised so its maximum is 1.
    """
    return (tau ** p) * ((1.0 - tau) ** q) / peak


# ------------------------------------------------------------------ Move --

class Move:
    """A planned pointer move.  Use ``plan_move`` to build one."""

    __slots__ = (
        "start", "end", "duration",
        "_d", "_ux", "_uy", "_vx", "_vy",
        "_amp", "_p", "_q", "_peak", "_ov", "_tau1",
        "_bminx", "_bmaxx", "_bminy", "_bmaxy",
    )

    def __init__(self, start, end, duration, *, d, ux, uy, vx, vy,
                 amp=0.0, p=2.0, q=2.0, peak=0.0625, ov=0.0, tau1=0.6,
                 bounds=None):
        self.start = (float(start[0]), float(start[1]))
        self.end = (float(end[0]), float(end[1]))
        self.duration = float(duration)
        self._d = float(d)
        self._ux, self._uy = ux, uy
        self._vx, self._vy = vx, vy
        self._amp = amp
        self._p, self._q, self._peak = p, q, peak
        self._ov = ov
        self._tau1 = tau1
        if bounds is None:
            self._bminx = self._bminy = None
            self._bmaxx = self._bmaxy = None
        else:
            w, h = bounds
            self._bminx, self._bmaxx = 0.0, float(w)
            self._bminy, self._bmaxy = 0.0, float(h)

    # ---- geometry helpers ------------------------------------------------
    def _along(self, tau: float) -> float:
        """Signed distance travelled along the chord direction at time fraction tau."""
        d = self._d
        ov = self._ov
        if ov <= 0.0:
            return d * _minjerk(tau)
        tau1 = self._tau1
        if tau < tau1:
            return (d + ov) * _minjerk(tau / tau1)
        return (d + ov) - ov * _minjerk((tau - tau1) / (1.0 - tau1))

    def _deviation(self, tau: float) -> float:
        """Signed perpendicular offset from the chord at time fraction tau."""
        return self._amp * _bump(tau, self._p, self._q, self._peak)

    def at(self, t: float) -> tuple[float, float]:
        """Pointer position at time ``t`` seconds after the move starts."""
        if self.duration <= 0.0:
            return self.end
        if t <= 0.0:
            return self.start
        if t >= self.duration:
            return self.end

        tau = t / self.duration
        a = self._along(tau)
        dev = self._deviation(tau)
        x = self.start[0] + a * self._ux + dev * self._vx
        y = self.start[1] + a * self._uy + dev * self._vy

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

    dur = duration if duration is not None else None
    k = rng.uniform(0.9, 1.1)
    if dur is None:
        dur = k * fitts_duration(d, target_width)
    dur = float(dur)
    if dur <= 0.0:
        return Move((sx, sy), (ex, ey), 0.0, d=d, ux=ux, uy=uy,
                    vx=vx, vy=vy, bounds=bounds)

    # Optional overshoot past the target, followed by a settle back.  The
    # stroke phase keeps the bulk of the move so the speed profile stays a
    # single dominant hump with a small settle hump (requirement M7).
    if overshoot and d >= 300.0:
        cap = min(0.06 * d, 30.0)
        low = min(cap, max(4.0, 0.02 * d))
        ov = rng.uniform(low, cap)
        tau1 = rng.uniform(0.68, 0.80)
    else:
        ov = 0.0
        tau1 = 1.0

    # Exactly one bend: a single-signed bow of the chord.  The amplitude stays
    # well below the peak stroke speed so the perpendicular motion never adds
    # a second, comparable speed hump.
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if ov > 0.0:
        amp_cap = min(0.09 * d, 0.25 * d * tau1 / (1.0 - tau1))
    else:
        amp_cap = 0.09 * d
    amp = rng.uniform(0.04, min(0.09, amp_cap / d)) * d
    p = float(rng.choice((2, 3)))
    q = 2.0
    peak = (p / (p + q)) ** p * (q / (p + q)) ** q

    return Move((sx, sy), (ex, ey), dur, d=d, ux=ux, uy=uy, vx=vx, vy=vy,
                amp=sign * amp, p=p, q=q, peak=peak, ov=ov, tau1=tau1,
                bounds=bounds)
