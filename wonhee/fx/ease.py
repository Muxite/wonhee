"""Easing curves and keyframes: t in 0..1 -> 0..1, and values over time.

The standard Penner / CSS curves (Robert Penner's equations, BSD-licensed idea, written fresh): a dozen lines, not a
package. Used by punch-in, callouts and loupes so a move settles instead of stopping dead.
"""
from __future__ import annotations

import math
from bisect import bisect_right


def _out_back(t: float, s: float = 1.70158) -> float:
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


CURVES = {
    "linear": lambda t: t,
    "in": lambda t: t * t * t,
    "out": lambda t: 1 - (1 - t) ** 3,
    "in_out": lambda t: 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2,
    "smooth": lambda t: t * t * (3 - 2 * t),
    "out_back": _out_back,          # overshoot then settle: pops, stickers
    "out_expo": lambda t: 1.0 if t >= 1 else 1 - 2 ** (-10 * t),   # snap: punch-ins
    "out_sine": lambda t: math.sin(t * math.pi / 2),
}


def ease(t: float, curve: str = "in_out") -> float:
    if curve not in CURVES:
        raise ValueError(f"unknown curve {curve!r}; known: {', '.join(CURVES)}")
    return float(CURVES[curve](min(1.0, max(0.0, t))))


def keyframes(keys: list[tuple[float, float]], t: float, curve: str = "in_out") -> float:
    """Value at time t from sorted (time, value) keys, eased between neighbours, held outside."""
    if not keys:
        raise ValueError("no keyframes")
    ts = [k[0] for k in keys]
    i = bisect_right(ts, t)
    if i == 0:
        return keys[0][1]
    if i == len(keys):
        return keys[-1][1]
    (t0, v0), (t1, v1) = keys[i - 1], keys[i]
    return v0 + (v1 - v0) * ease((t - t0) / max(t1 - t0, 1e-9), curve)


def smooth_path(xs: list[float | None], sigma: float = 2.0) -> list[float]:
    """Gaussian-smooth a per-frame value, filling None gaps by holding the neighbours (a lost track frame)."""
    vals, last = [], None
    for x in xs:
        last = x if x is not None else last
        vals.append(last)
    first = next((v for v in vals if v is not None), 0.0)
    vals = [first if v is None else v for v in vals]
    if sigma <= 0 or len(vals) < 2:
        return [float(v) for v in vals]
    r = max(1, int(3 * sigma))
    w = [math.exp(-(k * k) / (2 * sigma * sigma)) for k in range(-r, r + 1)]
    out = []
    for i in range(len(vals)):
        acc = tot = 0.0
        for k, wk in zip(range(-r, r + 1), w):
            j = min(len(vals) - 1, max(0, i + k))
            acc += vals[j] * wk
            tot += wk
        out.append(acc / tot)
    return out
