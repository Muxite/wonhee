"""Reference One Euro filter (stdlib, scalar), written by the local intern against held-out tests (19/19, 2026-12-15).
Used only as an oracle for the vectorised wonhee.edit.fruitface.one_euro.

A low-pass filter whose cutoff frequency rises with the speed of the signal:
slow (or constant) samples are smoothed heavily, fast changes are passed
through with little lag.  Standard library only, Python 3.12.

    alpha(cutoff, te) = 1 / (1 + tau / te),  tau = 1 / (2*pi*cutoff)
    dx      = (x - x_prev_filtered) / te
    dx_hat  = lowpass(dx, alpha(d_cutoff, te))        (derivative state starts at 0)
    cutoff  = min_cutoff + beta * abs(dx_hat)
    x_hat   = lowpass(x, alpha(cutoff, te))

where lowpass(v, a) = a*v + (1-a)*previous_output.
"""

from __future__ import annotations

import math

TWO_PI = 2.0 * math.pi


def _is_real_number(v) -> bool:
    """True for ints/floats (bools excluded) that are finite."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _check_params(freq, min_cutoff, beta, d_cutoff) -> None:
    if not _is_real_number(freq) or freq <= 0:
        raise ValueError(f"freq must be > 0, got {freq!r}")
    if not _is_real_number(min_cutoff) or min_cutoff <= 0:
        raise ValueError(f"min_cutoff must be > 0, got {min_cutoff!r}")
    if not _is_real_number(d_cutoff) or d_cutoff <= 0:
        raise ValueError(f"d_cutoff must be > 0, got {d_cutoff!r}")
    if not _is_real_number(beta) or beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta!r}")


class OneEuroFilter:
    """One Euro filter for a single scalar channel.

    ``freq`` is the nominal sampling rate (samples per second).  When ``f(x)``
    is called without a timestamp the sample is assumed to be ``1/freq``
    seconds after the previous one.  Passing an explicit timestamp ``t``
    (seconds, strictly increasing) lets the filter cope with irregular
    sampling and with gaps; a later call without ``t`` simply advances the
    clock by ``1/freq``.
    """

    def __init__(self, freq, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        _check_params(freq, min_cutoff, beta, d_cutoff)
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self) -> None:
        """Forget everything: the next sample is returned unchanged."""
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    # ---------------------------------------------------------------- maths
    @staticmethod
    def _alpha(cutoff, te):
        tau = 1.0 / (TWO_PI * cutoff)
        return 1.0 / (1.0 + tau / te)

    def _stamp(self, t):
        """Resolve a (possibly missing) timestamp, enforcing strict ordering."""
        if t is None:
            base = 0.0 if self.t_prev is None else self.t_prev
            return base + 1.0 / self.freq
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"t must be a finite number, got {t!r}")
        if self.t_prev is not None and t <= self.t_prev:
            raise ValueError(
                f"timestamps must strictly increase: {t} after {self.t_prev}"
            )
        return t

    def __call__(self, x, t=None) -> float:
        if not _is_real_number(x):
            raise ValueError(f"sample must be a real number, got {x!r}")
        x = float(x)
        t = self._stamp(t)

        if self.x_prev is None:
            # R2: the first sample is returned unchanged.
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x

        te = t - self.t_prev
        if te <= 0:
            raise ValueError(f"sample interval te must be > 0, got {te}")

        # Raw derivative, referenced to the *filtered* previous value.
        dx = (x - self.x_prev) / te

        # Low-pass the derivative (its state starts at 0).
        a_d = self._alpha(self.d_cutoff, te)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        # Speed-dependent cutoff, then filter the sample.
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, te)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class OneEuroVec:
    """n independent OneEuroFilter channels fed one list/tuple per call."""

    def __init__(self, n, freq, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        _check_params(freq, min_cutoff, beta, d_cutoff)
        self.n = n
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.channels = [
            OneEuroFilter(freq, min_cutoff, beta, d_cutoff) for _ in range(n)
        ]

    def reset(self) -> None:
        for ch in self.channels:
            ch.reset()

    def __call__(self, x, t=None) -> list:
        if isinstance(x, (list, tuple)):
            if len(x) != self.n:
                raise ValueError(
                    f"expected {self.n} values per sample, got {len(x)}"
                )
        else:
            raise ValueError(
                f"expected a sequence of {self.n} values, got {x!r}"
            )
        return [ch(xi, t) for ch, xi in zip(self.channels, x)]


def smooth_series(values, freq, min_cutoff=1.0, beta=0.0, d_cutoff=1.0,
                  times=None):
    """Filter a whole sequence.

    ``values`` may be floats (or ints) or equal-length lists/tuples of
    floats.  ``None`` entries are gaps: they come back as ``None`` and do not
    update the filter state -- the sample interval of the next real sample
    spans the gap.  ``times`` is an optional per-index timestamp sequence
    (strictly increasing); without it every index advances the clock by
    ``1/freq``.
    """
    vals = list(values)
    n = len(vals)
    if n == 0:
        return []

    if times is not None:
        times = list(times)
        if len(times) != n:
            raise ValueError(
                f"times must have the same length as values "
                f"({len(times)} != {n})"
            )
        prev = None
        for i, ti in enumerate(times):
            if not _is_real_number(ti):
                raise ValueError(f"times[{i}] must be a real number, got {ti!r}")
            if prev is not None and ti <= prev:
                raise ValueError(
                    f"times must strictly increase: times[{i}]={ti} "
                    f"after {prev}"
                )
            prev = ti

    first = next((v for v in vals if v is not None), None)
    if first is None:
        return [None] * n

    if isinstance(first, (list, tuple)):
        size = len(first)
        filt = OneEuroVec(size, freq, min_cutoff, beta, d_cutoff)
    else:
        filt = OneEuroFilter(freq, min_cutoff, beta, d_cutoff)

    out = []
    dt = 1.0 / float(freq)
    for i, v in enumerate(vals):
        if v is None:
            out.append(None)
            continue
        t = times[i] if times is not None else i * dt
        out.append(filt(v, t))
    return out
