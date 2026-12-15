"""camera.py - a calm virtual camera that leads the viewer's eye.

Given a list of Focus events (when and where something happens in a W x H frame),
plan_camera() builds a CameraPath: a list of keyframes (t, cx, cy, zoom) plus an
evaluator that returns the camera state at any time t.

Design notes
------------
* The camera state is the crop centre (cx, cy) and a zoom factor.  The view rect is
  W/zoom x H/zoom centred on (cx, cy).  Every state is clamped so the view rect is
  always fully inside the frame (C2), and clamping is applied at *every* evaluation,
  not only at keyframes.
* Focuses are merged (C8), framed (C3), optionally ignored when they fall inside the
  central deadzone of the current view (C7), then scheduled.
* Each focus produces at most two keyframes: the arrival keyframe (arriving at
  ``t - lead/2``, C5) and the end of the hold (``t + 0.5``, C4).  Hence
  ``len(keyframes) <= 2 * len(focuses) + 2`` (C9).
* Between keyframes the state follows a smootherstep S-curve.  The move duration is
  chosen so that the sampled speed never exceeds the pan/zoom caps (C6); if the
  window is too short the move simply arrives late instead of breaking a cap.

Standard library only, Python 3.12.

Written by the local intern (Qwen3.8-Flash-Next via Hermes) as work package `camera`, 2026-12-15: passed the
held-out suite (now tests/demo_reqs/test_camera_reqs.py) in round 1; spec in automax
services/intern/packages/camera/SPEC.md. Integrated unchanged apart from this paragraph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

__all__ = ["Focus", "CameraPath", "plan_camera"]

# Peak derivative of the smootherstep curve 6u^5-15u^4+10u^3  is 15/8 = 1.875.
_CURVE_PEAK = 15.0 / 8.0
# A hair above the peak, so the schedule always leaves margin under the caps.
_SAFE_PEAK = 1.9
_EPS = 1e-9
_WELL_SEPARATED = 3.0

Rect = Tuple[float, float, float, float]
State = Tuple[float, float, float]


@dataclass(frozen=True)
class Focus:
    """One "action" the camera should be looking at."""

    t: float
    rect: tuple[float, float, float, float]
    zoom: Optional[float] = None


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value to [lo, hi].  Degenerate intervals collapse to their midpoint."""
    if lo > hi:
        return 0.5 * (lo + hi)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _curve(u: float) -> float:
    """Smootherstep: an S-curve with zero derivative at both ends."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _padded(rect: Rect, margin: float) -> Rect:
    x, y, w, h = rect
    pad = margin * max(w, h, 40.0)
    return (x - pad, y - pad, w + 2.0 * pad, h + 2.0 * pad)


def _zoom_to_fit(rect: Rect, W: float, H: float) -> float:
    """Largest zoom at which rect fits inside the view (unbounded above)."""
    _, _, w, h = rect
    w = max(w, 1e-9)
    h = max(h, 1e-9)
    return min(W / w, H / h)


def _clamp_centre(cx: float, cy: float, zoom: float, W: float, H: float) -> tuple[float, float]:
    half_w = W / (2.0 * zoom)
    half_h = H / (2.0 * zoom)
    return _clamp(cx, half_w, W - half_w), _clamp(cy, half_h, H - half_h)


def _target_state(rect: Rect, wanted_zoom: Optional[float], W: float, H: float,
                  min_zoom: float, max_zoom: float, margin: float) -> State:
    """Target (cx, cy, zoom) for one focus, per C3."""
    pad_rect = _padded(rect, margin)
    if wanted_zoom is None:
        zoom = min(max_zoom, _zoom_to_fit(pad_rect, W, H))
    else:
        zoom = wanted_zoom
    zoom = _clamp(float(zoom), min_zoom, max_zoom)
    px, py, pw, ph = pad_rect
    cx, cy = _clamp_centre(px + pw / 2.0, py + ph / 2.0, zoom, W, H)
    return (cx, cy, zoom)


def _in_deadzone(rect: Rect, state: State, W: float, H: float,
                 deadzone: float, margin: float) -> bool:
    """True when the focus's padded rect sits inside the central deadzone of state."""
    cx, cy, zoom = state
    view_w = W / zoom
    view_h = H / zoom
    dz_w = deadzone * view_w
    dz_h = deadzone * view_h
    px, py, pw, ph = _padded(rect, margin)
    return (px >= cx - dz_w / 2.0 - _EPS and px + pw <= cx + dz_w / 2.0 + _EPS
            and py >= cy - dz_h / 2.0 - _EPS and py + ph <= cy + dz_h / 2.0 + _EPS)


def _move_need(a: State, b: State, W: float, max_pan_speed: float, max_zoom_speed: float) -> float:
    """Shortest duration (s) for an eased a->b move that respects the caps."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    need = 0.0
    pan_cap = max_pan_speed * W
    if pan_cap > 0.0:
        need = max(need, _SAFE_PEAK * math.hypot(dx, dy) / pan_cap)
        # Keeping the view inside the frame while the zoom changes drags the centre:
        # |d(cx_clamped)/dt| <= W * |dzoom/dt| / (2 * zoom^2).
        zmin = min(a[2], b[2])
        if zmin > 0.0 and max_pan_speed > 0.0:
            need = max(need, _SAFE_PEAK * abs(dz) / (2.0 * zmin * zmin * max_pan_speed))
    if max_zoom_speed > 0.0:
        need = max(need, _SAFE_PEAK * abs(dz) / max_zoom_speed)
    return need


class CameraPath:
    """A planned camera path: keyframes plus an evaluator."""

    def __init__(self, keyframes: list[tuple[float, float, float, float]],
                 W: float, H: float, min_zoom: float, max_zoom: float, duration: float) -> None:
        self.keyframes = keyframes
        self.W = W
        self.H = H
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom
        self.duration = duration

    def _state(self, t: float) -> State:
        kf = self.keyframes
        if t <= kf[0][0]:
            _, cx, cy, zoom = kf[0]
            return (cx, cy, zoom)
        if t >= kf[-1][0]:
            _, cx, cy, zoom = kf[-1]
            return (cx, cy, zoom)

        lo, hi = 0, len(kf) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if kf[mid][0] <= t:
                lo = mid
            else:
                hi = mid

        t0, cx0, cy0, z0 = kf[lo]
        t1, cx1, cy1, z1 = kf[lo + 1]
        span = t1 - t0
        if span <= 0.0:
            return (cx1, cy1, z1)

        u = _curve((t - t0) / span)
        cx = cx0 + (cx1 - cx0) * u
        cy = cy0 + (cy1 - cy0) * u
        zoom = _clamp(z0 + (z1 - z0) * u, self.min_zoom, self.max_zoom)
        cx, cy = _clamp_centre(cx, cy, zoom, self.W, self.H)
        return (cx, cy, zoom)

    def at(self, t: float) -> tuple[float, float, float]:
        """Camera state (cx, cy, zoom) at time t."""
        t = float(t)
        if t < 0.0:
            t = 0.0
        elif t > self.duration:
            t = self.duration
        return self._state(t)

    def view_rect(self, t: float) -> tuple[float, float, float, float]:
        """The crop (x, y, w, h) in frame pixels at time t."""
        cx, cy, zoom = self.at(t)
        w = self.W / zoom
        h = self.H / zoom
        return (cx - w / 2.0, cy - h / 2.0, w, h)


def plan_camera(focuses: list[Focus], *, size: tuple[int, int], duration: float,
                min_zoom: float = 1.0, max_zoom: float = 2.5, margin: float = 0.15,
                lead: float = 0.4, max_pan_speed: float = 0.9,
                max_zoom_speed: float = 1.5, deadzone: float = 0.6,
                min_gap: float = 0.6) -> CameraPath:
    """Build a CameraPath for the given focus events."""
    W, H = float(size[0]), float(size[1])
    duration = max(0.0, float(duration))
    min_zoom = float(min_zoom)
    max_zoom = float(max_zoom)
    if min_zoom > max_zoom:
        min_zoom, max_zoom = max_zoom, min_zoom
    min_zoom = max(min_zoom, 1e-6)
    margin = max(0.0, float(margin))
    lead = max(0.0, float(lead))
    max_pan_speed = max(1e-9, float(max_pan_speed))
    max_zoom_speed = max(1e-9, float(max_zoom_speed))
    deadzone = float(deadzone)
    min_gap = float(min_gap)

    # --- C8: merge consecutive focuses that are closer than min_gap -------------
    items: list[tuple[float, Rect, Optional[float]]] = []
    for f in sorted(focuses, key=lambda f: f.t):
        rect = tuple(float(v) for v in f.rect)
        if items and (f.t - items[-1][0]) < min_gap:
            t0, r0, z0 = items[-1]
            x, y, w, h = r0
            x2, y2, w2, h2 = rect
            nx = min(x, x2)
            ny = min(y, y2)
            nw = max(x + w, x2 + w2) - nx
            nh = max(y + h, y2 + h2) - ny
            items[-1] = (t0, (nx, ny, nw, nh), z0 if z0 is not None else f.zoom)
        else:
            items.append((float(f.t), rect, f.zoom))

    # --- C3 + C7: targets, with deadzone focuses collapsed to "stay put" -------
    targets: list[State] = []
    current: State = (W / 2.0, H / 2.0, min_zoom)
    for t, rect, wanted in items:
        target = _target_state(rect, wanted, W, H, min_zoom, max_zoom, margin)
        if _in_deadzone(rect, current, W, H, deadzone, margin):
            zoom_now = current[2]
            if abs(target[2] - zoom_now) <= 0.10 * zoom_now + _EPS:
                target = current
        targets.append(target)
        current = target

    # --- which focuses are "well separated" (C4) -------------------------------
    n = len(items)
    well = []
    for i, (t, _, _) in enumerate(items):
        prev = items[i - 1][0] if i > 0 else 0.0
        nxt = items[i + 1][0] if i + 1 < n else None
        well.append((t - prev >= _WELL_SEPARATED - _EPS)
                    and (nxt is None or nxt - t >= _WELL_SEPARATED - _EPS))

    # --- C9: schedule -------------------------------------------------------------
    keyframes: list[tuple[float, float, float, float]] = [(0.0, W / 2.0, H / 2.0, min_zoom)]
    prev_end = 0.0

    budget = 2 * len(focuses) + 2

    # A well separated first focus is still preceded by "t = 0", so the first move
    # does not begin before 0.5 s - but only when there is room for that hold without
    # making the arrival late.
    if items and well[0] and items[0][0] > 0.0 and duration > 0.5 and budget >= 4:
        first_start = min(0.5, duration)
        first_state = (W / 2.0, H / 2.0, min_zoom)
        if first_start + _move_need(first_state, targets[0], W, max_pan_speed, max_zoom_speed) \
                <= items[0][0] - lead / 2.0 + 1e-12:
            keyframes.append((first_start, *first_state))
            prev_end = first_start

    for i, ((t, rect, wanted), target) in enumerate(zip(items, targets)):
        now = (keyframes[-1][1], keyframes[-1][2], keyframes[-1][3])
        if abs(target[0] - now[0]) < 1e-12 and abs(target[1] - now[1]) < 1e-12 \
                and abs(target[2] - now[2]) < 1e-12:
            # C7: nothing to do; keep the hold boundary so the next move is not early.
            if well[i]:
                hold_end = min(max(prev_end, t + 0.5), duration)
                if hold_end > prev_end:
                    keyframes.append((hold_end, now[0], now[1], now[2]))
                prev_end = hold_end
            continue

        need = _move_need(now, target, W, max_pan_speed, max_zoom_speed)
        start = prev_end
        arrive = t - lead / 2.0
        if arrive < start:
            arrive = start
        if arrive < start + need:
            arrive = start + need          # cannot get there in time: arrive late
        if arrive > duration:
            # The timeline ends before the eased move can finish.  Move only as far
            # as the caps allow instead of breaking them (C6).
            available = duration - start
            if available <= 1e-12:
                continue
            frac = available / need if need > 0.0 else 1.0
            frac = min(1.0, frac)
            cx = now[0] + (target[0] - now[0]) * frac
            cy = now[1] + (target[1] - now[1]) * frac
            cz = now[2] + (target[2] - now[2]) * frac
            cx, cy = _clamp_centre(cx, cy, cz, W, H)
            target = (cx, cy, cz)
            arrive = duration
            if abs(target[0] - now[0]) < 1e-12 and abs(target[1] - now[1]) < 1e-12 \
                    and abs(target[2] - now[2]) < 1e-12:
                continue

        if keyframes and keyframes[-1][0] == arrive:
            keyframes[-1] = (arrive, target[0], target[1], target[2])
        else:
            keyframes.append((arrive, target[0], target[1], target[2]))

        hold_end = arrive
        if well[i]:
            hold_end = max(hold_end, min(t + 0.5, duration))
        if hold_end > arrive:
            keyframes.append((hold_end, target[0], target[1], target[2]))
        prev_end = hold_end

    if duration > keyframes[-1][0] and len(keyframes) + 1 <= budget:
        last = keyframes[-1]
        keyframes.append((duration, last[1], last[2], last[3]))

    # Collapse keyframes that landed on the same instant (keeping the later state).
    merged_kf: list[tuple[float, float, float, float]] = []
    for kf in keyframes:
        if merged_kf and kf[0] == merged_kf[-1][0]:
            merged_kf[-1] = kf
        else:
            merged_kf.append(kf)
    merged_kf.sort(key=lambda k: k[0])

    return CameraPath(merged_kf, W, H, min_zoom, max_zoom, duration)
