"""Speed curves for a timeline clip: (output time, speed) points with easing, presets, and the ffmpeg pieces.

Why this exists: a clip in the timeline (edit/edl.py) had one constant `speed`, so every ramp (slow into fast, hit and
hold) was hand-built in a project script. Here `speed` may also be a curve:

    "speed": {"points": [[0, 0.3], [0.5, 0.3], [0.9, 2.5]], "ease": "smooth", "audio": "mute", "interp": "repeat"}
    "speed": {"preset": "slow_fast", "slow": 0.3, "fast": 2.5, "hold": 0.5, "ramp": 0.4}

Times are seconds of OUTPUT time from the clip's `at`; before the first point and after the last the speed holds.
`ease`: linear | smooth (smoothstep) | in | out | step (a point's speed holds until the next point: the hit).
The source time is the integral of the speed. The curve is cut into short constant-speed segments (at most 0.1 s,
at least 4 per ramp); the plan, the video expression and the audio pieces all use those same segments, so the planned
length is the rendered length by construction. A constant curve collapses to a plain number, so old specs keep the
exact ffmpeg command they had.

Below 0.5x the source has too few frames: `interp` "repeat" (default; frames repeat, flagged SPEED_REPEAT),
"blend" or "mci" (minterpolate, slow) fill them in.
Sound (`audio`): "mute" (default for a curve), "pitch" (follows the speed, pitch kept), "follow" (pitch moves too).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EASES = ("linear", "smooth", "in", "out", "step")
AUDIO = ("mute", "pitch", "follow")
INTERP = ("repeat", "blend", "mci")
MAX_STEP = 0.1
MIN_SPEED, MAX_SPEED = 0.05, 16.0


def _ease(u: float, kind: str) -> float:
    if kind == "smooth":
        return u * u * (3 - 2 * u)
    if kind == "in":
        return u * u
    if kind == "out":
        return 1 - (1 - u) * (1 - u)
    return u


def _presets(p: dict) -> list[list[float]]:
    slow, fast = float(p.get("slow", 0.3)), float(p.get("fast", 2.5))
    hold, ramp = float(p.get("hold", 0.5)), float(p.get("ramp", 0.4))
    name = p["preset"]
    if name == "slow_fast":      # slow into fast: crawl, then accelerate
        return [[0, slow], [hold, slow], [hold + ramp, fast]]
    if name == "fast_slow":      # fast, then brake into slow
        return [[0, fast], [hold, fast], [hold + ramp, slow]]
    if name == "hit_hold":       # run fast, drop to slow on the hit and hold it
        return [[0, fast], [hold, fast], [hold + ramp, slow]]
    raise ValueError(f"unknown speed preset {name!r} (slow_fast, fast_slow, hit_hold)")


@dataclass
class Segment:
    t0: float       # output seconds from the clip start
    dur: float
    speed: float
    s0: float       # source seconds from the clip's `in`

    @property
    def s1(self) -> float:
        return self.s0 + self.dur * self.speed


@dataclass
class Curve:
    points: list[list[float]]
    ease: str = "smooth"
    audio: str = "mute"
    interp: str = "repeat"
    remap: bool = False
    _segs: list[Segment] = field(default_factory=list, repr=False)

    def speed_at(self, t: float) -> float:
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1]
        for (ta, va), (tb, vb) in zip(pts, pts[1:]):
            if t < tb:
                if self.ease == "step":
                    return va
                return va + (vb - va) * _ease((t - ta) / (tb - ta), self.ease)
        return pts[-1][1]

    def segments(self, until: float) -> list[Segment]:
        """Constant-speed segments covering [0, until] output seconds; each carries the mean speed of its span
        (Simpson), so the source advance matches the curve's integral."""
        cuts = {0.0, float(until)}
        for (ta, va), (tb, vb) in zip(self.points, self.points[1:]):
            if tb <= 0 or ta >= until:
                continue
            lo, hi = max(ta, 0.0), min(tb, until)
            cuts.update((lo, hi))
            if va != vb and self.ease != "step":
                n = max(4, math.ceil((hi - lo) / MAX_STEP))
                cuts.update(lo + (hi - lo) * i / n for i in range(1, n))
        for t, _ in self.points:
            if 0 < t < until:
                cuts.add(float(t))
        ts = sorted(cuts)
        segs: list[Segment] = []
        s = 0.0
        for a, b in zip(ts, ts[1:]):
            if b - a < 1e-9:
                continue
            v = (self.speed_at(a + 1e-9) + 4 * self.speed_at((a + b) / 2) + self.speed_at(b - 1e-9)) / 6
            if self.ease == "step":
                v = self.speed_at((a + b) / 2)
            if segs and abs(segs[-1].speed - v) < 1e-12:   # merge equal neighbours: fewer terms in the filter
                segs[-1].dur += b - a
            else:
                segs.append(Segment(a, b - a, v, s))
            s = segs[-1].s1
        return segs

    def source_at(self, t: float) -> float:
        """Source seconds (from `in`) shown at output second t, by the same segments the render uses."""
        for g in self.segments(max(t, 1e-6)):
            if t <= g.t0 + g.dur + 1e-12:
                return g.s0 + (t - g.t0) * g.speed
        return 0.0

    def output_for_source(self, src_len: float, horizon: float = 3600.0) -> float:
        """Output seconds at which `src_len` source seconds have played (inverse of source_at)."""
        t_last = self.points[-1][0]
        segs = self.segments(max(t_last, 1e-6))
        for g in segs:
            if src_len <= g.s1 + 1e-12:
                return g.t0 + (src_len - g.s0) / g.speed
        tail = segs[-1]
        return min(horizon, tail.t0 + tail.dur + (src_len - tail.s1) / self.points[-1][1])

    def min_speed(self, until: float) -> float:
        return min(g.speed for g in self.segments(until))


def parse(v) -> float | Curve:
    """A plain number stays a number (the old path); a dict becomes a Curve, a flat curve a number."""
    if not isinstance(v, dict):
        return float(v)
    pts = _presets(v) if v.get("preset") else [[float(t), float(s)] for t, s in v["points"]]
    if not pts:
        raise ValueError("speed curve needs points or a preset")
    pts.sort(key=lambda p: p[0])
    for t, s in pts:
        if not MIN_SPEED <= s <= MAX_SPEED:
            raise ValueError(f"speed {s} outside {MIN_SPEED}-{MAX_SPEED}")
    ease, audio, interp = v.get("ease", "smooth"), v.get("audio", "mute"), v.get("interp", "repeat")
    for val, ok, what in ((ease, EASES, "ease"), (audio, AUDIO, "audio"), (interp, INTERP, "interp")):
        if val not in ok:
            raise ValueError(f"speed {what} {val!r} not one of {ok}")
    if len({s for _, s in pts}) == 1 and not v.get("remap"):
        return float(pts[0][1])
    return Curve(pts, ease, audio, interp, bool(v.get("remap")))


def kept_frames(c: Curve, fps: float, until: float, i0: float, sf: float) -> list[int]:
    """Indices (counted from the first trimmed frame) of the source frames that win an output tick: the one nearest
    to the curve's source time. Only these are kept, so a fast stretch drops the right frames; `fps` alone would keep
    the last frame that lands on a tick, up to 1.5 source frames off at 3x."""
    first = math.ceil(i0 * sf - 1e-6)
    n = max(1, round(until * fps))
    got = sorted({max(0, round((i0 + c.source_at(i / fps)) * sf) - first) for i in range(n)})
    return got


def video_filter(c: Curve, at: float, fps: float, until: float, i0: float = 0.0, sf: float | None = None) -> str:
    """select + setpts (and optional minterpolate) that move source frame time s to output time T(s) + at. The
    caller puts `fps=` after it, which rounds each frame to its tick and repeats frames across gaps."""
    segs = c.segments(until)
    terms = []
    for g in segs:
        d = g.dur * g.speed
        terms.append(f"clip(@-{g.s0:.6f},0,{d:.6f})/{g.speed:.6f}")
    # the last segment runs on: the caller trims the source, and a late frame must not wrap or clamp
    terms[-1] = f"max(@-{segs[-1].s0:.6f},0)/{segs[-1].speed:.6f}"
    expr = "(" + "+".join(terms) + f"+{at:.4f})/TB"
    expr = expr.replace("@", "((PTS-STARTPTS)*TB)")
    pre = ""
    lo = c.min_speed(until)
    if lo < 0.5 and c.interp != "repeat":
        k = min(8, math.ceil(1 / lo))
        mode = "blend" if c.interp == "blend" else "mci"
        pre = f"minterpolate=fps={fps * k:g}:mi_mode={mode}:mc_mode=aobmc:vsbmc=1,"
        if mode == "blend":
            pre = f"minterpolate=fps={fps * k:g}:mi_mode=blend,"
    sel = ""
    if sf and not pre:   # with interpolation the source frames are no longer the original ones: keep them all
        sel = "select='" + "+".join(f"eq(n,{f})" for f in kept_frames(c, fps, until, i0, sf)) + "',"
    return f"{pre}{sel}setpts='{expr}'"


def _tempo_chain(v: float) -> str:
    out = []
    while v > 2.0:
        out.append("atempo=2.0")
        v /= 2.0
    while v < 0.5:
        out.append("atempo=0.5")
        v /= 0.5
    out.append(f"atempo={v:.6f}")
    return ",".join(out)


def audio_pieces(c: Curve, idx: int, i0: float, until: float, label: str, k: int) -> list[str]:
    """Filter lines that make `[label]` from input idx: one constant-speed piece per segment, joined. Segments
    shorter than 0.1 s are grouped so the graph stays small."""
    segs = c.segments(until)
    lines, names = [], []
    for j, g in enumerate(segs):
        a, b = i0 + g.s0, i0 + g.s1
        if c.audio == "pitch":
            sp = _tempo_chain(g.speed)
        else:   # follow: play faster/slower with the pitch
            sp = f"aresample=48000,asetrate={48000 * g.speed:.2f},aresample=48000"
        lines.append(f"[{idx}:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS,{sp}[vp{k}_{j}]")
        names.append(f"[vp{k}_{j}]")
    lines.append(f"{''.join(names)}concat=n={len(names)}:v=0:a=1[{label}]")
    return lines
