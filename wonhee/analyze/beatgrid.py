"""The beat grid of a music bed, measured: tempo, phase, the drum hits by kind, the energy sections, and how far a
cut lands from the beat.

Why: beat-cut reels (`wonhee cut beats`, wakeup-christmas) were timed from a `beat` typed by hand (0.9231 s), and
the 2026-11-29 reference study's beat lists came straight from a beat tracker, jitter and all (±60 ms between
neighbours). Borrowed from video-shotcraft's music-beat-sync method (github.com/Vincentwei1021/video-shotcraft,
references/music-beat-sync.md, read 2026-12-16): do not trust a tracker's tempo number; fit one straight line
t_i = t0 + i*T through the beat-like onsets by least squares, check the half- and double-tempo grids against the real
transients, keep the scores of every candidate, sort hits into kick / snare / hat by band, and after the render
measure every cut against the grid (perceptible past about 3 frames).

Numpy and scipy only (no librosa); CPU, about a second for a 3-minute song. All times are float seconds in the
source file's own clock; rounding to frames happens only in the caller."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from wonhee.analyze.listen import pcm

SR = 22050
HOP = 256                     # 11.6 ms per envelope frame
NFFT = 1024
BPM_LO, BPM_HI = 60.0, 200.0  # the 1x candidate is searched here; 0.5x / 2x may fall outside
TOL = 0.035                   # a grid beat "hits" a transient within 35 ms
BANDS = {"kick": [(40, 160)], "snare": [(150, 500), (1000, 3000)], "hat": [(6000, 11000)]}
MAX_SLAMS, SLAM_GAP_BEATS = 3, 16   # full-frame impacts: at most 3, 16 beats (or a quarter of the song) apart
PERCEPTIBLE_FRAMES = 3.0


@dataclass
class Grid:
    factor: float          # 0.5, 1 or 2 times the measured tempo
    bpm: float
    t0: float              # first beat at or after 0 (s)
    period: float          # T (s)
    match: float           # share of grid beats that land on a real transient
    coverage: float        # share of strong transients that land on a grid beat
    score: float           # harmonic mean of match and coverage
    mean_abs_ms: float     # mean distance from a grid beat to its transient, over the beats that hit
    drift_ms: float        # how far the residuals walk over the whole song (slope x duration)
    first_beat_hits: bool  # beat 0 sits on a real attack


@dataclass
class Hit:
    t: float
    kind: str              # kick | snare | hat
    s: float               # strength 0..1 within its kind
    beat: float            # position on the chosen grid (beat index, may be fractional)


@dataclass
class Section:
    start: float
    end: float
    level: str             # low | mid | high (tertiles of RMS per bar)
    first_beat: int


@dataclass
class BeatGrid:
    duration: float
    grid: Grid
    candidates: list[Grid]
    why: str
    beats: list[float]
    hits: list[Hit]
    slams: list[Hit]       # the few strongest kicks, the only places for a full-frame impact
    sections: list[Section]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def beat_time(self, n: float) -> float:
        return self.grid.t0 + n * self.grid.period


# ------------------------------------------------------------------ envelopes ------------------------------------

def _stft_mag(y: np.ndarray) -> np.ndarray:
    if len(y) < NFFT:
        y = np.pad(y, (0, NFFT - len(y)))
    n = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = y[idx] * np.hanning(NFFT)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1))        # (frames, bins)


def _rise(mag: np.ndarray) -> np.ndarray:
    """Per-bin rise of log magnitude from one frame to the next (half-wave rectified)."""
    lm = np.log1p(100 * mag)
    return np.maximum(0.0, np.diff(lm, axis=0, prepend=lm[:1]))


def _flux(rise: np.ndarray, lo: float = 0, hi: float | None = None) -> np.ndarray:
    """Spectral flux in [lo, hi) Hz: rises in energy, the attacks."""
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    sel = (f >= lo) & (f < (hi or SR / 2))
    d = rise[:, sel].sum(axis=1)
    d -= np.convolve(d, np.ones(16) / 16, mode="same")   # remove the slow loudness trend
    return np.maximum(d, 0.0)


ATTACK_LAG = 0.0157  # s: the flux peaks this long before the attack (calibrated on synthetic kicks, tests)


def _t(frame) -> np.ndarray | float:
    # the flux at frame i compares windows centred at i-1 and i; a Hann window sees the attack before its centre
    return (np.asarray(frame) * HOP + NFFT / 2 - HOP / 2) / SR + ATTACK_LAG


def _peaks(env: np.ndarray, k: float = 1.5, min_gap_s: float = 0.07) -> tuple[np.ndarray, np.ndarray]:
    """Onset frames and strengths: local maxima above median + k * MAD, at least min_gap_s apart. The time is
    refined to a sub-frame position by a parabola through the peak and its neighbours."""
    med = np.median(env)
    mad = np.median(np.abs(env - med)) + 1e-9
    idx, _ = find_peaks(env, height=med + k * mad, distance=max(1, int(min_gap_s * SR / HOP)))
    pos = idx.astype(float)
    for j, i in enumerate(idx):
        if 0 < i < len(env) - 1:
            a, b, c = env[i - 1], env[i], env[i + 1]
            den = a - 2 * b + c
            if den < 0:
                pos[j] = i + 0.5 * (a - c) / den
    return pos, env[idx]


# ------------------------------------------------------------------ tempo and grid --------------------------------

def _periods(onsets: np.ndarray, strength: np.ndarray, k: int = 8) -> list[float]:
    """Candidate beat periods (s): the peaks of phase agreement among the attacks (resultant length of
    exp(2*pi*i*t/T), weighted by strength squared so the loud hits lead), best first. The caller fits and scores
    each one: on the sparse trend beds the single best peak (or an autocorrelation) reads 69.6 or 98.8 BPM where
    the hits sit on a 65 BPM grid (wakeup-christmas, hand grid 0.9231 s)."""
    w = strength ** 2
    Ts = np.arange(60 / BPM_HI, 60 / BPM_LO, 0.0005)
    z = np.abs(np.exp(2j * np.pi * onsets[None, :] / Ts[:, None]) @ w) / w.sum()
    idx, _ = find_peaks(z, distance=8)
    idx = idx[np.argsort(-z[idx])][:k]
    return [float(Ts[i]) for i in idx] or [float(Ts[int(np.argmax(z))])]


def _fit(onsets: np.ndarray, strength: np.ndarray, period: float, duration: float) -> tuple[float, float]:
    """Least-squares line t_i = t0 + i*T through the onsets nearest each beat, after the best phase is found by
    a strength-weighted circular mean. Two passes: the first fit tightens the window for the second."""
    ph = (onsets % period) / period * 2 * math.pi
    t0 = (math.atan2(float((strength * np.sin(ph)).sum()), float((strength * np.cos(ph)).sum()))
          / (2 * math.pi) * period) % period
    T = period
    for win in (0.2, 0.12):
        n = np.round((onsets - t0) / T)
        near = np.abs(onsets - (t0 + n * T)) <= win * T
        # one onset per beat: the strongest
        best: dict[int, tuple[float, float]] = {}
        for t, s, i in zip(onsets[near], strength[near], n[near].astype(int)):
            if i not in best or s > best[i][1]:
                best[i] = (t, s)
        if len(best) < 4:
            break
        i = np.array(sorted(best))
        t = np.array([best[k][0] for k in i])
        A = np.vstack([i, np.ones_like(i)]).T.astype(float)
        (T, t0), *_ = np.linalg.lstsq(A, t, rcond=None)
    t0 = (t0 + TOL) % T - TOL   # a beat a few ms before 0 is beat 0, not a whole period later
    return float(t0), float(T)


def _score(t0: float, T: float, factor: float, onsets: np.ndarray, strength: np.ndarray,
           duration: float) -> Grid:
    beats = np.arange(t0, duration, T)
    if not len(beats) or not len(onsets):
        return Grid(factor, 60 / T, t0, T, 0, 0, 0, 0, 0, False)
    j = np.searchsorted(onsets, beats)
    cand = np.stack([onsets[np.clip(j - 1, 0, len(onsets) - 1)], onsets[np.clip(j, 0, len(onsets) - 1)]])
    d = np.min(np.abs(cand - beats[None, :]), axis=0)
    hit = d <= TOL
    match = float(hit.mean())
    strong = onsets[strength >= 0.5 * np.quantile(strength, 0.95)]
    k = np.round((strong - t0) / T)
    coverage = float((np.abs(strong - (t0 + k * T)) <= TOL).mean()) if len(strong) else 0.0
    score = 2 * match * coverage / (match + coverage) if match + coverage else 0.0
    signed = (cand[np.argmin(np.abs(cand - beats[None, :]), axis=0), np.arange(len(beats))] - beats)[hit]
    drift = 0.0
    if hit.sum() >= 4:
        slope = np.polyfit(beats[hit], signed, 1)[0]
        drift = float(slope * duration * 1000)
    return Grid(factor, round(60 / T, 3), round(t0, 4), round(T, 5), round(match, 3), round(coverage, 3),
                round(score, 3), round(float(np.abs(signed).mean() * 1000), 1) if hit.any() else 0.0,
                round(drift, 1), bool(hit[0]))


# ------------------------------------------------------------------ main entry ------------------------------------

def measure(path: Path | str, t_in: float = 0.0, dur: float | None = None, y: np.ndarray | None = None) -> BeatGrid:
    """Measure the grid of `path` (any file ffmpeg reads) from `t_in` for `dur` seconds. Times in the result are
    relative to `t_in`. Pass `y` (mono float at 22050 Hz) to skip decoding (tests)."""
    if y is None:
        y = pcm(Path(path), SR, t_in, dur)
    duration = len(y) / SR
    if duration < 4:
        raise ValueError(f"need at least 4 s of audio to find a beat, got {duration:.1f} s")
    # a little noise in front at the song's quietest level, so an attack at 0 s still rises out of something and
    # the start of the file itself is not an attack
    pad = NFFT / SR
    q = len(y) // HOP * HOP
    floor = float(np.quantile(np.sqrt((y[:q].reshape(-1, HOP) ** 2).mean(axis=1)), 0.1)) if q else 0.0
    lead = np.random.default_rng(0).normal(0.0, floor, NFFT)
    rise = _rise(_stft_mag(np.concatenate([lead, y])))
    # The grid is chosen on the accents (kick and snare body, under 500 Hz): off-beat hats are real attacks too,
    # and on the full band they make every double-tempo grid look perfect.
    acc = _flux(rise, 30, 500)
    on_f, on_s = _peaks(acc)
    # keep attacks a listener would call a hit: noise and tails peak far below the loud ones
    keep = on_s >= 0.2 * np.quantile(on_s, 0.95) if len(on_s) else on_s.astype(bool)
    on_f, on_s = on_f[keep], on_s[keep]
    onsets = _t(on_f) - pad
    warnings: list[str] = []
    if len(onsets) < 8:
        raise ValueError("almost no attacks in this audio: no beat to measure")

    # fit every candidate period and keep the one whose grid explains the attacks best (the score we report)
    fits = [_fit(onsets, on_s, P, duration) for P in _periods(onsets, on_s)]
    t0, T = max(fits, key=lambda f: _score(f[0], f[1], 1.0, onsets, on_s, duration).score)
    cands = []
    for f in (0.5, 1.0, 2.0):
        TT = T / f
        # each candidate gets its own phase and line fit, so 2x can land on off-beats if they are stronger
        t0f, Tf = _fit(onsets, on_s, TT, duration) if f != 1.0 else (t0, T)
        if abs(Tf - TT) > 0.05 * TT:   # the refit wandered to another tempo: keep the scaled one
            t0f, Tf = (t0 + TOL) % TT - TOL, TT
        cands.append(_score(t0f, Tf, f, onsets, on_s, duration))
    # 2x always covers more transients and 0.5x always matches more beats; prefer 1x unless another candidate
    # is clearly better on the harmonic mean of the two.
    one = cands[1]
    best = max(cands, key=lambda g: g.score + (0.03 if g.factor == 1.0 else 0.0))
    why = (f"{best.factor:g}x chosen: score {best.score:.2f} (match {best.match:.0%}, coverage {best.coverage:.0%}) "
           f"vs " + ", ".join(f"{g.factor:g}x {g.score:.2f}" for g in cands if g is not best))
    if best is not one:
        why += f"; the first estimate ({one.bpm:.1f} BPM) was off by a factor of {best.factor:g}"
    g = best
    if g.score < 0.7:
        warnings.append(f"weak grid (score {g.score:.2f}: {g.match:.0%} of beats land on an attack, {g.coverage:.0%} "
                        f"of the loud attacks land on a beat): tempo may change or the bed has no steady pulse; time "
                        f"cuts to the hits, or measure a shorter stretch")
    if abs(g.drift_ms) > 15:
        warnings.append(f"the grid drifts {g.drift_ms:+.0f} ms over the song: tempo is not constant")
    if not g.first_beat_hits:
        warnings.append("beat 0 is not on an attack (intro or pickup): count from the first hit you hear")
    beats = [round(float(b), 4) for b in np.arange(g.t0, duration, g.period)]

    hits: list[Hit] = []
    for kind, bands in BANDS.items():
        be = sum(_flux(rise, lo, hi) for lo, hi in bands)
        pf, ps = _peaks(be, k=3.0, min_gap_s=0.09)
        if not len(pf):
            continue
        ps = ps / ps.max()
        for t, s in zip(_t(pf) - pad, ps):
            if s >= 0.25:
                hits.append(Hit(round(float(t), 4), kind, round(float(s), 3),
                                round(float((t - g.t0) / g.period), 2)))
    hits.sort(key=lambda h: h.t)

    slams: list[Hit] = []
    gap = min(SLAM_GAP_BEATS, duration / 4 / g.period)   # 16 beats is longer than a whole slow reel
    for h in sorted((h for h in hits if h.kind == "kick"), key=lambda h: -h.s):
        if len(slams) >= MAX_SLAMS:
            break
        if all(abs(h.beat - s.beat) >= gap for s in slams):
            slams.append(h)
    slams.sort(key=lambda h: h.t)

    return BeatGrid(round(duration, 3), g, cands, why, beats, hits, slams, _sections(y, g, duration), warnings)


def _sections(y: np.ndarray, g: Grid, duration: float, bar: int = 4) -> list[Section]:
    """RMS per bar, labelled low / mid / high by tertile, adjacent bars of one level merged."""
    starts = np.arange(g.t0, duration, g.period * bar)
    if len(starts) < 3:
        return [Section(0.0, round(duration, 3), "mid", 0)]
    rms = []
    for s in starts:
        seg = y[int(s * SR): int(min(duration, s + g.period * bar) * SR)]
        rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    lo, hi = np.quantile(rms, [1 / 3, 2 / 3])
    lab = ["low" if r <= lo else "high" if r > hi else "mid" for r in rms]
    out: list[Section] = []
    for k, (s, lv) in enumerate(zip(starts, lab)):
        if out and out[-1].level == lv:
            out[-1].end = round(float(min(duration, s + g.period * bar)), 3)
        else:
            out.append(Section(round(float(s), 3), round(float(min(duration, s + g.period * bar)), 3), lv, k * bar))
    out[0].start = 0.0
    return out


# ------------------------------------------------------------------ cut check -------------------------------------

def cut_errors(bg: BeatGrid, cuts: list[float], fps: float, subdivision: int = 2) -> list[dict]:
    """For each cut time (s, same clock as the grid), the nearest grid line (beat, or half beat when
    subdivision=2) and the nearest real hit, with the errors in frames. `on_beat` is False past 3 frames."""
    hit_t = np.array([h.t for h in bg.hits]) if bg.hits else np.array([])
    rows = []
    for c in cuts:
        n = round((c - bg.grid.t0) / bg.grid.period * subdivision) / subdivision
        gt = bg.beat_time(n)
        row = {"cut": round(c, 4), "beat": n, "grid_t": round(gt, 4),
               "grid_err_frames": round((c - gt) * fps, 2)}
        if len(hit_t):
            j = int(np.argmin(np.abs(hit_t - c)))
            row["hit_t"] = float(hit_t[j])
            row["hit_kind"] = bg.hits[j].kind
            row["hit_err_frames"] = round(float(c - hit_t[j]) * fps, 2)
        row["on_beat"] = abs(row["grid_err_frames"]) <= PERCEPTIBLE_FRAMES
        rows.append(row)
    return rows


def summary(bg: BeatGrid) -> str:
    g = bg.grid
    lines = [f"{g.bpm:.2f} BPM, beat {g.period:.5f} s, first beat {g.t0:.4f} s, {len(bg.beats)} beats in "
             f"{bg.duration:.1f} s",
             f"grid: match {g.match:.0%}, coverage {g.coverage:.0%}, mean error {g.mean_abs_ms:.0f} ms, "
             f"drift {g.drift_ms:+.0f} ms",
             bg.why,
             "slams (the only places for a full-frame impact): " +
             (", ".join(f"{h.t:.2f} s (beat {h.beat:g})" for h in bg.slams) or "none"),
             "sections: " + ", ".join(f"{s.start:.1f}-{s.end:.1f} s {s.level}" for s in bg.sections)]
    counts = {k: sum(1 for h in bg.hits if h.kind == k) for k in BANDS}
    lines.append("hits: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    lines += [f"WARN {w}" for w in bg.warnings]
    return "\n".join(lines)
