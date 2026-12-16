"""Measure a sound's beats, onsets, gaps and drops, so cut times come from the waveform, not a guess.

Why this exists: across the Nov 2026 reels, timing was the biggest cause of correction rounds (about 14 owner
corrections). Agents cannot hear, and the vision model's beat times were wrong: on the Trndsttr reference Gemini said
140 bpm with the drop at 2.8 s, the waveform says 130 bpm with the gap at 3.9 s and the drop at 4.6 s. The grid was
measured by hand per project and hardcoded. This module is the measured answer a timeline snaps to.
Rule: LLMs say *what* happens, this says *when*.

Tempo and beats come from librosa's tracker (it follows small drift, so beats are tracked times, not a rigid grid).
A hand-rolled numpy autocorrelation and onset-chain fit were tried first and gave 74 to 188 bpm on that reference;
librosa gave 129.2. Gaps and drops are ours: a gap is a span far quieter than its surroundings (a pre-drop gap is
rarely digital silence), and a drop is a gap's end, or an energy step, scored by the jump in loudness and low end.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from wonhee.procenv import clean_env

SR = 22050
HOP = 256  # 11.6 ms frames: finer than one video frame at 30 fps


@dataclass
class BeatMap:
    duration: float
    bpm: float | None  # None when no stable pulse was found
    beats: list[float] = field(default_factory=list)  # tracked beat times
    onsets: list[tuple[float, float]] = field(default_factory=list)  # (time, strength 0..1)
    kicks: list[float] = field(default_factory=list)  # low-band onsets, where cuts usually want to land
    gaps: list[tuple[float, float]] = field(default_factory=list)  # quiet spans (pre-drop gaps, end screens)
    drops: list[tuple[float, float]] = field(default_factory=list)  # (time, score), best first
    body: tuple[float, float] = (0.0, 0.0)  # the span treated as the song (leading/trailing gaps trimmed)

    @property
    def inner_gaps(self) -> list[tuple[float, float]]:
        """Gaps inside the song body: not the silence before it starts or the end screen after it."""
        return [(a, b) for a, b in self.gaps if a > self.body[0] + 0.01 and b < self.body[1] - 0.01]

    @property
    def strong_drops(self) -> list[float]:
        """Drops scoring at least half the best, in time order. The first is the drop a meme lands on: ranking by score
        alone picked a louder second drop on the Trndsttr reference (9.24 s, where the trend hits 4.66 s), 2026-11-30."""
        if not self.drops:
            return []
        best = max(sc for _, sc in self.drops)
        return sorted(t for t, sc in self.drops if sc >= 0.5 * best)

    @property
    def main_drop(self) -> float | None:
        return self.strong_drops[0] if self.drops else None

    @property
    def period(self) -> float | None:
        return float(np.median(np.diff(self.beats))) if len(self.beats) > 1 else None

    def snap(self, t: float) -> float:
        """Nearest beat to t (t itself when there are no beats)."""
        if not self.beats:
            return t
        b = np.asarray(self.beats)
        return float(b[np.argmin(np.abs(b - t))])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["period"] = self.period
        d["inner_gaps"] = self.inner_gaps
        return d


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decode any audio or video file to mono float32 at sr."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True, env=clean_env())
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def _spans(mask: np.ndarray, fps: float, min_len: float) -> list[tuple[int, int]]:
    spans, i = [], 0
    while i < mask.size:
        if mask[i]:
            j = i
            while j < mask.size and mask[j]:
                j += 1
            if (j - i) / fps >= min_len:
                spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def _gaps(db: np.ndarray, fps: float, depth: float = 12.0, min_len: float = 0.15) -> list[tuple[int, int]]:
    """Frame spans `depth` dB under the median of the 3 s around them, or 40 dB under the loud part."""
    w = int(3 * fps) | 1
    pad = np.pad(db, w // 2, mode="edge")
    local = np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)
    quiet = (db < local - depth) | (db < np.percentile(db, 95) - 40)
    merged: list[tuple[int, int]] = []
    for a, b in _spans(quiet, fps, min_len):
        if merged and a - merged[-1][1] <= int(0.05 * fps):  # a click inside a gap does not split it
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _drops(db: np.ndarray, low: np.ndarray, fps: float, gaps: list[tuple[int, int]],
           beats: list[float]) -> list[tuple[float, float]]:
    """Candidate drops: gap ends plus the biggest energy steps, scored by loudness and low-end jump over 1.5 s."""
    n, span = db.size, int(1.5 * fps)
    lin = 10 ** (db / 20)

    def jump(i: int) -> float:
        a, b = lin[max(0, i - span):i], lin[i:min(n, i + span)]
        la, lb = low[max(0, i - span):i], low[i:min(n, i + span)]
        if a.size < 4 or b.size < 4:
            return 0.0
        return float(np.log((b.mean() + 1e-6) / (a.mean() + 1e-6)) + 2 * (lb.mean() - la.mean()))

    ends = {e for _, e in gaps}
    starts = [a for a, _ in gaps]
    step = max(1, int(0.25 * fps))
    cands = ends | {i for _, i in sorted(((jump(i), i) for i in range(span, n - span, step)), reverse=True)[:5]}
    best: dict[float, float] = {}
    for i in cands:
        if any(0 < s - i < int(0.6 * fps) for s in starts):
            continue  # loud for under 0.6 s then quiet again: a hit before a gap, not a drop
        score = jump(i) + (0.5 if i in ends else 0.0)
        if score <= 0.3:
            continue
        t = i / fps
        if beats:  # a drop sits on a beat; snap if one is within 80 ms
            b = min(beats, key=lambda x: abs(x - t))
            if abs(b - t) <= 0.08:
                t = b
        t = round(float(t), 3)
        best[t] = max(best.get(t, 0.0), round(score, 3))
    return sorted(best.items(), key=lambda x: -x[1])[:3]


def analyze_beats(path: str | Path | None = None, *, y: np.ndarray | None = None, sr: int = SR,
                  window: tuple[float, float] | None = None, bpm_hint: float | None = None) -> BeatMap:
    """Beat map of a file (or of samples `y`).

    Limits, measured 2026-11-29: librosa always returns a tempo, even for speech, and no on-grid or periodicity
    score we tried told the Trndsttr reference (music) from the Cordae clip (speech, maybe a bed under it). So the
    caller decides: for speech use whisper word times, not beats. Under ~6 s of music the tempo is unreliable
    (the 5.3 s wake component read 157 against 130); pass `bpm_hint` from the parent track.

    `window` (seconds) sets the span treated as the song, e.g. to skip a screen recording's end screen; by default
    a gap that touches either end of the file is trimmed. Times in the result are always from the start of the file.
    """
    import librosa  # heavy import (numba); keep module import cheap for the CLI

    if y is None:
        y = load_audio(path, sr)
    dur = len(y) / sr
    fps = sr / HOP
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-9)
    gaps = _gaps(db, fps)

    a, b = 0, db.size
    if window:
        a, b = int(window[0] * fps), min(db.size, int(window[1] * fps))
    else:
        if gaps and gaps[-1][1] >= db.size - 2:
            b = gaps[-1][0]
        if gaps and gaps[0][0] <= 1:
            a = gaps[0][1]
    body = y[a * HOP:b * HOP]

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[freqs < 180]), sr=sr, hop_length=HOP)
    m = min(env.size, low.size, db.size)
    env, low, db = env[:m] / (env.max() + 1e-12), low[:m] / (low.max() + 1e-12), db[:m]

    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, units="frames")
    kicks = librosa.onset.onset_detect(onset_envelope=low, sr=sr, hop_length=HOP, units="frames",
                                       delta=0.15, wait=int(0.15 * fps))
    beats: list[float] = []
    bpm = None
    if body.size > sr * 2:
        kw = {"bpm": float(bpm_hint)} if bpm_hint else {}  # fixes the tempo; the tracker still places the beats
        tempo, bt = librosa.beat.beat_track(y=body, sr=sr, hop_length=HOP, units="time", trim=False, **kw)  # keep quiet build-up beats
        tempo = float(np.atleast_1d(tempo)[0])
        if tempo > 0 and len(bt) >= 4:
            bpm = round(tempo, 2)
            beats = [round(float(t) + a * HOP / sr, 4) for t in bt]

    if len(beats) > 1:
        # A pause between two hits is not a gap: a real pre-drop gap outlasts the beat (Trndsttr: 0.66 s gap, 0.46 s
        # beat). Gaps touching either end of the file stay; they mark the song body.
        per = float(np.median(np.diff(beats)))
        gaps = [(i, j) for i, j in gaps if (j - i) / fps >= 0.75 * per or i <= 1 or j >= m - 2]
    t_of = lambda i: round(float(i * HOP / sr), 4)
    return BeatMap(
        duration=round(dur, 4), bpm=bpm, beats=beats,
        onsets=[(t_of(i), round(float(env[i]), 3)) for i in on if i < m],
        kicks=[t_of(i) for i in kicks], gaps=[(t_of(i), t_of(j)) for i, j in gaps],
        # A drop is part of the song: candidates outside the body (an end screen's burst) are not drops.
        # The song's own start is not a drop, even though it follows silence.
        drops=[d for d in _drops(db, low, fps, gaps, beats) if t_of(a) + 0.1 < d[0] < t_of(b)], body=(t_of(a), t_of(b)))


def strip_png(bm: BeatMap, y: np.ndarray, out: str | Path, sr: int = SR, width: int = 1800) -> Path:
    """Draw the beat map as one picture an agent or a person can check at a glance.

    Loudness envelope, beats as ticks numbered from 1, kicks as short marks, gaps shaded, drop candidates in red
    with their rank, and a seconds ruler. Seeing this is how a cut time gets confirmed without listening.
    """
    from PIL import Image, ImageDraw

    from wonhee.edit.text import font_for

    h, pad = 360, 40
    img = Image.new("RGB", (width, h), (16, 18, 22))
    d = ImageDraw.Draw(img)
    f = font_for("ui", 18)
    dur = max(bm.duration, 1e-6)
    X = lambda t: pad + (width - 2 * pad) * t / dur
    for a, b in bm.gaps:
        d.rectangle([X(a), 40, X(b), h - 60], fill=(40, 44, 60))
    n = max(1, int(len(y) / (width - 2 * pad)))
    env = np.sqrt(np.add.reduceat(y.astype(np.float64) ** 2, np.arange(0, len(y), n)) / n)
    env = env / (env.max() + 1e-12)
    mid = (40 + h - 60) / 2
    for i, v in enumerate(env[: width - 2 * pad]):
        d.line([pad + i, mid - v * 110, pad + i, mid + v * 110], fill=(120, 170, 200))
    for k in bm.kicks:
        d.line([X(k), h - 75, X(k), h - 62], fill=(250, 210, 90), width=2)
    for i, bt in enumerate(bm.beats):
        d.line([X(bt), 40, X(bt), 52], fill=(235, 235, 235), width=2)
        if len(bm.beats) <= 60:
            d.text((X(bt) - 5, 18), str(i + 1), fill=(235, 235, 235), font=f)
    for r, (t, _) in enumerate(bm.drops):
        d.line([X(t), 40, X(t), h - 60], fill=(235, 70, 70), width=3)
        d.text((X(t) + 4, 56 + 22 * r), f"drop{r + 1} {t:.2f}", fill=(235, 70, 70), font=f)  # staggered
    step = 0.5 if dur <= 15 else (1 if dur <= 40 else 5)
    t = 0.0
    while t <= dur:
        d.line([X(t), h - 58, X(t), h - 50], fill=(150, 150, 150))
        if abs(t - round(t)) < 1e-6:
            d.text((X(t) - 6, h - 46), f"{t:g}", fill=(170, 170, 170), font=f)
        t += step
    label = f"bpm {bm.bpm}  beats {len(bm.beats)}  (white ticks: beats, yellow: kicks, shaded: gaps)"
    d.text((pad, h - 24), label, fill=(200, 200, 200), font=f)
    out = Path(out)
    img.save(out)
    return out
