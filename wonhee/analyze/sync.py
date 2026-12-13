"""Multi-device sync: line up every device's recording of the same session on one clock (the voice mic's).

Why it exists: the "day X of making Y" series is shot on up to four devices at once (a separate voice mic, an iPad
screen recording, a face cam, a laptop screen recording), each started by hand at a different moment. Every device
records its own microphone, so the sound of the room is the shared clock. Muk claps three times in a ~1 s rhythm at
the start (docs/production/dayx.md); a three-clap pattern is rare in speech, so finding it in each track gives a
coarse offset that can't lock onto the wrong sentence. GCC-PHAT around the claps then refines it to a fraction of a
millisecond, and a second measurement near the end (an end clap, or a windowed correlation) gives the clock drift
between devices (cheap recorders run a few ppm apart: 50 ppm is ~1 frame over 11 minutes).

Mapping, per device: device_time = offset + rate * voice_time. Plain numpy/scipy on 16 kHz mono; no model, no DB.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SR = 16000
HOP = 80  # 5 ms energy frames: claps rise in under 2 ms, so this resolves them; GCC-PHAT does the fine part
FRAME_S = HOP / SR


def load_audio(path: Path, sr: int = SR, start: float | None = None, dur: float | None = None) -> np.ndarray:
    """Mono float32 at `sr`, the first audio stream, optionally a window. Empty array when the file has none."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{max(0.0, start):.4f}"]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-map", "0:a:0?", "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg could not read audio from {path}: {r.stderr.decode()[-400:]}")
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float32)


# ---------------------------------------------------------------- claps

def _highpass(x: np.ndarray, sr: int, hz: float = 1500.0) -> np.ndarray:
    """Claps are broadband; most speech energy sits below 1.5 kHz. A high-pass makes a clap tower over talk."""
    from scipy.signal import butter, sosfilt

    return sosfilt(butter(4, hz, "highpass", fs=sr, output="sos"), x).astype(np.float32)


def log_energy(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """log10 energy of the high-passed signal per 5 ms frame."""
    h = _highpass(x, sr)
    n = len(h) // HOP
    if n == 0:
        return np.zeros(0, np.float32)
    e = (h[: n * HOP].reshape(n, HOP) ** 2).sum(1)
    return np.log10(e + 1e-10)


@dataclass
class Onset:
    t: float  # seconds
    attack: float  # rise in log10 energy over the 100 ms before (1.0 = 10 dB)
    decay: float  # fall in log10 energy over the 150 ms after


def onsets(x: np.ndarray, sr: int = SR, min_attack: float = 1.2, min_decay: float = 0.6, gap_s: float = 0.15,
           over: float = 0.6) -> list[Onset]:
    """Sharp transients: a local energy peak that rose at least `min_attack` (12 dB) above the quietest of the 100
    ms before it and falls `min_decay` (6 dB) within 150 ms. Speech plosives rise too but keep sounding."""
    le = log_energy(x, sr)
    n = len(le)
    pre, post = int(0.1 / FRAME_S), int(0.15 / FRAME_S)
    out: list[Onset] = []
    if n < pre + post + 3:
        return out
    from scipy.ndimage import minimum_filter1d

    # Attack is the rise over the 15 ms before the peak, measured from a floor no lower than the recording's own
    # quiet level (digital silence would make any sound look like a 100 dB attack). A clap rises in a few ms;
    # a syllable takes 50+ ms, so most of its rise falls outside the window.
    le = np.maximum(le, np.percentile(le, 10))
    rise = int(0.015 / FRAME_S)
    floor = np.minimum.reduce([np.roll(le, k) for k in range(rise, rise + 3)])
    floor[: rise + 3] = le[: rise + 3].min()
    attack = le - floor
    quiet = minimum_filter1d(le, size=pre, origin=(pre - 1) // 2, mode="nearest")
    decay = np.full(n, -np.inf)
    decay[: n - post] = le[: n - post] - le[post:]
    peak = (le >= np.roll(le, 1)) & (le >= np.roll(le, -1))
    # A clap near any mic is far louder in this band than the talk around it: its peak must clear the loudest
    # 0.5% of frames by `over` (6 dB). Plosives and sibilants are short or bright, but not that loud.
    loud = le >= np.percentile(le, 99.5) + over
    cand = np.flatnonzero(peak & loud & (attack >= min_attack) & (decay >= min_decay) & (le - quiet >= min_attack))
    gap = int(gap_s / FRAME_S)
    last = -gap
    for i in cand:
        if i - last < gap:
            if out and attack[i] > out[-1].attack:
                out[-1] = Onset(i * FRAME_S, float(attack[i]), float(decay[i]))
                last = i
            continue
        out.append(Onset(i * FRAME_S, float(attack[i]), float(decay[i])))
        last = i
    return out


@dataclass
class Clap:
    times: tuple[float, float, float]
    score: float

    @property
    def t(self) -> float:
        return self.times[0]

    @property
    def gaps(self) -> tuple[float, float]:
        return self.times[1] - self.times[0], self.times[2] - self.times[1]


def clap_triplets(ons: list[Onset], lo: float = 0.35, hi: float = 1.6, even: float = 0.3) -> list[Clap]:
    """Every run of three onsets spaced lo..hi s apart, the two gaps within `even` (30%) of each other, with no
    louder onset in between. Scored by the attacks (sharp, loud claps score high)."""
    out = []
    for i, a in enumerate(ons):
        for j in range(i + 1, len(ons)):
            b = ons[j]
            g1 = b.t - a.t
            if g1 > hi:
                break
            if g1 < lo:
                continue
            for k in range(j + 1, len(ons)):
                c = ons[k]
                g2 = c.t - b.t
                if g2 > hi:
                    break
                if g2 < lo or abs(g1 - g2) > even * (g1 + g2) / 2:
                    continue
                weakest = min(a.attack, b.attack, c.attack)
                between = [o.attack for o in ons[i + 1:k] if o is not b]
                if between and max(between) > weakest:
                    continue
                score = a.attack + b.attack + c.attack + weakest - abs(g1 - g2) * 4
                out.append(Clap((a.t, b.t, c.t), round(float(score), 3)))
    return out


def find_claps(x: np.ndarray, sr: int = SR) -> dict:
    """The start clap (earliest clear triplet in the first 40% of the recording or 3 minutes, whichever is longer) and an
    optional end clap (best triplet in the last 40%, at least 10 s after the start one). None when absent."""
    dur = len(x) / sr
    trips = clap_triplets(onsets(x, sr))
    head = max(0.4 * dur, min(dur, 180.0))
    early = [c for c in trips if c.t <= head]
    top = max((c.score for c in early), default=0.0)
    # the earliest clear triplet, not the loudest: a short session's end clap may be louder than its start clap
    start = min((c for c in early if c.score >= 0.6 * top), key=lambda c: c.t, default=None)
    end = max((c for c in trips if c.t >= 0.6 * dur and (start is None or c.t > start.times[2] + 10)),
              key=lambda c: c.score, default=None)
    return {"start": start, "end": end, "n_triplets": len(trips)}


def match_claps(ref: Clap | None, dev: Clap | None, tol: float = 0.03) -> float | None:
    """Coarse offset (device - reference) when both found the same rhythm (each gap within `tol`), else None."""
    if ref is None or dev is None:
        return None
    if any(abs(a - b) > tol for a, b in zip(ref.gaps, dev.gaps)):
        return None
    return float(np.mean([d - r for d, r in zip(dev.times, ref.times)]))


# ---------------------------------------------------------------- GCC-PHAT

def gcc_phat(sig: np.ndarray, ref: np.ndarray, sr: int = SR, max_lag: float | None = None,
             center: float = 0.0) -> tuple[float, float]:
    """Delay of `sig` relative to `ref` in seconds (positive: the same sound comes later in sig) and the peak's
    strength as peak / next-best peak outside ±4 ms (>3 is a clear lock). Searches center ± max_lag.
    Phase transform: every frequency weighs the same, so room colour and different mics don't smear the peak.
    Sub-sample by a parabola through the peak and its neighbours."""
    n = len(sig) + len(ref)
    nfft = 1 << int(np.ceil(np.log2(max(n, 2))))
    S = np.fft.rfft(sig, nfft)
    R = np.fft.rfft(ref, nfft)
    X = S * np.conj(R)
    # PHAT-beta (0.8) inside 150 Hz..5 kHz: whitening still sharpens the peak and ignores room colour, but bins
    # outside the band every phone mic shares are left out, so their noise can't add sidelobes.
    f = np.fft.rfftfreq(nfft, 1 / sr)
    X = X / (np.abs(X) + 1e-12) ** 0.8 * ((f >= 150) & (f <= 5000))
    cc = np.fft.irfft(X, nfft)
    lags = np.concatenate([np.arange(0, nfft // 2), np.arange(-nfft // 2, 0)])
    keep = np.ones(nfft, bool)
    if max_lag is not None:
        keep = np.abs(lags / sr - center) <= max_lag
    keep &= (lags > -len(ref)) & (lags < len(sig))
    if not keep.any():
        return center, 0.0
    idx = np.flatnonzero(keep)
    vals = cc[idx]
    b = idx[int(np.argmax(vals))]
    peak = cc[b]
    shift = 0.0
    y0, y2 = cc[(b - 1) % nfft], cc[(b + 1) % nfft]
    den = y0 - 2 * peak + y2
    if den < 0:
        shift = 0.5 * (y0 - y2) / den
    away = np.abs(lags[idx] - lags[b]) > int(0.004 * sr)
    side = float(np.max(vals[away])) if away.any() else 0.0
    psr = float(peak / side) if side > 0 else float("inf")
    return float((lags[b] + shift) / sr), psr


# ---------------------------------------------------------------- one device against the reference

@dataclass
class SyncResult:
    offset: float  # device seconds at reference t = 0
    rate: float  # device seconds per reference second (1 + drift)
    confidence: float  # 0..1
    method: str  # clap+gcc | gcc-whole | clap-only | none
    psr: float | None  # GCC-PHAT peak strength at the start anchor
    clap_ref: float | None  # start clap time on the reference clock
    clap_dev: float | None
    drift_ms: float | None  # drift accumulated over the overlap, ms (None = not measured)
    end_method: str | None  # end-clap | gcc-window | None
    notes: list[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 6) if v == v and abs(v) != float("inf") else None
        return d

    def dev_time(self, ref_t: float) -> float:
        return self.offset + self.rate * ref_t


def _window(x: np.ndarray, t0: float, dur: float, sr: int = SR) -> tuple[np.ndarray, float]:
    a = max(0, int(round(t0 * sr)))
    return x[a: a + int(dur * sr)], a / sr


def _confidence(psr: float | None, clap: bool, agree: bool | None) -> float:
    c = 0.0
    if psr is not None and psr == psr:
        c = min(1.0, max(0.0, (min(psr, 12.0) - 1.0) / 6.0)) * 0.7
    if clap:
        c += 0.2
    if agree:
        c += 0.1
    elif agree is False:
        c *= 0.5
    return round(min(1.0, c), 3)


def sync_pair(ref: np.ndarray, dev: np.ndarray, sr: int = SR, ref_claps: dict | None = None,
              dev_claps: dict | None = None, max_offset: float = 300.0) -> SyncResult:
    """Offset, rate and confidence of `dev` against `ref` (both mono at sr).

    1. Start clap in both, same rhythm: coarse offset. 2. GCC-PHAT on a 6 s window around the reference clap,
    searched ±0.25 s around the coarse offset (refine). Without a matched clap: GCC-PHAT of the first 5 minutes of
    each, ±max_offset. 3. Drift: the end clap if both have it, else GCC-PHAT on an 8 s window near the end of the
    overlap, ±0.3 s around the start mapping; used only when its peak is clear."""
    notes: list[str] = []
    rc = ref_claps if ref_claps is not None else find_claps(ref, sr)
    dc = dev_claps if dev_claps is not None else find_claps(dev, sr)
    coarse = match_claps(rc["start"], dc["start"])
    clap_ref = rc["start"].t if rc["start"] else None
    if coarse is not None:
        win, w0 = _window(ref, clap_ref - 1.0, 6.0, sr)
        seg, s0 = _window(dev, clap_ref - 1.0 + coarse - 0.5, 7.0, sr)
        lag, psr = gcc_phat(seg, win, sr, max_lag=0.25, center=coarse - (s0 - w0))
        off = s0 - w0 + lag
        agree = abs(off - coarse) < 0.03
        if not agree:
            notes.append(f"clap says {coarse:+.3f}s, correlation says {off:+.3f}s: kept the correlation")
        method = "clap+gcc"
        if psr < 1.5:  # correlation is noise: trust the clap rhythm alone
            off, method = coarse, "clap-only"
            notes.append("weak correlation around the clap: used the clap times only (±5 ms)")
    else:
        if rc["start"] is None:
            notes.append("no 3-clap start found on the reference")
        if dc["start"] is None:
            notes.append("no 3-clap start found on this device")
        elif rc["start"] is not None:
            notes.append("clap rhythms differ between tracks: not used")
        a = ref[: int(min(len(ref), 300 * sr))]
        b = dev[: int(min(len(dev), 300 * sr))]
        off, psr = gcc_phat(b, a, sr, max_lag=max_offset)
        agree, method = None, "gcc-whole"
        if psr < 2.0:
            notes.append("whole-track correlation is weak: check the sync mosaic, or re-record with the clap")
    # off: delay of the device's sound behind the reference (device_t = ref_t + off) at the start anchor
    anchor_ref = clap_ref if coarse is not None else 0.0
    rate, drift_ms, end_method = 1.0, None, None
    if rc["end"] is not None and dc["end"] is not None:
        end_off = match_claps(rc["end"], dc["end"])
        if end_off is not None:
            win, w0 = _window(ref, rc["end"].t - 1.0, 6.0, sr)
            seg, s0 = _window(dev, rc["end"].t - 1.0 + end_off - 0.5, 7.0, sr)
            lag, p2 = gcc_phat(seg, win, sr, max_lag=0.1, center=end_off - (s0 - w0))
            if p2 >= 1.5:
                end_off = s0 - w0 + lag
            span = rc["end"].t - anchor_ref
            if span > 5:
                rate = 1.0 + (end_off - off) / span
                drift_ms, end_method = (end_off - off) * 1000, "end-clap"
    if end_method is None:
        overlap_end = min(len(ref) / sr, (len(dev) / sr) - off)
        t_end = overlap_end - 25.0
        if t_end - anchor_ref > 30:
            win, w0 = _window(ref, t_end, 8.0, sr)  # short: drift stretches a long window and blurs the peak
            seg, s0 = _window(dev, t_end + off - 0.4, 8.8, sr)
            lag, p2 = gcc_phat(seg, win, sr, max_lag=0.3, center=off - (s0 - w0))
            if p2 >= 3.0:
                end_off = s0 - w0 + lag
                span = (t_end + 4.0) - anchor_ref
                rate = 1.0 + (end_off - off) / span
                drift_ms, end_method = (end_off - off) * 1000, "gcc-window"
            else:
                notes.append("drift not measured: the end window did not lock (fine for short sessions)")
    offset = off + anchor_ref - rate * anchor_ref  # device_t = offset + rate * ref_t
    conf = _confidence(psr, coarse is not None, agree)
    return SyncResult(offset, rate, conf, method, psr, clap_ref,
                      dc["start"].t if dc["start"] else None, drift_ms, end_method, notes)


def label(conf: float) -> str:
    return "high" if conf >= 0.75 else "ok" if conf >= 0.45 else "LOW"
