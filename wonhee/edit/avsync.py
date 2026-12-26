"""Keep cleaned audio in sync with the picture: measure what each filter delays and take it back out.

Some ffmpeg filters hold the signal back (arnndn about 17 ms, afftdn 25 ms, alimiter's 5 ms lookahead at 48 kHz),
so a cleaned voice trails the mouth. The sum of the filters' own latencies is not what the ear hears: the
compressor and the denoisers reshape onsets, and the chain's real delay on speech was 40 ms where the latencies add
to 47. So `effective_delay` runs the actual chain over the loudest 20 s of the clip's own audio and measures, with the
same loudness-envelope correlation `offset_ms` uses on the result, how late it comes out; `trim_filters` then drops
that many samples and pads the tail so the length is kept. `filter_delay` (one filter on a probe signal) is only
the fallback for audio too quiet to measure, and the per-step table in DESIGN D23.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from wonhee.fsutil import run_timed
from wonhee.procenv import clean_env

TOLERANCE_MS = 5.0  # the contract (DESIGN D23): cleaned against raw within this
RETRIM_MS = 1.0  # a render further off than this is trimmed once more by what it measures
PROBE_S = 2.0
MAX_LAG_S = 0.25


def _ff(args: list[str], **kw) -> subprocess.CompletedProcess:
    return run_timed(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], env=clean_env(),
                     capture_output=True, **kw)


def sample_rate(src: Path) -> int:
    proc = run_timed(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                      "-of", "json", str(src)], env=clean_env(), capture_output=True, text=True)
    streams = json.loads(proc.stdout or "{}").get("streams") or []
    if proc.returncode != 0 or not streams:
        raise ValueError(f"{src}: no audio stream")
    return int(streams[0]["sample_rate"])


def decode(src: Path, sr: int, seconds: float | None = None) -> np.ndarray:
    """First audio stream as mono float32 at `sr`."""
    args = ["-i", str(src), "-map", "0:a:0", "-ac", "1", "-ar", str(sr)]
    if seconds:
        args += ["-t", f"{seconds}"]
    proc = _ff([*args, "-f", "f32le", "-"])
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg decode of {src} failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return np.frombuffer(proc.stdout[: len(proc.stdout) // 4 * 4], np.float32)


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> int:
    """Samples by which `b` trails `a` (negative: leads), searched within +-max_lag."""
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    size = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    return int(np.argmax(c)) - max_lag


def _envelope(x: np.ndarray, sr: int, window_s: float = 0.001) -> np.ndarray:
    w = max(1, int(sr * window_s))
    return np.convolve(np.abs(x), np.ones(w, np.float32) / w, "same")


def offset_ms(ref: Path, test: Path, sr: int = 16000) -> float:
    """How many ms `test`'s audio trails `ref`'s (negative: leads), from the loudness envelopes at 1 ms resolution."""
    a, b = decode(ref, sr), decode(test, sr)
    lag = _xcorr_lag(_envelope(a, sr), _envelope(b, sr), int(MAX_LAG_S * sr))
    return round(lag * 1000.0 / sr, 2)


def probe_signal(sr: int, seconds: float = PROBE_S) -> np.ndarray:
    """Syllable-like voiced bursts (12 ms rise) over faint hiss. A hard click is the wrong probe: RNNoise smooths it
    and the compressor reshapes it, so its onset moves by up to 7 ms for reasons that are not delay."""
    n, rng = int(seconds * sr), np.random.default_rng(7)
    t = np.arange(n) / sr
    x = rng.normal(0, 0.002, n)
    for on in np.arange(0.2, seconds - 0.3, 0.45):
        m = (t >= on) & (t < on + 0.2)
        tt = t[m] - on
        x[m] += 0.4 * np.minimum(1, tt / 0.012) * np.exp(-tt * 5) * sum(np.sin(2 * np.pi * 140 * k * tt) / k
                                                                         for k in range(1, 12))
    return x.astype(np.float32)


def write_wav(x: np.ndarray, sr: int, dest: Path) -> None:
    proc = _ff(["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-c:a", "pcm_f32le", str(dest)],
               input=np.ascontiguousarray(x).tobytes())
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg write of {dest} failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")


def split_filters(chain: str) -> list[str]:
    """Split a filter chain at its top-level commas (not inside quotes)."""
    out, cur, quote = [], "", False
    for ch in chain:
        if ch == "'":
            quote = not quote
        if ch == "," and not quote:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [f for f in [*out, cur] if f]


@lru_cache(maxsize=256)
def filter_delay(filt: str, sr: int) -> int:
    """Samples one filter holds the signal back at rate `sr`, measured on the probe (0 for a filter with no delay)."""
    with tempfile.TemporaryDirectory(prefix="wonhee-delay-") as tmp:
        src, out = Path(tmp) / "probe.wav", Path(tmp) / "out.wav"
        probe = probe_signal(sr)
        write_wav(probe, sr, src)
        proc = _ff(["-i", str(src), "-af", filt, "-ar", str(sr), "-c:a", "pcm_f32le", str(out)])
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg could not probe {filt!r}: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
        got = decode(out, sr)
    lag = _xcorr_lag(_envelope(probe, sr), _envelope(got, sr), int(MAX_LAG_S * sr))
    return max(0, lag)


def chain_delay(chain: str, sr: int) -> int:
    return sum(filter_delay(f, sr) for f in split_filters(chain))


def trim_filters(d: int) -> str:
    """Drop the first `d` samples and pad the tail back, so the length is kept."""
    return f"atrim=start_sample={d},asetpts=PTS-STARTPTS,apad=pad_len={d}"


def _loudest_window(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    n = int(seconds * sr)
    if len(x) <= n:
        return x
    hop = sr
    power = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, len(x), hop))
    k = max(1, int(seconds))
    best = int(np.argmax(np.convolve(power, np.ones(k), "valid")))
    return x[best * hop: best * hop + n]


def effective_delay(chain: str, src: Path, out_sr: int, seconds: float = 20.0, sr: int = 16000) -> int:
    """Samples (at `out_sr`) by which `chain` makes `src`'s audio late, measured on its loudest `seconds`.

    The chain runs with the clip's real speech, so compression and denoising shape the envelope the way they will
    in the render. Audio too quiet to measure falls back to the sum of the filters' own latencies."""
    in_sr = sample_rate(src)
    x = _loudest_window(decode(src, in_sr), in_sr, seconds)
    if not chain or len(x) < in_sr or float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) < 1e-4:
        return round(chain_delay(chain, in_sr) * out_sr / in_sr) if chain else 0
    with tempfile.TemporaryDirectory(prefix="wonhee-delay-") as tmp:
        seg, out = Path(tmp) / "seg.wav", Path(tmp) / "out.wav"
        write_wav(x, in_sr, seg)
        proc = _ff(["-i", str(seg), "-af", chain, "-ar", str(out_sr), "-c:a", "pcm_f32le", str(out)])
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg could not measure the chain: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
        ms = offset_ms(seg, out, sr)
    return max(0, round(ms * out_sr / 1000))
