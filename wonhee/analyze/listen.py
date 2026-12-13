"""The maker's ear: does a reel's music bed play as one take, and is anyone talking in it?

Why: on wakeup-christmas v6 (AUT-261) the maker spliced the trend sound from slices to dodge a stray voice, checked
loudness and SSIM, wrote "not checked by ear" and handed off a bed that looped one vocal phrase six times. Numbers
about the picture never hear that. This module locates every half second of the reel's audio in the source it was
cut from: the offsets must move forward one to one. A jump forward is a splice, a jump back a loop. Without the
source it can only list near-identical repeats, which real music also has, so those are warnings.
CPU only; speech uses the Silero VAD that ships with faster-whisper."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SR = 8000


def pcm(path: Path, sr: int = SR, t_in: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t_in:.3f}"] + (["-t", f"{dur:.3f}"] if dur else []) + [
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def _ncc(win: np.ndarray, ref: np.ndarray) -> tuple[int, float]:
    """Best offset of `win` inside `ref` by normalised cross-correlation (FFT)."""
    n = len(ref) + len(win)
    size = 1 << (n - 1).bit_length()
    w = win - win.mean()
    c = np.fft.irfft(np.fft.rfft(ref, size) * np.conj(np.fft.rfft(w, size)), size)[:len(ref) - len(win) + 1]
    e = np.sqrt(np.convolve(ref ** 2, np.ones(len(win)), "valid") - np.convolve(ref, np.ones(len(win)), "valid") ** 2
                / len(win))
    score = c / (np.sqrt((w ** 2).sum()) * np.maximum(e, 1e-6))
    k = int(score.argmax())
    return k, float(score[k])


def continuity(out: np.ndarray, ref: np.ndarray, sr: int = SR, win: float = 0.5,
               tol: float = 0.06) -> list[dict]:
    """Where each window of `out` sits in `ref`. Returns the jumps: `splice` (forward) or `loop` (back)."""
    n = int(win * sr)
    rows = []
    for k in range(0, len(out) - n + 1, n):
        seg = out[k:k + n]
        if np.sqrt((seg ** 2).mean()) < 0.003:  # silence and fades place anywhere; skip them
            continue
        off, score = _ncc(seg, ref)
        rows.append({"t": k / sr, "src": off / sr, "score": score})
    jumps = []
    good = [r for r in rows if r["score"] > 0.5]
    for a, b in zip(good, good[1:]):
        delta = (b["src"] - a["src"]) - (b["t"] - a["t"])
        if abs(delta) > tol:
            jumps.append({"t": round(b["t"], 2), "kind": "loop" if delta < 0 else "splice",
                          "from_src": round(a["src"] + (b["t"] - a["t"]), 2), "to_src": round(b["src"], 2)})
    unplaced = [round(r["t"], 2) for r in rows if r["score"] <= 0.5]
    return jumps + ([{"t": unplaced[0], "kind": "unplaced", "count": len(unplaced)}] if unplaced else [])


def repeats(x: np.ndarray, sr: int = SR, hop: float = 0.05, min_len: float = 0.6, thr: float = 0.995) -> list[dict]:
    """Stretches that repeat a recent stretch almost exactly (lag 0.3-4 s): a looped slice, or a looping beat."""
    h = int(hop * sr)
    nfr = len(x) // h
    if nfr < 4:
        return []
    fr = x[:nfr * h].reshape(nfr, h)
    f = np.log1p(np.abs(np.fft.rfft(fr * np.hanning(h), axis=1)))
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    loud = np.sqrt((fr ** 2).mean(1)) > 0.003
    found = []
    for lag in range(int(0.3 / hop), min(int(4 / hop), nfr - 1)):
        sim = (f[lag:] * f[:-lag]).sum(1) > thr
        sim &= loud[lag:] & loud[:-lag]
        run = 0
        for i, s in enumerate(np.append(sim, False)):
            if s:
                run += 1
                continue
            if run * hop >= min_len:
                t0 = (i - run + lag) * hop
                if not any(abs(t0 - r["t"]) < 0.3 for r in found):
                    found.append({"t": round(t0, 2), "len": round(run * hop, 2), "lag": round(lag * hop, 2)})
            run = 0
    return sorted(found, key=lambda r: r["t"])


def speech(path: Path) -> list[tuple[float, float]]:
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return []
    x = pcm(path, 16000)
    ts = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300, speech_pad_ms=100))
    return [(round(t["start"] / 16000, 2), round(t["end"] / 16000, 2)) for t in ts]


def listen(path: Path, ref: Path | None = None, ref_in: float = 0.0) -> tuple[bool, str]:
    """ok is False on a splice or loop in the bed. Speech and (without a ref) repeats are reported, not failed."""
    out = pcm(path)
    if not len(out):
        return False, f"{path}: no audio (a reel is never silent)"
    lines, ok = [f"listen {path.name}: {len(out) / SR:.2f} s"], True
    if ref:
        jumps = continuity(out, pcm(ref, SR, ref_in))
        bad = [j for j in jumps if j["kind"] in ("splice", "loop")]
        ok = not bad
        if not jumps:
            lines.append(f"bed: one continuous take of {Path(ref).name} (from {ref_in:.2f} s) - ok")
        for j in jumps:
            if j["kind"] == "unplaced":
                lines.append(f"warn: {j['count']} half-seconds not found in the source, first at {j['t']} s "
                             "(another sound, heavy effects, or a different source)")
            else:
                lines.append(f"FAIL {j['kind']} at {j['t']} s: source jumps from {j['from_src']} s to {j['to_src']} s")
    else:
        lines.append("no --ref given: the bed's continuity is not checked (pass the source the bed was cut from)")
        for r in repeats(out):
            lines.append(f"warn: {r['len']} s at {r['t']} s repeats what played {r['lag']} s earlier "
                         "(a looped slice, or the song's own loop: listen there)")
    for a, b in speech(path):
        lines.append(f"voice: {a}-{b} s (speech or singing in the bed; fine for a trend sound, not for a clean bed)")
    lines.append("listen: " + ("ok" if ok else "FAIL"))
    return ok, "\n".join(lines)
