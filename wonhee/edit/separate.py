"""Voice isolation on the GPU: split a clip's audio into voice and everything else (music, traffic, room).

Demucs (htdemucs, MIT, weights from the HF hub on first use) separates vocals / drums / bass / other; the voice is
the `vocals` stem and the bed is the sum of the rest. Needs the `gpu` dependency group; on a CPU it still works,
about 10x slower. Audio goes in and out through ffmpeg as raw float32, so any container works.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from wonhee.fsutil import run_timed
from wonhee.procenv import clean_env

_sep: dict[str, object] = {}
_sep_lock = threading.Lock()  # a warm worker may load from more than one thread; build each model once
SAMPLE_RATE = 44100  # htdemucs' rate: the stems are written at it
NEED_MB = 2500  # htdemucs with its default 7.8 s segments, plus CUDA context


def _release() -> None:
    with _sep_lock:
        _sep.clear()


def available() -> bool:
    try:
        import demucs.api  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _separator(model: str):
    with _sep_lock:
        if model not in _sep:
            import torch
            from demucs.api import Separator
            from wonhee.resources import cuda_fits
            dev = "cuda" if torch.cuda.is_available() and cuda_fits(NEED_MB) else "cpu"  # full GPU: ~10x slower, alive
            _sep[model] = Separator(model=model, device=dev)
        return _sep[model]


def _tail(stderr: bytes | str | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    return (stderr or "").strip()[-400:] or "no stderr"


def _decode(src: Path, sr: int) -> np.ndarray:
    proc = run_timed(["ffmpeg", "-loglevel", "error", "-i", str(src), "-map", "0:a:0", "-ac", "2", "-ar", str(sr),
                      "-f", "f32le", "-"], env=clean_env(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode of {src} failed: {_tail(proc.stderr)}")
    raw = proc.stdout[: len(proc.stdout) // 8 * 8]  # whole stereo float32 frames only
    if not raw:
        raise ValueError(f"{src} has no decodable audio")
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def _encode(wav: np.ndarray, sr: int, dest: Path) -> None:
    proc = run_timed(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
                      "-c:a", "pcm_f32le", str(dest)], input=np.ascontiguousarray(wav.T).tobytes(), env=clean_env(),
                     capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode to {dest} failed: {_tail(proc.stderr)}")


def split_voice(src: Path, voice: Path, bed: Path, model: str = "htdemucs") -> None:
    """Write the voice stem and the rest (music, noise) as float WAVs at the model's rate (44.1 kHz)."""
    import torch
    sep = _separator(model)
    sr = sep.samplerate
    wav = torch.from_numpy(_decode(src, sr))
    with torch.no_grad():
        _, stems = sep.separate_tensor(wav, sr)
    v = stems["vocals"].cpu().numpy()
    rest = sum(t for k, t in stems.items() if k != "vocals").cpu().numpy()
    _encode(v, sr, voice)
    _encode(rest, sr, bed)
