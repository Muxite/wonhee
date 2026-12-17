"""The clip bundle: every primitive a technique needs, measured once per clip and cached by content hash.

`wonhee bundle clip.mp4 --need matte,face,words,beats,depth` writes, under <home>/bundle/<sha24>/:

    matte-<method>-<prompt>.mp4   grey video, white = subject, full clip at source size and fps
    face.json                     face boxes over time (YuNet)
    words.json                    word timings (faster-whisper)
    beats.json                    beat grid
    depth-<method>.mp4            grey video, white = near
    manifest.json                 per entry: primitive, method, method version, file, params, seconds taken

Each entry carries its method and version, so a better method (SAM 3.1 for the matte) invalidates only its own
outputs, never the face boxes or the words. Same idea as analyze/atlas.py (content hash, cheap re-reads).

Why: textbehind, vfx and track each computed masks their own way, on their own schedule. Now they read one matte.
Methods are listed in catalog.toml; non-commercial methods refuse to run unless allow_nc (WONHEE_FX_ALLOW_NC=1).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from wonhee.fx import ops

PRIMITIVES = ("matte", "face", "words", "beats", "depth")
PRIMITIVE_ID = {"matte": "alpha_matte", "face": "face", "words": "words", "beats": "beat_grid", "depth": "depth"}


class BundleError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ video helpers

def probe(src: Path) -> tuple[int, int, float, int]:
    """(w, h, fps, frames) after autorotation."""
    from wonhee.edit.cut import _decoded_size
    w, h = _decoded_size(src)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=avg_frame_rate,nb_frames:format=duration", "-of", "json", str(src)],
                       capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    s = (d.get("streams") or [{}])[0]
    num, _, den = (s.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    n = int(s.get("nb_frames") or 0) or round(float(d.get("format", {}).get("duration", 0)) * fps)
    return w, h, fps, n


def frames(src: Path, size: tuple[int, int] | None = None, grey: bool = False):
    """Yield every frame (BGR uint8, or grey) at `size` (w, h) or the decoded size, autorotated."""
    W, H, _, _ = probe(src)
    w, h = size or (W, H)
    fmt, ch = ("gray", 1) if grey else ("bgr24", 3)
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", fmt, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * ch
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            a = np.frombuffer(buf, np.uint8)
            yield (a.reshape(h, w) if grey else a.reshape(h, w, 3)).copy()
    finally:
        p.stdout.close()
        p.wait()


class GreyWriter:
    """A float 0..1 frame stream to a near-lossless grey mp4 (crf 12: edges survive, a 10 s matte is a few MB)."""

    def __init__(self, dst: Path, size: tuple[int, int], fps: float):
        w, h = size
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                                   f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-crf", "12",
                                   "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)

    def write(self, a: np.ndarray) -> None:
        self.p.stdin.write((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait():
            raise BundleError("ffmpeg failed writing a grey video")


def read_grey(path: Path, size: tuple[int, int] | None = None) -> list[np.ndarray]:
    """A grey video as float32 0..1 frames (at `size` (w, h) if given)."""
    return [f.astype(np.float32) / 255.0 for f in frames(Path(path), size, grey=True)]


# ------------------------------------------------------------------------------------------------ matte methods

def slug(prompt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:32] or "subject"


def _keyframed(src: Path, dst: Path, fn: Callable[[np.ndarray], np.ndarray], proc_long: int, every: int,
               keep: float) -> dict:
    """An image model on every `every`-th frame at `proc_long`, linear blend between, motion-gated EMA de-chatter,
    upscaled with a guided filter on the full frame (so the edge follows the real edge, not the model's grid)."""
    from wonhee.edit.mask import guided
    W, H, fps, _ = probe(src)
    s = min(1.0, proc_long / max(W, H))
    pw, ph = max(2, round(W * s)), max(2, round(H * s))
    small = list(frames(src, (pw, ph)))
    if not small:
        raise BundleError(f"no frames in {src}")
    n = len(small)
    keys = sorted(set(range(0, n, max(1, every))) | {n - 1})
    km = {k: np.clip(fn(small[k]), 0, 1).astype(np.float32) for k in keys}
    out, prev = GreyWriter(dst, (W, H), fps), None
    r = max(2, round(0.006 * max(W, H)))
    for i, full in enumerate(frames(src)):
        if i >= n:
            break
        a = max(k for k in keys if k <= i)
        b = min((k for k in keys if k >= i), default=a)
        t = 0.0 if b == a else (i - a) / (b - a)
        m = km[a] * (1 - t) + km[b] * t
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        m = guided(m, full, r)
        prev = ops.ema(prev, m, keep)
        out.write(prev)
    out.close()
    return {"frames": n, "keys": len(keys), "proc": [pw, ph]}


def _matte_onnx(kind: str) -> Callable:
    def run(src: Path, dst: Path, *, prompt: str, models_dir: Path, every: int = 3, **_) -> dict:
        # saliency models ignore the prompt: the entry is still keyed by it, so callers ask for mattes one way
        from wonhee.edit import mask as mk
        return _keyframed(src, dst, lambda im: mk.subject(im, models_dir, kind, feather=0),
                          320 * 2 if kind == "person" else 1024, every, 0.5)
    return run


def _matte_sam2(src: Path, dst: Path, *, prompt: str, box: list[float] | None = None, **_) -> dict:
    from wonhee.edit.track import track
    with tempfile.TemporaryDirectory(prefix="wonhee-bundle-") as tmp:
        r = track(src, Path(tmp), prompt=None if box else prompt, box=box)
        shutil.move(str(r.mask_video), dst)
        tj = json.loads(r.track_json.read_text())
    return {"frames": r.frames, "lost": r.lost, "device": r.device,
            "boxes": [f["box"] for f in tj["frames"]]}


def _matte_sam3(src: Path, dst: Path, **_) -> dict:
    raise BundleError("matte method sam3 is not installed yet: needs a Python 3.12 env with `pip install "
                      "git+https://github.com/facebookresearch/sam3` and the gated facebook/sam3.1 weights "
                      "(SAM License: commercial use allowed). Use sam2-track meanwhile.")


@dataclass(frozen=True)
class Method:
    fn: Callable
    version: int
    commercial: bool = True
    gpu: bool = False


METHODS: dict[str, dict[str, Method]] = {
    "matte": {"sam2-track": Method(_matte_sam2, 1, gpu=True), "birefnet": Method(_matte_onnx("birefnet-lite"), 1),
              "u2net": Method(_matte_onnx("person"), 1), "sam3": Method(_matte_sam3, 0, gpu=True)},
}
DEFAULT = {"matte": "sam2-track", "face": "yunet", "words": "faster-whisper", "beats": "beatgrid",
           "depth": "da2-small"}


def _face(src: Path, dst: Path, *, models_dir: Path, **_) -> dict:
    from wonhee.analyze import faces as fz
    found, (w, h) = fz.track(src, models_dir, fps=5.0)
    dst.write_text(json.dumps({"size": [w, h], "fps": 5.0,
                               "faces": [{"t": f.t, "box": list(f.box)} for f in found]}))
    return {"samples": len(found)}


def _words(src: Path, dst: Path, *, transcriber=None, **_) -> dict:
    if transcriber is None:
        from wonhee.analyze.speech import WhisperTranscriber
        from wonhee.config import Settings
        s = Settings()
        transcriber = WhisperTranscriber(s.whisper_model, s.whisper_device, s.whisper_compute_type)
    tr = transcriber.transcribe(src)
    ws = [{"start": w.start_ms / 1000, "end": w.end_ms / 1000, "text": w.text.strip()}
          for seg in tr.segments for w in (seg.words or [])]
    dst.write_text(json.dumps({"language": tr.language, "words": ws}))
    return {"words": len(ws)}


def _beats(src: Path, dst: Path, **_) -> dict:
    from wonhee.analyze import beatgrid
    bg = beatgrid.measure(src)
    dst.write_text(json.dumps(bg.to_dict()))
    return {"bpm": round(bg.grid.bpm, 1), "beats": len(bg.beats)}


def _depth(src: Path, dst: Path, *, every: int = 2, **_) -> dict:
    from wonhee.analyze import depth as dp
    return _keyframed(src, dst, dp.depth, 518, every, 0.6)


METHODS.update({"face": {"yunet": Method(_face, 1)}, "words": {"faster-whisper": Method(_words, 1, gpu=True)},
                "beats": {"beatgrid": Method(_beats, 1)}, "depth": {"da2-small": Method(_depth, 1, gpu=True)}})
EXT = {"matte": ".mp4", "face": ".json", "words": ".json", "beats": ".json", "depth": ".mp4"}


# ------------------------------------------------------------------------------------------------ the bundle

@dataclass
class Bundle:
    src: Path
    dir: Path
    manifest: dict

    def entry(self, need: str, prompt: str = "person") -> dict | None:
        return self.manifest["entries"].get(_entry_key(need, prompt))

    def path(self, need: str, prompt: str = "person") -> Path:
        e = self.entry(need, prompt)
        if e is None:
            raise BundleError(f"{need}{':' + prompt if need == 'matte' else ''} not in the bundle for {self.src.name}; "
                              f"run `wonhee bundle {self.src} --need {need}`")
        return self.dir / e["file"]

    def matte(self, prompt: str = "person", size: tuple[int, int] | None = None) -> list[np.ndarray]:
        return read_grey(self.path("matte", prompt), size)

    def json(self, need: str) -> dict:
        return json.loads(self.path(need).read_text())


def _entry_key(need: str, prompt: str) -> str:
    return f"matte:{slug(prompt)}" if need == "matte" else need


def _file(need: str, method: str, prompt: str) -> str:
    if need == "matte":
        return f"matte-{method}-{slug(prompt)}.mp4"
    if need == "depth":
        return f"depth-{method}.mp4"
    return f"{need}{EXT[need]}"


def cache_key(src: Path) -> str:
    from wonhee.media import sha256_file
    return sha256_file(Path(src))[:24]


def allow_nc() -> bool:
    return os.environ.get("WONHEE_FX_ALLOW_NC", "") in ("1", "true", "yes")


def build(src: Path, cache_dir: Path, need: list[str], *, models_dir: Path | None = None, prompts: list[str] | None = None,
          methods: dict[str, str] | None = None, force: bool = False, progress=None, **opts) -> Bundle:
    """Make (or reuse) the asked primitives for `src`. `prompts` name what the matte follows (one matte per prompt:
    the subject, then occluders such as "hand"). `methods` overrides the default per primitive."""
    src = Path(src)
    if not src.is_file():
        raise BundleError(f"no such file {src}")
    d = Path(cache_dir) / cache_key(src)
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {"src": str(src), "entries": {}}
    man["src"] = str(src)
    methods = {**DEFAULT, **(methods or {})}
    for need_ in need:
        if need_ not in PRIMITIVES:
            raise BundleError(f"unknown primitive {need_!r}; known: {', '.join(PRIMITIVES)}")
        name = methods[need_]
        m = METHODS[need_].get(name)
        if m is None:
            raise BundleError(f"no {need_} method {name!r}; known: {', '.join(METHODS[need_])}")
        if not m.commercial and not allow_nc():
            raise BundleError(f"{need_} method {name} is non-commercial: set WONHEE_FX_ALLOW_NC=1 to use it")
        for prompt in (prompts or ["person"]) if need_ == "matte" else ["-"]:
            key = _entry_key(need_, prompt)
            fname = _file(need_, name, prompt)
            old = man["entries"].get(key)
            fresh = old and old["method"] == name and old["version"] == m.version and (d / old["file"]).exists()
            if fresh and not force:
                continue
            if progress:
                progress(f"bundle: {key} via {name}")
            t0 = time.time()
            tmp = d / (fname + ".part" + EXT[need_])
            info = m.fn(src, tmp, prompt=prompt, models_dir=models_dir, **opts)
            tmp.replace(d / fname)
            if old and old["file"] != fname and (d / old["file"]).exists():
                (d / old["file"]).unlink()   # an older method's output: the manifest no longer points at it
            man["entries"][key] = {"primitive": PRIMITIVE_ID[need_], "method": name, "version": m.version,
                                   "file": fname, "prompt": prompt if need_ == "matte" else None,
                                   "seconds": round(time.time() - t0, 2), "info": info}
            mp.write_text(json.dumps(man, indent=1))
    return Bundle(src, d, man)


def open_bundle(src: Path, cache_dir: Path) -> Bundle | None:
    d = Path(cache_dir) / cache_key(src)
    mp = d / "manifest.json"
    return Bundle(Path(src), d, json.loads(mp.read_text())) if mp.exists() else None


def summary(b: Bundle) -> str:
    out = [f"bundle {b.dir}"]
    for k, e in sorted(b.manifest["entries"].items()):
        info = ", ".join(f"{a}={v}" for a, v in e.get("info", {}).items() if a != "boxes")
        out.append(f"  {k:<16} {e['method']} v{e['version']}  {e['file']}  ({e['seconds']} s{', ' + info if info else ''})")
    return "\n".join(out)
