"""Clips joined by dips to a colour, with captions that change only under the colour (gap 2 of the 2026-12-13 study).

Three of the seven reference reels are built on this: a reaction clip, a dip to white, the next line of text, the
same or the next clip. The study measured the rule the edit follows: the text never changes in plain view, only on a
frame where the colour covers at least half the picture, and the vignette sits above the white so the flash reads as
an oval glow. `transitions.Dip` holds the frame counts, `timeline.dip_layout` / `caption_windows` place everything on
the output frame grid, and this module renders it with ffmpeg in one graph:

- each clip is trimmed, cover-fitted and normalised to the output fps;
- its first `down` and last `up` frames are blended with the colour at the dip's exact per-frame opacity (blend with
  an expression of N, on just those frames, so the cost is a few frames, not the whole clip);
- `hold` frames of solid colour are inserted;
- the vignette (black, alpha rising to the corners) goes over everything, then the captions.

Deterministic: the same inputs give the same bytes (bitexact flags, no timestamps).
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wonhee import media
from wonhee.edit.text import TextSpec, render_layer
from wonhee.edit.timeline import caption_windows, check_caption_swaps, dip_layout
from wonhee.fsutil import run_timed
from wonhee.procenv import clean_env

from .transitions import Dip

ENCODE = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
          "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact"]


class DipChainError(RuntimeError):
    pass


@dataclass(frozen=True)
class Seg:
    """A piece of a source video: from `start` seconds, `frames` output frames long (None = to the source's end)."""
    path: str
    start: float = 0.0
    frames: int | None = None


def _alpha(size: tuple[int, int], amount: float) -> np.ndarray:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)   # 0 centre, 1 corner
    return np.clip(amount * np.clip((r - 0.25) / 0.75, 0, 1) ** 1.6, 0, 1)


def amount_for(ratio: float) -> float:
    """The corner alpha that makes a white frame measure `ratio` (corner / centre luma, the ledger's `vignette`
    column; DeZOeh's white hold measures 0.615). Solved on the ledger's own regions, so render and measure agree."""
    from wonhee.analyze.ledger import AH, AW
    yy, xx = np.mgrid[0:AH, 0:AW]
    r2 = ((xx - AW / 2) / (AW / 2)) ** 2 + ((yy - AH / 2) / (AH / 2)) ** 2
    centre, corner = r2 < 0.15, r2 > 1.3
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lum = 1 - _alpha((AW, AH), mid)
        if lum[corner].mean() / lum[centre].mean() > ratio:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def vignette_png(size: tuple[int, int], ratio: float, path: Path) -> Path:
    """Black layer whose alpha rises from 0 in the middle to the corners, strong enough that a white frame measures
    `ratio` corner / centre luma (1.0 = no vignette)."""
    from PIL import Image
    w, h = size
    a = _alpha(size, amount_for(ratio))
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 3] = np.round(a * 255).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(path)
    return path


def ig_classic(text: str, y: float = 0.30, size: float = 0.026, stroke: float = 0.0) -> TextSpec:
    """The study's caption look: small white sans, no box, a soft shadow (cap height 2-3.5% of the frame). y is
    the centre height as a fraction of the frame. stroke: black outline in em; 0 = none (DgsF31), about 0.1 = the
    thick TikTok stroke of the wake-up trend (DeZOeh)."""
    return TextSpec(text, preset="outline", size_frac=size, stroke_em=stroke, at=(0.5, y), width_frac=0.84)


def _frames_of(seg: Seg, fps: int) -> int:
    if seg.frames is not None:
        return seg.frames
    p = media.probe(Path(seg.path))
    if not p.duration_ms:
        raise DipChainError(f"{seg.path}: no duration")
    return max(1, round((p.duration_ms / 1000 - seg.start) * fps))


def _colour_yuv(color: str) -> tuple[int, int, int]:
    from PIL import ImageColor
    r, g, b = ImageColor.getrgb(color)[:3]
    y = 16 + (65.481 * r + 128.553 * g + 24.966 * b) / 255
    u = 128 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255
    v = 128 + (112.0 * r - 93.786 * g - 18.214 * b) / 255
    return round(y), round(u), round(v)


def render(segs: list[Seg], dips: list[Dip], out: str | Path, size: tuple[int, int] = (1080, 1920), fps: int = 30,
           captions: list[TextSpec | str | None] | None = None, swap_at: str = "peak", vignette: float = 1.0,
           audio: str | Path | None = None, audio_start: float = 0.0) -> dict:
    """Render the chain. `captions` has one entry per clip (None = no text on that clip) and changes under each dip
    at `swap_at` (first / peak / last frame of the >= 50% window). `vignette` is the corner / centre luma a white
    frame should measure (1.0 = none, 0.615 = DeZOeh), laid over everything including the white. Returns the layout
    (frame numbers) as a dict."""
    if len(dips) != len(segs) - 1:
        raise DipChainError(f"{len(segs)} clips need {len(segs) - 1} dips")
    w, h = size
    n = [_frames_of(s, fps) for s in segs]
    clips, spans, total = dip_layout(n, dips)
    windows = caption_windows(spans, total, swap_at)
    check_caption_swaps(windows, spans)
    caps = list(captions or [])
    if caps and len(caps) != len(segs):
        raise DipChainError(f"{len(segs)} clips need {len(segs)} captions (None for none), got {len(caps)}")
    with tempfile.TemporaryDirectory(prefix="dipchain-") as td:
        tmp = Path(td)
        inputs: list[str] = []
        graph: list[str] = []
        parts: list[str] = []
        for i, s in enumerate(segs):
            inputs += ["-ss", f"{s.start:.6f}", "-i", str(s.path)]
            down = dips[i - 1].down if i > 0 else 0
            up = dips[i].up if i < len(dips) else 0
            fill = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={fps},"
                    f"format=yuv420p,trim=end_frame={n[i]},setpts=N/({fps}*TB)")
            graph.append(f"[{i}:v]{fill},split=3[c{i}a][c{i}b][c{i}c]")
            pieces = []
            if down:
                d = dips[i - 1]
                yy, uu, vv = _colour_yuv(d.color)
                graph.append(f"[c{i}a]trim=end_frame={down},setpts=N/({fps}*TB),"
                             f"geq=lum='lum(X,Y)*(1-O)+{yy}*O':cb='cb(X,Y)*(1-O)+{uu}*O':cr='cr(X,Y)*(1-O)+{vv}*O'"
                             .replace("O", f"(1-(N+1)/{down + 1})") + f"[h{i}]")
                pieces.append(f"[h{i}]")
            else:
                graph.append(f"[c{i}a]nullsink")
            graph.append(f"[c{i}b]trim=start_frame={down}:end_frame={n[i] - up},setpts=N/({fps}*TB)[b{i}]")
            pieces.append(f"[b{i}]")
            if up:
                d = dips[i]
                yy, uu, vv = _colour_yuv(d.color)
                graph.append(f"[c{i}c]trim=start_frame={n[i] - up},setpts=N/({fps}*TB),"
                             f"geq=lum='lum(X,Y)*(1-O)+{yy}*O':cb='cb(X,Y)*(1-O)+{uu}*O':cr='cr(X,Y)*(1-O)+{vv}*O'"
                             .replace("O", f"((N+1)/{up + 1})") + f"[t{i}]")
                pieces.append(f"[t{i}]")
            else:
                graph.append(f"[c{i}c]nullsink")
            parts += pieces
            if i < len(dips) and dips[i].hold:
                d = dips[i]
                graph.append(f"color=c={d.color}:s={w}x{h}:r={fps},format=yuv420p,trim=end_frame={d.hold},"
                             f"setpts=N/({fps}*TB)[k{i}]")
                parts.append(f"[k{i}]")
        graph.append("".join(parts) + f"concat=n={len(parts)}:v=1:a=0,setpts=N/({fps}*TB)[v0]")
        last, k = "v0", len(segs)
        if vignette < 1.0:
            png = vignette_png(size, vignette, tmp / "vignette.png")
            inputs += ["-i", str(png)]
            graph.append(f"[{k}:v]format=rgba[vg];[{last}][vg]overlay=0:0:format=auto[v1]")
            last, k = "v1", k + 1
        for j, cap in enumerate(caps):
            if cap is None or (isinstance(cap, str) and not cap.strip()):
                continue
            spec = ig_classic(cap) if isinstance(cap, str) else cap
            png = tmp / f"cap{j}.png"
            render_layer(spec, size).save(png)
            a, b = windows[j]
            inputs += ["-i", str(png)]
            graph.append(f"[{k}:v]format=rgba[p{j}];[{last}][p{j}]overlay=0:0:enable='between(n,{a},{b - 1})'"
                         f"[w{j}]")
            last, k = f"w{j}", k + 1
        graph.append(f"[{last}]format=yuv420p[vout]")
        amap: list[str] = []
        if audio:
            inputs += ["-ss", f"{audio_start:.6f}", "-i", str(audio)]
            amap = ["-map", f"{k}:a:0", "-c:a", "aac", "-b:a", "192k"]
        script = tmp / "graph.txt"
        script.write_text(";\n".join(graph), encoding="utf-8")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex_script", str(script), "-map", "[vout]",
               *amap, "-frames:v", str(total), *ENCODE, "-r", str(fps), str(out)]
        if audio:
            cmd.insert(-1, "-shortest")
        proc = run_timed(cmd, capture_output=True, text=True, env=clean_env())
        if proc.returncode != 0:
            raise DipChainError("ffmpeg failed:\n" + "\n".join(proc.stderr.strip().splitlines()[-12:]))
    return {"frames": total, "fps": fps, "clips": clips,
            "dips": [{"start": s.start, "hold": [s.hold_start, s.hold_end], "end": s.end, "covered": list(s.covered)}
                     for s in spans],
            "captions": windows, "out": str(out)}
