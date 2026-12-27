"""Looks: named colour grades / film textures as ffmpeg filter strings, for video and stills.

Each preset is one filter chain, so a future single-pass render can splice it into its graph instead of
re-encoding (docs/production/policies.md §2). `intensity` scales every deviation from neutral: 0 = untouched,
1 = the preset as designed, 2 = double.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

Preset = Literal["moody", "grain", "moody_grain", "digicam", "faded", "bw_grain", "warm_pink", "cool_night", "lofi_cam",
                 "mono_crush", "lofi_repost", "none"]

MONO_FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")


def _f(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


def _moody(k: float) -> list[str]:
    # underexposed, low-saturation, cool shadows, warm-ish highlights, soft vignette
    return [f"eq=brightness={_f(-0.07 * k)}:contrast={_f(1 + 0.10 * k)}:saturation={_f(1 - 0.28 * k)}"
            f":gamma={_f(1 - 0.10 * k)}",
            f"colorbalance=rs={_f(-0.03 * k)}:bs={_f(0.05 * k)}:rh={_f(0.03 * k)}:bh={_f(-0.02 * k)}",
            "vignette=angle=PI/5"]


def _digicam(k: float) -> list[str]:
    # 2010s point-and-shoot: punchy contrast, slightly hot and cool whites, crunchy sharpening
    return [f"eq=contrast={_f(1 + 0.18 * k)}:brightness={_f(0.025 * k)}:saturation={_f(1 + 0.12 * k)}",
            f"colorbalance=bh={_f(0.04 * k)}:bm={_f(0.02 * k)}",
            f"unsharp=5:5:{_f(0.9 * k)}"]


def _faded(k: float) -> list[str]:
    # lifted blacks, rolled-off whites, muted colour
    return [f"curves=all='0/{_f(0.07 * k)} 1/{_f(1 - 0.05 * k)}'", f"eq=saturation={_f(1 - 0.15 * k)}"]


def _bw(k: float) -> list[str]:
    return ["hue=s=0", f"eq=contrast={_f(1 + 0.15 * k)}"]


def _warm_pink(k: float) -> list[str]:
    # the "Ottawa, Japan" grade: warm, pink highlights, a touch less green
    return [f"eq=saturation={_f(1 + 0.10 * k)}:gamma_r={_f(1 + 0.05 * k)}:gamma_b={_f(1 - 0.03 * k)}",
            f"colorbalance=rh={_f(0.06 * k)}:bh={_f(0.04 * k)}:gh={_f(-0.03 * k)}"]


def _cool_night(k: float) -> list[str]:
    # teal shadows, warm highlights, slightly darker: neon / night-city footage
    return [f"eq=brightness={_f(-0.03 * k)}:contrast={_f(1 + 0.08 * k)}:saturation={_f(1 + 0.05 * k)}",
            f"colorbalance=bs={_f(0.08 * k)}:gs={_f(0.02 * k)}:rh={_f(0.04 * k)}"]


def _lofi_cam(k: float) -> list[str]:
    # phone-cam lo-fi (reel study c48, docs/specs/2026-10-20-reel-styles-design.md §5): muted colour (~0.55 saturation),
    # a slight blur, a magenta-tinted lift in the shadows and a strong vignette (PI/4.2 at intensity 1: edge/centre luminance 0.46 on a flat frame, the c48 value); the preset's grain is added after
    return [f"eq=saturation={_f(1 - 0.45 * k)}:contrast={_f(1 - 0.04 * k)}",
            f"gblur=sigma={_f(0.8 * k)}:steps=1",
            f"curves=all='0/{_f(0.05 * k)} 1/1'",
            f"colorbalance=rs={_f(0.06 * k)}:gs={_f(-0.03 * k)}:bs={_f(0.04 * k)}",
            f"vignette=angle=PI/{_f(1 + 3.2 * k)}"]


def _lofi_repost(k: float) -> list[str]:
    # AUT-621 "low-quality look": a phone clip compressed and reposted many times, not a colour filter. Measured
    # off Drive ref 35840.mp4 (IG sticker + repost "x" watermark masked out): mean Laplacian variance ~32 (vs a
    # normal handheld clip, hundreds+), FFT high-frequency ratio ~0.002, saturation ~0.34, luma ~52/255 (dark),
    # 5th-pct luma ~13 (lifted, murky, not crushed black), near-zero highlight clipping (pale, not blown), 8x8
    # blockiness ~1.13 (barely above the 1.0 no-blocking baseline -- confirms no visible JPEG grid, so this grade
    # alone is not the look: the resolution/motion-smear loss carrying the actual damage lives in
    # `lofi_repost_extra`, spliced in by the `look` node before this grade). Dark, flat, slightly green-murky
    # shadows, pale rolled-off highlights, muted colour.
    return [f"eq=brightness={_f(-0.05 * k)}:contrast={_f(1 - 0.06 * k)}:saturation={_f(1 - 0.42 * k)}"
            f":gamma={_f(1 - 0.07 * k)}",
            f"colorbalance=rs={_f(-0.02 * k)}:gs={_f(0.02 * k)}:bs={_f(-0.015 * k)}",
            f"curves=all='0/{_f(0.035 * k)} 1/{_f(1 - 0.02 * k)}'"]


def lofi_repost_short_side(intensity: float) -> int:
    """Short side (px) the clip is shrunk to before being blown back up: 200 at 1.0, x0.45 per +1.0 of strength
    (~122 at 1.6, 90 at 2.0), floor 72. Re-picked by eye (AUT-630 review round 1): an earlier 560 px pass left
    the default reading as a colour grade on clean video in motion -- jacket stripes, zipper teeth, door trim
    stayed crisp -- while the reference is visibly mushier throughout. 200 px plus the stronger post-shrink
    blur below reads as the reference's kind of damage (fine texture gone, big shapes like the headset box and
    door frame still readable) without losing the subject. The old scheme shrank to a fraction of the source's
    own size, so a 4K clip kept ~7x the detail of 720p at the same setting."""
    return max(72, round(200 * 0.45 ** (min(2.0, intensity) - 1)))


def lofi_repost_extra(intensity: float) -> list[str]:
    """The part of `lofi_repost` a colour grade can't give: real resolution loss (downsample then upsample back,
    softening fine texture into mush while bigger edges stay firmer -- the reference's shirt/skin/wood smear) and
    temporal motion smear (`tmix`, blending the current frame with its last two so a fast hand or knife drags a
    trail, current frame always weighted highest so the trail reads as motion blur, not a backwards-lagging
    double exposure). `PRESETS`'s `Callable[[float], list[str]]` grade functions take only `intensity`, so this
    stays outside `filter_chain` and the `look` node splices it in before the grade (same pattern as
    `box_filter`). No-op at intensity 0.

    Fixed 2026-12-27 (review on AUT-621): this used to take the frame's own width/height and bake literal
    pixel sizes into the scale filters. `media.probe`'s width/height are the file's *coded* dimensions, taken
    before ffmpeg applies a rotation side-data (e.g. a portrait phone clip stored sideways, `rotation=-90`);
    ffmpeg auto-rotates the decoded frame before `-vf` runs, so scaling back to the coded (pre-rotation) size
    stretched every such clip into the wrong aspect ratio. Using `iw`/`ih` (the filter's own, already-rotated
    runtime frame size) in both the downscale and the upscale-back expressions needs no caller-supplied
    dimensions at all, so there is nothing left to get out of sync with rotation.
    """
    if intensity <= 0:
        return []
    k = min(2.0, intensity)
    short = lofi_repost_short_side(k)
    # AUT-630: shrink to a *fixed* short side set by strength, never above the source (min(1, ...)), so a 4K and a
    # 1080p clip end up with the same amount of detail. The first scale is runtime-relative (iw/ih), so rotation
    # side-data stays right; the way back goes through scale2ref to the pre-shrink frame, because the shrink
    # factor is no longer a constant we can divide by. The blur runs at the low resolution (same sigma in
    # low-res pixels at any source size). trunc(.../2)*2 keeps even sizes for yuv420p.
    fac = f"min(1,{short}/min(iw,ih))"
    # sigma is in low-res pixels (post-shrink), so it needs to be bigger than the old source-pixel blur to read
    # at this much smaller frame size -- re-picked alongside short_side (AUT-630 review round 1).
    sigma = 1.2 * k
    blur = f",gblur=sigma={_f(sigma)}:steps=1" if sigma > 0.01 else ""
    graph = (f"split[lq_o][lq_d];[lq_d]scale='max(2,trunc(iw*{fac}/2)*2)':'max(2,trunc(ih*{fac}/2)*2)':flags=bilinear"
             f"{blur}[lq_s];[lq_s][lq_o]scale2ref=w=iw:h=ih:flags=bilinear[lq_x][lq_r];[lq_r]nullsink;[lq_x]null")
    parts = [graph]
    # tmix weights go oldest -> newest; the current frame is always the largest (3) so a moving object's
    # latest position stays the sharpest point and earlier positions fade behind it, instead of a hard 2-frame
    # double exposure (equal weights) or a past-heavy ghost that lags behind where the subject actually is.
    parts.append(f"tmix=frames=3:weights='{_f(0.6 * k)} {_f(1.2 * k)} 3'")
    return parts


def _mono_crush(k: float) -> list[str]:
    # the trend-insert B&W (reference study 2026-12-13, DeZOeh / Df2E / DgsF31): no colour, crushed blacks and
    # clipped whites, luma std ~87-106 against ~60 for the warm footage around it
    lo, hi = 0.12 * k, 1 - 0.10 * k
    return ["hue=s=0", f"curves=all='0/0 {_f(lo)}/0 {_f(hi)}/1 1/1'", f"eq=contrast={_f(1 + 0.12 * k)}"]


def box_filter(width: int, height: int, aspect: float, color: str = "black") -> str:
    """Letterbox: the picture cover-fitted into a centred `aspect` (w/h) box on a `color` frame of width x height,
    e.g. 1.28 for the B&W insert in DeZOeh, 1.0 for DgsF31's square box."""
    bw = width - width % 2
    bh = min(height, round(bw / aspect / 2) * 2)
    return (f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:{color},setsar=1")


# preset -> (grade, default grain strength at intensity 1)
PRESETS: dict[str, tuple[Callable[[float], list[str]], int]] = {
    "moody": (_moody, 0),
    "grain": (lambda k: [], 24),
    "moody_grain": (_moody, 20),
    "digicam": (_digicam, 6),
    "faded": (_faded, 8),
    "bw_grain": (_bw, 26),
    "warm_pink": (_warm_pink, 0),
    "cool_night": (_cool_night, 0),
    "lofi_cam": (_lofi_cam, 8),
    "mono_crush": (_mono_crush, 0),
    "lofi_repost": (_lofi_repost, 0),
    "none": (lambda k: [], 0),
}


def filter_chain(preset: str, intensity: float = 1.0, *, video: bool, grain: int | None = None,
                 datestamp_file: Path | None = None, height: int | None = None) -> str:
    """The ffmpeg -vf chain for a look. `grain` overrides the preset's grain (0 turns it off).

    Grain is luma-only noise; temporal (changes per frame) for video, fixed for stills.
    `datestamp_file` holds the stamp text (a file, so no filtergraph escaping); `height` sizes it.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown look '{preset}'; known: {', '.join(PRESETS)}")
    grade, g0 = PRESETS[preset]
    parts = grade(intensity) if intensity > 0 else []
    g = round(g0 * intensity) if grain is None else grain
    if g > 0:
        parts.append(f"noise=c0s={min(g, 100)}" + (":c0f=t" if video else ""))
    if datestamp_file is not None:
        parts.append(datestamp_filter(datestamp_file, height or 1080))
    parts.append("format=yuv420p" if video else "format=yuvj444p")
    return ",".join(parts)


def datestamp_filter(text_file: Path, height: int) -> str:
    """Orange LCD-style date in the bottom-right corner, like a 2000s digicam."""
    font = next((f for f in MONO_FONTS if Path(f).exists()), None)
    size = max(12, round(height * 0.032))
    src = f"fontfile={font}" if font else "font=Monospace"
    return (f"drawtext={src}:textfile={text_file}:fontsize={size}:fontcolor=0xFF9A2E"
            f":borderw={max(1, size // 14)}:bordercolor=0xC23A00@0.55"
            f":x=w-tw-{round(height * 0.04)}:y=h-th-{round(height * 0.05)}")
