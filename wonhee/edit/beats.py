"""Beat-cut reels: trend edits laid on one continuous music bed (docs/production/footage.md › Beat cuts).

Promoted from the wakeup-christmas builds (AUT-261, tools/build1-7.py), where every version was a new hand-rolled
script and two of them broke the same way: a music bed spliced from slices (a skipping record) and a zoom blur made
by averaging frames (onion-skin ghosts). Here the bed is always one take, effects come from `wonhee.edit.vfx`, and
the trend grammar the 2026-12-13 reference study measured (docs/references/insta-2026-12-13.md) is built in: dips to
white or black with the caption swapped on the peak, letterboxed inserts, a hard contrast jump for B&W templates.

A spec is JSON (paths relative to the spec file, or to its `root`, itself relative to the spec file):

    {"size": [1080, 1920], "fps": 30, "beat": 0.9231,                # or "auto": measured from the bed
     "audio": {"src": "trend.m4a", "in": 0.0, "loudnorm": -9, "fade_out": 0.3},
     "length": 10.85,                                  # optional: trims the reel (and the bed) to this
     "caption": {"font": "Figtree-VF.ttf", "size": 72, "y": 0.20, "border": 4},
     "shots": [
       {"src": "desk.mp4", "in": 1.0, "beats": 1, "caption": "reports", "out": "white"},
       {"src": "ref.mp4", "in": 4.47, "dur": 2.7, "crop": [0, 537, 1080, 845], "fit": "width", "bw": 1.3},
       {"src": "soup.mp4", "in": 2.0, "beats": 0.5, "gamma": 0.7, "push": 0.0025,
        "intro_blur": {"amount": 0.9, "frames": 6, "keep": 0.22}, "vfx": [{"fx": "soft_light", "amount": 0.35}],
        "ffgrade": "eq=contrast=1.1:saturation=1.25"}]}

Shot keys: `src`, `in` (s), `dur` (s) or `beats`, `speed` (2 = twice as fast), `crop` [x, y, w, h] in pixels of the
decoded frame (short side at most the output's long side), `fit` "cover" (fill, centred on `focus` [fx, fy]) or
"width" (fit the width, letterbox on black, centred at `box_y`), `gamma` (<1 lifts), `push` (scale added per frame),
`intro_blur` (a blur that resolves over the first `frames`: the "zoom blur into the cut"; `"kind": "vertical"` is
the wake-up trend's vertical smear into its insert, which decays over about 9 frames), `print` (the
photo-stack move: the shot pops in as a tilted white-bordered card over a darkened blur of itself; keys `scale`
0.8, `angle` degrees 4, `border` px 22, `pop` frames 4, `bg` background brightness 0.3), `vfx` (a
wonhee.edit.vfx stack, centre mask only), `bw` (desaturate, then this contrast), `ffgrade` (an ffmpeg filter run on
the finished shot), `caption` (shown for the whole shot) with `caption_pos` [fx, fy] (centre x and top y as fractions of the frame;
default centred at the spec's caption y), `out` "cut" | "white" | "black" with `dip` [up, down]
frames (default 0.1 s each side; the peak sits on the boundary, so the caption swaps on the full white/black), or
[up, hold, down] for exact counts (a `transitions.Dip`: up and down visible ramp frames, hold full frames from the
boundary on). Top-level `dip_vignette` (corner / centre luma of a white dip frame, 0.615 = the wake-up trend's ref
#2) shades the dip colour like the reference's vignette.

Captions: `"caption": {"engine": "pil", "font": "Archivo-VF.ttf", "axes": {"wght": 900, "wdth": 100}, "size": 96,
"stroke": 9, "stroke_color": "black", "color": "white"}` draws them with PIL (variable-font axes, a thick stroke, "\\n"
line breaks) and composites them over the dip, so they can sit in both files; the default engine is ffmpeg drawtext.
Every PIL caption box is moved out of the Instagram UI (top strip, the right-hand button rail, the bottom caption
block; docs/production/watchouts.md) and reported in plan.json; `captions_ui/` gets one frame per caption with the
zones drawn on it. Top-level `"blank": {"captions": true, "audio": false}` makes the blank carry the captions and no
audio track at all (default: no captions, with audio).

`"beat": "auto"` measures the bed's beat grid from `audio.in` (wonhee.analyze.beatgrid) and uses its period. Either
way, when the spec has audio, plan.json gets `grid` (BPM, period, first beat, fit quality, warnings, the few strongest
kicks that may carry a full-frame impact) and `on_beat`: every boundary against the nearest beat or half beat and the
nearest real hit, in frames; past 3 frames it is off the beat (video-shotcraft's render-back check). plan.json also
gets `legible`: every caption's contrast against the pixels behind it (wonhee.analyze.legible), with the fix.

Outputs: <name>_preview.mp4 (captions), <name>_blank.mp4 (none unless `blank.captions`), events.jpg (the frames around every cut and dip,
so a reviewer sees 1-6 frame events that a one-frame-a-second watch skips), and plan.json (frame of every boundary)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wonhee.analyze import legible
from wonhee.edit import fx, vfx
from wonhee.edit.montage import dipchain
from wonhee.edit.montage.transitions import Dip

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"


class BeatsError(ValueError):
    pass


def load(path: Path) -> dict:
    spec = json.loads(Path(path).read_text())
    spec["_dir"] = str(Path(path).resolve().parent)
    if not spec.get("shots"):
        raise BeatsError("a beats spec needs shots")
    for k, s in enumerate(spec["shots"]):
        if "src" not in s:
            raise BeatsError(f"shot {k}: no src")
        if "dur" not in s and "beats" not in s:
            raise BeatsError(f"shot {k}: give dur (s) or beats")
        if "beats" in s and not spec.get("beat"):
            raise BeatsError(f"shot {k}: beats needs the spec's beat (seconds per beat)")
        if s.get("out", "cut") not in ("cut", "white", "black"):
            raise BeatsError(f"shot {k}: out must be cut, white or black")
        if s.get("fit", "cover") not in ("cover", "width", "blur"):
            raise BeatsError(f"shot {k}: fit must be cover, width or blur")
        cp = s.get("caption_pos")
        if cp is not None and not (len(cp) == 2 and all(0 <= v <= 1 for v in cp)):
            raise BeatsError(f"shot {k}: caption_pos must be [fx, fy] between 0 and 1")
        vfx.check(s.get("vfx", []))
        if not _path(spec, s["src"]).is_file():
            raise BeatsError(f"shot {k}: no such clip {_path(spec, s['src'])}")
    if spec.get("audio") and not _path(spec, spec["audio"]["src"]).is_file():
        raise BeatsError(f"no such audio {_path(spec, spec['audio']['src'])}")
    b = spec.get("beat")
    if b is not None and b != "auto" and not (isinstance(b, (int, float)) and b > 0):
        raise BeatsError('beat must be seconds per beat or "auto"')
    if b == "auto" and not spec.get("audio"):
        raise BeatsError('beat "auto" measures the audio bed: give audio')
    return spec


def measure_grid(spec: dict):
    """The bed's beat grid from `audio.in` (times in the reel's clock); with beat "auto" its period becomes the
    spec's beat. None without audio."""
    from wonhee.analyze import beatgrid
    a = spec.get("audio")
    if not a:
        return None
    try:
        grid = beatgrid.measure(_path(spec, a["src"]), float(a.get("in", 0)), spec.get("length"))
    except ValueError as e:
        if spec.get("beat") == "auto":
            raise BeatsError(f"beat auto: {e}") from e
        return None
    if spec.get("beat") == "auto":
        spec["beat"] = grid.grid.period
    return grid


def grid_report(grid, spans: list[tuple[int, int]], fps: float) -> dict:
    from wonhee.analyze import beatgrid
    g = grid.grid
    return {"grid": {"bpm": g.bpm, "period": g.period, "first_beat": g.t0, "match": g.match,
                     "mean_abs_ms": g.mean_abs_ms, "why": grid.why, "warnings": grid.warnings,
                     "slams": [h.t for h in grid.slams]},
            "on_beat": beatgrid.cut_errors(grid, [f0 / fps for f0, _ in spans[1:]], fps)}


def _path(spec: dict, p: str) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else (Path(spec["_dir"]) / spec.get("root", ".") / q).resolve()


def plan(spec: dict) -> list[tuple[int, int]]:
    """(first frame, frame count) per shot. Edges are rounded once from cumulative seconds, so rounding never
    drifts against the music."""
    fps = spec.get("fps", 30)
    if spec.get("beat") == "auto":
        raise BeatsError('beat "auto" is resolved by measure_grid(spec) before plan')
    edges, t = [0.0], 0.0
    for s in spec["shots"]:
        t += s["dur"] if "dur" in s else s["beats"] * spec["beat"]
        edges.append(t)
    if spec.get("length"):
        edges = [min(e, spec["length"]) for e in edges]
        edges[-1] = spec["length"]
    fr = [round(e * fps) for e in edges]
    return [(fr[k], fr[k + 1] - fr[k]) for k in range(len(spec["shots"]))]


def _fit(f: np.ndarray, s: dict, W: int, H: int) -> np.ndarray:
    if s.get("crop"):
        x, y, w, h = (int(v) for v in s["crop"])
        f = f[y:y + h, x:x + w]
    h, w = f.shape[:2]
    if s.get("fit", "cover") == "width":
        sc = W / w
        g = cv2.resize(f, (W, max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
        out = np.zeros((H, W, 3), np.uint8)
        y0 = round(H * s.get("box_y", 0.5) - g.shape[0] / 2)
        a, b = max(0, y0), min(H, y0 + g.shape[0])
        out[a:b] = g[a - y0:b - y0]
        return out
    if s.get("fit") == "blur":  # the whole picture at full width over a darkened blurred cover of itself
        bg = _fit(f, {"focus": s.get("focus", (0.5, 0.5))}, W, H)
        bg = (cv2.GaussianBlur(bg, (0, 0), W / 30) * float(s.get("bg", 0.45))).astype(np.uint8)
        g = cv2.resize(f, (W, max(1, round(h * W / w))), interpolation=cv2.INTER_AREA)
        y0 = round(H * s.get("box_y", 0.5) - g.shape[0] / 2)
        a, b = max(0, y0), min(H, y0 + g.shape[0])
        bg[a:b] = g[a - y0:b - y0]
        return bg
    sc = max(W / w, H / h)
    g = cv2.resize(f, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    fx, fy = s.get("focus", (0.5, 0.5))
    x0 = int(np.clip(round(g.shape[1] * fx - W / 2), 0, g.shape[1] - W))
    y0 = int(np.clip(round(g.shape[0] * fy - H / 2), 0, g.shape[0] - H))
    return g[y0:y0 + H, x0:x0 + W]


def _print_card(f: np.ndarray, p: dict, i: int) -> np.ndarray:
    """The picture as a tilted white-bordered print on a darkened blur of itself. It lands with a small overshoot
    (bigger and more tilted for the first `pop` frames), like the photo stack in the trend's template."""
    H, W = f.shape[:2]
    pop = max(1, int(p.get("pop", 4)))
    k = max(0.0, 1 - i / pop) ** 2
    border = int(p.get("border", 22))
    cw = round(W * float(p.get("scale", 0.8)))
    ch = round(cw * 1.18)
    sc = max(cw / W, ch / H)
    g = cv2.resize(f, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
    y0, x0 = (g.shape[0] - ch) // 2, (g.shape[1] - cw) // 2
    pic = g[y0:y0 + ch, x0:x0 + cw]
    card = np.full((ch + 2 * border + border // 2, cw + 2 * border, 3), 1.0, np.float32)
    card[border:border + ch, border:border + cw] = pic
    ang = float(p.get("angle", 4)) * (1 + 1.5 * k)
    zoom = 1 + 0.14 * k
    h2, w2 = card.shape[:2]
    M = cv2.getRotationMatrix2D((w2 / 2, h2 / 2), ang, zoom)
    M[:, 2] += (W / 2 - w2 / 2, H / 2 - h2 / 2)
    layer = cv2.warpAffine(card, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(np.ones((h2, w2), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    bg = cv2.GaussianBlur(f, (0, 0), max(6.0, W / 28)) * float(p.get("bg", 0.3))
    shadow = cv2.GaussianBlur(np.roll(alpha, (round(H * 0.012), round(W * 0.012)), axis=(0, 1)), (0, 0), W / 60)
    bg = bg * (1 - 0.6 * shadow[..., None])
    return layer * alpha[..., None] + bg * (1 - alpha[..., None])


def _shot_frames(spec: dict, s: dict, n: int) -> list[np.ndarray]:
    fps, (W, H) = spec.get("fps", 30), spec.get("size", (1080, 1920))
    speed = float(s.get("speed", 1.0))
    raw, _ = vfx.decode(_path(spec, s["src"]), float(s.get("in", 0.0)), n / fps * speed + 0.25, max(W, H),
                        fps / speed)
    blur = s.get("intro_blur") or {}
    stack = s.get("vfx", [])
    center = vfx.center_mask(H, W) if stack else None
    out = []
    for i in range(n):
        f = _fit(raw[min(i, len(raw) - 1)], s, W, H)
        x = f.astype(np.float32) / 255
        if s.get("gamma"):
            x = x ** float(s["gamma"])
        if s.get("push"):
            x = vfx._scale_about(x, 1 + float(s["push"]) * i, 0.5, 0.5)
        if s.get("print"):
            x = _print_card(x, s["print"], i)
        if blur:
            amt = float(blur.get("amount", 0.9)) * max(0.0, 1 - i / float(blur.get("frames", 6))) ** 2
            if blur.get("kind", "zoom") == "vertical":  # the wake-up trend's insert entry (silvan ref, f138-147)
                x = fx.motion_blur(x, amt, angle=90.0) if amt > 0 else x
            else:
                x = vfx.zoom_blur(x, None, amount=amt, keep=float(blur.get("keep", 0.22)))
        if stack:
            x = vfx.run_stack(x, stack, lambda kind: center, i)
        if s.get("bw"):
            y = vfx._luma(x)[..., None]
            x = np.repeat(np.clip((y - 0.5) * float(s["bw"]) + 0.5, 0, 1), 3, axis=2)
        out.append(np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8))
    return out


def _shot_key(spec: dict, s: dict, n: int) -> str:
    src = _path(spec, s["src"])
    st = src.stat()
    keep = {k: v for k, v in s.items() if k not in ("caption", "out", "dip")}
    blob = json.dumps([str(src), st.st_size, st.st_mtime_ns, keep, n, spec.get("fps", 30), spec.get("size")],
                      sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def render_shot(spec: dict, s: dict, n: int, cache: Path) -> Path:
    """One shot to an intermediate clip (cached on everything that changes its pixels)."""
    dst = cache / f"shot_{_shot_key(spec, s, n)}.mp4"
    if dst.exists():
        return dst
    tmp = dst.with_suffix(".raw.mp4")
    vfx.encode(_shot_frames(spec, s, n), tmp, spec.get("fps", 30), crf=12)
    if s.get("ffgrade"):
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(tmp), "-vf",
                            f"{s['ffgrade']},format=yuv420p,setsar=1", "-c:v", "libx264", "-crf", "12", "-preset",
                            "fast", str(dst)], capture_output=True, text=True)
        tmp.unlink(missing_ok=True)
        if r.returncode:
            raise BeatsError(f"ffgrade failed: {r.stderr[-400:]}")
    else:
        tmp.rename(dst)
    return dst


def dip_curve(spec: dict, spans: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Per output frame: dip strength 0..1 and its colour (1 white, 0 black). The peak sits on the boundary frame."""
    fps = spec.get("fps", 30)
    total = spans[-1][0] + spans[-1][1]
    a, col = np.zeros(total), np.ones(total)
    for k, s in enumerate(spec["shots"][:-1]):
        if s.get("out", "cut") == "cut":
            continue
        b = spans[k + 1][0]
        c = 1.0 if s["out"] == "white" else 0.0
        dip = s.get("dip", (round(0.1 * fps), round(0.1 * fps)))
        if len(dip) == 3:  # [up, hold, down]: transitions.Dip, exact frame counts as the ledger measures them
            d = Dip("white" if c else "black", *dip)
            for j, v in enumerate(d.opacity()):
                i = b - d.up + j
                if 0 <= i < total and v > a[i]:
                    a[i], col[i] = v, c
            continue
        up, down = dip  # legacy [up, down]: the ramp ends are 0, so it measures (up-1) / 1 / (down-1)
        for i in range(b - up, b + down + 1):
            if 0 <= i < total:
                v = (i - (b - up)) / up if i < b and up else ((b + down - i) / down if i > b and down else 1.0)
                if v > a[i]:
                    a[i], col[i] = v, c
    return a, col


def _cap_x(s: dict) -> str:
    cp = s.get("caption_pos")
    return f"w*{cp[0]}-text_w/2" if cp else "(w-text_w)/2"


def _cap_y(s: dict, cs: dict) -> float:
    cp = s.get("caption_pos")
    return cp[1] if cp else cs.get("y", 0.20)


def _caption_filter(spec: dict, spans: list[tuple[int, int]]) -> str:
    fps = spec.get("fps", 30)
    cs = spec.get("caption", {})
    font = cs.get("font", "Figtree-VF.ttf")
    fp = FONTS / font if not Path(font).is_absolute() else Path(font)
    parts = []
    for s, (f0, n) in zip(spec["shots"], spans):
        if not s.get("caption"):
            continue
        t = s["caption"].replace("\\", "\\\\").replace("'", "’").replace(":", "\\:")
        a0, a1 = f0 / fps, (f0 + n) / fps - 0.001
        parts.append(f"drawtext=fontfile={fp}:text='{t}':fontcolor={cs.get('color', 'white')}:"
                     f"fontsize={cs.get('size', 72)}:borderw={cs.get('border', 4)}:bordercolor=black@0.45:"
                     f"x={_cap_x(s)}:y=h*{_cap_y(s, cs)}:enable='between(t,{a0:.4f},{a1:.4f})'")
    return ",".join(parts)


# Instagram UI zones as fractions of the frame (docs/production/watchouts.md, measured 2026-10-20): the header takes
# the top 7.5 %, the username/caption block starts at 79 %, the button rail is the right 13 % from 37 % to 86 %.
UI_TOP, UI_BOTTOM, UI_RAIL_X, UI_RAIL_Y = 0.075, 0.79, 0.87, (0.37, 0.86)


def _pil_font(cs: dict) -> ImageFont.FreeTypeFont:
    font = cs.get("font", "Archivo-VF.ttf")
    fp = FONTS / font if not Path(font).is_absolute() else Path(font)
    f = ImageFont.truetype(str(fp), int(cs.get("size", 96)))
    axes = {{"wght": "Weight", "wdth": "Width"}.get(k, k): v for k, v in (cs.get("axes") or {}).items()}
    if axes:  # variable font: pin the named axes, leave the rest at their defaults
        f.set_variation_by_axes([axes.get(a["name"].decode() if isinstance(a["name"], bytes) else a["name"],
                                          a["default"]) for a in f.get_variation_axes()])
    return f


def caption_layer(spec: dict, s: dict) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """(rgb float 0..1, alpha 0..1, info) of one shot's caption, moved out of the IG UI zones. info has the box in
    pixels (x0, y0, x1, y1), whether it had to move, and the requested box."""
    if not s.get("caption"):
        return None
    W, H = spec.get("size", (1080, 1920))
    cs = {**spec.get("caption", {}), **s.get("caption_style", {})}
    f = _pil_font(cs)
    stroke = int(cs.get("stroke", cs.get("border", 8)))
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    spacing = int(cs.get("size", 96) * 0.08)
    bb = probe.multiline_textbbox((0, 0), s["caption"], font=f, stroke_width=stroke, align="center", spacing=spacing)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    cp = s.get("caption_pos")
    cx, top = (cp[0] * W, cp[1] * H) if cp else (W / 2, cs.get("y", 0.28) * H)
    want = (cx - tw / 2, top, cx + tw / 2, top + th)
    x0, y0 = want[0], want[1]
    margin = W * 0.04
    # the rail is only a problem where the box reaches into its height band: slide it left until it clears
    y1 = y0 + th
    if y1 > H * UI_RAIL_Y[0] and y0 < H * UI_RAIL_Y[1] and x0 + tw > W * UI_RAIL_X:
        x0 = W * UI_RAIL_X - tw
    x0 = min(max(x0, margin), W - margin - tw)
    y0 = min(max(y0, H * UI_TOP + stroke), H * UI_BOTTOM - th - stroke)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).multiline_text((x0 - bb[0], y0 - bb[1]), s["caption"], font=f, fill=cs.get("color", "white"),
                                         stroke_width=stroke, stroke_fill=cs.get("stroke_color", "black"),
                                         align="center", spacing=spacing)
    a = np.asarray(layer).astype(np.float32) / 255
    box = (round(x0), round(y0), round(x0 + tw), round(y0 + th))
    info = {"box": box, "moved": abs(x0 - want[0]) > 1 or abs(y0 - want[1]) > 1,
            "box_frac": [round(box[0] / W, 3), round(box[1] / H, 3), round(box[2] / W, 3), round(box[3] / H, 3)]}
    return a[..., :3], a[..., 3], info


def draw_ui_zones(frame: np.ndarray) -> np.ndarray:
    """The frame with the Instagram UI zones tinted red (review picture: a caption must not touch them)."""
    H, W = frame.shape[:2]
    out = frame.astype(np.float32)
    zones = [(0, 0, W, int(H * UI_TOP)), (0, int(H * UI_BOTTOM), W, H),
             (int(W * UI_RAIL_X), int(H * UI_RAIL_Y[0]), W, int(H * UI_RAIL_Y[1]))]
    for x0, y0, x1, y1 in zones:
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * 0.45 + np.array([40, 40, 255], np.float32) * 0.55
    return out.astype(np.uint8)


def _audio(spec: dict, length: float, dst: Path) -> Path:
    a = spec.get("audio")
    if not a:
        raise BeatsError("a beats reel needs audio (never silent)")
    fade = float(a.get("fade_out", 0.3))
    af = f"atrim=0:{length:.4f},asetpts=PTS-STARTPTS"
    if fade:
        af += f",afade=t=out:st={max(0.0, length - fade):.3f}:d={fade}"
    if a.get("loudnorm") is not None:
        af += f",loudnorm=I={a['loudnorm']}:TP=-1:LRA=7"
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{float(a.get('in', 0)):.4f}", "-i",
                        str(_path(spec, a["src"])), "-af", af, "-ar", "48000", "-ac", "2", str(dst)],
                       capture_output=True, text=True)
    if r.returncode:
        raise BeatsError(f"audio failed: {r.stderr[-400:]}")
    return dst


def _encoder(dst: Path, W: int, H: int, fps: float, audio: Path | None, vf: str, length: float) -> subprocess.Popen:
    """`audio` None writes no audio stream at all (the blank for a sound Muk syncs in Instagram)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{fps}", "-i", "-"] + (["-i", str(audio), "-map", "0:v", "-map", "1:a"] if audio else ["-map", "0:v"])
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-t", f"{length:.4f}", "-c:v", "libx264", "-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "192k"] if audio else ["-an"]
    cmd += ["-movflags", "+faststart", str(dst)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def events_sheet(thumbs: list[np.ndarray], marks: list[int], fps: float, dst: Path, around: int = 4) -> Path:
    """One row per boundary: the frames from `around` before to `around` after, numbered, the boundary boxed."""
    rows = []
    for b in marks:
        cells = []
        for i in range(b - around, b + around + 1):
            if 0 <= i < len(thumbs):
                c = thumbs[i].copy()
            else:
                c = np.zeros_like(thumbs[0])
            cv2.putText(c, f"{i} {i / fps:.2f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                        cv2.LINE_AA)
            if i == b:
                cv2.rectangle(c, (0, 0), (c.shape[1] - 1, c.shape[0] - 1), (0, 0, 255), 3)
            cells.append(c)
        rows.append(np.hstack(cells))
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.vstack(rows) if rows else thumbs[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return dst


def render(spec_path: Path, out: Path | None = None, name: str | None = None) -> dict:
    spec = load(spec_path)
    fps, (W, H) = spec.get("fps", 30), spec.get("size", (1080, 1920))
    grid = measure_grid(spec)
    spans = plan(spec)
    if any(n <= 0 for _, n in spans):
        raise BeatsError("a shot ends up with no frames (check length and durations)")
    total = spans[-1][0] + spans[-1][1]
    length = total / fps
    out = Path(out) if out else Path(spec["_dir"]) / "outputs" / spec.get("version", "v1")
    name = name or spec.get("name") or Path(spec_path).stem
    cache = Path(spec["_dir"]) / ".beats_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    segs = [render_shot(spec, s, n, cache) for s, (_, n) in zip(spec["shots"], spans)]
    audio = _audio(spec, length, cache / f"bed_{name}.wav")
    a, col = dip_curve(spec, spans)
    # dip_vignette: corner / centre luma of a white dip frame (the ledger's `vignette`; DeZOeh = 0.615). Only the
    # colour layer is shaded, so the shots under the dip are unchanged.
    shade = None
    if spec.get("dip_vignette", 1.0) < 1.0:
        shade = (1 - dipchain._alpha((W, H), dipchain.amount_for(spec["dip_vignette"])))[..., None].astype(np.float32)
    preview, blank = out / f"{name}_preview.mp4", out / f"{name}_blank.mp4"
    bs = spec.get("blank", {})
    pil = spec.get("caption", {}).get("engine", "drawtext") == "pil"
    if bs.get("captions") and not pil:
        raise BeatsError("blank.captions needs caption.engine \"pil\"")
    encs = [_encoder(preview, W, H, fps, audio, "" if pil else _caption_filter(spec, spans), length),
            _encoder(blank, W, H, fps, None if bs.get("audio") is False else audio, "", length)]
    layers = [caption_layer(spec, s) if pil else None for s in spec["shots"]]
    ui_dir = out / "captions_ui"
    thumbs, gi = [], 0
    # caption contrast (analyze/legible.py): the composited frame against the same frame without captions, 4 per s
    every, legible_rows = max(1, round(fps / 4)), []
    cap_rgb = legible.parse_color(spec.get("caption", {}).get("color", "white"))
    tw, th = 135, round(135 * H / W)
    for k, (seg, (_, n)) in enumerate(zip(segs, spans)):
        frames, _ = vfx.decode(seg, 0.0, None, max(W, H), fps)
        lay = layers[k]
        for i in range(n):
            f = frames[min(i, len(frames) - 1)]
            if f.shape[:2] != (H, W):
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            if a[gi] > 0:
                colour = 255 * col[gi] * (shade if shade is not None else 1.0)
                f = np.clip(f.astype(np.float32) * (1 - a[gi]) + colour * a[gi] + 0.5, 0, 255).astype(np.uint8)
            b = np.ascontiguousarray(f).tobytes()
            if lay is not None:  # captions sit over the dip at full opacity, as in the references
                rgb, al = lay[0] * 255, lay[1][..., None]
                g = np.clip(f.astype(np.float32) * (1 - al) + rgb[..., ::-1] * al + 0.5, 0, 255).astype(np.uint8)
                if i == n // 2 and a[gi] == 0:
                    ui_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(ui_dir / f"{k:02d}_{spec['shots'][k]['caption'].split(chr(10))[0][:20]}.jpg"),
                                draw_ui_zones(g), [cv2.IMWRITE_JPEG_QUALITY, 90])
                if (gi % every == 0 or a[gi] > 0.5) and (r := legible.measure_frame(g, f, gi / fps, color=cap_rgb,
                                                                     cover=lay[1] > 0.5)) is not None:
                    legible_rows.append(r)
                bg = np.ascontiguousarray(g).tobytes()
                encs[0].stdin.write(bg)
                encs[1].stdin.write(bg if bs.get("captions") else b)
            else:
                for e in encs:
                    e.stdin.write(b)
            thumbs.append(cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA))
            gi += 1
    for e, dst in zip(encs, (preview, blank)):
        e.stdin.close()
        err = e.stderr.read().decode(errors="replace")
        if e.wait():
            raise BeatsError(f"encode failed for {dst}: {err[-600:]}")
    marks = [f0 for f0, _ in spans[1:]]
    events = events_sheet(thumbs, marks, fps, out / "events.jpg")
    info = {"preview": str(preview), "blank": str(blank), "events": str(events), "frames": total, "fps": fps,
            "seconds": round(length, 3),
            "shots": [{"src": s["src"], "first_frame": f0, "frames": n, "start_s": round(f0 / fps, 3),
                       "caption": s.get("caption"), "out": s.get("out", "cut"),
                       **({"caption_box": lay[2]} if lay else {})} for s, (f0, n), lay in
                      zip(spec["shots"], spans, layers)]}
    if grid is not None:
        info.update(grid_report(grid, spans, fps))
    if pil:
        info["legible"] = legible.report(legible_rows)
    elif not bs.get("captions") and any(s.get("caption") for s in spec["shots"]):
        # drawtext: the blank is the clean twin; sample 4 a second plus every frame deep in a dip
        info["legible"] = legible.check_video(preview, blank, color=cap_rgb,
                                              times=[(i + 0.5) / fps for i in np.nonzero(a > 0.5)[0]])
    (out / "plan.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
