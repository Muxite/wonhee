"""Caption loop: one clip, one caption, one grade, optionally played forward then back so it loops.

Why: a static caption over existing footage is the cheapest reel there is, and the four lazy-genius reels (2026-12-24)
came from one project script. This is that script's mechanics as a spec. It writes two files per reel: a preview with
the caption burned in (to judge placement and timing) and a blank without it, because the real caption is typed in
Instagram's own app. Sound is the clip's own or none; no music is generated here.

CPU only, DB-free. Each render is two ffmpeg passes over a few seconds of one clip, so memory stays small (the one
buffered stretch is half the length of a forward-then-back loop, at output size)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageFilter

from wonhee.edit import igtext
from wonhee.procenv import clean_env
from wonhee.review.gates import SAFE

# Named grades are ffmpeg filter chains; any other `grade` string is used as a raw chain. "none" leaves the picture.
GRADES = {
    "none": "null",
    "night": "eq=brightness=-0.09:contrast=0.86:saturation=0.62,colorbalance=rs=-.05:bs=.09:rm=-.05:bm=.07,vignette=PI/5",
    "dusk": "eq=brightness=-0.12:contrast=0.88:saturation=0.5,vignette=PI/6",
    "wet": "eq=brightness=-0.03:saturation=0.85",
    "muted": "eq=saturation=0.8",
}
LOOPS = ("none", "pingpong")
AUDIO = ("clip", "none")
KEYS = {"name", "clip", "in", "text", "length", "mode", "place", "y", "scale", "style", "grade", "loop", "audio", "lufs",
        "fit_safe"}
FPS = 30


def default_length(text: str) -> float:
    """Reading time: words / 4 + 2 s (the rule the four lazy-genius reels used)."""
    return round(len(text.split()) / 4 + 2.0, 2)


def check_spec(spec: dict) -> dict:
    """The spec with defaults filled in; raises ValueError naming the key that is wrong."""
    bad = set(spec) - KEYS
    if bad:
        raise ValueError(f"unknown spec key(s) {sorted(bad)}; keys: {sorted(KEYS)}")
    for k in ("name", "clip", "text"):
        if not spec.get(k):
            raise ValueError(f"spec needs {k!r}")
    s = {"in": 0.0, "mode": "plain_white", "scale": 0.8, "style": "classic", "grade": "none", "loop": "none",
         "audio": "clip", "y": 0.25, "fit_safe": True, "lufs": None, **spec}
    s["length"] = float(spec["length"]) if spec.get("length") else default_length(s["text"])
    if s["loop"] not in LOOPS:
        raise ValueError(f"loop must be one of {LOOPS}, not {s['loop']!r}")
    if s["audio"] not in AUDIO:
        raise ValueError(f"audio must be one of {AUDIO}, not {s['audio']!r}")
    if s["style"] not in igtext.STYLES or s["mode"] not in ("plain_white", "plain_black", "label_white", "label_black",
                                                            "outline"):
        raise ValueError(f"unknown caption style {s['style']!r} or mode {s['mode']!r}")
    if "place" in spec and spec["place"] not in igtext.PLACES:
        raise ValueError(f"place must be one of {sorted(igtext.PLACES)}")
    return s


def _layer(s: dict, scale: float, limit_px: float | None = None) -> tuple[Image.Image, list[int]]:
    blk = igtext.render(s["text"], s["style"], s["mode"], width=1080, scale=scale, limit_px=limit_px)
    im = Image.new("RGBA", (1080, 1920))
    top = (round(1920 * igtext.PLACES[s["place"]]) if s.get("place") else round(1920 * s["y"] - blk.image.height / 2))
    im.alpha_composite(blk.image, ((1080 - blk.image.width) // 2, top))
    x0, y0, x1, y1 = im.getbbox()
    box = [x0, y0, x1 - x0, y1 - y0]   # the text block itself, not its shadow
    if s["mode"] == "plain_white":   # Instagram's own faint text shadow, a bit wider so it holds over texture
        sh = Image.new("RGBA", im.size)
        sh.putalpha(im.getchannel("A").filter(ImageFilter.GaussianBlur(9)).point(lambda v: min(255, int(v * 0.75))))
        sh.alpha_composite(im)
        im = sh
    return im, box


def _inside_safe(box: list[int]) -> bool:
    x, y, w, h = box
    return (x >= SAFE["left"] * 1080 and y >= SAFE["top"] * 1920 and x + w <= 1080 * (1 - SAFE["right"])
            and y + h <= 1920 * (1 - SAFE["bottom"]))


def caption_layer(s: dict, size: tuple[int, int] = (1080, 1920)) -> tuple[Image.Image, list[int], float]:
    """The full-frame RGBA caption layer, its text box [x, y, w, h] in 1080x1920 pixels and the scale used. `y` is the
    block's centre as a share of the height; `place` (top / upper / middle / lower) puts its top there instead. With
    `fit_safe` the text shrinks in 2 % steps until it is clear of Instagram's button areas (the `wonhee check` zones)."""
    scale = s["scale"]
    im, box = _layer(s, scale)
    while s["fit_safe"] and not _inside_safe(box) and scale > 0.3:
        # A centred block clears the right-hand buttons only if it is at most twice the distance from the middle to
        # that edge wide, so wrap the text to that width first, then shrink it if it is still too tall.
        pad = 2 * igtext.STYLES[s["style"]].pad_x * scale + 4
        im, box = _layer(s, scale, 2 * 1080 * (0.5 - SAFE["right"]) - pad)
        if not _inside_safe(box):
            scale = round(scale - 0.02, 2)
    return (im if size == (1080, 1920) else im.resize(size, Image.LANCZOS)), box, scale


def _ff(*a) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True, env=clean_env())


def render(spec: dict, out_dir: Path, draft: bool = False) -> dict:
    """Write <name>-blank.mp4, <name>-preview.mp4 and <name>-preview.slot.json (the caption box, which `wonhee check`
    tests against Instagram's button areas) into out_dir. A draft is 540x960 at a lower quality."""
    s = check_spec(spec)
    clip = Path(s["clip"]).expanduser()
    if not clip.exists():
        raise ValueError(f"clip not found: {clip}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = (540, 960) if draft else (1080, 1920)
    d = s["length"]
    pp = s["loop"] == "pingpong"
    take = d / 2 if pp else d
    have = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(clip)], capture_output=True, text=True, check=True).stdout)
    if s["in"] + take > have + 0.05:   # ffmpeg would quietly write a shorter reel
        raise ValueError(f"clip is {have:.2f} s: {take:.2f} s from {s['in']} s runs {s['in'] + take - have:.2f} s past "
                         f"its end; lower `in` or `length`")
    v = f"[0:v]fps={FPS},scale={w}:{h},{GRADES.get(s['grade'], s['grade'])},format=yuv420p"
    v += ",split[x][y];[y]reverse[z];[x][z]concat=n=2:v=1[v]" if pp else "[v]"
    enc = ["-c:v", "libx264", "-crf", 28 if draft else 17, "-preset", "veryfast" if draft else "medium",
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart", "-t", d]
    blank, preview = out_dir / f"{s['name']}-blank.mp4", out_dir / f"{s['name']}-preview.mp4"
    if s["audio"] == "clip":
        a = "[0:a]aresample=48000,highpass=f=70" + (",asplit[p][q];[q]areverse[r];[p][r]concat=n=2:v=0:a=1[a]" if pp
                                                      else "[a]")
        maps, aenc = ["-map", "[v]", "-map", "[a]"], ["-c:a", "aac", "-b:a", "192k"]
        if s["lufs"] is not None:   # optional: bring a quiet ambient clip to a level `wonhee check` accepts
            a = a.replace("[a]", f",loudnorm=I={s['lufs']}:TP=-2,aresample=48000,alimiter=limit=.8:level=disabled[a]")
        fc = v + ";" + a
    else:
        maps, aenc, fc = ["-map", "[v]", "-an"], [], v
    _ff("-ss", s["in"], "-t", take, "-i", clip, "-filter_complex", fc, *maps, *enc, *aenc, blank)
    layer, box, scale = caption_layer(s, (w, h))
    png = out_dir / f"{s['name']}-caption.png"
    layer.save(png)
    penc = list(enc)
    penc[penc.index("-crf") + 1] = 28 if draft else 20
    _ff("-i", blank, "-i", png, "-filter_complex", "[0:v][1:v]overlay=0:0,format=yuv420p[v]", "-map", "[v]",
        *(["-map", "0:a", "-c:a", "copy"] if s["audio"] == "clip" else ["-an"]), *penc, preview)
    k = w / 1080
    slot = {"text": s["text"], "box": [round(box[0] * k), round(box[1] * k), round((box[0] + box[2]) * k),
                                       round((box[1] + box[3]) * k)], "frame": [w, h]}
    (out_dir / f"{s['name']}-preview.slot.json").write_text(json.dumps(slot), encoding="utf-8")
    return {"preview": str(preview), "blank": str(blank), "length": d, "box": box, "loop": s["loop"], "scale": scale}
