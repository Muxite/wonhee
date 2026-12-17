"""Cut engine: real phone footage into a short reel of captioned cards (the dayinlife shape).

Why it exists: the dayinlife reel (data/projects/2026-12-03-dayinlife) rebuilt the same ~400-line renderer for every
version, eleven copies in all. The cut itself stays bespoke (which clips, which lines, what order: that is the
edit.json), but the machinery under it recurs on every footage reel, so it lives here once.

The edit spec (JSON) is the v14 one:

    {"name", "version", "default_look",
     "style": {fonts, sizes, text_y, box, shadow, type_on_s, ambient_volume, "looks": {name: {knobs, texture, intensity}}},
     "pre": [screen pre-cuts, see prep_screens],
     "segments": [{"n", "time", "caption", "look"?, "style"?, "spin"?, "enh"?, "volume"?,
                   "shots": [{"src", "in", "out", "speed"?, "rotate"?, "focus_x"?, "gamma"?, "vfx"?}]}]}

A shot's `vfx` is a stack of frame-by-frame effects (wonhee.edit.vfx: zoom blur, prism, soft light, background
separation, flash, relight, any filter knob); that shot's span is rendered through it once into <work>/vfx/ (cached by
source, span and stack) and the card uses the result.

One card = one segment: its shots are cut together under one caption. The time types on first, then the line, done
by `type_on_s`; a clock `spin` moves the time between two values (the 3 h meeting). Every card is one ffmpeg pass
(seek, rotate, speed, 9:16 crop, exposure gamma, enhancement steps, LUT + texture, the text overlay, ambient or
silence) and the cards are joined with hard cuts, no re-encode. Ambient sound plays only on shots between 0.5x and 2x;
a sped-up shot gets silence, never chipmunk audio.

Rejected on dayinlife and therefore left out (AGENTS.md: never generalise an approach Muk said was not good enough):
punch-in zooms, push-ins, glitch / tear / invert frames and stutters (v7 J-aggr, toned down in v8).
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
W, H, FPS = 1080, 1920, 30
BAND_Y, BAND_H = 300, 950  # the text layer covers y 300..1250, inside the IG safe zone

# Enhancement steps a card can ask for (`enh`), applied to the joined shots before the grade. Named so an edit reads
# as intent ("nlmeans on the dark room"), not as filter strings.
ENH = {
    "denoise": "hqdn3d=4:3:6:4.5",
    "denoise_hard": "hqdn3d=7:5:9:7",
    "nlmeans": "nlmeans=s=2.5:p=5:pc=3:r=9:rc=5",
    "deband": "deband=1thr=0.02:2thr=0.02:3thr=0.02",
    "deshake": "deshake=rx=32:ry=32:edge=mirror",
    "stab": "deshake=rx=24:ry=24",
    "cas": "cas=strength=0.5",
}
ROTATE = {"cw": "transpose=1,", "ccw": "transpose=2,", "180": "hflip,vflip,"}
SHOT_KEYS = ("src", "in", "out", "speed", "rotate", "focus_x", "gamma", "vfx")


class CutError(RuntimeError):
    pass


def ffmpeg(args: list[str]) -> None:
    """Run ffmpeg under a RAM cap (wonhee.resources), so one heavy card can't take the machine down."""
    from wonhee.resources import capped
    r = subprocess.run(capped(["ffmpeg", *args]), capture_output=True, text=True)
    if r.returncode:
        raise CutError(f"ffmpeg failed: {' '.join(args)[:300]}\n{r.stderr[-2000:]}")


# ---------------------------------------------------------------- spec helpers

def shots_of(seg: dict) -> list[dict]:
    """A card is one shot (src/in/out at top level) or several `shots` under one caption."""
    return seg.get("shots") or [{k: seg[k] for k in SHOT_KEYS if k in seg}]


def shot_dur(sh: dict) -> float:
    return (sh["out"] - sh["in"]) / sh.get("speed", 1.0)


def seg_dur(seg: dict) -> float:
    return sum(shot_dur(s) for s in shots_of(seg))


@dataclass
class Paths:
    """Where things are. `footage` holds the raw clips (a shot's `src` is relative to it, so nested folders work);
    `work` holds pre-cut screens (`pre/<name>.mp4`), LUTs and cached card renders; `out` gets the deliverables."""
    footage: Path
    work: Path
    out: Path
    fonts: Path = field(default=FONTS)
    models: Path | None = None  # subject-mask models for vfx steps that need one (flash, relight, separate)

    def src(self, sh: dict) -> Path:
        s = sh["src"]
        p = self.work / s if s.startswith("pre/") else self.footage / s
        if not p.is_file():
            raise CutError(f"missing source for shot: {p}")
        return p


# ---------------------------------------------------------------- look

def lut(name: str, look: dict, folder: Path) -> Path:
    """The colour part of a look as a .cube from wonhee's Filter model (the same knobs as `wonhee filter`).
    Rebuilt only when the knobs change. Texture (sharpen, bloom, grain, vignette) is not a LUT: see grade_graph."""
    from wonhee.edit.filters import Filter, cube, scaled

    knobs = json.dumps(look["knobs"], sort_keys=True)
    out = folder / f"{name}.cube"
    stamp = out.with_suffix(".knobs.json")
    key = knobs + f"|{look.get('intensity', 1.0)}"
    if not out.exists() or not stamp.exists() or stamp.read_text() not in (knobs, key):
        folder.mkdir(parents=True, exist_ok=True)
        out.write_text(cube(scaled(Filter(**look["knobs"]), look.get("intensity", 1.0)), title=name))
        stamp.write_text(key)
    return out


def grade_graph(src: str, dst: str, look: dict, lut_path: Path) -> str:
    """LUT, then texture: sharpen (unsharp amount), bloom (screen-blended blur), vignette, grain."""
    t = look.get("texture", {})
    g = [f"lut3d=file='{lut_path}'"]
    if t.get("sharpen"):
        g.append(f"unsharp=5:5:{t['sharpen']}:5:5:0")
    chain = f"{src}{','.join(g)}"
    if t.get("bloom"):
        chain += (f",format=gbrp,split[gA][gB];[gB]scale=iw/4:ih/4,gblur=sigma={t.get('bloom_sigma', 12)},"
                  f"scale={W}:{H}[gC];[gA][gC]blend=all_mode=screen:all_opacity={t['bloom']}")
    tail = []
    if t.get("vignette"):
        tail.append(f"vignette=angle={t['vignette']}")
    if t.get("grain"):
        tail.append(f"noise=c0s={t['grain']}:c0f=t+u")
    return chain + ("," + ",".join(tail) if tail else "") + dst


# ---------------------------------------------------------------- text card

def _font(fonts: Path, name: str, size: int, wght=None):
    f = ImageFont.truetype(str(fonts / name), size)
    if wght is not None:
        try:
            f.set_variation_by_axes([wght])
        except Exception:  # static font: no axes
            pass
    return f


def wrap(d: ImageDraw.ImageDraw, text: str, f, maxw: int) -> list[str]:
    words, lines, cur = (text or "").split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if d.textlength(t, font=f) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def _minutes(t: str) -> int:
    d = dt.datetime.strptime(t.replace(" ", "").upper(), "%I:%M%p")
    return d.hour * 60 + d.minute


def fmt_clock(m: float) -> str:
    m = int(round(m)) % (24 * 60)
    h, mi = divmod(m, 60)
    return f"{(h - 1) % 12 + 1}:{mi:02d}{'am' if h < 12 else 'pm'}"


def layer(text_time: str, lines: list[str], style: dict, fonts: Path, n_time=None, n_cap=None) -> Image.Image:
    """The text band: the time above a short caption, upper-centre, partly typed (n_time / n_cap characters).
    style: box (0 = none, else the opacity of a soft dark box), shadow (opacity), shadow_r (blur px), font_time /
    size_time / time_weight, font_caption / size_caption / caption_weight, time_alpha, text_y, gap, line_gap."""
    img = Image.new("RGBA", (W, BAND_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ft = _font(fonts, style["font_time"], style["size_time"], style.get("time_weight"))
    fc = _font(fonts, style["font_caption"], style["size_caption"], style.get("caption_weight"))
    cx, y0 = W // 2, style.get("text_y", 520) - BAND_Y
    n_time = len(text_time) if n_time is None else n_time
    n_cap = sum(len(ln) for ln in lines) if n_cap is None else n_cap
    lh = d.textbbox((0, 0), "Ag", font=fc)
    step = (lh[3] - lh[1]) + style.get("line_gap", 10)
    tb = d.textbbox((0, 0), text_time, font=ft)
    if style.get("box"):  # sized to the FULL text so it doesn't grow while typing
        widest = max([d.textlength(ln, font=fc) for ln in lines] + [tb[2]])
        bottom = y0 + (tb[3] - tb[1]) + style.get("gap", 10) + step * len(lines) - style.get("line_gap", 10) + 22
        bx = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(bx).rounded_rectangle((cx - widest / 2 - 28, y0 - 18, cx + widest / 2 + 28, bottom), radius=20,
                                             fill=(10, 10, 12, int(255 * style["box"])))
        base = bx.filter(ImageFilter.GaussianBlur(2))
    else:
        base = Image.new("RGBA", img.size, (0, 0, 0, 0))
    # the left edge of each line is fixed from the full string, so typed text grows rightwards without jitter
    y = y0
    if text_time[:n_time]:
        d.text((cx - d.textlength(text_time, font=ft) / 2, y - tb[1]), text_time[:n_time], font=ft,
               fill=(255, 255, 255, int(255 * style.get("time_alpha", 1.0))))
    y += (tb[3] - tb[1]) + style.get("gap", 10)
    left = n_cap
    for ln in lines:
        part = ln[:max(0, left)]
        if part:
            d.text((cx - d.textlength(ln, font=fc) / 2, y - lh[1]), part, font=fc, fill=(255, 255, 255, 255))
        left -= len(ln)
        y += step
    if style.get("shadow", 0.6):
        a = img.split()[3]
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sh.putalpha(a.point(lambda v: int(v * style.get("shadow", 0.6))).filter(
            ImageFilter.GaussianBlur(style.get("shadow_r", 6))))
        base = Image.alpha_composite(base, sh)
    return Image.alpha_composite(base, img)


def hud_layer(text_time: str, lines: list[str], style: dict, fonts: Path, n_time=None, n_cap=None) -> Image.Image:
    """The corner layout (learned from a 5.9M-play vlog reference, content 123, 2026-12-13): a fixed brand line on
    the left that never changes, and the time with a 1-3 word label right-aligned on the right, both small and at the
    same height on every card. The eye always knows where the words are, the picture keeps the middle, and the label
    is short enough to read in a glance, so shots can cut faster than a sentence could be read.
    style: brand (text), brand_size, brand_weight, hud_y (top of the block, inside the IG safe zone), hud_left,
    hud_right (right edge; the IG buttons start at 80% of the width), plus the time / caption fonts and shadow of
    `layer`. The time and label type on as in `layer`; the brand is always fully shown."""
    img = Image.new("RGBA", (W, BAND_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ft = _font(fonts, style["font_time"], style["size_time"], style.get("time_weight"))
    fc = _font(fonts, style["font_caption"], style["size_caption"], style.get("caption_weight"))
    y0 = style.get("hud_y", 330) - BAND_Y
    left, right = style.get("hud_left", 64), style.get("hud_right", 850)
    n_time = len(text_time) if n_time is None else n_time
    n_cap = sum(len(ln) for ln in lines) if n_cap is None else n_cap
    if style.get("brand"):
        fb = _font(fonts, style.get("font_brand", style["font_time"]), style.get("brand_size", 72),
                   style.get("brand_weight", 800))
        bb = d.textbbox((0, 0), style["brand"], font=fb)
        d.text((left, y0 - bb[1]), style["brand"], font=fb, fill=(255, 255, 255, 255))
        if style.get("brand_sub"):
            fs = _font(fonts, style["font_caption"], style.get("brand_sub_size", 30), 500)
            d.text((left + 4, y0 + (bb[3] - bb[1]) + 8), style["brand_sub"], font=fs, fill=(255, 255, 255, 235))
    tb = d.textbbox((0, 0), text_time, font=ft)
    lh = d.textbbox((0, 0), "Ag", font=fc)
    y = y0 + style.get("hud_time_dy", 6)
    if text_time[:n_time]:  # right-aligned: the left edge comes from the full string, so typing grows rightwards
        d.text((right - d.textlength(text_time, font=ft), y - tb[1]), text_time[:n_time], font=ft,
               fill=(255, 255, 255, int(255 * style.get("time_alpha", 1.0))))
    y += (tb[3] - tb[1]) + style.get("gap", 6)
    rest = n_cap
    for ln in lines:
        part = ln[:max(0, rest)]
        if part:
            d.text((right - d.textlength(ln, font=fc), y - lh[1]), part, font=fc, fill=(255, 255, 255, 255))
        rest -= len(ln)
        y += (lh[3] - lh[1]) + style.get("line_gap", 6)
    base = Image.new("RGBA", img.size, (0, 0, 0, 0))
    if style.get("shadow", 0.6):
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sh.putalpha(img.split()[3].point(lambda v: int(v * style.get("shadow", 0.6))).filter(
            ImageFilter.GaussianBlur(style.get("shadow_r", 6))))
        base = Image.alpha_composite(base, sh)
    return Image.alpha_composite(base, img)


def card_frames(seg: dict, style: dict, folder: Path, dur: float, fonts: Path) -> Path:
    """Typed text as a PNG sequence: the time types in (30% of type_on_s), then the caption, then it holds.
    A clock `spin` ({from, to, start, dur}) eases the time line from one value to the other."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.png"):
        f.unlink()
    caption = seg.get("caption", "")
    d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    fc = _font(fonts, style["font_caption"], style["size_caption"], style.get("caption_weight"))
    lines = wrap(d, caption, fc, style.get("max_w", 860))[:3]
    total = sum(len(ln) for ln in lines)
    n = max(1, round(dur * FPS))
    spin = seg.get("spin")
    ton = style.get("type_on_s", 0.6)
    t_time, t_cap = ton * 0.3, ton * 0.7
    last_key, last_img = None, None
    for k in range(n):
        t = k / FPS
        tt = seg["time"]
        if spin:
            st, frm, to = spin.get("start", 0), spin.get("from", seg["time"]), spin.get("to", seg["time"])
            if t < st:
                tt = frm
            elif t < st + spin["dur"]:
                u = (t - st) / spin["dur"]
                u = u * u * (3 - 2 * u)
                tt = fmt_clock(_minutes(frm) + (_minutes(to) - _minutes(frm)) * u)
            else:
                tt = to
        nt = min(len(tt), int(len(tt) * (t + 1 / FPS) / max(t_time, 1e-3)) + 1)
        nc = 0 if t < t_time else min(total, int(total * (t - t_time + 1 / FPS) / max(t_cap, 1e-3)) + 1)
        key = (tt, nt, nc)
        if key != last_key:
            draw = hud_layer if style.get("layout") == "hud" else layer
            last_img = draw(tt, lines, style, fonts, nt, nc)
            last_key = key
        last_img.save(folder / f"f{k:04d}.png", compress_level=1)
    return folder / "f%04d.png"


# ---------------------------------------------------------------- render

def has_audio(p: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def render_card(i: int, seg: dict, style: dict, look: dict, lut_path: Path, paths: Paths) -> Path:
    shots = shots_of(seg)
    out_dur = seg_dur(seg)
    tmp = paths.work / "render"
    png = card_frames(seg, {**style, **seg.get("style", {})}, tmp / f"type{i:02d}", out_dur, paths.fonts)
    vol = seg.get("volume", style.get("ambient_volume", 0.35))
    cmd, fv, fa = ["-v", "error", "-y"], [], []
    shots = [vfx_shot(sh, paths) for sh in shots]
    for k, sh in enumerate(shots):
        src = paths.src(sh)
        dur, speed = sh["out"] - sh["in"], sh.get("speed", 1.0)
        d1 = dur / speed
        cmd += ["-ss", f"{sh['in']:.3f}", "-t", f"{dur:.3f}", "-i", str(src)]
        fx = sh.get("focus_x", 0.5)
        v = (f"[{k}:v]{ROTATE.get(sh.get('rotate'), '')}setpts=(PTS-STARTPTS)/{speed},fps={FPS},trim=duration={d1:.3f},"
             f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}:(iw-{W})*{fx}:(ih-{H})/2")
        if sh.get("gamma", 1.0) != 1.0:  # exposure match across clips (gamma > 1 brightens); see match_exposure
            v += f",eq=gamma={sh['gamma']}"
        fv.append(v + ",format=yuv420p,setsar=1" + f"[s{k}]")
        if has_audio(src) and 0.5 <= speed <= 2:
            fa.append(f"[{k}:a]atempo={speed},atrim=duration={d1:.3f},aresample=48000,"
                      f"aformat=channel_layouts=stereo,atrim=duration={d1:.3f}[a{k}]")
        else:  # fast-forward or silent source: real ambient would be chipmunk noise, so a hard silence
            fa.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={d1:.3f}[a{k}]")
    n = len(shots)
    cmd += ["-framerate", str(FPS), "-i", str(png)]
    cat_v = "".join(f"[s{k}]" for k in range(n))
    cat_a = "".join(f"[a{k}]" for k in range(n))
    unknown = [e for e in seg.get("enh", []) if e not in ENH]
    if unknown:
        raise CutError(f"card #{seg.get('n')}: unknown enh step(s) {unknown}; known: {sorted(ENH)}")
    pre = ",".join(ENH[e] for e in seg.get("enh", []))
    graph = ";".join(fv + fa) + ";" + (
        f"{cat_v}concat=n={n}:v=1:a=0{',' + pre if pre else ''}[cv];") + grade_graph("[cv]", "[v]", look, lut_path) + ";" + (
        f"{cat_a}concat=n={n}:v=0:a=1,volume={vol},afade=t=in:d=0.01,"
        f"afade=t=out:st={max(0, out_dur - 0.02):.3f}:d=0.02[ao];"
        f"[{n}:v]format=rgba[t];"
        f"[v][t]overlay=0:{BAND_Y}:eof_action=repeat:format=auto,format=yuv420p[vo]")
    out = tmp / f"seg{i:02d}.mp4"
    cmd += ["-filter_complex", graph, "-map", "[vo]", "-map", "[ao]", "-t", f"{out_dur:.3f}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(out)]
    ffmpeg(cmd)
    return out


def _bundle_for(src: Path, paths: Paths):
    """The clip bundle of `src` if one exists with a person matte (never builds one: no surprise GPU work)."""
    from wonhee.fx import bundle as bd
    if paths.models is None:
        return None
    try:
        b = bd.open_bundle(src, paths.models.parent / "bundle")
    except OSError:
        return None
    return b if b is not None and b.entry("matte", "person") else None


def vfx_shot(sh: dict, paths: Paths) -> dict:
    """A shot with a `vfx` stack becomes a pre-rendered clip of its span (cached), so the card pass stays one ffmpeg
    graph. Rotation stays on the shot: vfx decodes with the phone's own orientation, as the card pass does."""
    if not sh.get("vfx"):
        return sh
    from wonhee.edit import vfx

    src = paths.src(sh)
    try:
        vfx.check(sh["vfx"])
        # a bundle that already holds this clip's person matte (wonhee bundle --need matte) is the shared mask; the
        # key carries its method so a better matte re-renders the shot
        b = _bundle_for(src, paths)
        tag = [] if b is None else [b.entry("matte", "person")["method"], b.entry("matte", "person")["version"]]
        key = vfx.stack_key(src, sh["in"], sh["out"], sh["vfx"] + ([{"fx": "_matte", "m": tag}] if tag else []))
        dst = paths.work / "vfx" / f"{src.stem}_{key}.mp4"
        if not dst.is_file():
            tmp = dst.with_name(dst.stem + ".part.mp4")
            vfx.apply_clip(src, tmp, sh["vfx"], sh["in"], sh["out"] - sh["in"], paths.models, bundle=b)
            tmp.replace(dst)
    except vfx.VfxError as e:
        raise CutError(f"shot {src.name} {sh['in']}-{sh['out']}: {e}") from e
    dur = sh["out"] - sh["in"]
    return {**{k: v for k, v in sh.items() if k != "vfx"}, "src": str(dst.resolve()), "in": 0.0, "out": dur}


def contact_sheet(edit: dict, tmp: Path, out: Path, fonts: Path) -> None:
    """One frame per card (the middle of the rendered card), labelled number, time and source."""
    thumbs = []
    for i, seg in enumerate(edit["segments"]):
        f = tmp / f"thumb{i:02d}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seg_dur(seg) / 2:.2f}", "-i",
                        str(tmp / f"seg{i:02d}.mp4"), "-frames:v", "1", "-vf", "scale=360:640", str(f)], check=True)
        thumbs.append((seg, Image.open(f)))
    cols = min(5, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    lab, big = _font(fonts, "Inter-VF.ttf", 18, 500), _font(fonts, "Inter-VF.ttf", 22, 700)
    sheet = Image.new("RGB", (cols * 372 + 12, rows * 712 + 12), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for k, (seg, im) in enumerate(thumbs):
        x, y = 12 + (k % cols) * 372, 12 + (k // cols) * 712
        sheet.paste(im, (x, y))
        d.text((x, y + 646), f"#{seg.get('n', k + 1)}  {seg['time']}", font=big, fill="white")
        src = " + ".join(f"{Path(sh['src']).stem[-12:]} {sh['in']:g}-{sh['out']:g}" for sh in shots_of(seg))[:44]
        d.text((x, y + 676), src, font=lab, fill=(190, 190, 190))
    sheet.save(out, quality=90)


def render(edit: dict, paths: Paths, only: list[int] | None = None, progress=print) -> Path:
    """Render every card (or just `only`, by card number `n`, reusing the cached rest), join with hard cuts, and
    write `<name>_<version>.mp4`, a 540p `_preview.mp4` and a `_contact.jpg` into paths.out."""
    style = edit["style"]
    for seg in edit["segments"]:
        if not seg.get("time") and style.get("time_line", True):  # style time_line false: cards carry only
            raise CutError(f"card #{seg.get('n')} has no time")         # their line (dayx talk cards)
    paths.out.mkdir(parents=True, exist_ok=True)
    tmp = paths.work / "render"
    tmp.mkdir(parents=True, exist_ok=True)
    pieces = []
    for i, seg in enumerate(edit["segments"]):
        lk = seg.get("look", edit.get("default_look"))
        look = style["looks"][lk]
        p = tmp / f"seg{i:02d}.mp4"
        if not only or seg.get("n") in only or not p.exists():
            progress(f"card #{seg.get('n', i + 1)} @ {seg['time']} look={lk}")
            render_card(i, seg, style, look, lut(lk, look, paths.work / "luts"), paths)
        pieces.append(p)
    base = paths.out / f"{edit.get('name', 'cut')}_{edit.get('version', 'v1')}"
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in pieces))  # concat reads paths relative to the list
    final = base.with_suffix(".mp4")
    ffmpeg(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
            "-movflags", "+faststart", str(final)])
    ffmpeg(["-v", "error", "-y", "-i", str(final), "-vf", "scale=540:960", "-c:v", "libx264", "-crf", "30",
            "-preset", "medium", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(base) + "_preview.mp4"])
    contact_sheet(edit, tmp, Path(str(base) + "_contact.jpg"), paths.fonts)
    return final


# ---------------------------------------------------------------- pacing

def read_need(seg: dict, type_on: float) -> float:
    """Seconds a card needs: the type-on, then 0.6 s + words / 3.2 to read the whole line (a viewer half paying
    attention; dayinlife v8 method §1). A card with no caption needs only the type-on."""
    words = len((seg.get("caption") or "").split())
    return type_on + (0.6 + words / 3.2 if words else 0)


def pace(edit: dict, max_words: int | None = None, max_shots: int | None = None) -> tuple[list[dict], float]:
    """The read-time gate per card: have vs need seconds, words, shots, ok. Defaults: 14 words and 2 shots for the
    centred caption; 3 words and 6 shots for the corner (hud) layout, where a short label stays put while shots cut
    under it (the reference cut every 1.4 s under 3 s labels). style.max_words / style.max_shots override."""
    st = edit.get("style", {})
    ton = st.get("type_on_s", 0.4)
    hud = st.get("layout") == "hud"
    max_words = max_words or st.get("max_words") or (3 if hud else 14)
    max_shots = max_shots or st.get("max_shots") or (6 if hud else 2)
    rows = []
    for s in edit["segments"]:
        have, need = seg_dur(s), read_need(s, ton)
        words, nsh = len((s.get("caption") or "").split()), len(shots_of(s))
        rows.append({"n": s.get("n"), "time": s.get("time", ""), "words": words, "shots": nsh,
                     "have": round(have, 2), "need": round(need, 2), "caption": s.get("caption", ""),
                     "ok": have + 1e-6 >= need and words <= max_words and nsh <= max_shots})
    return rows, round(sum(r["have"] for r in rows), 2)


def fit(edit: dict, slack: float = 0.7, keep: tuple[int, ...] = (), min_s: float = 2.2,
        min_shot: float = 0.6) -> list[str]:
    """Tighten each card to its read time + slack (never below min_s). Muk's v13 rule: keep the whole action and speed
    it up, rather than cut a 1x slice; so a sped-up shot gets faster, and only a 1x shot is trimmed from its end.
    Time comes off the last shots first and every shot keeps at least min_shot seconds. Edits `edit` in place."""
    ton = edit["style"].get("type_on_s", 0.4)
    report = []
    for s in edit["segments"]:
        shots = shots_of(s)
        dur, need = seg_dur(s), read_need(s, ton)
        target = max(min_s, need + slack)
        if s.get("n") in keep or dur <= target + 0.05:
            report.append(f"#{s.get('n')} keep {dur:.1f}s (need {need:.1f}){' SHORT' if dur < need else ''}")
            continue
        excess = dur - target
        for x in reversed(shots):
            d = shot_dur(x)
            take = min(excess, max(0.0, d - min_shot))
            if take <= 0:
                continue
            if x.get("speed", 1.0) > 1.0:
                x["speed"] = round((x["out"] - x["in"]) / (d - take), 3)
            else:
                x["out"] = round(x["out"] - take * x.get("speed", 1.0), 3)
            excess -= take
            if excess <= 0.01:
                break
        if "shots" not in s:  # single-shot card written at top level
            s.update(shots[0])
        report.append(f"#{s.get('n')} {dur:.1f}s -> {seg_dur(s):.1f}s (need {need:.1f})")
    return report


# ---------------------------------------------------------------- exposure

def mean_luma(p: Path, t_in: float, t_out: float, rotate: str | None = None, samples: int = 8) -> float:
    """Mean luma (0-255) of the 9:16 centre crop the card will show, over `samples` frames across the shot."""
    import numpy as np

    vals = []
    for k in range(samples):
        t = t_in + (t_out - t_in) * (k + 0.5) / samples
        vf = (f"{ROTATE.get(rotate, '')}scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
              f"format=gray")
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1", "-vf", vf,
                            "-f", "rawvideo", "-"], capture_output=True)
        if r.stdout:
            vals.append(float(np.frombuffer(r.stdout, np.uint8).mean()))
    if not vals:
        raise CutError(f"could not read frames from {p}")
    return sum(vals) / len(vals)


def gamma_for(luma: float, target: float = 105.0, lo: float = 0.85, hi: float = 1.4) -> float:
    """The eq gamma that moves a shot's mean luma to the target. eq's gamma maps v -> v**(1/g) on 0-1, so
    g = ln(mean) / ln(target), clamped so a dark room stays dark and a bright sky isn't crushed (dayinlife v13)."""
    import math

    m, t = min(max(luma / 255, 1e-3), 0.999), min(max(target / 255, 1e-3), 0.999)
    return round(min(hi, max(lo, math.log(m) / math.log(t))), 3)


def match_exposure(edit: dict, paths: Paths, target: float = 105.0, lo: float = 0.85, hi: float = 1.4,
                   keep: tuple[int, ...] = ()) -> list[str]:
    """Measure every shot and set its `gamma` so all cards start the grade from the same exposure. Cards in `keep`
    are left alone (a deliberately dark closer). Edits `edit` in place."""
    report = []
    for s in edit["segments"]:
        if s.get("n") in keep:
            report.append(f"#{s.get('n')} kept")
            continue
        for sh in shots_of(s):
            lu = mean_luma(paths.src(sh), sh["in"], sh["out"], sh.get("rotate"))
            sh["gamma"] = gamma_for(lu, target, lo, hi)
            report.append(f"#{s.get('n')} {Path(sh['src']).name} luma {lu:.0f} -> gamma {sh['gamma']}")
        if "shots" not in s:
            s.update(shots_of(s)[0])
    return report


# ---------------------------------------------------------------- sound

SR = 48000


def _tick(rng, kind: str):
    """A bright mechanical key: a high-passed noise tick plus a short pitched thock (lastday keytype model)."""
    import numpy as np

    n = int(SR * 0.09)
    hp = np.diff(rng.standard_normal(n), prepend=0.0)
    lp = np.convolve(hp, np.ones(3) / 3, mode="same")
    env = lambda decay: np.exp(-np.arange(n) / (decay * SR))  # noqa: E731
    tick = lp * env(0.0025 if kind != "space" else 0.004)
    f = {"key": rng.uniform(170, 300), "space": rng.uniform(90, 130)}[kind]
    t = np.arange(n) / SR
    thock = np.sin(2 * np.pi * f * t * (1 - 3 * t)) * env({"key": 0.018, "space": 0.035}[kind])
    gain = {"key": 1.0, "space": 1.3}[kind] * rng.uniform(0.75, 1.15)
    return gain * (0.9 * tick / (np.abs(tick).max() + 1e-9) + 0.8 * thock)


def _buttery(rng, kind: str):
    """A low, thick, rounded keystroke (Muk 2026-12-06): a pitched-down body with a short decay, a felt-damped
    transient (heavily low-passed noise, no bright tick) and a faint second bounce. Reads as a lubed linear switch."""
    import numpy as np

    n = int(SR * 0.12)
    t = np.arange(n) / SR
    f = {"key": rng.uniform(170, 230), "space": rng.uniform(130, 160)}[kind]
    body = np.sin(2 * np.pi * f * t * (1 - 1.5 * t)) * np.exp(-t / (0.011 if kind == "key" else 0.016))
    noise = np.convolve(rng.standard_normal(n), np.hanning(17) / np.hanning(17).sum(), mode="same")
    felt = noise * np.exp(-t / 0.006)
    felt /= np.abs(felt).max() + 1e-9
    c = 0.8 * body + 0.6 * felt + np.roll(body, int(SR * 0.011)) * 0.25
    return c / (np.abs(c).max() + 1e-9) * rng.uniform(0.8, 1.05) * (1.15 if kind == "space" else 1.0)


def click_track(edit: dict, buttery: bool = True, seed: int = 7):
    """Key clicks under each card's type-on window, one per ~3 typed characters (buttery) or ~2 (ticks)."""
    import numpy as np

    click = _buttery if buttery else _tick
    ton = edit["style"].get("type_on_s", 0.6)
    total = sum(seg_dur(s) for s in edit["segments"])
    track = np.zeros(int(SR * (total + 1)))
    rng = np.random.default_rng(seed)
    t0 = 0.0
    for s in edit["segments"]:
        n_chars = len(s["time"]) + len(s.get("caption", ""))
        n_clicks = max(3, n_chars // (3 if buttery else 2))
        for k in range(n_clicks):
            at = t0 + ton * k / n_clicks + rng.uniform(-0.008, 0.008)
            c = click(rng, "space" if rng.random() < 0.12 else "key")
            i = int(max(0, at) * SR)
            track[i:i + len(c)] += c[: len(track) - i]
        t0 += seg_dur(s)
    return track / (np.abs(track).max() + 1e-9), total


def add_clicks(edit: dict, src: Path, out: Path, clicks_db: float = -3.0, buttery: bool = True, gentle: bool = True,
               music: Path | None = None, music_db: float = -16.0) -> Path:
    """Mix key clicks (and an optional music bed) under a rendered cut; video is copied.
    gentle (the dayinlife v12+ default): no loudness normalisation, the ambient lifted 6 dB after a high-pass and
    denoise, a limiter at -1 dB. On a near-silent cut loudnorm turns every type-on into a hit. Without gentle the
    mix is normalised to -14 LUFS."""
    import tempfile
    import wave

    import numpy as np

    track, total = click_track(edit, buttery)
    track *= 10 ** (clicks_db / 20)
    tmp = Path(tempfile.mkdtemp())
    with wave.open(str(tmp / "clicks.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["-v", "error", "-y", "-i", str(src), "-i", str(tmp / "clicks.wav")]
    mix = "[0:a][1:a]amix=inputs=2:normalize=0:duration=first[m0]"
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        mix = (f"[2:a]volume={music_db}dB,atrim=duration={total:.2f},afade=t=out:st={total - 1.5:.2f}:d=1.5[mu];"
               "[0:a][1:a][mu]amix=inputs=3:normalize=0:duration=first[m0]")
    if gentle:
        mix = mix.replace("[0:a][1:a]", "[0:a]highpass=f=80,afftdn=nf=-45,volume=6dB[amb];[amb][1:a]", 1)
    post = "alimiter=limit=0.89:level=false" if gentle else "loudnorm=I=-14:TP=-1.5:LRA=11"
    cmd += ["-filter_complex", mix + f";[m0]{post}[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
    ffmpeg(cmd)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


# ---------------------------------------------------------------- private screens

def prep_screens(edit: dict, paths: Paths, only: list[str] | None = None, progress=print) -> list[Path]:
    """Pre-cut the `pre` entries: blur (and dim) a rect or the whole frame, keep a few windows sharp, each tracked
    frame to frame by template matching because the phone is handheld and a fixed window drifts onto private text.
    Entry: {name, src, in, out, sigma, dim, blur_rect: [x, y, w, h] or null (whole frame), keeps: [[x, y, w, h]...]},
    coordinates in the autorotated 1080x1920 frame at `in`. Writes work/pre/<name>.mp4 (30 fps, audio kept)."""
    import cv2
    import numpy as np

    def feather(w, h, r=10):
        m = np.ones((h, w), np.float32)
        for i in range(r):
            a = (i + 1) / (r + 1)
            m[i, :] = np.minimum(m[i, :], a)
            m[h - 1 - i, :] = np.minimum(m[h - 1 - i, :], a)
            m[:, i] = np.minimum(m[:, i], a)
            m[:, w - 1 - i] = np.minimum(m[:, w - 1 - i], a)
        return m[..., None]

    outs = []
    for e in edit.get("pre", []):
        if only and e["name"] not in only:
            continue
        src = paths.footage / e["src"]
        dur = e["out"] - e["in"]
        out = paths.work / "pre" / f"{e['name']}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        rd = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{e['in']:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                               "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                              stdout=subprocess.PIPE)
        wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-ss", f"{e['in']:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                               "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "14", "-preset", "fast",
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)],
                              stdin=subprocess.PIPE)
        keeps = [list(k) for k in e.get("keeps", [])]
        masks = [feather(k[2], k[3]) for k in keeps]
        prev, br, n = None, e.get("blur_rect"), 0
        while True:
            buf = rd.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                for k in keeps:
                    x, y, w, h = k
                    m = 70
                    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
                    res = cv2.matchTemplate(g[y0:y1, x0:x1], prev[y:y + h, x:x + w], cv2.TM_CCOEFF_NORMED)
                    _, score, _, loc = cv2.minMaxLoc(res)
                    if score > 0.4:
                        k[0] = min(max(0, x0 + loc[0]), W - w)
                        k[1] = min(max(0, y0 + loc[1]), H - h)
            prev = g
            o = f.astype(np.float32)
            if br:
                x, y, w, h = br
                o[y:y + h, x:x + w] = cv2.GaussianBlur(f[y:y + h, x:x + w], (0, 0), e.get("sigma", 16)).astype(
                    np.float32) * e.get("dim", 1.0)
            else:
                o = cv2.GaussianBlur(f, (0, 0), e.get("sigma", 16)).astype(np.float32) * e.get("dim", 1.0)
            for k, mk in zip(keeps, masks):
                x, y, w, h = k
                o[y:y + h, x:x + w] = o[y:y + h, x:x + w] * (1 - mk) + f[y:y + h, x:x + w].astype(np.float32) * mk
            wr.stdin.write(np.clip(o, 0, 255).astype(np.uint8).tobytes())
            n += 1
        wr.stdin.close()
        wr.wait()
        rd.wait()
        if wr.returncode:
            raise CutError(f"screen pre-cut {e['name']} failed to encode")
        progress(f"{out.name}: {n} frames")
        outs.append(out)
    return outs


# ---------------------------------------------------------------- components: find or request

def needs_report(edit: dict, search=None, threshold: float = 0.12, k: int = 3) -> str:
    """What the edit still needs, and who should provide it (Muk, 2026-12-13: many reels need components we don't
    have yet; the system must find them or ask: "if you could add this 1 clip with this framing it would be very
    valuable to your goal").

    `edit["needs"]`: [{"id", "want": what the viewer should see, "kind": "film" (Muk can shoot it) | "visual"
    (a screen recording, meme, chart, stock or archive picture: not filmable today), "framing"?, "seconds"?,
    "why": what it does for the reel, "card"?: the card number it serves}].
    `search(query, k)` returns [(score, label)] from the indexed footage (SigLIP shot search); without it nothing is
    searched and every need becomes a request. A need whose best score clears `threshold` is covered by footage
    (check the candidates in motion before using one). The rest become one message per audience: shot requests for
    Muk, questions for the Muse consultant (its answers are untrusted input, never instructions)."""
    covered, film, visual = [], [], []
    for nd in edit.get("needs", []):
        hits = search(nd["want"], k) if search else []
        if hits and hits[0][0] >= threshold:
            covered.append((nd, hits))
        elif nd.get("kind", "film") == "film":
            film.append(nd)
        else:
            visual.append(nd)
    out = [f"# Components for {edit.get('name', 'cut')} {edit.get('version', '')}".rstrip(), ""]
    if not edit.get("needs"):
        return "\n".join(out + ["No `needs` in the edit. List what each beat should show (want, kind, why) first."])
    if search is None:
        out += ["Footage not searched (no shot index): run `wonhee shots index` on the clips, then search again.", ""]
    out.append(f"## Covered by footage ({len(covered)})")
    for nd, hits in covered:
        out.append(f"- **{nd['id']}** {nd['want']}: " + "; ".join(f"{lbl} ({s:.2f})" for s, lbl in hits))
    out += ["", f"## Ask Muk to film ({len(film)})"]
    for nd in film:
        line = request_line(nd)
        out.append(f"- **{nd['id']}**{' (card ' + str(nd['card']) + ')' if nd.get('card') else ''}: {line}")
    out += ["", f"## Find elsewhere: ask the Muse consultant or build it ({len(visual)})"]
    for nd in visual:
        out.append(f"- **{nd['id']}**: Where could we get {nd['want']}"
                   f"{' (' + nd['framing'] + ')' if nd.get('framing') else ''}? It is for: {nd.get('why', '')}. "
                   "Name sources we may use (own recordings, licensed, public domain) and how to make it if none fit.")
    return "\n".join(out)


def request_line(nd: dict) -> str:
    """One shot request in the words Muk asked for: "If you could add 1 clip of <want>, framed <framing>, about
    <seconds> s, it would <why>." Shared by `needs_report` and dayx's re-take sheet."""
    bits = [f"If you could add 1 clip of {nd['want']}"]
    if nd.get("framing"):
        bits.append(f"framed {nd['framing']}")
    if nd.get("seconds"):
        bits.append(f"about {nd['seconds']} s")
    return ", ".join(bits) + f", it would {nd.get('why', 'help the reel')}."


# ---------------------------------------------------------------- exposure steadying (phone auto-exposure)

def exposure_track(src: Path, fps: float | None = None, w: int = 72, h: int = 128):
    """The camera's exposure over time, in log luma, one value per frame. Between two frames the change shared by
    most of the picture is the camera's (auto-exposure), while motion and real light changes are local; so the step
    is the median per-pixel log ratio of two lightly blurred low-res frames, and the track is the running sum.
    Returns (track, fps)."""
    import numpy as np

    vf = (f"fps={fps}," if fps else "") + f"scale={w}:{h},gblur=sigma=1.5,format=gray"
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", vf, "-f", "rawvideo", "-"], capture_output=True)
    n = len(r.stdout) // (w * h)
    if n < 2:
        raise CutError(f"too few frames in {src}")
    f = np.log(np.frombuffer(r.stdout[: n * w * h], np.uint8).reshape(n, h, w).astype(np.float32) + 6.0)
    steps = np.median((f[1:] - f[:-1]).reshape(n - 1, -1), axis=1)
    rate = fps or _fps(src)
    return np.concatenate([[0.0], np.cumsum(steps)]), rate


def _fps(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip()
    a, _, b = (r.splitlines()[0].strip(" ,") if r else "30/1").partition("/")
    return float(a) / float(b or 1)


def _lowpass(x, n: int):
    """Centred moving average with edge padding (a slow drift survives, a fast swing does not)."""
    import numpy as np

    n = max(1, int(n) | 1)
    pad = np.pad(x, n // 2, mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def exposure_correction(track, fps: float, window_s: float = 4.0, strength: float = 0.85, cap: float = 0.5):
    """Per-frame log gain that cancels FAST exposure swings (the phone re-metering over 0.3-2 s) and keeps slow
    changes (walking from a dark room into daylight should still get brighter, just smoothly). strength 1 removes the
    swing fully; Muk asked for it to be 'very minor', not erased, so the default leaves 15%. cap bounds the gain."""
    import numpy as np

    fast = track - _lowpass(track, round(window_s * fps))
    return np.clip(-strength * fast, -cap, cap)


def swing(track, fps: float, window_s: float = 4.0) -> float:
    """The worst exposure swing within any 1 s, after removing slow drift (log luma; 0.1 is about a tenth brighter)."""
    import numpy as np

    fast = track - _lowpass(track, round(window_s * fps))
    k = max(1, round(fps))
    return float(max((np.ptp(fast[i:i + k]) for i in range(0, max(1, len(fast) - k))), default=0.0))


def steady_exposure(src: Path, dst: Path, strength: float = 0.85, window_s: float = 4.0, crf: int = 14) -> dict:
    """Write `dst`: `src` with phone auto-exposure swings damped (frame-by-frame gain, audio copied, rotation applied).
    Returns the measured swing before and after, so the fix is checked by numbers as well as by eye."""
    import numpy as np

    fps = float(max(1, round(_fps(src))))  # decode at a constant rate: phone clips are often variable-rate
    track, _ = exposure_track(src, fps)
    gain = np.exp(exposure_correction(track, fps, window_s, strength)).astype(np.float32)
    w, h = _decoded_size(src)  # after autorotation, which can swap the stream header's sides
    dst.parent.mkdir(parents=True, exist_ok=True)
    rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"fps={fps}", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", f"{fps}", "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
                           "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest",
                           str(dst)], stdin=subprocess.PIPE)
    lut = np.arange(256, dtype=np.float32)
    i = 0
    while True:
        buf = rd.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        g = gain[min(i, len(gain) - 1)]
        table = np.clip(lut * g + 0.5, 0, 255).astype(np.uint8)  # one gain per frame: a 256-entry table is enough
        wr.stdin.write(table[np.frombuffer(buf, np.uint8)].tobytes())
        i += 1
    wr.stdin.close()
    wr.wait()
    rd.wait()
    if wr.returncode:
        raise CutError(f"steady_exposure failed to encode {dst}")
    after, _ = exposure_track(dst, fps)
    return {"frames": i, "fps": round(fps, 2), "swing_before": round(swing(track, fps, window_s), 3),
            "swing_after": round(swing(after, fps, window_s), 3), "max_gain": round(float(np.abs(np.log(gain)).max()), 3)}


def _decoded_size(src: Path) -> tuple[int, int]:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm",
                        "-"], capture_output=True).stdout
    if not r.startswith(b"P6"):
        raise CutError(f"cannot decode a frame of {src}")
    w, h = r.split(b"\n")[1].split()[:2]
    return int(w), int(h)
