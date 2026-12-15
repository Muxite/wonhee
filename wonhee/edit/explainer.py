"""Generated inserts for explainer videos: equations, math plots, keyword titles and a tier board.

Learned from three contact sheets of a talking-head math explainer Muk sent on 2026-12-15 (2 s a frame; notes in
docs/references/studies/sponge-math-explainer.md). What that style draws, none of which comes from a picture search:
- equations floating in the upper third over the speaker, white serif TeX with no box, piling up as he talks;
- full-frame dark plot slides: a thin white curve on a faint grid, labelled points (P, Q, P+Q) and chords in yellow,
  a small TeX title top-left; points over a finite field as a scatter;
- keyword titles in heavy yellow caps ("STEP ONE"), and a hook of small white caps lines over one huge yellow line;
- a tier board that sits on the lower half for the whole video and fills in, row by row, as each item is named;
- a 'Comment "WORD"' call to action at the end.

Everything here is deterministic (matplotlib mathtext and Agg, PIL), so a plan re-renders the same frames. The
functions return RGBA layers; `edit.illustrate` places and animates them."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
YELLOW = (250, 222, 40)
TIER_COLORS = ["#f27a7a", "#f6b26b", "#ffe082", "#fff2a8", "#b6e3a0", "#9fd3f0", "#c9b6f2", "#d0d0d0"]


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), max(6, size))


def _rgb(hex_or_tuple) -> tuple[int, int, int]:
    if isinstance(hex_or_tuple, str):
        h = hex_or_tuple.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    return tuple(hex_or_tuple)  # type: ignore[return-value]


# ---- equations ------------------------------------------------------------------------------------------------------

def tex_ok(tex: str) -> bool:
    """True if matplotlib mathtext can draw it (the planner's TeX is checked before it reaches a render)."""
    try:
        tex_layer(tex, 40)
        return True
    except Exception:  # noqa: BLE001 - any parse error means "don't use this cue"
        return False


@lru_cache(maxsize=256)
def tex_layer(tex: str, height: int, color: tuple[int, int, int] = (255, 255, 255), alpha: float = 0.9) -> Image.Image:
    """TeX (mathtext subset, Computer Modern) as a tight RGBA layer whose text is about `height` px tall.
    `tex` may be written with or without surrounding $...$."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    s = tex.strip()
    if not (s.startswith("$") and s.endswith("$")):
        s = f"${s}$"
    fig = Figure(figsize=(12, 2), dpi=100)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    fig.text(0.02, 0.5, s, fontsize=height * 0.72, color="white", va="center",
             math_fontfamily="cm")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=100, bbox_inches="tight", pad_inches=0.05)
    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")
    a = np.asarray(im)[:, :, 3].astype(np.float32) * alpha
    out = Image.new("RGBA", im.size, (*color, 0))
    out.putalpha(Image.fromarray(a.astype(np.uint8)))
    box = out.getbbox()
    return out.crop(box) if box else out


# ---- plots ----------------------------------------------------------------------------------------------------------

def _safe_eval(expr: str, env: dict):
    allowed = {k: getattr(np, k) for k in ("sin", "cos", "tan", "exp", "log", "sqrt", "abs", "pi", "e", "sinh",
                                           "cosh", "tanh", "arctan", "floor", "mod")}
    if any(tok in expr for tok in ("__", "import", "lambda", "open", "exec", "eval")):
        raise ValueError("expression not allowed")
    return eval(expr.replace("^", "**"), {"__builtins__": {}}, {**allowed, **env})  # noqa: S307 - names whitelisted


def plot_layers(spec: dict, w: int, h: int, light: bool = False) -> tuple[Image.Image, Image.Image]:
    """Draw a math plot slide. Returns (base, marks): the curve/field without and with the labelled points and
    chords, so a render can draw the curve on first and pop the marks in after.

    spec keys:
      kind: "curve" (implicit f(x,y)=0, e.g. "y^2 - (x^3 - 2*x + 2)"), "function" (y = f(x)), "field" (points of
            y^2 = x^3 + a x + b mod p) or "scatter" (given points);
      eq / expr: the expression; a, b, p for field; xy for scatter: [[x, y], ...];
      xlim, ylim: [lo, hi]; title: TeX shown small top-left; points: [{"x", "y", "label"}]; chords: [[x0,y0,x1,y1]];
      highlight: indices of points drawn yellow and larger (default: the last labelled point)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fg, bg, grid = ((20, 20, 20), (246, 245, 240), (215, 215, 210)) if light else ((235, 235, 235), (14, 14, 16),
                                                                                    (42, 42, 46))
    to = lambda c: tuple(v / 255 for v in c)  # noqa: E731
    kind = spec.get("kind", "curve")
    xl = spec.get("xlim", [-3, 3])
    yl = spec.get("ylim", [-4, 4])

    sk = w / 1080  # matplotlib sizes are points at dpi 100: scale them with the frame
    lw = 2.6 * sk

    def make(with_marks: bool) -> Image.Image:
        fig = Figure(figsize=(w / 100, h / 100), dpi=100)
        FigureCanvasAgg(fig)
        fig.patch.set_facecolor(to(bg))
        ax = fig.add_axes((0.06, 0.18, 0.88, 0.62))
        ax.set_facecolor(to(bg))
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=to(grid), labelsize=8, length=0)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, color=to(grid), lw=0.6)
        ax.axhline(0, color=to(grid), lw=1.0)
        ax.axvline(0, color=to(grid), lw=1.0)
        if kind == "field":
            a, b, p = int(spec.get("a", 0)), int(spec.get("b", 7)), int(spec.get("p", 97))
            pts = [(x, y) for x in range(p) for y in range(p) if (y * y - (x ** 3 + a * x + b)) % p == 0]
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(xs, ys, s=max(4, 2400 / p) * sk * sk, color=to(fg), lw=0)
            ax.set_xlim(-1, p)
            ax.set_ylim(-1, p)
        elif kind == "scatter":
            xy = np.array(spec.get("xy", [[0, 0]]), dtype=float)
            ax.scatter(xy[:, 0], xy[:, 1], s=14, color=to(fg), lw=0)
            ax.set_xlim(*xl)
            ax.set_ylim(*yl)
        else:
            xs = np.linspace(xl[0], xl[1], 900)
            if kind == "function":
                ax.plot(xs, _safe_eval(spec.get("expr", "x"), {"x": xs}), color=to(fg), lw=lw)
            else:
                ys = np.linspace(yl[0], yl[1], 900)
                X, Y = np.meshgrid(xs, ys)
                Z = _safe_eval(spec.get("eq", "y^2 - (x^3 - 2*x + 2)"), {"x": X, "y": Y})
                ax.contour(X, Y, Z, levels=[0], colors=[to(fg)], linewidths=lw)
            ax.set_xlim(*xl)
            ax.set_ylim(*yl)
        ax.set_aspect("auto")
        if with_marks:
            pts = spec.get("points", [])
            hi = set(spec.get("highlight", [len(pts) - 1] if pts else []))
            for x0, y0, x1, y1 in spec.get("chords", []):
                ax.plot([x0, x1], [y0, y1], color=to(YELLOW), lw=lw * 0.8)
            for k, pt in enumerate(pts):
                c = to(YELLOW) if k in hi else to(fg)
                ax.scatter([pt["x"]], [pt["y"]], s=(140 if k in hi else 80) * sk * sk, color=c, zorder=5)
                if pt.get("label"):
                    ax.annotate(f"${pt['label']}$" if "$" not in pt["label"] else pt["label"], (pt["x"], pt["y"]),
                                textcoords="offset points", xytext=(10, 8), color=c, fontsize=30 * sk,
                                math_fontfamily="cm")
        if spec.get("title"):
            t = spec["title"] if "$" in spec["title"] else f"${spec['title']}$"
            fig.text(0.5, 0.86, t, color=to(fg), fontsize=40 * sk, ha="center", math_fontfamily="cm")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((w, h))

    return make(False), make(True)


def reveal(base: Image.Image, marks: Image.Image, t: float, bg_light: bool = False) -> Image.Image:
    """The plot 'draws on': a left-to-right wipe over the first 45% of the cue, then the marks fade in by 65%."""
    w, h = base.size
    bg = (246, 245, 240) if bg_light else (14, 14, 16)
    k = min(1.0, t / 0.45)
    out = Image.new("RGB", (w, h), bg)
    cut = max(1, round(w * (1 - (1 - k) ** 2)))
    out.paste(base.crop((0, 0, cut, h)), (0, 0))
    if t > 0.45:
        out = Image.blend(out, marks, min(1.0, (t - 0.45) / 0.2))
    return out


# ---- titles ---------------------------------------------------------------------------------------------------------

def title_layer(text: str, W: int, max_size: int = 112, width: float = 0.88,
                color: tuple[int, int, int] = YELLOW) -> Image.Image:
    """Keyword title: heavy caps. Lines in *stars* (or every line when none has stars) are big and yellow; other
    lines are smaller white caps, the explainer's hook ("THE SAME CURVE / THAT PROVED / *FERMAT'S LAST THEOREM*")."""
    raw = [ln.strip() for ln in text.split("\n") if ln.strip()]
    starred = any(ln.startswith("*") and ln.endswith("*") for ln in raw)
    lines = []
    for ln in raw:
        big = (ln.startswith("*") and ln.endswith("*")) or not starred
        lines.append((ln.strip("*").upper(), big))
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    rows = []
    for txt, big in lines:
        size = max_size if big else round(max_size * 0.42)
        f = font("NotoSans-Bold.ttf", size)
        while probe.textlength(txt, font=f) > W * width and size > 20:
            size -= 4
            f = font("NotoSans-Bold.ttf", size)
        rows.append((txt, f, size, color if big else (255, 255, 255)))
    pad = 30
    hgt = sum(round(s * 1.04) for _, _, s, _ in rows) + 2 * pad
    lay = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    y = pad
    for txt, f, s, col in rows:
        tw = d.textlength(txt, font=f)
        d.text(((W - tw) / 2, y), txt, font=f, fill=(*col, 255), stroke_width=max(2, s // 22),
               stroke_fill=(0, 0, 0, 255))
        y += round(s * 1.04)
    sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
    sh.putalpha(lay.getchannel("A").point(lambda v: v * 0.55))
    sh = sh.filter(ImageFilter.GaussianBlur(8))
    sh.alpha_composite(lay)
    return sh


def word_layer(text: str, W: int, size: int, color=(255, 255, 255)) -> Image.Image:
    """One bold sans word with a soft dark shadow: the explainer's caption."""
    f = font("NotoSans-Bold.ttf", size)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    while probe.textlength(text, font=f) > W * 0.9 and size > 20:
        size -= 4
        f = font("NotoSans-Bold.ttf", size)
    tw = round(probe.textlength(text, font=f))
    lay = Image.new("RGBA", (tw + 40, round(size * 1.5)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.text((20, size * 0.15), text, font=f, fill=(*_rgb(color), 255), stroke_width=max(1, size // 30),
           stroke_fill=(0, 0, 0, 255))
    sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
    sh.putalpha(lay.getchannel("A").point(lambda v: v * 0.7))
    sh = sh.filter(ImageFilter.GaussianBlur(5))
    sh.alpha_composite(lay)
    return sh


def cta_layer(text: str, W: int, size: int) -> Image.Image:
    """'Comment "MATH"': white sans with the quoted part in yellow."""
    f = font("NotoSans-Bold.ttf", size)
    parts = []
    rest = text
    while '"' in rest or "“" in rest:
        q = rest.replace("“", '"').replace("”", '"')
        a = q.index('"')
        b = q.find('"', a + 1)
        if b < 0:
            break
        parts += [(q[:a], (255, 255, 255)), ("“" + q[a + 1:b] + "”", YELLOW)]
        rest = q[b + 1:]
    parts.append((rest, (255, 255, 255)))
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    tw = sum(probe.textlength(p, font=f) for p, _ in parts)
    lay = Image.new("RGBA", (round(tw) + 40, round(size * 1.6)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    x = 20.0
    for p, col in parts:
        d.text((x, size * 0.2), p, font=f, fill=(*col, 255), stroke_width=max(1, size // 28), stroke_fill=(0, 0, 0))
        x += d.textlength(p, font=f)
    return lay


# ---- tier board -----------------------------------------------------------------------------------------------------

def tier_board(rows: list[tuple[str, str]], items: list[list[Image.Image]], W: int, H: int, *, y: float = 0.53,
               h: float = 0.40, x0: float = 0.10, x1: float = 0.90) -> tuple[Image.Image, tuple[int, int],
                                                                            list[tuple[int, int, int, int]]]:
    """The persistent tier list: coloured label cells on the left, a dark track per row on the right, item
    thumbnails filling each row left to right. Returns (layer, origin, slot boxes for the next item of each row,
    in layer coordinates)."""
    bw, bh = round(W * (x1 - x0)), round(H * h)
    n = max(1, len(rows))
    rh = bh // n
    lw = round(bw * 0.24)
    lay = Image.new("RGBA", (bw, rh * n), (16, 16, 18, 238))
    d = ImageDraw.Draw(lay)
    fsize = max(10, round(rh * 0.24))
    f = font("NotoSans-Bold.ttf", fsize)
    slots = []
    for k, (name, col) in enumerate(rows):
        top = k * rh
        d.rectangle((0, top, lw - 2, top + rh - 2), fill=(*_rgb(col), 255))
        words, line, out = name.split(), "", []
        for wd in words:
            if d.textlength((line + " " + wd).strip(), font=f) > lw * 0.86 and line:
                out.append(line)
                line = wd
            else:
                line = (line + " " + wd).strip()
        out.append(line)
        ty = top + (rh - len(out) * fsize * 1.1) / 2
        for ln in out:
            d.text(((lw - d.textlength(ln, font=f)) / 2, ty), ln, font=f, fill=(20, 20, 20))
            ty += fsize * 1.1
        d.line((lw, top + rh - 1, bw, top + rh - 1), fill=(40, 40, 44), width=2)
        tw = round(rh * 0.92 * 1.3)
        xx = lw + 8
        for im in (items[k] if k < len(items) else []):
            th = _thumb(im, tw - 6, rh - 8)
            lay.alpha_composite(th, (xx, top + (rh - th.height) // 2))
            xx += th.width + 6
        slots.append((xx, top + 4, xx + tw - 6, top + rh - 4))
    return lay, (round(W * x0), round(H * y)), slots


def _thumb(im: Image.Image, w: int, h: int) -> Image.Image:
    pic = im.convert("RGB").copy()
    pic.thumbnail((w - 6, h - 6), Image.Resampling.LANCZOS)
    card = Image.new("RGBA", (pic.width + 6, pic.height + 6), (255, 255, 255, 255))
    card.paste(pic, (3, 3))
    return card


def item_card(im: Image.Image | None, label: str, W: int) -> Image.Image:
    """The pop-up shown while an item is named: a white card with a serif title and its picture."""
    cw = round(W * 0.5)
    ch = round(cw * 0.66)
    card = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
    d = ImageDraw.Draw(card)
    f = font("InstrumentSerif-Regular.ttf", round(cw * 0.085))
    d.text(((cw - d.textlength(label, font=f)) / 2, cw * 0.03), label, font=f, fill=(20, 20, 20))
    if im is not None:
        pic = im.convert("RGB").copy()
        top = round(cw * 0.16)
        pic.thumbnail((cw - 40, ch - top - 16), Image.Resampling.LANCZOS)
        card.paste(pic, ((cw - pic.width) // 2, top + (ch - top - 16 - pic.height) // 2))
    m = Image.new("L", card.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, cw - 1, ch - 1), 8, fill=255)
    card.putalpha(m)
    return card


def highlight(im: Image.Image, boxes: list[list[float]]) -> Image.Image:
    """Yellow marker over parts of a screenshot (boxes as [x0, y0, x1, y1] fractions of the picture)."""
    out = im.convert("RGBA")
    lay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for x0, y0, x1, y1 in boxes:
        d.rectangle((x0 * out.width, y0 * out.height, x1 * out.width, y1 * out.height), fill=(*YELLOW, 110))
    out.alpha_composite(lay)
    return out


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


__all__ = ["tex_ok", "tex_layer", "plot_layers", "reveal", "title_layer", "word_layer", "cta_layer", "tier_board",
           "item_card", "highlight", "TIER_COLORS", "YELLOW", "ease", "lerp"]
