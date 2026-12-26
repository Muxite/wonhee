"""Count-up numbers on screen that land on the exact value (techniques `data_overlay`; DESIGN › Count-up number).

Why: the fastest-agent series lives on numbers (a score going from A to B, before and after). A number that ends one
digit off, wobbles sideways while it counts, or sits under the app's buttons ruins the claim it is there to make.

What: a value counts from `from` to `to` over `dur` seconds, eases out, and holds. Prefix, suffix, decimals,
thousands separator, an optional second row (before / after) and an optional bar. The start is a time, a word from a
transcript or a beat of a beat grid. All text is drawn by `beats.caption_layer` (the canonical caption renderer:
fonts, stroke, Instagram UI zones), nothing new.

Exactness is by construction and checked on the render log: values are `Decimal`s rounded half-even to `decimals`
(monotone, so a rounded value never leaves the range or goes back), the final value is `to` itself, and the layout
is fixed from the widest string, so the centre of the digits never moves. `verify` reads the log (one row per frame:
the drawn text, the ink box) and OCRs the last frame when tesseract is installed. CPU only, about 0.4 GB."""
from __future__ import annotations

import json
import re
import subprocess
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import cv2
import numpy as np

from wonhee.analyze import legible
from wonhee.edit import beats

EASES = {
    "linear": lambda p: p,
    "out_quad": lambda p: 1 - (1 - p) ** 2,
    "out_cubic": lambda p: 1 - (1 - p) ** 3,
    "out_expo": lambda p: 1.0 if p >= 1 else 1 - 2 ** (-10 * p),
}
HOLD_MIN = 1.0           # seconds the final value must stay up
EDGE_TOL = 1             # px the centre of the digits may move
BG_PRESETS = {"dark": (22, 22, 26), "light": (236, 234, 228)}  # BGR-ish greys; light footage is the hard case for white text


class CountError(ValueError):
    pass


# ------------------------------------------------------------------ values ----------------------------------------

def _dec(x, name: str) -> Decimal:
    try:
        return Decimal(str(x))
    except Exception:
        raise CountError(f"{name} must be a number, got {x!r}")


def fmt(v: Decimal, row: dict) -> str:
    """`v` as drawn: prefix, thousands separators, `decimals` places, suffix."""
    dec = int(row.get("decimals", 0))
    q = v.quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_EVEN)
    neg = q < 0
    s = f"{abs(q):.{dec}f}"
    whole, _, frac = s.partition(".")
    sep = row.get("thousands", "")
    if sep:
        whole = re.sub(r"(?<=\d)(?=(\d{3})+$)", sep, whole)
    out = whole + ("." + frac if frac else "")
    return ("-" if neg else "") + str(row.get("prefix", "")) + out + str(row.get("suffix", ""))


def value_at(row: dict, t: float, t0: float) -> Decimal:
    """The (unrounded-to-display) value at time t: A at t0, B at t0+dur, never outside [A, B]."""
    a, b = _dec(row["from"], "from"), _dec(row["to"], "to")
    dur = float(row["dur"])
    p = (t - t0) / dur
    if p <= 0:
        return a
    if p >= 1:
        return b
    e = EASES[row.get("ease", "out_cubic")](p)
    v = a + (b - a) * Decimal(repr(e))
    return min(max(v, min(a, b)), max(a, b))


def shown(row: dict, t: float, t0: float) -> str:
    """Text for the row at t. At and after the end it is `to` formatted, with no float in between."""
    return fmt(value_at(row, t, t0), row)


def _exact(x, decimals: int) -> bool:
    d = _dec(x, "value")
    return d == d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)


# ------------------------------------------------------------------ spec ------------------------------------------

def _start(spec: dict, root: Path) -> float:
    c = spec["counter"]
    if "at_word" in c:
        w = c["at_word"]
        words = json.loads((root / w["words"]).read_text())
        words = words.get("words", words) if isinstance(words, dict) else words
        want, n = re.sub(r"\W", "", str(w["word"]).lower()), int(w.get("occurrence", 1))
        hits = []
        for x in words:
            txt = re.sub(r"\W", "", str(x.get("text", x.get("word", ""))).lower())
            if txt == want:
                hits.append(x.get("start_ms", (x.get("start", 0) * 1000)) / 1000)
        if len(hits) < n:
            raise CountError(f"word {w['word']!r} said {len(hits)}x in {w['words']}, wanted occurrence {n}")
        return float(hits[n - 1]) + float(w.get("offset", 0))
    if "at_beat" in c:
        b = c["at_beat"]
        g = json.loads((root / b["grid"]).read_text())
        gg = g.get("grid", g)
        t0, period = float(gg["t0"]), float(gg["period"])
        return t0 + float(b.get("n", 0)) * period + float(b.get("offset", 0)) - float(b.get("in", 0))
    return float(c.get("at", 0.5))


def load_spec(path: Path) -> dict:
    spec = json.loads(Path(path).read_text())
    spec.setdefault("size", [1080, 1920])
    spec.setdefault("fps", 30)
    spec.setdefault("caption", {"font": "Archivo-VF.ttf", "axes": {"wght": 800}, "stroke": 8})
    if "counter" not in spec:
        raise CountError("spec needs a 'counter'")
    return spec


def rows_of(spec: dict) -> list[dict]:
    """The counter rows top to bottom: the counter itself, then `second` (before / after) when given. Each row
    inherits the counter's timing, formatting and size unless it sets its own."""
    c = spec["counter"]
    base = {k: c[k] for k in ("dur", "ease", "decimals", "thousands", "prefix", "suffix", "size") if k in c}
    rows = [dict(c)]
    if c.get("second"):
        rows.append({**base, **c["second"]})
    for r in rows:
        for k in ("from", "to"):
            if k not in r:
                raise CountError(f"counter needs '{k}'")
        r.setdefault("dur", 2.0)
        r["decimals"] = int(r.get("decimals", 0))
        if r.get("ease", "out_cubic") not in EASES:
            raise CountError(f"ease {r['ease']!r} unknown; use {', '.join(EASES)}")
        for k in ("from", "to"):
            if not _exact(r[k], r["decimals"]):
                raise CountError(f"{k}={r[k]} has more places than decimals={r['decimals']}: it would not show as given")
    return rows


# ------------------------------------------------------------------ layout ----------------------------------------

def _digits_widest(row: dict) -> list[str]:
    """Strings that bound the width: both ends, and the widest digit pattern at the longest digit count."""
    ends = [fmt(_dec(row["from"], "from"), row), fmt(_dec(row["to"], "to"), row)]
    n = max(len(re.sub(r"\D", "", s)) for s in ends)
    dec = row["decimals"]
    wide = Decimal("8" * (n - dec) + ("." + "8" * dec if dec else "")) if n > dec else Decimal("8")
    if min(_dec(row["from"], "from"), _dec(row["to"], "to")) < 0:
        wide = -wide
    return ends + [fmt(wide, row)]


def _style(spec: dict, size: int) -> dict:
    return {**spec["caption"], "size": size, "stroke": int(spec["caption"].get("stroke", 8) * size / 140) or 2}


def _ink_centre(a: np.ndarray) -> tuple[float, int, int]:
    cols = np.where((a > 0.5).any(axis=0))[0]
    if not len(cols):
        return 0.0, 0, 0
    return (cols[0] + cols[-1] + 1) / 2, int(cols[0]), int(cols[-1]) + 1


def _layer(spec: dict, text: str, size: int, cx: float, top: float, centre_px: float | None = None):
    """caption_layer for `text`, then slid sideways by whole pixels so the centre of the ink sits on `centre_px`
    (caption_layer centres the text box, which can be a pixel or two off the ink: that is a visible wobble)."""
    s = {"caption": text, "caption_pos": (cx, top), "caption_style": _style(spec, size)}
    rgb, a, info = beats.caption_layer({**spec, "caption": {}}, s)
    if centre_px is not None:
        c, _, _ = _ink_centre(a)
        d = int(round(centre_px - c))
        if d:
            rgb, a = np.roll(rgb, d, axis=1), np.roll(a, d, axis=1)
            b = info["box"]
            info = {**info, "box": (b[0] + d, b[1], b[2] + d, b[3])}
    return rgb, a, info


def _fit_size(spec: dict, strings: list[str], size: int, x: float, y: float) -> int:
    """Largest size (stepping down 6 %) at which the widest string spans at most 72 % of the frame width, so a
    centred number never reaches the button rail and caption_layer never has to slide it."""
    W = spec["size"][0]
    while size > 40:
        wd = max(_layer(spec, s, size, x, y)[2]["box"][2] - _layer(spec, s, size, x, y)[2]["box"][0] for s in strings)
        if wd <= W * 0.72:
            break
        size = int(size * 0.94)
    return size


def layout(spec: dict, rows: list[dict]) -> list[dict]:
    """Fix each row's label and value positions once, from the widest string, so no frame can re-centre."""
    W, H = spec["size"]
    out, y = [], float(spec["counter"].get("y", 0.34))
    for r in rows:
        x = float(r.get("x", 0.5))
        item = {"label": None}
        size = _fit_size(spec, _digits_widest(r), int(r.get("size", 150)), x, y)
        if r.get("label"):
            lab_size = int(size * 0.3)
            lab = _layer(spec, r["label"], lab_size, x, y, x * W)
            item["label"] = {"text": r["label"], "size": lab_size, "top": lab[2]["box"][1] / H}
            y = lab[2]["box"][3] / H + 0.012
        widest = _digits_widest(r)
        wl = max((_layer(spec, s, size, x, y) for s in widest), key=lambda L: L[2]["box"][2] - L[2]["box"][0])
        box = wl[2]["box"]
        item.update(size=size, cx=x, centre_px=x * W, top=box[1] / H, bottom=box[3] / H,
                    widest=widest[-1])
        out.append(item)
        y = box[3] / H + 0.04
    return out


def _bar_rect(spec: dict, row: dict, it: dict) -> tuple[int, int, int, int] | None:
    if not row.get("bar"):
        return None
    W, H = spec["size"]
    w = int(W * 0.56)
    x0 = int(it["centre_px"] - w / 2)
    y0 = int(it["bottom"] * H) + 26
    return x0, y0, x0 + w, y0 + 22


# ------------------------------------------------------------------ render ----------------------------------------

def _bg_frames(spec: dict, root: Path, n: int):
    W, H = spec["size"]
    bg = spec.get("bg", "dark")
    if isinstance(bg, str) and bg in BG_PRESETS:
        top = np.array(BG_PRESETS[bg], np.float32)
        ramp = np.linspace(1.0, 0.82 if bg == "dark" else 0.92, H, dtype=np.float32)[:, None, None]
        fr = np.broadcast_to((top * ramp), (H, W, 3)).astype(np.uint8)
        for _ in range(n):
            yield fr
        return
    src = bg if isinstance(bg, str) else bg["src"]
    t_in = 0.0 if isinstance(bg, str) else float(bg.get("in", 0))
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t_in}", "-stream_loop", "-1",
                          "-i", str(root / src), "-vf",
                          f"fps={spec['fps']},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
                          "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    got = 0
    last = None
    while got < n:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        last = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        got += 1
        yield last
    p.stdout.close()
    p.wait()
    while got < n and last is not None:
        got += 1
        yield last


def _blend(frame: np.ndarray, rgb: np.ndarray, a: np.ndarray, box: tuple, pad: int = 24) -> None:
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, W), min(box[3] + pad, H)
    al = a[y0:y1, x0:x1, None]
    src = rgb[y0:y1, x0:x1, ::-1] * 255          # layer is rgb, frame is bgr
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1 - al) + src * al).astype(np.uint8)


def render(spec_path: Path, out: Path, root: Path | None = None, log=print) -> dict:
    """Render the counter over its background to `out` (mp4); write `<out stem>.log.json` beside it. Returns the
    log summary (verify() reads the same file)."""
    spec_path = Path(spec_path)
    spec = load_spec(spec_path)
    root = Path(root) if root else spec_path.resolve().parent
    W, H = spec["size"]
    fps = spec["fps"]
    rows = rows_of(spec)
    t0 = _start(spec, root)
    end = max(t0 + float(r["dur"]) for r in rows)
    length = float(spec.get("duration", end + HOLD_MIN + 0.5))
    if length < end + HOLD_MIN:
        raise CountError(f"duration {length}s leaves {length - end:.2f}s of hold; the final value needs >= {HOLD_MIN}s")
    lay = layout(spec, rows)
    n = round(length * fps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14",
                            "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE)
    color = legible.parse_color(spec["caption"].get("color", "white")) or (255, 255, 255)
    frames_log, contrast = [], []
    static = {}
    for i, bgf in enumerate(_bg_frames(spec, root, n)):
        t = i / fps
        frame = bgf.astype(np.float32)
        cover = np.zeros((H, W), np.float32)
        entry = {"frame": i, "t": round(t, 4), "rows": []}
        for r, it in zip(rows, lay):
            if it["label"]:
                if "label" not in static.setdefault(id(it), {}):
                    lb = it["label"]
                    static[id(it)]["label"] = _layer(spec, lb["text"], lb["size"], it["cx"], lb["top"], it["centre_px"])
                lrgb, la, linfo = static[id(it)]["label"]
                _blend(frame, lrgb, la, linfo["box"])
                cover = np.maximum(cover, la)
            text = shown(r, t, t0)
            rgb, a, info = _layer(spec, text, it["size"], it["cx"], it["top"], it["centre_px"])
            _blend(frame, rgb, a, info["box"])
            cover = np.maximum(cover, a)
            _, ink0, ink1 = _ink_centre(a)
            ink = [ink0, ink1]
            rect = _bar_rect(spec, r, it)
            if rect:
                frac = float(abs(value_at(r, t, t0) - _dec(r["from"], "f")) /
                             (abs(_dec(r["to"], "t") - _dec(r["from"], "f")) or 1)) if not isinstance(r["bar"], dict) \
                    else float(_dec(value_at(r, t, t0), "v") / _dec(r["bar"]["max"], "m"))
                x0, y0, x1, y1 = rect
                frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * 0.35 + 60 * 0.65  # dim track
                frame[y0:y1, x0:x0 + int((x1 - x0) * min(max(frac, 0), 1))] = color[::-1]
                cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], 1.0)
            entry["rows"].append({"text": text, "value": str(value_at(r, t, t0)), "box": list(info["box"]),
                                  "ink_x": ink, "moved": info["moved"]})
        f8 = np.clip(frame, 0, 255).astype(np.uint8)
        if i % 6 == 0 or i == n - 1:
            fr = legible.measure_frame(f8, bgf, t, color=color, cover=cover)
            if fr:
                contrast.append(fr)
        enc.stdin.write(f8.tobytes())
        frames_log.append(entry)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed to encode the counter")
    last = f8
    cv2.imwrite(str(out.with_suffix(".last.png")), last)
    meta = {"spec": spec, "rows": [{k: v for k, v in r.items() if k != "second"} for r in rows], "t0": t0, "end": end,
            "fps": fps, "frames": n, "seconds": length, "layout": lay, "contrast": legible.report(contrast),
            "log": frames_log}
    logp = out.with_suffix(".log.json")
    logp.write_text(json.dumps(meta))
    return {"out": out, "log": logp, "frames": n, "seconds": length, "t0": t0, "end": end,
            "contrast": meta["contrast"]["verdict"]}


# ------------------------------------------------------------------ verify ----------------------------------------

def _ocr(png: Path, box: list[int], color: tuple[int, int, int]) -> str | None:
    """Read the drawn value off the last frame: keep only the fill colour, black on white, then tesseract."""
    import shutil
    if not shutil.which("tesseract"):
        return None
    im = cv2.imread(str(png))
    x0, y0, x1, y1 = box
    crop = im[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
    near = (np.abs(crop.astype(int) - np.array(color[::-1])).max(axis=2) <= 12)
    bw = np.where(near, 0, 255).astype(np.uint8)
    bw = cv2.copyMakeBorder(cv2.resize(bw, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 30, 30, 30, 30,
                            cv2.BORDER_CONSTANT, value=255)
    tmp = png.with_suffix(".ocr.png")
    cv2.imwrite(str(tmp), bw)
    r = subprocess.run(["tesseract", str(tmp), "-", "--psm", "7", "-c",
                        "tessedit_char_whitelist=0123456789$%.,-+x€£"], capture_output=True, text=True)
    tmp.unlink(missing_ok=True)
    return r.stdout.strip().replace(" ", "")


def verify(log_path: Path, ocr: bool = True) -> dict:
    """The five numeric checks from the render log. Returns {checks: [{name, asked, measured, ok}], ok}."""
    m = json.loads(Path(log_path).read_text())
    frames, fps, rows = m["log"], m["fps"], m["rows"]
    spec = m["spec"]
    W, H = spec["size"]
    checks = []

    def add(name, asked, measured, ok):
        checks.append({"name": name, "asked": asked, "measured": measured, "ok": bool(ok)})

    for k, r in enumerate(rows):
        tag = f"row{k + 1}"
        want = fmt(_dec(r["to"], "to"), r)
        texts = [f["rows"][k]["text"] for f in frames]
        vals = [Decimal(f["rows"][k]["value"]) for f in frames]
        # 1. final frame is exactly B, and it holds
        first = next(i for i, tx in enumerate(texts) if tx == want and all(t == want for t in texts[i:]))\
            if texts[-1] == want else None
        held = (len(texts) - first) / fps if first is not None else 0.0
        add(f"{tag} final text", want, texts[-1], texts[-1] == want)
        add(f"{tag} hold s", f">= {HOLD_MIN}", round(held, 3), first is not None and held >= HOLD_MIN - 1e-9)
        # 2. in range, never backwards (on the drawn numbers: compare the displayed Decimal after rounding)
        a, b = _dec(r["from"], "from"), _dec(r["to"], "to")
        lo, hi = min(a, b), max(a, b)
        drawn = [_rounded(v, r) for v in vals]
        out_of = [d for d in drawn if d < lo or d > hi]
        step = 1 if b >= a else -1
        back = sum(1 for p, q in zip(drawn, drawn[1:]) if (q - p) * step < 0)
        add(f"{tag} in range", f"{lo}..{hi}", f"{min(drawn)}..{max(drawn)}", not out_of)
        add(f"{tag} backwards steps", 0, back, back == 0)
        # 3. centre of the digits does not move
        centres = [(f["rows"][k]["ink_x"][0] + f["rows"][k]["ink_x"][1]) / 2 for f in frames]
        move = max(centres) - min(centres)
        add(f"{tag} centre moves px", f"<= {EDGE_TOL}", round(move, 2), move <= EDGE_TOL)
        # 4b. text out of the app's button areas
        bad = [f["frame"] for f in frames if _in_ui(f["rows"][k]["box"], W, H)]
        add(f"{tag} inside UI zones frames", 0, len(bad), not bad)
    c = m["contrast"]
    add("contrast verdict", "pass", f"{c['verdict']} worst {c['worst']['ratio'] if c['worst'] else None}:1",
        c["verdict"] == "pass")
    if ocr:
        png = Path(log_path).with_name(Path(log_path).name.replace(".log.json", ".last.png"))
        color = legible.parse_color(spec["caption"].get("color", "white")) or (255, 255, 255)
        for k, r in enumerate(rows):
            want = _ocr_chars(fmt(_dec(r["to"], "to"), r))
            got = _ocr(png, frames[-1]["rows"][k]["box"], color) if png.exists() else None
            add(f"row{k + 1} OCR last frame", want, got, got is not None and got == want)
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def _ocr_chars(s: str) -> str:
    """The part of a drawn string the OCR whitelist can read (digits and money / percent marks; unit letters drop)."""
    return re.sub(r"[^0-9$%.,\-+x€£]", "", s)


def _rounded(v: Decimal, r: dict) -> Decimal:
    return v.quantize(Decimal(1).scaleb(-r["decimals"]), rounding=ROUND_HALF_EVEN)


def _in_ui(box, W, H) -> bool:
    x0, y0, x1, y1 = box
    if y0 < H * beats.UI_TOP or y1 > H * beats.UI_BOTTOM:
        return True
    return bool(y1 > H * beats.UI_RAIL_Y[0] and y0 < H * beats.UI_RAIL_Y[1] and x1 > W * beats.UI_RAIL_X)


def table(res: dict) -> str:
    w = max(len(c["name"]) for c in res["checks"])
    lines = [f"{'check'.ljust(w)}  asked -> measured  verdict"]
    for c in res["checks"]:
        lines.append(f"{c['name'].ljust(w)}  {c['asked']} -> {c['measured']}  {'ok' if c['ok'] else 'MISS'}")
    return "\n".join(lines)
