"""Turn a recorded take into the final video: virtual camera crop, a clean drawn cursor, click ripples, and
keystroke audio locked to the frames.

The crop uses fractional source boxes (PIL resize with box=), never integer pixel crops: a slow pan that snaps to
whole source pixels shimmers, which reads as exactly the jitter this tool exists to remove.
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from wonhee.demo import camera as CAM
from wonhee.demo.camera import Focus

# Arrow cursor outline in CSS px, tip at (0, 0): the classic pointer shape.
ARROW = [(0, 0), (0, 16.5), (4.1, 12.6), (6.9, 18.9), (9.4, 17.8), (6.7, 11.7), (12.2, 11.7)]
SS = 4   # supersampling for the sprite
TYPING_REC = "data/posts/2026-11-26-er-diagram/tools/typing_raw.wav"   # same take worksim uses


def cursor_sprite(px: float) -> tuple[Image.Image, tuple[float, float]]:
    """RGBA arrow whose CSS-px unit is px output pixels, with a soft shadow. Returns (image, tip offset)."""
    u = px * SS
    pad = int(6 * u)
    w, h = int(14 * u) + 2 * pad, int(21 * u) + 2 * pad
    pts = [(pad + x * u, pad + y * u) for x, y in ARROW]
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).polygon([(x + 0.8 * u, y + 1.4 * u) for x, y in pts], fill=90)
    shadow = shadow.filter(ImageFilter.GaussianBlur(1.6 * u))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img = Image.composite(Image.new("RGBA", (w, h), (0, 0, 0, 255)), Image.new("RGBA", (w, h), (0, 0, 0, 0)), shadow)
    d = ImageDraw.Draw(img)
    d.polygon(pts, fill=(255, 255, 255, 255))                      # white outline...
    inner = _inset(pts, 1.35 * u)
    d.polygon(inner, fill=(18, 18, 22, 255))                       # ...dark body
    img = img.resize((max(1, w // SS), max(1, h // SS)), Image.LANCZOS)
    return img, (pad / SS, pad / SS)


def _inset(pts, d):
    """Shrink a convex-ish polygon by moving each vertex toward the centroid (good enough for an arrow outline)."""
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    out = []
    for x, y in pts:
        vx, vy = cx - x, cy - y
        n = math.hypot(vx, vy) or 1
        k = min(d * 1.6, n * 0.5)
        out.append((x + vx / n * k, y + vy / n * k))
    return out


def _out_ease(u):
    return 1 - (1 - u) ** 3


def reveal_focuses(frames_dir: pathlib.Path, take: dict, after: float = 1.1, min_area: float = 0.004) -> list[Focus]:
    """What did each click cause? Diff the frame at the click against the frame `after` seconds later and turn the
    changed area (a toast, a results list, a dialog) into a focus, so the camera shows the consequence of an action,
    not only the button. The cursor is not in the frames (it is drawn later), so it never counts as a change."""
    fps, (W, H) = take["fps"], take["size"]
    n = take["n_frames"]
    out = []
    for ct, _x, _y in take["clicks"]:
        a, b = int(ct * fps), min(n - 1, int((ct + after) * fps))
        if b <= a:
            continue
        A = np.asarray(Image.open(frames_dir / f"{a:06d}.jpg").convert("L").reduce(8), np.float32)
        B = np.asarray(Image.open(frames_dir / f"{b:06d}.jpg").convert("L").reduce(8), np.float32)
        m = np.abs(A - B) > 18
        if m.mean() < min_area:
            continue
        ys, xs = np.nonzero(m)
        x0, x1 = np.percentile(xs, [2, 98]) * 8
        y0, y1 = np.percentile(ys, [2, 98]) * 8
        out.append(Focus(ct + after * 0.6, (float(x0), float(y0), float(x1 - x0 + 8), float(y1 - y0 + 8))))
    return out


def backdrop(size, inset: float, radius: float, top=(38, 32, 74), bottom=(14, 12, 28)):
    """The stage the page sits on when framed: a quiet vertical gradient, a rounded window mask and a soft shadow.
    Returns (background RGB, window mask L, window box)."""
    OW, OH = size
    g = np.linspace(0, 1, OH)[:, None, None]
    bg = (np.array(top)[None, None] * (1 - g) + np.array(bottom)[None, None] * g).repeat(OW, axis=1)
    bg = Image.fromarray(bg.astype(np.uint8), "RGB")
    m = int(round(min(OW, OH) * inset))
    box = (m, m, OW - m, OH - m)
    r = int(radius * OH / 1080)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, r, fill=255)
    sh = Image.new("L", size, 0)
    ImageDraw.Draw(sh).rounded_rectangle((box[0], box[1] + r // 2, box[2], box[3] + r // 2), r, fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(OH * 0.022))
    bg = Image.composite(Image.new("RGB", size, (0, 0, 0)), bg, sh)
    return bg, mask, box


def compose(frames_dir, out, *, out_size=(1920, 1080), camera: dict | None = None, audio: bool = True,
            cursor_px: float = 1.0, crf: int = 18, frame: dict | None = None) -> pathlib.Path:
    """frame: None for a full-bleed page, or {"inset": 0.05, "radius": 22} to set the page as a rounded window on a
    gradient stage (the camera then moves inside the window)."""
    frames_dir = pathlib.Path(frames_dir)
    take = json.loads((frames_dir / "take.json").read_text())
    fps, (W, H), scale = take["fps"], take["size"], take["scale"]
    n = take["n_frames"]
    dur = n / fps
    focuses = [Focus(f["t"], tuple(f["rect"]), f.get("zoom")) for f in take["focuses"]]
    cam_opts = dict(min_zoom=1.0, max_zoom=1.8, margin=0.25, lead=0.6, max_pan_speed=0.55, max_zoom_speed=0.7,
                    deadzone=0.7, min_gap=0.8)
    cam_opts.update(camera or {})
    if cam_opts.pop("reveal", True):            # show what each click caused
        focuses = sorted(focuses + reveal_focuses(frames_dir, take), key=lambda f: f.t)
    wide = cam_opts.pop("end_wide", 1.0)        # finish on the whole page: a calm closing frame
    if wide and dur > wide + 0.5:
        focuses.append(Focus(dur - wide, (0.0, 0.0, float(W), float(H))))
    cam = CAM.plan_camera(focuses, size=(W, H), duration=dur, **cam_opts) if cam_opts.pop("enabled", True) else None
    FW, FH = out_size
    stage = None
    if frame:
        stage = backdrop(out_size, float(frame.get("inset", 0.05)), float(frame.get("radius", 22)))
        bx0, by0, bx1, by1 = stage[2]
        OW, OH = bx1 - bx0, by1 - by0          # the page renders at the window's size
    else:
        OW, OH = FW, FH
    out = pathlib.Path(out)
    silent = out.with_suffix(".video.mp4") if audio else out
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)], stdin=subprocess.PIPE)
    sprites: dict[int, tuple] = {}
    press = 0.0
    for f in range(n):
        t = f / fps
        img = Image.open(frames_dir / f"{f:06d}.jpg").convert("RGB")
        if cam:
            x, y, w, h = cam.view_rect(t)
        else:
            x, y, w, h = 0.0, 0.0, float(W), float(H)
        frame = img.resize((OW, OH), Image.LANCZOS, box=(x, y, x + w, y + h))
        k = OW / w                                     # source px -> output px
        # click ripples (drawn under the cursor)
        over = Image.new("RGBA", (OW, OH), (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for ct, cx, cy in take["clicks"]:
            age = t - ct
            if 0 <= age < 0.5:
                u = _out_ease(age / 0.5)
                r = (6 + 26 * u) * scale * k / 2
                a = int(150 * (1 - age / 0.5) ** 1.5)
                px, py = (cx - x) * k, (cy - y) * k
                d.ellipse((px - r, py - r, px + r, py + r), outline=(91, 76, 240, a), width=max(2, int(2.2 * k * scale / 2)))
                d.ellipse((px - r * 0.55, py - r * 0.55, px + r * 0.55, py + r * 0.55), fill=(91, 76, 240, a // 4))
        cur = take["cursor"][f]
        if cur:
            cx, cy, pressed = cur
            press += ((1.0 if pressed else 0.0) - press) * 0.45      # quick, smooth press-in and release
            unit = scale * k * cursor_px * (1 - 0.14 * press)
            key = round(unit * 20)
            if key not in sprites:
                sprites[key] = cursor_sprite(key / 20)
            spr, (ox, oy) = sprites[key]
            # place at a sub-pixel offset: a cursor snapped to whole pixels shimmers against a sub-pixel pan
            px, py = (cx - x) * k - ox, (cy - y) * k - oy
            ix, iy = math.floor(px), math.floor(py)
            fx, fy = px - ix, py - iy
            if fx > 1e-3 or fy > 1e-3:
                spr = spr.transform(spr.size, Image.AFFINE, (1, 0, -fx, 0, 1, -fy), resample=Image.BILINEAR)
            over.alpha_composite(spr, (ix, iy)) if 0 <= ix and 0 <= iy else over.paste(spr, (ix, iy), spr)
        if stage:          # page into the rounded window first, overlays after, so the cursor may leave the window
            bg, mask, (bx0, by0, _bx1, _by1) = stage
            canvas = bg.copy()
            canvas.paste(img_page := frame, (bx0, by0), mask.crop((bx0, by0, bx0 + OW, by0 + OH)))
            full = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
            full.paste(over, (bx0, by0))
            frame = Image.alpha_composite(canvas.convert("RGBA"), full).convert("RGB")
            del img_page
        else:
            frame = Image.alpha_composite(frame.convert("RGBA"), over).convert("RGB")
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    if audio:
        wav = out.with_suffix(".keys.wav")
        keys_audio(take, wav, dur)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)], check=True)
        silent.unlink()
    return out


def keys_audio(take: dict, out_wav, secs: float, level: float = 0.35):
    """Soft keyboard and click sounds at the planned times (worksim's synthetic key bank, mixed quieter)."""
    from wonhee.edit.worksim.keys import SR, _variants
    rng = np.random.default_rng(11)
    rec = next((str(p) for p in (pathlib.Path(TYPING_REC), pathlib.Path.home() / "projects/wonhee" / TYPING_REC)
                if p.exists()), None)
    bank = _variants(rng, rec)          # hits cut from Muk's real typing when the recording is on this machine
    ev = [(t, "enter" if k == "Enter" else "space" if k == " " else "tab" if k == "Backspace" else "key")
          for t, k in take["keys"]]
    ev += [(t, "down") for t, _x, _y in take["clicks"]] + [(t + 0.09, "up") for t, _x, _y in take["clicks"]]
    N = int((secs + 0.3) * SR)
    mix = np.zeros(N)
    for t, kind in sorted(ev):
        s = bank[kind][rng.integers(len(bank[kind]))] * rng.uniform(0.8, 1.1)
        i = int(t * SR)
        if 0 <= i < N:
            mix[i:i + len(s)] += s[:N - i]
    peak = np.abs(mix).max() or 1
    mix = np.tanh(mix / peak * 1.2) * level
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    return out_wav
