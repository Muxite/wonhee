"""The review packet: what goes to the owner with a draft, so one look answers "is this right?" without scrubbing.

Why: corrections arrived one at a time because the owner had to find each problem by playing the draft. A contact sheet
taken at the moments the edit says matter (every cut, every caption change, the loop seam as a last/first pair) puts
them side by side; the gates and the viewer's read sit under it with a line of what nobody checked. Spec 2026-11-29 ›
3.6. Frames at timeline events after ghost-editor's approval sheet (github.com/kurbaitaev/ghost-editor; MIT, see
docs/THIRD_PARTY.md); written fresh here.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from wonhee.procenv import clean_env

THUMB_W, COLS, MAX_FRAMES, MERGE, GAP = 270, 4, 16, 0.15, 2.0
MAX_MB = 8.0          # a draft over this is slow to open on the phone; send the 540 px draft instead


@dataclass
class Event:
    t: float
    why: str


def events(video: Path, duration: float) -> list[Event]:
    """Moments worth a frame: from <stem>.resolved.json when the timeline wrote one (clip starts, text on and off,
    images), else every second. Always the first frame and, last, the final frame (the loop seam pair)."""
    res = video.with_name(video.stem + ".resolved.json")
    ev = [Event(0.0, "start")]
    if res.exists():
        r = json.loads(res.read_text())
        for k, v in enumerate(r.get("video", [])):
            if v["at"] > 0:
                ev.append(Event(v["at"], f"cut to clip {k}"))
        for t in r.get("text", []):
            short = t["text"][:22] + ("…" if len(t["text"]) > 22 else "")
            ev.append(Event(t["at"] + 0.05, f"text on: {short}"))
            if t["until"] < duration - 0.1:
                ev.append(Event(t["until"] + 0.05, "text off"))
        for _src, at, _until in r.get("images", []):
            if at > 0:
                ev.append(Event(at + 0.05, "image on"))
    else:
        ev += [Event(float(s), "") for s in range(1, int(duration))]
    ev = sorted((e for e in ev if e.t < duration - 0.05), key=lambda e: e.t)
    fill, ends = [], [e.t for e in ev] + [duration]
    for a, b in zip(ends, ends[1:]):   # a long stretch with no event still gets looked at
        n = int((b - a) // GAP)
        fill += [Event(round(a + (b - a) * (i + 1) / (n + 1), 2), "mid-shot") for i in range(n)]
    ev = sorted(ev + fill, key=lambda e: e.t)
    kept: list[Event] = []
    for e in ev:  # events closer than MERGE share one frame
        if kept and e.t - kept[-1].t < MERGE:
            kept[-1].why += f" + {e.why}"
        else:
            kept.append(e)
    if len(kept) > MAX_FRAMES - 1:  # keep the start, then an even spread
        step = (len(kept) - 1) / (MAX_FRAMES - 2)
        kept = [kept[0]] + [kept[1 + round(i * step)] for i in range(MAX_FRAMES - 2)]
    return kept + [Event(max(0.0, duration - 0.04), "last frame (loops to start)")]


def _frame(video: Path, t: float, out: Path, last: bool = False) -> bool:
    # a seek to just before the end often decodes nothing; for the last frame, decode the final half second and keep
    # whatever frame comes last
    seek = ["-sseof", "-0.5"] if last else ["-ss", f"{t:.3f}"]
    tail = ["-update", "1"] if last else ["-frames:v", "1"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *seek, "-i", str(video), *tail, "-vf", f"scale={THUMB_W}:-2",
                        str(out)], capture_output=True, env=clean_env())
    return r.returncode == 0 and out.exists()


def sheet(video: Path, evs: list[Event], out: Path, title: str, verdict: str) -> Path:
    """A grid of frames, each labelled with its time and why it was picked; the loop pair ends the sheet."""
    import tempfile

    from PIL import Image, ImageDraw, ImageFont

    from wonhee.edit.text import FONTS

    def font(px, bold=False):
        return ImageFont.truetype(str(FONTS / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")), px)

    with tempfile.TemporaryDirectory() as td:
        thumbs = []
        for k, e in enumerate(evs):
            p = Path(td) / f"{k}.png"
            if _frame(video, e.t, p, last=k == len(evs) - 1):
                thumbs.append((e, Image.open(p).convert("RGB")))
            elif k == len(evs) - 1:
                raise ValueError(f"could not read the last frame of {video}")
        if not thumbs:
            raise ValueError(f"could not read frames from {video}")
        th = thumbs[0][1].height
        cap, pad, head = 46, 10, 64
        rows = -(-len(thumbs) // COLS)
        W = COLS * (THUMB_W + pad) + pad
        im = Image.new("RGB", (W, head + rows * (th + cap + pad) + pad), (24, 27, 33))
        d = ImageDraw.Draw(im)
        d.text((pad, 12), title, font=font(20, True), fill=(235, 238, 242))
        col = {"PASS": (90, 200, 150), "WARN": (240, 170, 80), "FAIL": (240, 90, 80)}.get(verdict.split()[0],
                                                                                          (200, 200, 200))
        d.text((pad, 38), verdict, font=font(15), fill=col)
        f1, f2 = font(15, True), font(13)
        for k, (e, t) in enumerate(thumbs):
            x = pad + (k % COLS) * (THUMB_W + pad)
            y = head + (k // COLS) * (th + cap + pad)
            im.paste(t, (x, y))
            seam = k == len(thumbs) - 1
            if seam:
                d.rectangle([x - 2, y - 2, x + THUMB_W + 1, y + th + 1], outline=(240, 170, 80), width=3)
            d.text((x, y + th + 4), f"{e.t:6.2f} s", font=f1, fill=(235, 238, 242))
            why = e.why if len(e.why) <= 34 else e.why[:33] + "…"
            d.text((x, y + th + 24), why, font=f2, fill=(160, 168, 180))
        im.save(out)
    return out


REPLY = """Reply in words (any order, skip what's fine):
- the joke: lands / doesn't, because ...
- timing: <time> should be earlier / later by ...
- caption: wording ..., place ..., size ...
- look / sound: ...
- ship it / one more round"""
