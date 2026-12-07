"""Overlay a `wonhee.art` still effect on a worksim top video from a start time to the end (spec key `"fx"`).

Why: the simulated software is what the camera sees and the effect sits on top (Muk, AUT-155: cyberpsycho "will appear
3s into the video"). The still effect is too destructive at full strength to read a terminal through, so each held
frame is mixed over the clean frame, and some frames drop back to near-clean: the screen flickers between readable and
overloaded. Frames are re-rendered at `fps` (default 12) with a new seed each, and held in between (also the glitch look).

spec: {"fx": {"effect": "cyberpsycho", "start": 3.0, "end": null, "fps": 12, "mix": [0.4, 0.65], "clean": 0.3,
              "ramp": 0.4, "seed": 7, "palette": "ember", "params": {"warp": 0.3, "tear": 0.4, "hud": 0.5},
              "target": "top", "spike": {"every": 4.0, "len": 0.8, "mix": 0.85}}}

`target` (AUT-173) is read by service.worksim, not here: "top" (default), "face" or "both" picks which video(s) get the
effect. `spike` (default none = the v10 look) lifts the mix to `spike.mix` for `len` seconds every `every` seconds,
counted from `start` (a spike begins at start, start+every, ...); outside spikes the normal `mix` range applies.

Irregular spikes (AUT-176): `"spike": {"irregular": true, "first": 2.0, "gap": [1.0, 4.0], "major_chance": 0.33,
"minor": {"len": [0.15, 0.35], "mix": [0.7, 0.8]}, "major": {"len": [0.5, 1.0], "mix": [0.9, 1.0]}, "seed": 11}`.
The whole schedule is drawn once from `seed` (own rng, so frame noise is untouched): the first burst starts exactly at
`first` (seconds of video time), each next one starts after a gap drawn from `gap` once the previous ends, and is major
with probability `major_chance`. It is written to `spikes.json` beside the output. Times before `start` stay clean."""
from __future__ import annotations

import subprocess

import cv2
import numpy as np

DEFAULTS = {"effect": "cyberpsycho", "start": 3.0, "end": None, "fps": 12, "mix": [0.4, 0.65], "clean": 0.3,
            "ramp": 0.4, "seed": 7, "palette": "ember", "params": {"warp": 0.3, "tear": 0.4, "hud": 0.5}}


TARGETS = ("top", "face", "both")


def in_spike(t: float, start: float, spike: dict | None) -> bool:
    """True while time t falls in a burst: the first `len` seconds of every `every`-second cycle from `start`."""
    if not spike or t < start:
        return False
    return (t - start) % spike["every"] < spike["len"]


IRREGULAR = {"irregular": True, "first": 2.0, "gap": [1.0, 4.0], "major_chance": 0.33,
             "minor": {"len": [0.15, 0.35], "mix": [0.7, 0.8]}, "major": {"len": [0.5, 1.0], "mix": [0.9, 1.0]},
             "seed": 11}


def schedule(spike: dict, duration: float) -> list[dict]:
    """Draw the burst list [{start, len, mix, kind}] for a clip of `duration` s. Deterministic per spike["seed"]."""
    sp = {**IRREGULAR, **spike}
    rng = np.random.default_rng(sp["seed"])
    out, t = [], float(sp["first"])
    while t < duration:
        kind = "major" if rng.random() < sp["major_chance"] else "minor"
        k = sp[kind]
        ln, mix = float(rng.uniform(*k["len"])), float(rng.uniform(*k["mix"]))
        out.append({"start": round(t, 3), "len": round(ln, 3), "mix": round(mix, 3), "kind": kind})
        t += ln + float(rng.uniform(*sp["gap"]))
    return out


def burst_at(t: float, sched: list[dict]) -> dict | None:
    return next((b for b in sched if b["start"] <= t < b["start"] + b["len"]), None)


def apply(top: str, out: str, fx: dict) -> str:
    from wonhee.art import compose
    c = {**DEFAULTS, **fx}
    cap = cv2.VideoCapture(top)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "fast",
                           "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    rng = np.random.default_rng(c["seed"])
    sp = c.get("spike")
    sched = None
    if sp and sp.get("irregular"):
        import json
        from pathlib import Path
        sched = schedule(sp, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps)
        (Path(out).parent / "spikes.json").write_text(json.dumps(sched, indent=1))
    step = max(1, round(fps / c["fps"]))
    i, held, n_fx = 0, None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps
        on = t >= c["start"] and (c["end"] is None or t < c["end"])
        if on:
            if held is None or (i % step == 0):
                k = min(1.0, (t - c["start"]) / max(c["ramp"], 1e-6))
                m = 0.12 if rng.random() < c["clean"] else rng.uniform(*c["mix"])
                if sched is not None:
                    b = burst_at(t, sched)
                    if b:
                        m = b["mix"]
                elif in_spike(t, c["start"], sp):
                    m = c["spike"]["mix"]   # a burst: always overloaded, never a near-clean frame
                m *= k
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                img = compose.render_effect(c["effect"], size=(W, H), seed=int(rng.integers(1 << 30)),
                                            palette=c["palette"], params=c["params"], source=rgb.astype(np.float32) / 255)   # the art library takes float 0..1
                img = np.clip(img, 0, 1) * 255
                held = (img, m)
                n_fx += 1
            fx_img, m = held
            fr = cv2.addWeighted(fr, 1 - m, cv2.cvtColor(fx_img.astype(np.uint8), cv2.COLOR_RGB2BGR), m, 0)
            # the effect re-renders from the held source frame, so the screen under it keeps moving only on step frames
        ff.stdin.write(np.ascontiguousarray(fr).tobytes())
        i += 1
    ff.stdin.close()
    ff.wait()
    return f"fx {c['effect']} from {c['start']}s: {n_fx} effect frames of {i} -> {out}"
