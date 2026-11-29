"""list_loop: captions through a list, one per measured beat unit; static (never drops, loops) or payoff at the drop."""
from __future__ import annotations

import json
from pathlib import Path

from wonhee.analyze.beats import analyze_beats
from wonhee.edit import edl
from wonhee.edit.placeholder import card


def _units(spec: dict) -> tuple[list[tuple[float, float]], object]:
    win = spec.get("sound_window")
    bm = analyze_beats(spec["sound"], window=tuple(win) if win else None)
    step, b0 = int(spec.get("step", 2)), int(spec.get("start_beat", 1))
    beats = bm.beats
    units = []
    i = b0 - 1
    while i + step < len(beats):
        units.append((beats[i], beats[i + step]))
        i += step
    return units, bm


def timeline(spec: dict, out_dir: Path) -> dict:
    W, H = 1080, 1920
    items = list(spec["items"])
    variant = spec.get("variant", "static")
    units, bm = _units(spec)
    gap0 = bm.inner_gaps[0][0] if bm.inner_gaps else None
    # Units that finish before the first gap: the build-up. The static variant never plays past them.
    pre = [k for k, (a, b) in enumerate(units, 1) if gap0 is None or b <= gap0 + 0.05]
    if not pre:
        raise ValueError("no whole beat units before the first gap; check `step` / `start_beat` on the beat strip")
    k = pre[-1]
    text, t = [], 0.0
    if variant == "static":
        seq = list(range(1, k + 1))
        while len(seq) < len(items):
            seq += [k - 1, k] if k >= 2 else [k]
        seq = seq[: max(len(items), k)]
        # Seconds, not beat numbers: the renderer must use exactly this (windowed) measurement.
        slices = [[float(units[u - 1][0]), float(units[u - 1][1])] for u in seq]
        lens = [units[u - 1][1] - units[u - 1][0] for u in seq]
        for j, ln in enumerate(lens):
            if j < len(items):
                text.append({"text": items[j], "at": round(t, 4), "until": round(t + ln, 4)})
            t += ln
        dur = t
        audio = [{"src": spec["sound"], "at": 0, "slices": slices}]
        video_until, drop, x_at, p_len = dur, None, dur, 0.0
    else:
        drop = bm.drops[0][0] if bm.drops else None
        if drop is None:
            raise ValueError("payoff variant needs a measured drop in the sound")
        start = units[0][0]
        x_at = drop - start
        shown = [it for j, it in enumerate(items[:-1]) if j < len(pre)]
        for j, item in enumerate(shown):
            a, b = units[j]
            # The last build-up item holds through the gap, so the screen is never captionless before the drop.
            until = x_at if j == len(shown) - 1 else b - start
            text.append({"text": item, "at": round(a - start, 4), "until": round(until, 4)})
        dur = x_at + float(spec.get("after_drop", 2.0))
        audio = [{"src": spec["sound"], "in": start, "at": 0}]
        video_until = x_at if spec.get("payoff") else dur
        p_len = 0.0
        if spec.get("payoff"):
            from wonhee.edit.edl import _probe_dur
            p_len = min(dur - x_at, _probe_dur(spec["payoff"]) - float(spec.get("payoff_anchor", 0)))
        # X lands on the drop; while the payoff clip plays its own burned-in text, ours waits (no doubled caption).
        x_from = x_at + (p_len if spec.get("payoff") and not spec.get("x_over_payoff") else 0.0)
        text.append({"text": items[-1], "at": round(x_from, 4), "until": round(dur, 4)})
    video, images = [], []
    spans = [(0.0, video_until)]
    if variant == "payoff" and spec.get("payoff") and x_at + p_len < dur:
        spans.append((x_at + p_len, dur))  # back to your shot after the payoff clip
    for a, b in spans:
        if spec.get("footage"):
            video.append({"src": spec["footage"], "in": float(spec.get("footage_in", 0)) + a, "at": a, "until": b,
                          "audio": "mute", "loop": True})
        else:
            png = card(out_dir / "footage_placeholder.png", (W, H),
                       ["YOUR SHOT GOES HERE", spec.get("footage_note", "your shot"), "locked, no movement"])
            images.append({"src": str(png), "at": a, "until": b})
    if variant == "payoff" and spec.get("payoff"):
        anchor = float(spec.get("payoff_anchor", 0))
        video.append({"src": spec["payoff"], "in": anchor, "at": x_at, "until": x_at + p_len, "audio": "mute"})
    style, mode, y = spec.get("style", "classic"), spec.get("mode", "outline"), spec.get("y", 0.30)
    for tx in text:
        tx.update({"style": style, "mode": mode, "y": y})
    return {"canvas": [W, H], "fps": 30, "bg": "#000000", "duration": round(dur, 4), "video": video,
            "images": images, "audio": audio, "text": text,
            "_measured": {"bpm": bm.bpm, "units_before_gap": k, "gap": bm.inner_gaps[0] if bm.inner_gaps else None,
                          "drop": drop}}


def make(spec: dict, out_dir: Path, draft: bool = True) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    tl = timeline(spec, out_dir)
    (out_dir / "list_loop.json").write_text(json.dumps(tl, indent=1))
    out = out_dir / ("list_loop.draft.mp4" if draft else "list_loop.mp4")
    edl.render({k: v for k, v in tl.items() if not k.startswith("_")}, out, draft=draft, silent_copy=True)
    m = tl["_measured"]
    return (f"list_loop ({spec.get('variant', 'static')}): {tl['duration']} s, {len(tl['text'])} captions, "
            f"bpm {m['bpm']}, {m['units_before_gap']} units before the gap, drop {m['drop']}\n-> {out}\n"
            f"-> {out.with_name(out.stem + '.silent.mp4')} (post this; attach the sound in the app)")
