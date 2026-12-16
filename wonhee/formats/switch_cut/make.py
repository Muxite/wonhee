"""switch_cut: your take, then a meme clip from the cut on, with the meme's own audio; caption on the whole time."""
from __future__ import annotations

import json
from pathlib import Path

from wonhee.edit import edl, igtext
from wonhee.edit.placeholder import card


def timeline(spec: dict, out_dir: Path) -> dict:
    W, H = 1080, 1920
    layout = spec.get("layout", "frame")
    win = spec.get("window", [0, 700, 1080, 962]) if layout == "frame" else [0, 0, W, H]
    cut = float(spec.get("cut", 2.2))
    m_in = float(spec.get("meme_in", 0))
    m_out = float(spec["meme_out"]) if spec.get("meme_out") is not None else m_in + 6.5
    dur = cut + (m_out - m_in)
    style = spec.get("style") or igtext.choose_style(spec["caption"])
    video, images = [], []
    if spec.get("take"):
        video.append({"src": spec["take"], "in": spec.get("take_in", 0), "at": 0, "until": cut, "box": win,
                      "audio": spec.get("take_audio", "mute")})
    else:
        png = card(out_dir / "take_placeholder.png", (win[2], win[3]),
                   ["YOUR SHOT GOES HERE", spec.get("take_note", "your shot"), f"{cut:.2f} s, cut on the moment"])
        images.append({"src": str(png), "at": 0, "until": cut, "xy": win[:2]})
    video.append({"src": spec["meme"], "in": m_in, "out": m_out, "at": cut, "until": dur, "box": win, "audio": "keep"})
    if layout == "frame":
        blk = igtext.render(spec["caption"], style, spec.get("mode", "plain_white"))
        y = max(0.12, (win[1] - 48 - blk.image.height) / H)  # caption band sits just above the window
        mode = spec.get("mode", "plain_white")
    else:
        y, mode = 0.14, spec.get("mode", "label_white")
    return {"canvas": [W, H], "fps": 30, "bg": spec.get("bg", "#111b1e"), "duration": round(dur, 4),
            "video": video, "images": images,
            "text": [{"text": spec["caption"], "style": style, "mode": mode, "y": round(y, 4)}]}


def make(spec: dict, out_dir: Path, draft: bool = True) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    tl = timeline(spec, out_dir)
    (out_dir / "switch_cut.json").write_text(json.dumps(tl, indent=1))
    out = out_dir / ("switch_cut.draft.mp4" if draft else "switch_cut.mp4")
    edl.render(tl, out, draft=draft)
    return (f"switch_cut: {tl['duration']} s, cut at {spec.get('cut', 2.2)} s, "
            f"{'your take' if spec.get('take') else 'placeholder card'} -> {Path(spec['meme']).name}\n-> {out}")
