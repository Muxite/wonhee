"""Track a subject through a clip: one prompt on the first frame, a mask and a box on every frame.

Grounding-DINO finds the subject from words on frame 0 (or you pass a box), then SAM 2.1's video model carries
that mask forward with its memory bank. Same weights as edit/mask.py (Apache-2.0, already in the HF cache), so
nothing new to download. What it's for: text behind a person, a grade or blur on the subject only, a sticker
that follows a hand, and the tracked keep-windows over private screens that were hand-built for the wake-up reel.

Memory. Frames stream through one at a time from an ffmpeg pipe at `max_side` (SAM works at 1024 anyway), so a
60 s 1080x1920 clip never sits in RAM as a whole; only SAM's small per-frame state does. Masks are upscaled
back to the source size and written as a grey video (white = subject) next to `track.json` (box per frame).
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wonhee.edit.mask import DINO_ID, SAM_ID, boxes_for  # noqa: F401 - SAM_ID: same weights, image and video
from wonhee.resources import capped, cuda_fits

NEED_MB = 2500  # SAM 2.1 base+ video in bf16 with its memory bank at 1024 px (measured ~1.9 GB peak)


@dataclass
class TrackResult:
    mask_video: Path
    track_json: Path
    frames: int
    device: str
    lost: int  # frames where the subject vanished (empty mask)


def _probe(src: Path) -> tuple[int, int, float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "json", str(src)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den or 1)


def _frames(src: Path, w: int, h: int, start: float, dur: float | None):
    """Yield RGB frames at (w, h), one at a time, straight from ffmpeg (autorotate applied)."""
    cmd = ["ffmpeg", "-v", "error", *(["-ss", f"{start:.3f}"] if start else []), "-i", str(src),
           *(["-t", f"{dur:.3f}"] if dur else []), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(capped(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()  # writable: torch.from_numpy needs it
    finally:
        p.stdout.close()
        p.wait()


def _models(device: str):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    from wonhee.edit.mask import _pretrained
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = _pretrained(Sam2VideoModel, SAM_ID).to(device, dtype=dtype).eval()
    return torch, model, _pretrained(Sam2VideoProcessor, SAM_ID), dtype


def track(src: Path, out_dir: Path, *, prompt: str | None = None, box: list[float] | None = None,
          start: float = 0.0, dur: float | None = None, max_side: int = 1024, threshold: float = 0.0,
          progress=None) -> TrackResult:
    """Mask and box of `prompt` (or the `box`, source pixels xyxy, on the first frame) for every frame."""
    if not prompt and not box:
        raise ValueError("track needs a prompt (what to follow, e.g. 'person') or a first-frame box")
    _, _, fps = _probe(src)
    from wonhee.edit.cut import _decoded_size
    W, H = _decoded_size(src)  # after autorotation: phone clips store portrait as rotated landscape
    k = min(1.0, max_side / max(W, H))
    w, h = max(2, int(W * k) // 2 * 2), max(2, int(H * k) // 2 * 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if cuda_fits(NEED_MB) else "cpu"  # a full GPU makes it slow, not dead
    torch, model, proc, dtype = _models(device)

    mask_path, json_path = out_dir / "mask.mp4", out_dir / "track.json"
    enc = subprocess.Popen(capped(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                                   "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-crf", "12",
                                   "-pix_fmt", "yuv420p", str(mask_path)]), stdin=subprocess.PIPE)
    session = proc.init_video_session(inference_device=device, dtype=dtype)
    rows, lost = [], 0
    try:
        with torch.inference_mode():
            for i, rgb in enumerate(_frames(src, w, h, start, dur)):
                inputs = proc(images=rgb, device=device, return_tensors="pt")
                if i == 0:
                    if box is None:
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        found = boxes_for(bgr, prompt)
                        if not found:
                            raise ValueError(f"no {prompt!r} found on the first frame; pass a box instead")
                        b = found[0][0]
                        from wonhee.edit.mask import _release
                        _release()  # DINO + the image SAM are done: free their VRAM before the video run grows
                    else:
                        b = [v * k for v in box]
                    proc.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=1,
                                                         input_boxes=[[b]], original_size=inputs.original_sizes[0])
                out = model(inference_session=session, frame=inputs.pixel_values[0].to(dtype))
                m = proc.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes,
                                            binarize=False)[0]
                prob = torch.sigmoid(m[0, 0].float()).cpu().numpy() if m.dtype != torch.bool else m[0, 0].float().cpu().numpy()
                big = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
                on = big > 0.5 + threshold
                if on.any():
                    ys, xs = np.nonzero(on)
                    rows.append({"f": i, "t": round(start + i / fps, 3),
                                 "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                 "area": round(float(on.mean()), 4)})
                else:
                    lost += 1
                    rows.append({"f": i, "t": round(start + i / fps, 3), "box": None, "area": 0.0})
                enc.stdin.write((np.clip(big, 0, 1) * 255).astype(np.uint8).tobytes())
                if progress and i % 30 == 0:
                    progress(f"track: frame {i}")
    finally:
        enc.stdin.close()
        enc.wait()
        del session, model
        if device == "cuda":
            torch.cuda.empty_cache()
    json_path.write_text(json.dumps({"src": str(src), "prompt": prompt, "fps": fps, "size": [W, H],
                                     "device": device, "frames": rows}, indent=0))
    return TrackResult(mask_path, json_path, len(rows), device, lost)
