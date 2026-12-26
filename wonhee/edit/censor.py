"""Cover a moving target so a take stays usable without showing what is on screen or who is in frame.

Why (AUT-501, filed from Claude's own ask what to build next, 2026-12-26): a desk clip was thrown out because
chats were visible on screen; PM day-in-the-life footage carries company slides and other people's faces. The
fx technique (`blur_follow`, `wonhee/fx/techniques.py`) reads a box/face/prompt target per frame from here and
paints over it with blur, pixelate or a solid plate.

Fail-safe is the whole point: a censor that is unsure where the target is must cover more of the frame, never
less, and say so. `pad_box` always grows the box; a caller passes a bigger `frac` for a low-confidence frame
instead of shrinking the box or dropping it. No model here: plane tracking (`wonhee.fx.track2d`) and face
detection (`wonhee.analyze.faces`) do the finding, these functions only turn a target into (box, confidence)
per frame and (box, style) into covered pixels. Pure numpy/OpenCV, CPU only.
"""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[float, float, float, float]   # x0, y0, x1, y1 in source px


def pad_box(box: Box, w: int, h: int, frac: float) -> Box:
    """`box` grown by `frac` x its own width/height on every side, clipped to the frame. `frac` is never negative
    here: a censor grows its cover, it does not shrink it."""
    x0, y0, x1, y1 = box
    bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
    dx, dy = bw * max(0.0, frac), bh * max(0.0, frac)
    return (max(0.0, x0 - dx), max(0.0, y0 - dy), min(float(w), x1 + dx), min(float(h), y1 + dy))


def apply_cover(frame: np.ndarray, box: Box, style: str = "blur", strength: float = 1.0) -> np.ndarray:
    """Paint `box` (source px, clipped to the frame) over on a copy of `frame`. Hard-edged, full opacity: a
    feathered edge would leave a readable rim of the thing underneath, which fails the whole point of a censor.

    blur       two Gaussian passes, kernel sized to the box's short side (one pass alone still shows the shape of
               high-contrast text at a small box size)
    pixelate   downsample to blocks sized to the box, then nearest-neighbour back up
    solid      flat fill in the box's own mean colour (reads as a plate, not a hard sticker, but still opaque)
    """
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return frame
    out = frame.copy()
    roi = out[y0:y1, x0:x1]
    bw, bh = x1 - x0, y1 - y0
    if style == "solid":
        out[y0:y1, x0:x1] = roi.reshape(-1, roi.shape[-1]).mean(axis=0).astype(roi.dtype)
        return out
    if style == "pixelate":
        # 0.12x still let tesseract read the planted text back (measured, AUT-501 done-when #2); 0.4x does not
        block = max(4, round(min(bw, bh) * 0.4 * max(0.1, strength)))
        small = cv2.resize(roi, (max(1, bw // block), max(1, bh // block)), interpolation=cv2.INTER_LINEAR)
        cov = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)
    elif style == "blur":
        # Downsample-blur-upsample, not a huge-kernel GaussianBlur: a real 1050x600 private-screen box with a
        # kernel sized to its own side (the first version here) took a GaussianBlur O(pixels x kernel) from
        # milliseconds to minutes once the box was that big (measured on pm-dayinthelife footage, AUT-501). This
        # way the cost is O(pixels) however big the box is. div=8 already erased the planted synthetic text from
        # the OCR check (done-when #2); on a real screen (pm-dayinthelife footage, naturally soft with camera
        # focus elsewhere) div=8 defeated the OCR too but still left a human-readable letter shape, so the
        # default is 16: no longer legible by eye on that clip, and tesseract still reads nothing.
        div = max(1, round(16 * max(0.1, strength)))
        sw, sh = max(2, bw // div), max(2, bh // div)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 1.0)
        cov = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f"style must be blur, pixelate or solid, not {style!r}")
    out[y0:y1, x0:x1] = cov
    return out


# ------------------------------------------------------------------------------------------------ box / plane target

def plane_cover(frames: list[np.ndarray], box_xywh: tuple[float, float, float, float], *, w: int, h: int,
                start: int = 0, pad: float = 0.18, low_conf_pad: float = 1.8
                ) -> list[tuple[Box, float]]:
    """A moving, turning panel: the box's corners tracked as a plane (`wonhee.fx.track2d.track_plane`), the cover
    being the axis-aligned bounding rect of the tracked quad (bounding the rotated panel, never the bare quad,
    so a readable corner cannot peek out between the cover and a turn). `frames` are already at tracking
    resolution; `w`/`h` is that same resolution. Padded more (`low_conf_pad` x `pad`) on a frame where the plane
    tracker could not re-acquire and fell back to point tracking: that frame is the one most likely to be wrong,
    so it gets the bigger cover. Returns one (box, confidence) per frame; confidence is 1.0 locked, 0.5 fallback."""
    from wonhee.fx.track2d import track_plane

    x, y, bw, bh = box_xywh
    quad0 = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
    locked: list[bool] = []
    quads = track_plane(frames, quad0, start=start, conf_out=locked)
    out = []
    for q, ok in zip(quads, locked):
        qq = np.float32(q)
        box = (float(qq[:, 0].min()), float(qq[:, 1].min()), float(qq[:, 0].max()), float(qq[:, 1].max()))
        frac = pad if ok else pad * low_conf_pad
        out.append((pad_box(box, w, h, frac), 1.0 if ok else 0.5))
    return out


# ------------------------------------------------------------------------------------------------ face target

def face_cover(per_frame_boxes: list[list[tuple[int, int, int, int]]], *, mode: str, w: int, h: int,
              scale: tuple[float, float] = (1.0, 1.0), pad: float = 0.12, hold_pad: float = 1.6
              ) -> list[list[tuple[Box, float]]]:
    """`per_frame_boxes` (one list of raw face boxes per frame, from `wonhee.analyze.faces.track_all`) turned into
    the boxes to cover. `mode`: "largest" (only the biggest face), "all-but:largest" (every face except the
    single biggest, re-ranked every frame so a face that grows past another is still the one left bare), or
    "all". A frame with no detection holds the last known set, padded further (`hold_pad` x `pad`, confidence
    0.4): a momentary miss covers more, not nothing. Before any detection at all, an empty frame covers nothing
    (nothing to fail safe toward yet) and is left for the caller to flag."""
    if mode not in ("largest", "all-but:largest", "all"):
        raise ValueError(f"faces mode must be largest, all-but:largest or all, not {mode!r}")
    sx, sy = scale
    out: list[list[tuple[Box, float]]] = []
    last: list[Box] | None = None
    for boxes in per_frame_boxes:
        scaled = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in boxes]
        if scaled:
            ranked = sorted(scaled, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            if mode == "largest":
                picked = ranked[:1]
            elif mode == "all-but:largest":
                picked = ranked[1:]
            else:
                picked = ranked
            sel = [(pad_box(b, w, h, pad), 1.0) for b in picked]
            last = [s[0] for s in sel]
        elif last is not None:
            sel = [(pad_box(b, w, h, pad * hold_pad), 0.4) for b in last]
        else:
            sel = []
        out.append(sel)
    return out
