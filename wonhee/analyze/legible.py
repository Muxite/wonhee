"""Can the caption be read against what is really behind it? A deterministic contrast check on rendered pixels.

Why (Muk, 2026-12-16): "be careful about captions like light colors on light backgrounds that become hard to read.
thats a relatively simple deterministic check". A caption's colour is chosen once; the footage under it changes every
frame (a white plate, a bright window, a dip to white). Checks on the spec or one still miss that.

How: compare the captioned render with the same render without captions (beats writes both). Where they differ is
the caption (fill and any stroke or backing). In that mask the fill is the cluster of pixels deepest inside the
glyphs; the "edge" is a thin ring just outside the fill, read from the captioned frame, so it holds the stroke or
backing when there is one and the footage when there is not. Legibility is the WCAG 2 contrast ratio between the
fill colour and that ring, taken at the ring's worst 10 % (a caption with half its letters on a white plate is
unreadable even if the average is fine). Thresholds: under 3.0 fails (below WCAG AA for large text), under 4.5 warns.
Numpy and OpenCV only, CPU."""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

FAIL, WARN = 3.0, 4.5
DIFF = 10          # max channel difference that counts as caption (frames from one render; videos: 24)
MIN_PIXELS = 400   # fewer caption pixels than this in a frame: no caption on it
RING = 3           # px around the fill that the eye reads the letter edge against


def rel_luminance(rgb: np.ndarray) -> np.ndarray:
    """WCAG 2 relative luminance of sRGB values 0-255 (any shape ending in 3)."""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def ratio(l1, l2):
    hi, lo = np.maximum(l1, l2), np.minimum(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


@dataclass
class FrameResult:
    t: float
    fill: tuple[int, int, int]
    edge: tuple[int, int, int]      # the ring colour at its worst
    ratio: float                    # fill vs the worst 10 % of the ring
    median_ratio: float
    stroke: bool                    # the caption carries its own outline or backing
    box: tuple[int, int, int, int]  # x, y, w, h of the caption pixels
    status: str


def _status(r: float) -> str:
    return "fail" if r < FAIL else "warn" if r < WARN else "pass"


def measure_frame(captioned: np.ndarray, clean: np.ndarray, t: float = 0.0, diff: int = None,
                  color: tuple[int, int, int] | None = None, cover: np.ndarray | None = None) -> FrameResult | None:
    """BGR frames of the same size. None when the frame carries no caption. `diff`: the per-channel change that
    counts as caption (default DIFF; raise it for two separately encoded videos). `color`: the caption's RGB fill
    when the renderer knows it; letters the same colour as the footage leave no difference, so only their outline
    shows, and without the hint that outline would be taken for the letters. `cover`: the caption layer's own
    coverage (alpha > 0) when the renderer has it, in place of the difference."""
    if cover is not None:
        mask = (np.asarray(cover) > 0).astype(np.uint8)
    else:
        d = np.abs(captioned.astype(np.int16) - clean.astype(np.int16)).max(axis=2)
        mask = (d > (DIFF if diff is None else diff)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if int(mask.sum()) < MIN_PIXELS:
        return None
    rgb = cv2.cvtColor(captioned, cv2.COLOR_BGR2RGB)
    m = mask > 0
    if color is not None:
        # the renderer named the fill: the letters are the pixels of that colour inside the caption. Letters the same
        # colour as the footage leave no difference, so take the region the outline encloses, not just the mask.
        region = mask.copy()
        if cover is None:
            region = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            flood = np.pad(1 - region, 1, constant_values=1)
            cv2.floodFill(flood, None, (0, 0), 0)
            region = region | flood[1:-1, 1:-1]
        fillm = (region > 0) & (np.abs(rgb.astype(np.int16) - np.array(color)).max(axis=2) < 48)
        fillm = cv2.morphologyEx(fillm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # the outline is what the caption changed, minus the letters; the filled holes (the inside of an "o") are
        # footage, and only count when they are the letters themselves
        surround = (m & (fillm == 0)).astype(np.uint8)
        two = cv2.erode(surround, np.ones((3, 3), np.uint8)).sum() > 0.25 * max(1, surround.sum()) and \
            surround.sum() > 0.05 * max(1, region.sum())
        if fillm.sum() < MIN_PIXELS // 4:
            # the named colour is not on screen as a letter: it vanished into the footage under the caption
            back = np.median(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)[m], axis=0)
            r0 = float(ratio(rel_luminance(np.array(color)), rel_luminance(back)))
            ys, xs = np.nonzero(mask)
            return FrameResult(round(t, 3), tuple(int(v) for v in color), tuple(int(v) for v in back), round(r0, 2),
                               round(r0, 2), False, (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1),
                                                     int(np.ptp(ys) + 1)), _status(r0))
        stroke = bool(two)
        mask = region
    else:
        # Two colours in the caption (fill + stroke or backing)? The one that touches the outside of the mask is
        # the surround; the other is the fill. One colour: it is all fill.
        px = rgb[m].astype(np.float32)
        border = (cv2.dilate(1 - mask, np.ones((3, 3), np.uint8)) > 0) & m
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, lab, cen = cv2.kmeans(px, 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        labels = np.full(mask.shape, -1, np.int32)
        labels[m] = lab
        share = np.bincount(lab, minlength=2) / len(lab)
        on_border = np.array([(border & (labels == k)).sum() / max(1, (labels == k).sum()) for k in (0, 1)])
        f = int(np.argmin(on_border))
        surround = (labels == 1 - f).astype(np.uint8)
        # a real stroke or backing is thick; the 1 px anti-aliased fringe of a plain caption is not
        thick = cv2.erode(surround, np.ones((3, 3), np.uint8)).sum() > 0.25 * max(1, surround.sum())
        two = np.abs(cen[0] - cen[1]).max() > 60 and share.min() > 0.05 and thick
        if two:
            fillm = (labels == f).astype(np.uint8)
            stroke = True
        else:
            depth = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            fillm = (depth >= max(1.0, np.quantile(depth[m], 0.5))).astype(np.uint8)
            stroke = False
        fillm = cv2.morphologyEx(fillm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if fillm.sum() < MIN_PIXELS // 4:
        return None
    inner = cv2.erode(fillm, np.ones((3, 3), np.uint8))
    fill = np.median(rgb[(inner if inner.sum() > 20 else fillm) > 0], axis=0)
    lf = rel_luminance(fill)
    # the ring 2..RING+2 px out from the fill: past the anti-aliased edge, onto the stroke, backing or footage
    # one-colour captions: the whole caption mask is letter, so the ring starts outside all of it
    near = cv2.dilate(fillm if two else mask, np.ones((3, 3), np.uint8))
    far = cv2.dilate(fillm, np.ones((2 * RING + 5, 2 * RING + 5), np.uint8))
    ring = (far > 0) & (near == 0)
    if two:
        # the letter is read against its own stroke or backing, not the footage past it; take the stroke's core, as
        # its soft outer edge (and the codec's smear of it) blends toward the footage and is not what the eye uses
        # The stroke is the caption's own colour; its pixels that blend toward the fill are anti-aliasing and codec
        # smear, not what the eye reads the letter against. Keep the half of the stroke that differs most from the
        # fill, then take the worst of that (a semi-transparent border over a white plate still shows up there).
        ring &= surround > 0
        if ring.sum() > 20:
            rc = ratio(lf, rel_luminance(rgb[ring]))
            keep = rc >= np.median(rc)
            ys_, xs_ = np.nonzero(ring)
            ring = np.zeros_like(ring)
            ring[ys_[keep], xs_[keep]] = True
    edge_px = rgb[ring]
    if not len(edge_px):
        return None
    r = ratio(lf, rel_luminance(edge_px))
    worst_i = np.argsort(r)[: max(1, len(r) // 10)]
    worst = float(np.mean(r[worst_i]))
    ys, xs = np.nonzero(mask)
    status = _status(worst)
    return FrameResult(round(t, 3), tuple(int(v) for v in fill), tuple(int(v) for v in edge_px[worst_i].mean(axis=0)),
                       round(worst, 2), round(float(np.median(r)), 2), stroke,
                       (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)), status)


def parse_color(c: str | None) -> tuple[int, int, int] | None:
    """An ffmpeg / PIL colour name or hex ("white", "#ffcc00", "yellow@0.9") as RGB; None if unreadable."""
    from PIL import ImageColor
    try:
        return ImageColor.getrgb(str(c).split("@")[0].replace("0x", "#"))[:3]
    except ValueError:
        return None


def fix_for(fr: FrameResult) -> str:
    light = rel_luminance(np.array(fr.fill)) > 0.4
    dark = "black" if light else "white"
    if fr.stroke:
        return (f"thicken the {dark} stroke (the edge reads {fr.ratio:.1f}:1) or add a {dark} backing box behind the "
                f"caption")
    return f"add a {dark} stroke of 4+ px or a {dark} backing box; or move the caption off the bright area"


def _frames(path: Path, w: int, h: int, fps: float):
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", f"fps={fps}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def _size(path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def _grab(path: Path, t: float, w: int, h: int) -> np.ndarray | None:
    b = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.4f}", "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(h, w, 3) if len(b) == w * h * 3 else None


def check_video(captioned: Path | str, clean: Path | str, fps: float = 4.0, times: list[float] = (),
                color: tuple[int, int, int] | None = None) -> dict:
    """Every 1/fps s of `captioned` against the same frame of `clean`, plus the frames at `times` (a 1-frame dip
    to white falls between samples, and it is where white captions vanish). Returns the verdict, the failing and
    warning frames (time, ratio, colours, box, fix) and counts."""
    captioned, clean = Path(captioned), Path(clean)
    w, h = _size(captioned)
    if (w, h) != _size(clean):
        raise ValueError(f"size differs: {captioned.name} {w}x{h} vs {clean.name} {_size(clean)}")
    rows: list[FrameResult] = []
    for i, (a, b) in enumerate(zip(_frames(captioned, w, h, fps), _frames(clean, w, h, fps))):
        r = measure_frame(a, b, i / fps, diff=24, color=color)
        if r:
            rows.append(r)
    for t in times:
        a, b = _grab(captioned, t, w, h), _grab(clean, t, w, h)
        if a is not None and b is not None and (r := measure_frame(a, b, t, diff=24, color=color)):
            rows.append(r)
    rows.sort(key=lambda r: r.t)
    return report(rows)


def report(rows: list[FrameResult]) -> dict:
    """Verdict over measured frames: fail if any frame fails, warn if any warns."""
    bad = [r for r in rows if r.status != "pass"]
    verdict = "fail" if any(r.status == "fail" for r in rows) else "warn" if bad else "pass"
    return {"verdict": verdict, "frames_with_caption": len(rows), "worst": asdict(min(rows, key=lambda r: r.ratio))
            if rows else None, "flagged": [{**asdict(r), "fix": fix_for(r)} for r in bad]}


def summary(res: dict) -> str:
    if not res["frames_with_caption"]:
        return "caption contrast: no caption found (captioned and clean renders are the same)"
    w = res["worst"]
    head = (f"caption contrast: {res['verdict'].upper()}, worst {w['ratio']}:1 at {w['t']:.2f} s "
            f"(fill {w['fill']} on {w['edge']}; fail < {FAIL}, warn < {WARN}), "
            f"{len(res['flagged'])} of {res['frames_with_caption']} captioned samples flagged")
    lines = [head]
    # one line per run of flagged samples
    runs: list[list[dict]] = []
    for f in res["flagged"]:
        if runs and f["t"] - runs[-1][-1]["t"] <= 0.3:
            runs[-1].append(f)
        else:
            runs.append([f])
    for run in runs[:8]:
        worst = min(run, key=lambda f: f["ratio"])
        lines.append(f"  {run[0]['t']:.2f}-{run[-1]['t']:.2f} s {worst['status']} {worst['ratio']}:1: {worst['fix']}")
    return "\n".join(lines)
