"""Per-frame ledger of a video at its native frame rate: every decoded frame is measured, none is sampled.

Why it exists (2026-12-13): `breakdown.py` steps at 12 fps. On the reference reels that missed 2-frame dips to black,
1-frame smear cuts and caption swaps under a white hold, all of which last under 0.2 s. This module decodes every
frame, asserts the count equals ffprobe's `nb_read_frames` (so a sparse run fails loudly instead of looking complete),
and then groups the raw per-frame numbers into events an editor would name:

- `cut`: a hard cut (histogram jump plus pixel jump) that is not part of a transition;
- `dip`: a fade to a colour and back, with frames up / held / down, the peak luma, the vignette at the peak and
  whether the picture changed underneath (`transitions`);
- `overlay`: a small region changed while the picture stood still (a caption or sticker appearing or swapping);
- `flash`, `zoom_step`, `fast_motion` (whip / smear), `dissolve_like`, `motion_shift`;
- cadence: duplicate-frame share per shot, so 30 fps content in a 60 fps file or 24 in 30 is named, not mistaken
  for stutter;
- reuse: the same footage shown again later (a reaction clip played three times), by matching normalised thumbnails.

CPU only (OpenCV, numpy), about 1-3 s of compute per second of 1080p video. Everything here is measured; nothing is
guessed. Pass 1 of `wonhee study` (the model watching the video) is the other half: it names what these are.
"""
from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

AW, AH = 270, 480          # analysis size for flow / diff (9:16; other aspects are squeezed, which flow tolerates)
SW = 540                   # sharpness measured at this width
TW, TH = 16, 28            # reuse thumbnail size
PIX_CHG = 20               # grey levels a pixel must move to count as changed (overlay detector)
GX, GY = 6, 12             # change grid (cells of 45x40 px at analysis size)
CELL_ON = 0.05             # a cell counts as changed when this share of its pixels changed
DUP_DIFF = 0.05            # mean abs diff under which a frame repeats the previous one
REUSE_ERR = 0.12           # thumbnail error under which two frames show the same footage (DeZOeh: 0.05 vs 0.25+)
REUSE_MIN = 8              # frames a reuse match must hold, at a steady offset
WHITE, BLACK = 200.0, 15.0 # mean luma a dip's peak must pass


class LedgerError(RuntimeError):
    pass


@dataclass
class Transition:
    kind: str              # dip_white | dip_black
    start: int             # first frame of the ramp up
    peak_start: int        # first held frame
    peak_end: int          # last held frame
    end: int               # last frame of the ramp down
    up: int
    hold: int
    down: int
    peak_luma: float
    vignette: float        # corner / centre luma at the peak (1 = flat; DeZOeh's white peak is about 0.58)
    linear: float          # worst deviation of the ramps from a straight line, as a share of the ramp's range
    scene_change: bool     # the picture after the dip is different footage from the picture before
    t: float = 0.0


@dataclass
class Reuse:
    start: int             # first frame of the later showing
    end: int
    source_start: int      # the matching frame of the first showing
    offset: int            # start - source_start
    err: float             # mean thumbnail error over the run
    kind: str              # reused_clip (moving footage) | same_setup (a near-static framing seen again)


@dataclass
class Ledger:
    video: str
    fps: float
    frames: int
    width: int
    height: int
    rows: list[dict]
    events: list[dict] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    shots: list[dict] = field(default_factory=list)
    reuse: list[Reuse] = field(default_factory=list)
    cells: np.ndarray | None = None    # (frames, GY*GX) float: mean abs change of each grid cell from the previous frame


def probe_frames(path: Path) -> tuple[int, float]:
    """(nb_read_frames, fps) from ffprobe, decoding the whole stream to count (the container's count can lie)."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames,r_frame_rate,avg_frame_rate", "-of", "json",
                        str(path)], capture_output=True, text=True)
    if p.returncode != 0:
        raise LedgerError(f"ffprobe failed on {path}: {p.stderr.strip()[-300:]}")
    s = json.loads(p.stdout)["streams"][0]
    rate = s.get("avg_frame_rate") or s["r_frame_rate"]
    n, d = rate.split("/")
    fps = float(n) / float(d) if float(d) else 0.0
    if not fps:
        n, d = s["r_frame_rate"].split("/")
        fps = float(n) / float(d)
    return int(s["nb_read_frames"]), fps


def _global_motion(g: np.ndarray, flow: np.ndarray) -> tuple[float, float, float, float]:
    """Similarity transform fitted to the dense flow on a grid: scale, rotation (deg), tx, ty (px, analysis size)."""
    import cv2
    h, w = g.shape
    ys, xs = np.mgrid[8:h - 8:12, 8:w - 8:12]
    src = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    dst = src + flow[ys.ravel(), xs.ravel()]
    m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if m is None:
        return 1.0, 0.0, 0.0, 0.0
    a, b = m[0, 0], m[1, 0]
    c = np.array([w / 2, h / 2])
    tc = m[:, :2] @ c + m[:, 2] - c
    return float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a))), float(tc[0]), float(tc[1])


def _thumb(g: np.ndarray) -> np.ndarray:
    import cv2
    t = cv2.resize(g, (TW, TH), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    sd = float(t.std())
    return (t - t.mean()) / (sd if sd > 4 else 4.0)   # flat frames (white, black) stay near zero, never blow up


def measure(path: str | Path, flow: bool = True) -> tuple[Ledger, np.ndarray]:
    """Decode and measure every frame. Returns the ledger (events not yet detected) and the reuse thumbnails."""
    import cv2
    path = Path(path)
    expected, fps = probe_frames(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise LedgerError(f"cannot open {path}")
    rows: list[dict] = []
    thumbs: list[np.ndarray] = []
    masks: dict[int, np.ndarray] = {}
    prev_g = prev_hist = prev_small = None
    W = H = 0
    yy, xx = np.mgrid[0:AH, 0:AW]
    r2 = ((xx - AW / 2) / (AW / 2)) ** 2 + ((yy - AH / 2) / (AH / 2)) ** 2
    centre, corner = r2 < 0.15, r2 > 1.3
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        H, W = bgr.shape[:2]
        small = cv2.resize(bgr, (AW, AH), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lum = g.astype(np.float32)
        sharp_src = cv2.cvtColor(cv2.resize(bgr, (SW, max(2, int(SW * H / W))), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        b, gch, r = (float(small[..., k].mean()) for k in range(3))
        row = {
            "frame": i, "t": round(i / fps, 4),
            "luma": round(float(lum.mean()), 2),
            "luma_p2": float(np.percentile(lum, 2)), "luma_p98": float(np.percentile(lum, 98)),
            "centre": round(float(lum[centre].mean()), 1), "corner": round(float(lum[corner].mean()), 1),
            "contrast": round(float(lum.std()), 2),
            "sat": round(float(hsv[..., 1].mean()), 2),
            "r": round(r, 1), "g": round(gch, 1), "b": round(b, 1), "warm": round(r - b, 2),
            "sharp": round(float(cv2.Laplacian(sharp_src, cv2.CV_64F).var()), 1),
            "diff": 0.0, "chg_area": 0.0, "chg_cells": 0, "chg_x0": "", "chg_x1": "", "chg_y0": "", "chg_y1": "",
            "hist_d": 0.0,
            "flow_mag": 0.0, "flow_p90": 0.0, "scale": 1.0, "rot": 0.0, "tx": 0.0, "ty": 0.0,
        }
        if prev_g is not None:
            d = np.abs(lum - prev_small)
            row["diff"] = round(float(d.mean()), 3)
            chg = d > PIX_CHG
            row["chg_area"] = round(float(chg.mean()), 5)
            cells = chg.reshape(GY, AH // GY, GX, AW // GX).mean(axis=(1, 3)) > CELL_ON
            row["chg_cells"] = int(cells.sum())
            masks[i] = d.reshape(GY, AH // GY, GX, AW // GX).mean(axis=(1, 3)).ravel()
            if cells.any():
                ys, xs = np.nonzero(cells.any(axis=1))[0], np.nonzero(cells.any(axis=0))[0]
                row["chg_y0"], row["chg_y1"] = round(ys[0] / GY, 3), round((ys[-1] + 1) / GY, 3)
                row["chg_x0"], row["chg_x1"] = round(xs[0] / GX, 3), round((xs[-1] + 1) / GX, 3)
            row["hist_d"] = round(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)), 4)
            if flow:
                f = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.hypot(f[..., 0], f[..., 1])
                row["flow_mag"] = round(float(mag.mean()), 3)
                row["flow_p90"] = round(float(np.percentile(mag, 90)), 3)
                s, rt, tx, ty = _global_motion(g, f)
                row.update(scale=round(s, 5), rot=round(rt, 3), tx=round(tx, 3), ty=round(ty, 3))
        rows.append(row)
        thumbs.append(_thumb(g))
        prev_g, prev_hist, prev_small = g, hist, lum
        i += 1
    cap.release()
    if len(rows) != expected:
        raise LedgerError(f"decoded {len(rows)} frames but ffprobe counted {expected}: refusing a sparse ledger")
    if not rows:
        raise LedgerError(f"{path}: no frames")
    cell_arr = np.zeros((len(rows), GX * GY), np.float32)
    for k, m in masks.items():
        cell_arr[k] = m
    return Ledger(str(path), fps, len(rows), W, H, rows, cells=cell_arr), np.stack(thumbs)


# ---- detectors ------------------------------------------------------------------------------------------------

def _col(rows: list[dict], k: str) -> np.ndarray:
    return np.array([float(r[k]) for r in rows])


def find_dips(rows: list[dict], fps: float, thumbs: np.ndarray | None = None) -> list[Transition]:
    """Fades to white or black and back. A peak is a run of frames past WHITE / BLACK; the ramps extend outwards while
    the luma keeps moving towards the peak (duplicate frames, as in 30-in-60 content, are allowed one at a time).
    Up / held / down frame counts are what an editor would type into a dip transition."""
    L, D = _col(rows, "luma"), _col(rows, "diff")
    n = len(L)
    out: list[Transition] = []
    for kind, ext in (("dip_white", L >= WHITE), ("dip_black", L <= BLACK)):
        sign = 1.0 if kind == "dip_white" else -1.0
        i = 0
        while i < n:
            if not ext[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and ext[j + 1]:
                j += 1
            pk = float(L[i:j + 1].max() if sign > 0 else L[i:j + 1].min())
            held = [k for k in range(i, j + 1) if abs(L[k] - pk) <= 2.5]
            p0, p1 = held[0], held[-1]

            def extend(start: int, step: int) -> int:
                a, dup_run = start, 0
                while 0 <= a + step < n:
                    nxt = a + step
                    toward = sign * (L[a] - L[nxt])          # > 0 while moving away from the peak
                    is_dup = D[max(a, nxt)] < DUP_DIFF
                    if toward >= 2.0:
                        a, dup_run = nxt, 0
                    elif is_dup and dup_run < 2:      # 30-in-60 content repeats a frame once or twice
                        a, dup_run = nxt, dup_run + 1
                    else:
                        break
                # a trailing duplicate is not part of the ramp
                while a != start and D[max(a, a - step)] < DUP_DIFF and abs(L[a] - L[a - step]) < 0.3:
                    a -= step
                return a

            a, b = extend(p0, -1), extend(p1, +1)
            # a and b are the last plain frames either side (opacity 0): the ramps are the frames strictly between,
            # which is what an editor types into a dip (round trip: a rendered Dip(6, 6, 6) measures 6 / 6 / 6)
            if a < p0:
                a += 1
            if b > p1:
                b -= 1
            up, down, hold = p0 - a, b - p1, p1 - p0 + 1
            depth = sign * (pk - min(L[a], L[b]) if sign > 0 else sign * (pk - max(L[a], L[b])))
            if (up >= 1 or down >= 1) and abs(depth) >= 40:
                lin = 0.0
                for s, e in ((a, p0), (p1, b)):
                    if e - s >= 2:
                        seg = L[s:e + 1]
                        line = np.linspace(seg[0], seg[-1], len(seg))
                        rng = max(abs(seg[-1] - seg[0]), 1.0)
                        lin = max(lin, float(np.abs(seg - line).max() / rng))
                pr = rows[p0]
                vig = round(float(pr["corner"]) / max(float(pr["centre"]), 1.0), 3) if sign > 0 else 1.0
                change = False
                if thumbs is not None and a > 0 and b < n - 1:
                    change = bool(np.abs(thumbs[a - 1] - thumbs[min(n - 1, b + 1)]).mean() > 0.4)   # same take, moved: ~0.25
                out.append(Transition(kind, a, p0, p1, b, up, hold, down, round(pk, 1), vig, round(lin, 3),
                                      change, round(a / fps, 3)))
            i = j + 1
    out.sort(key=lambda t: t.start)
    return out


def find_reuse(thumbs: np.ndarray, rows: list[dict], fps: float, cuts: list[int]) -> list[Reuse]:
    """Later frames that show the same footage as earlier ones: a run of at least REUSE_MIN frames whose thumbnails
    match frames at least a second earlier at a steady offset. Moving footage is `reused_clip`; a near-static framing
    seen again (talking-head jump cuts) is `same_setup`."""
    n = len(thumbs)
    flat = np.array([float(r["contrast"]) < 6 for r in rows])     # white / black frames match everything
    gap = max(1, int(round(fps)))
    best_j = np.full(n, -1)
    best_e = np.full(n, np.inf)
    for i in range(gap, n):
        if flat[i]:
            continue
        cand = thumbs[:i - gap + 1]
        e = np.abs(cand - thumbs[i]).mean(axis=1)
        e[flat[:i - gap + 1]] = np.inf
        j = int(np.argmin(e))
        best_j[i], best_e[i] = j, e[j]
    fm = _col(rows, "flow_mag")
    out: list[Reuse] = []
    i = 0
    while i < n:
        if best_e[i] >= REUSE_ERR:
            i += 1
            continue
        off = i - best_j[i]
        k = i
        while k + 1 < n and best_e[k + 1] < REUSE_ERR and abs((k + 1 - best_j[k + 1]) - off) <= 2:
            k += 1
        if k - i + 1 >= REUSE_MIN:
            moving = float(np.median(fm[i:k + 1])) > 0.4
            out.append(Reuse(i, k, int(best_j[i]), int(off), round(float(best_e[i:k + 1].mean()), 3),
                             "reused_clip" if moving else "same_setup"))
        i = k + 1
    return out


def _step(cells: np.ndarray | None, live: np.ndarray, i: int, span: int = 30) -> bool:
    """Frame i changed a few grid cells in one step: the change there is at least 3x what the nearest real frame on
    each side did to the same cells (repeated frames and whole-frame changes such as a fade ramp or a cut are
    skipped). A caption, sticker or photo appearing, swapping or clearing passes; moving footage, which keeps changing
    the same cells frame after frame, does not."""
    if cells is None:
        return False
    n = len(cells)
    here = cells[i] > PIX_CHG / 4
    if not here.any():
        return False
    e = float(cells[i][here].mean())
    wide = (cells > PIX_CHG / 4).sum(axis=1) > 0.6 * cells.shape[1]

    def side(rng) -> float:
        for j in rng:
            if live[j] and not wide[j]:
                return float(cells[j][here].mean())
        return 0.0

    return e >= 3 * max(side(range(i - 1, max(0, i - span), -1)), side(range(i + 1, min(n, i + span))), 0.5)


def detect(led: Ledger, thumbs: np.ndarray | None = None) -> Ledger:
    rows, fps = led.rows, led.fps
    n = len(rows)
    hd, df, lu = _col(rows, "hist_d"), _col(rows, "diff"), _col(rows, "luma")
    fm, sc, sh, fp = _col(rows, "flow_mag"), _col(rows, "scale"), _col(rows, "sharp"), _col(rows, "flow_p90")
    led.transitions = find_dips(rows, fps, thumbs)
    in_dip = np.zeros(n, bool)
    ramp = np.zeros(n, bool)          # the fading frames of a dip: everything changes there, so no overlay is read
    for t in led.transitions:
        in_dip[t.start:t.end + 2] = True       # + the first plain frame: its step from the last ramp frame is fade
        ramp[t.start:t.peak_start] = True
        ramp[t.peak_end + 1:t.end + 1] = True
    ev: list[dict] = []

    def add(i: int, kind: str, detail: str, **extra) -> None:
        ev.append({"frame": int(i), "t": round(i / fps, 3), "kind": kind, "detail": detail, **extra})

    win = max(3, int(fps // 4))
    live = df >= DUP_DIFF            # baselines skip repeated frames, or 30-in-60 content makes every step look sharp
    live[0] = False
    for i in range(1, n):
        lo, hi = max(1, i - 2 * win), min(n, i + 2 * win + 1)
        nb = [k for k in range(lo, hi) if k != i and live[k]]
        base = float(np.median(hd[nb])) if nb else 0.0
        dbase = float(np.median(df[nb])) if nb else 0.0
        if not live[i]:
            continue
        if not in_dip[i] and hd[i] > max(0.25, base * 3 + 0.08) and df[i] > max(6.0, 3 * dbase):
            add(i, "cut", f"hist_d={hd[i]:.3f} diff={df[i]:.1f}")
        elif not in_dip[i] and hd[i] < 0.25 and fp[i] > max(5.0, 4 * float(np.median(fp[nb])) if nb else 5.0) \
                and fp[i] > 3 * max(fp[i - 1], fp[i + 1] if i + 1 < n else 0.0):
            # jump cut: same setup (histogram barely moves) but the flow cannot follow the jump for one frame
            add(i, "jump_cut", f"flow_p90={fp[i]:.1f} hist_d={hd[i]:.3f}")
        elif not ramp[i] and (in_dip[i] or hd[i] < 0.15):
            # overlay: a few grid cells changed while the rest stood still (a caption, sticker or photo appearing,
            # swapping or clearing), also under a dip's hold
            r = rows[i]
            if 1 <= int(r["chg_cells"]) <= 0.4 * GX * GY and fm[i] < 1.5 and _step(led.cells, live, i):
                add(i, "overlay", f"cells={r['chg_cells']} x {r['chg_x0']}-{r['chg_x1']} y {r['chg_y0']}-{r['chg_y1']}")
        if 1 <= i < n - 1 and not in_dip[i] and lu[i] - max(lu[i - 1], lu[i + 1]) > 18:
            add(i, "flash", f"luma {lu[i-1]:.0f}->{lu[i]:.0f}->{lu[i+1]:.0f}")
        if abs(sc[i] - 1) > 0.025 and hd[i] < 0.25:
            add(i, "zoom_step", f"scale={sc[i]:.4f}")
        if fm[i] > 12:
            add(i, "fast_motion", f"flow={fm[i]:.1f} sharp={sh[i]:.0f}")
    for t in led.transitions:
        add(t.start, t.kind, f"up {t.up} / hold {t.hold} / down {t.down}, peak {t.peak_luma}, vignette {t.vignette}, "
                             f"{'new footage after' if t.scene_change else 'same footage after'}")
    cut_frames = {e["frame"] for e in ev if e["kind"] == "cut"}
    run = 0
    for i in range(1, n):
        if 0.08 < hd[i] < 0.25 and fm[i] < 4 and i not in cut_frames and not in_dip[i]:
            run += 1
        else:
            if run >= 4:
                add(i - run, "dissolve_like", f"{run} frames of steady histogram change")
            run = 0
    w = max(4, int(fps / 4))
    for i in range(w, n - w, w):
        a, b = fm[i - w:i].mean(), fm[i:i + w].mean()
        if min(a, b) > 0.3 and max(a, b) / min(a, b) > 2.5:
            add(i, "motion_shift", f"flow {a:.2f}->{b:.2f}")
    ev.sort(key=lambda e: (e["frame"], e["kind"]))
    led.events = ev

    # shots: split at hard cuts and at the peak of every dip that changes footage
    jumps = {e["frame"] for e in ev if e["kind"] == "jump_cut"}
    bounds = sorted({0, n} | cut_frames | jumps | {t.peak_start for t in led.transitions if t.scene_change})
    shots = []
    for a, b in zip(bounds, bounds[1:]):
        seg = rows[a:b]
        dup = df[a + 1:b] < DUP_DIFF
        moving = fm[a + 1:b][~dup] if (~dup).any() else np.zeros(1)
        dup_share = float(dup.mean()) if len(dup) else 0.0
        content_fps = round(led.fps * (1 - dup_share), 1) if float(np.median(moving)) > 0.3 else None
        shots.append({
            "shot": len(shots) + 1, "start_f": a, "end_f": b - 1, "frames": b - a,
            "start_t": round(a / fps, 3), "dur_s": round((b - a) / fps, 3),
            "luma": round(float(np.mean([x["luma"] for x in seg])), 1),
            "p2": round(float(np.mean([x["luma_p2"] for x in seg])), 1),
            "p98": round(float(np.mean([x["luma_p98"] for x in seg])), 1),
            "contrast": round(float(np.mean([x["contrast"] for x in seg])), 1),
            "sat": round(float(np.mean([x["sat"] for x in seg])), 1),
            "warm": round(float(np.mean([x["warm"] for x in seg])), 1),
            "flow": round(float(np.mean(fm[a + 1:b])) if b - a > 1 else 0.0, 2),
            "zoom_total": round(float(np.prod(sc[a + 1:b])) if b - a > 1 else 1.0, 3),
            "dup_share": round(dup_share, 2), "content_fps": content_fps,
        })
    led.shots = shots
    if thumbs is not None:
        led.reuse = find_reuse(thumbs, rows, fps, sorted(cut_frames))
        for r in led.reuse:
            add(r.start, r.kind, f"frames {r.start}-{r.end} repeat {r.source_start}-{r.source_start + r.end - r.start}"
                                 f" (err {r.err})")
        ev.sort(key=lambda e: (e["frame"], e["kind"]))
    return led


def build(path: str | Path) -> Ledger:
    led, thumbs = measure(path)
    return detect(led, thumbs)


# ---- output ---------------------------------------------------------------------------------------------------

def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def summary(led: Ledger) -> dict:
    durs = [s["dur_s"] for s in led.shots] or [0.0]
    kinds: dict[str, int] = {}
    for e in led.events:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    fpss = sorted({s["content_fps"] for s in led.shots if s["content_fps"]})
    return {"video": Path(led.video).name, "fps": round(led.fps, 3), "frames": led.frames,
            "size": f"{led.width}x{led.height}", "shots": len(led.shots),
            "mean_shot_s": round(float(np.mean(durs)), 3), "median_shot_s": round(float(np.median(durs)), 3),
            "transitions": len(led.transitions), "reuse": len(led.reuse), "content_fps": fpss, "events": kinds}


def ledger_md(led: Ledger) -> str:
    s = summary(led)
    out = [f"# Ledger: {s['video']}", "",
           f"{s['frames']} frames at {s['fps']} fps ({s['size']}), every frame measured. {s['shots']} shots, "
           f"median {s['median_shot_s']} s. Content frame rates seen: {s['content_fps'] or 'n/a (static)'}.", "",
           "## Transitions", ""]
    if led.transitions:
        out += ["| frames | kind | up / hold / down | peak | vignette | ramp off-line | footage |", "|---|---|---|---|---|---|---|"]
        out += [f"| {t.start}-{t.end} | {t.kind} | {t.up} / {t.hold} / {t.down} | {t.peak_luma} | {t.vignette} | "
                f"{t.linear} | {'new' if t.scene_change else 'same'} |" for t in led.transitions]
    else:
        out.append("none")
    out += ["", "## Reused footage", ""]
    out += [f"- frames {r.start}-{r.end} = frames {r.source_start}-{r.source_start + r.end - r.start} "
            f"({r.kind}, err {r.err})" for r in led.reuse] or ["none"]
    out += ["", "## Shots", "", "| # | frames | s | luma | contrast | warm | flow | zoom | content fps |",
            "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {x['shot']} | {x['start_f']}-{x['end_f']} | {x['dur_s']} | {x['luma']} | {x['contrast']} | {x['warm']} "
            f"| {x['flow']} | {x['zoom_total']} | {x['content_fps'] or ''} |" for x in led.shots]
    out += ["", "## Events (cuts, overlays, flashes, zooms, whips)", ""]
    out += [f"- f{e['frame']} ({e['t']} s) {e['kind']}: {e['detail']}" for e in led.events
            if e["kind"] not in ("dip_white", "dip_black", "reused_clip", "same_setup")]
    return "\n".join(out) + "\n"


def write(led: Ledger, out: str | Path) -> Path:
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    _csv(root / "frames.csv", led.rows)
    _csv(root / "events.csv", led.events)
    _csv(root / "shots.csv", led.shots)
    _csv(root / "transitions.csv", [asdict(t) for t in led.transitions])
    _csv(root / "reuse.csv", [asdict(r) for r in led.reuse])
    (root / "summary.json").write_text(json.dumps(summary(led), indent=1))
    (root / "LEDGER.md").write_text(ledger_md(led))
    return root
