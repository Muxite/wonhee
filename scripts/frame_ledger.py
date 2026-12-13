"""Per-frame ledger of a reel at its native frame rate: every frame, no sampling.

Usage: python scripts/frame_ledger.py VIDEO OUT_DIR

Writes OUT_DIR/frames.csv (one row per decoded frame), OUT_DIR/events.csv
(hard cuts and flagged soft events) and OUT_DIR/shots.csv. The frame count in
frames.csv must equal ffprobe's nb_read_frames; the script asserts it, so a run
that silently skipped frames fails instead of producing a sparse ledger.

Needs opencv-python-headless, numpy (not wonhee dependencies yet: run from a scratch venv with python -I).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

AW, AH = 270, 480  # analysis size for flow / diff (9:16)
SW = 540  # sharpness measured at this width


def probe_frames(path: Path) -> tuple[int, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return int(s["nb_read_frames"]), float(n) / float(d)


def global_motion(prev_g: np.ndarray, g: np.ndarray, flow: np.ndarray) -> tuple[float, float, float, float]:
    """Similarity transform fitted to the dense flow on a grid: scale, rot(deg), tx, ty (px at analysis size)."""
    h, w = g.shape
    ys, xs = np.mgrid[8:h - 8:12, 8:w - 8:12]
    src = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    f = flow[ys.ravel(), xs.ravel()]
    dst = src + f
    m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if m is None:
        return 1.0, 0.0, 0.0, 0.0
    a, b = m[0, 0], m[1, 0]
    scale = float(np.hypot(a, b))
    rot = float(np.degrees(np.arctan2(b, a)))
    # translation of the frame centre
    c = np.array([w / 2, h / 2])
    tc = m[:, :2] @ c + m[:, 2] - c
    return scale, rot, float(tc[0]), float(tc[1])


def main(video: str, out_dir: str) -> None:
    path, out = Path(video), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    expected, fps = probe_frames(path)
    cap = cv2.VideoCapture(str(path))
    rows = []
    prev_g = prev_hist = prev_small = None
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        H, W = bgr.shape[:2]
        small = cv2.resize(bgr, (AW, AH), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lum_small = g.astype(np.float32)
        sharp_img = cv2.resize(luma, (SW, int(SW * H / W)), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        b, gch, r = (small[..., k].astype(np.float32).mean() for k in range(3))
        row = {
            "frame": i, "t": round(i / fps, 4),
            "luma": round(float(lum_small.mean()), 2),
            "luma_p2": float(np.percentile(lum_small, 2)), "luma_p98": float(np.percentile(lum_small, 98)),
            "contrast": round(float(lum_small.std()), 2),
            "sat": round(float(hsv[..., 1].mean()), 2),
            "r": round(r, 1), "g": round(gch, 1), "b": round(b, 1),
            "warm": round(r - b, 2),
            "sharp": round(float(cv2.Laplacian(sharp_img, cv2.CV_64F).var()), 1),
            "diff": 0.0, "hist_d": 0.0, "flow_mag": 0.0, "flow_p90": 0.0,
            "scale": 1.0, "rot": 0.0, "tx": 0.0, "ty": 0.0,
        }
        if prev_g is not None:
            row["diff"] = round(float(np.abs(lum_small - prev_small).mean()), 3)
            row["hist_d"] = round(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)), 4)
            flow = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            row["flow_mag"] = round(float(mag.mean()), 3)
            row["flow_p90"] = round(float(np.percentile(mag, 90)), 3)
            s, rt, tx, ty = global_motion(prev_g, g, flow)
            row.update(scale=round(s, 5), rot=round(rt, 3), tx=round(tx, 3), ty=round(ty, 3))
        rows.append(row)
        prev_g, prev_hist, prev_small = g, hist, lum_small
        i += 1
    cap.release()
    assert len(rows) == expected, f"decoded {len(rows)} frames, ffprobe counted {expected}"

    with open(out / "frames.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    events = detect(rows, fps)
    with open(out / "events.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["frame", "t", "kind", "detail"])
        wr.writeheader()
        wr.writerows(events)

    cuts = [0] + [e["frame"] for e in events if e["kind"] == "cut"] + [len(rows)]
    shots = []
    for a, b_ in zip(cuts, cuts[1:]):
        seg = rows[a:b_]
        shots.append({
            "shot": len(shots) + 1, "start_f": a, "end_f": b_ - 1, "frames": b_ - a,
            "start_t": round(a / fps, 3), "dur_s": round((b_ - a) / fps, 3),
            "luma": round(np.mean([x["luma"] for x in seg]), 1),
            "p2": round(np.mean([x["luma_p2"] for x in seg]), 1),
            "p98": round(np.mean([x["luma_p98"] for x in seg]), 1),
            "sat": round(np.mean([x["sat"] for x in seg]), 1),
            "warm": round(np.mean([x["warm"] for x in seg]), 1),
            "rgb": "%d/%d/%d" % tuple(round(np.mean([x[k] for x in seg])) for k in "rgb"),
            "flow": round(np.mean([x["flow_mag"] for x in seg[1:]] or [0]), 2),
            "zoom_total": round(float(np.prod([x["scale"] for x in seg[1:]] or [1])), 3),
        })
    with open(out / "shots.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(shots[0]))
        wr.writeheader()
        wr.writerows(shots)
    durs = [s["dur_s"] for s in shots]
    print(json.dumps({"video": path.name, "fps": fps, "frames": len(rows), "shots": len(shots),
                      "mean_shot_s": round(float(np.mean(durs)), 3),
                      "median_shot_s": round(float(np.median(durs)), 3),
                      "events": {k: sum(e["kind"] == k for e in events) for k in {e["kind"] for e in events}}}))


def detect(rows: list[dict], fps: float) -> list[dict]:
    n = len(rows)
    hd = np.array([r["hist_d"] for r in rows])
    df = np.array([r["diff"] for r in rows])
    lu = np.array([r["luma"] for r in rows])
    fm = np.array([r["flow_mag"] for r in rows])
    sc = np.array([r["scale"] for r in rows])
    sh = np.array([r["sharp"] for r in rows])
    ev = []

    def add(i, kind, detail):
        ev.append({"frame": int(i), "t": round(i / fps, 3), "kind": kind, "detail": detail})

    win = max(3, int(fps // 4))
    for i in range(1, n):
        lo, hi = max(1, i - win), min(n, i + win + 1)
        neigh = np.r_[hd[lo:i], hd[i + 1:hi]]
        base = float(np.median(neigh)) if len(neigh) else 0.0
        # hard cut: histogram jump well above local level, plus a pixel jump
        if hd[i] > max(0.25, base * 3 + 0.08) and df[i] > max(6.0, 3 * float(np.median(np.r_[df[lo:i], df[i + 1:hi]]))):
            add(i, "cut", f"hist_d={hd[i]:.3f} diff={df[i]:.1f} base={base:.3f}")
        # flash: luma spikes up vs both neighbours by a lot
        if 1 <= i < n - 1 and lu[i] - max(lu[i - 1], lu[i + 1]) > 18:
            add(i, "flash", f"luma {lu[i-1]:.0f}->{lu[i]:.0f}->{lu[i+1]:.0f}")
        if lu[i] > 225:
            add(i, "white_frame", f"luma={lu[i]:.0f}")
        if lu[i] < 12:
            add(i, "black_frame", f"luma={lu[i]:.0f}")
        # zoom punch: per-frame scale change > 2.5%
        if abs(sc[i] - 1) > 0.025 and hd[i] < 0.25:
            add(i, "zoom_step", f"scale={sc[i]:.4f}")
        # whip / heavy motion with blur
        if fm[i] > 12:
            add(i, "fast_motion", f"flow={fm[i]:.1f} sharp={sh[i]:.0f}")
    # dissolves: >=4 consecutive frames of moderate hist change without a hard cut
    run = 0
    cut_frames = {e["frame"] for e in ev if e["kind"] == "cut"}
    for i in range(1, n):
        if 0.08 < hd[i] < 0.25 and fm[i] < 4 and i not in cut_frames:
            run += 1
        else:
            if run >= 4:
                add(i - run, "dissolve_like", f"{run} frames of steady hist change")
            run = 0
    # speed ramps: flow magnitude shift between adjacent 0.25 s windows by >2.5x
    w = max(4, int(fps / 4))
    for i in range(w, n - w, w):
        a, b = fm[i - w:i].mean(), fm[i:i + w].mean()
        if min(a, b) > 0.3 and max(a, b) / min(a, b) > 2.5:
            add(i, "motion_shift", f"flow {a:.2f}->{b:.2f}")
    ev.sort(key=lambda e: (e["frame"], e["kind"]))
    return ev


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
