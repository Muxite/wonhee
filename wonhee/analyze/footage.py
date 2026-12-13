"""Footage scan: one measured table for a whole tree of raw clips, before any model looks at it.

Why it exists: a footage reel starts from far more footage than it uses (dayinlife: 67 clips, 8.4 GB, two shoot days
for a 35-50 s cut). Picking well needs facts a model must not guess (docs/production/video-review.md): when each clip
really started, how long it runs, which way it is rotated, how bright, sharp and busy it is, and where it is dead.
This module measures those on the CPU and caches them per file, so a rescan after new footage lands only reads the
new clips.

Drive content folders sometimes hold more content folders (Muk, 2026-12-13), so the walk is recursive and every clip
records its folder relative to the root. Any `outputs/` folder, at any depth, is our own renders and is skipped.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
IMAGE = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
SKIP_DIRS = {"outputs", ".git", "__pycache__"}
SAMPLE_FPS = 2  # measurement rate: enough for dead spans and busy stretches, cheap on long walks
SCAN_VERSION = 2  # 2: exposure_swing


def walk(root: Path) -> list[Path]:
    """Every media file under root, nested folders included, outputs/ and hidden folders skipped, sorted."""
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).parts
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel[:-1]):
            continue
        if p.is_file() and p.suffix.lower() in VIDEO | IMAGE and not p.name.startswith("."):
            out.append(p)
    return out


def probe(p: Path) -> dict:
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                                   str(p)], capture_output=True, text=True, check=True).stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise ValueError(f"no video stream in {p}")
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if not rot and "rotate" in v.get("tags", {}):
        rot = -int(v["tags"]["rotate"])
    num, den = v.get("r_frame_rate", "0/1").split("/")
    dur = j["format"].get("duration")
    return {"duration": round(float(dur), 3) if dur else None, "fps": round(int(num) / int(den), 2) if int(den) else None,
            "w": v["width"], "h": v["height"], "rotation": rot,
            "portrait_shown": (v["height"] > v["width"]) != (abs(rot) % 180 == 90),
            "creation_utc": j["format"].get("tags", {}).get("creation_time"),
            "has_audio": any(s["codec_type"] == "audio" for s in j["streams"])}


def start_local(name: str, info: dict, tz: ZoneInfo) -> str | None:
    """When the clip started, local wall clock. Pixel names (PXL_YYYYMMDD_HHMMSS) are UTC; Samsung-style names
    (YYYYMMDD_HHMMSS) are local start time; otherwise creation_time (UTC, about the END of recording) minus the
    duration. None when nothing says."""
    m = re.search(r"PXL_(\d{8})_(\d{6})", name)
    if m:
        t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
        return t.astimezone(tz).isoformat()
    m = re.search(r"(?:^|[^\d])(\d{8})_(\d{6})", name)
    if m:
        return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=tz).isoformat()
    ct = info.get("creation_utc")
    if ct:
        t = dt.datetime.fromisoformat(ct.replace("Z", "+00:00"))
        return (t - dt.timedelta(seconds=info.get("duration") or 0)).astimezone(tz).isoformat()
    return None


def measure(p: Path, info: dict) -> dict:
    """Per half-second: mean luma (0-255), sharpness (variance of the Laplacian, higher = crisper) and change
    (mean absolute difference from the previous sample, 0-255: camera or subject motion). Then a summary and the
    dead spans (>= 3 s with almost no change), on a 9:16-ish small decode of what the viewer will see."""
    import cv2
    import numpy as np

    vw, vh = 180, 320
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vf",
                        f"fps={SAMPLE_FPS},scale={vw}:{vh}:force_original_aspect_ratio=increase,crop={vw}:{vh},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    n = len(r.stdout) // (vw * vh)
    if n == 0:
        return {"samples": 0}
    frames = np.frombuffer(r.stdout[: n * vw * vh], np.uint8).reshape(n, vh, vw)
    luma = frames.mean(axis=(1, 2))
    sharp = np.array([cv2.Laplacian(f, cv2.CV_64F).var() for f in frames])
    change = np.concatenate([[0.0], np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))])
    # camera exposure: the change most of the picture shares (median log ratio), slow drift removed; see cut.swing
    lg = np.log(frames.astype(np.float32) + 6.0)
    track = np.concatenate([[0.0], np.cumsum(np.median((lg[1:] - lg[:-1]).reshape(n - 1, -1), axis=1))])
    win = max(1, 4 * SAMPLE_FPS) | 1
    slow = np.convolve(np.pad(track, win // 2, mode="edge"), np.ones(win) / win, mode="valid")
    fast = track - slow
    ae = max((float(np.ptp(fast[i:i + 2 * SAMPLE_FPS])) for i in range(max(1, n - 2 * SAMPLE_FPS))), default=0.0)
    still = change < 1.5
    dead, run = [], 0
    for i, s in enumerate(list(still) + [False]):
        if s and i > 0:
            run += 1
        else:
            if run >= 3 * SAMPLE_FPS:
                dead.append([round((i - run) / SAMPLE_FPS, 1), round(i / SAMPLE_FPS, 1)])
            run = 0

    def q(a, k):
        return round(float(np.percentile(a, k)), 1)

    return {"samples": int(n), "luma": round(float(luma.mean()), 1), "luma_p10": q(luma, 10), "luma_p90": q(luma, 90),
            "sharp": round(float(np.median(sharp)), 1), "sharp_p10": q(sharp, 10),
            "change": round(float(change[1:].mean()) if n > 1 else 0.0, 2), "change_p90": q(change, 90),
            "dead": dead, "exposure_swing": round(ae, 3),
            "curve": {"luma": [round(float(x)) for x in luma], "sharp": [round(float(x)) for x in sharp],
                      "change": [round(float(x), 1) for x in change]}}


def flags(rec: dict) -> list[str]:
    """Plain warnings an editor should see before picking the clip. Thresholds are first guesses from the dayinlife
    footage and are meant to be tuned on evidence."""
    out = []
    m = rec.get("measure") or {}
    if m.get("luma") is not None and m["luma"] < 60:
        out.append("dark: needs lift and denoise (nlmeans)")
    if m.get("luma_p90") is not None and m["luma_p90"] > 225:
        out.append("bright highlights: may clip")
    if m.get("sharp") is not None and m["sharp"] < 40:
        out.append("soft: out of focus or motion blur")
    if m.get("change") is not None and m["change"] > 18:
        out.append("very busy: whip or heavy shake")
    if rec.get("duration") and rec["duration"] < 1.5:
        out.append("very short")
    if (m.get("exposure_swing") or 0) > 0.12:
        out.append("exposure pumps: steady it (wonhee cut steady)")
    if m.get("dead"):
        out.append(f"{len(m['dead'])} dead span(s)")
    return out


def scan(root: Path, cache: dict | None = None, tz: str = "America/Toronto", progress=print,
         measure_media: bool = True) -> dict:
    """Scan a footage tree. `cache` is a previous result: a file whose size and mtime are unchanged is not read
    again. Returns {"root", "tz", "version", "clips": {relpath: record}} with records sorted by start time."""
    zone = ZoneInfo(tz)
    old = (cache or {}).get("clips", {}) if (cache or {}).get("version") == SCAN_VERSION else {}
    clips = {}
    for p in walk(root):
        rel = str(p.relative_to(root))
        st = p.stat()
        prev = old.get(rel)
        if prev and prev.get("size") == st.st_size and prev.get("mtime") == int(st.st_mtime) and (
                prev.get("measure") or not measure_media or prev["kind"] == "image"):
            clips[rel] = prev
            continue
        kind = "video" if p.suffix.lower() in VIDEO else "image"
        rec = {"kind": kind, "folder": str(p.parent.relative_to(root)) if p.parent != root else "",
               "size": st.st_size, "mtime": int(st.st_mtime)}
        try:
            if kind == "video":
                rec.update(probe(p))
                if measure_media:
                    rec["measure"] = measure(p, rec)
            rec["start_local"] = start_local(p.name, rec, zone)
        except (subprocess.CalledProcessError, ValueError) as e:
            rec["error"] = str(e)[:200]
        rec["flags"] = flags(rec)
        clips[rel] = rec
        progress(f"{rel}: {rec.get('duration') or '-'}s {', '.join(rec['flags'])}")
    order = sorted(clips, key=lambda k: (clips[k].get("start_local") or "~", k))
    return {"root": str(root), "tz": tz, "version": SCAN_VERSION, "clips": {k: clips[k] for k in order}}


def table(result: dict) -> str:
    """The scan as a markdown table an agent or Muk can read: one row per clip, in shooting order."""
    rows = ["| clip | folder | start | dur s | rot | fps | luma | sharp | change | flags |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    folders = set()
    for rel, r in result["clips"].items():
        folders.add(r.get("folder", ""))
        m = r.get("measure") or {}
        start = (r.get("start_local") or "")[5:16].replace("T", " ")
        rows.append(f"| {Path(rel).name} | {r.get('folder') or '.'} | {start} | {r.get('duration') or ''} | "
                    f"{r.get('rotation', '')} | {r.get('fps') or ''} | {m.get('luma', '')} | {m.get('sharp', '')} | "
                    f"{m.get('change', '')} | {'; '.join(r.get('flags', []))} |")
    vids = [r for r in result["clips"].values() if r["kind"] == "video"]
    total = sum(r.get("duration") or 0 for r in vids)
    head = (f"{len(vids)} videos ({total / 60:.1f} min), {len(result['clips']) - len(vids)} images, "
            f"{len(folders)} folder(s): {', '.join(sorted(f or '.' for f in folders))}")
    return head + "\n\n" + "\n".join(rows)
