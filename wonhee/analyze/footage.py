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


# --- the b-roll index: what is in every raw clip on Drive, so nobody has to watch it again (Muk, 2026-12-23) ---
#
# Keyed by the file's md5, which Drive lists without a download: duplicates collapse, and a moved or renamed file keeps
# its description. Three tiers, cheapest first (docs/production/footage.md › The b-roll index):
#   0  list Drive, drop what is not our raw footage, probe
#   1  keyframes at ~1 fps on the CPU: motion, light, the few frames that differ most, the motion peaks
#   2  someone looks at one contact sheet per few clips and writes `desc`; closer looks only at a peak

INDEX_VERSION = 1
# (glob on the Drive path, why it is not b-roll). First match wins; matched case-insensitively.
NOT_BROLL = [
    ("*/outputs/*", "our render"), ("broll/*", "this index"), ("content/*", "our render"),
    ("series/*", "our render"), ("stage/*", "our render"), ("ready-to-post/*", "our render"),
    ("recolor/*", "our render"), ("slop/*", "our render"), ("dayinlife-fx/*", "our render"),
    ("broll working/trndsttr_*", "our render"), ("instagram/1st-time-taco-bell/t*", "our render"),
    ("linkedin/*", "animation export"), ("posts/gamedev/*", "game export"), ("posts/step*", "game export"),
    ("vid_*", "someone else's reel"), ("ref/*", "someone else's reel"), ("broll working/ref_*", "someone else's reel"),
    ("wakeup-christmas/*", "someone else's reel"),
    ("instagram/pretending to work/*", "screen recording of someone else's reel"),
]
PRIVACY = ("clear", "check", "no")  # check: fix or ask first (the note says what); no: never show
PEAK_MIN, PEAK_RATIO = 12.0, 2.5  # a motion peak: mean abs diff over 12/255 and over 2.5x the clip's own median
SAME_FRAME = 9.0  # mean abs diff of 24x24 colour thumbs under this = the same picture, not worth a second look
_WEIGHT = {"tags": 3.0, "summary": 2.0, "moments": 1.5, "use": 1.0, "path": 1.0}


def why_not_broll(path: str) -> str | None:
    from fnmatch import fnmatch
    return next((why for pat, why in NOT_BROLL if fnmatch(path.lower(), pat)), None)


def merge_listing(index: dict | None, listing: list[dict]) -> dict:
    """The index brought up to date with `rclone lsjson -R --hash`. New files get a bare record, moved files keep
    everything they had, files gone from Drive stay but are marked `gone` (their description may still be wanted)."""
    old = (index or {}).get("clips", {})
    clips: dict[str, dict] = {}
    skipped = []
    for f in sorted(listing, key=lambda f: f["Path"]):
        if Path(f["Path"]).suffix.lower() not in VIDEO:
            continue
        if why := why_not_broll(f["Path"]):
            skipped.append({"path": f["Path"], "why": why})
            continue
        key = f.get("Hashes", {}).get("md5")
        if not key:  # Drive hashes a file when its upload ends
            skipped.append({"path": f["Path"], "why": "still uploading"})
            continue
        if key not in clips:
            clips[key] = {**old.get(key, {}), "files": [], "size": f["Size"]}
            clips[key].pop("gone", None)
        clips[key]["files"].append({"path": f["Path"], "id": f["ID"]})
    for key, r in old.items():
        if key not in clips and not all(why_not_broll(f["path"]) for f in r["files"]):  # a new rule drops it for good
            clips[key] = {**r, "gone": True}
    return {"version": INDEX_VERSION, "clips": clips, "skipped": skipped}


def picks(thumbs, motion: list[float], cap: int) -> list[int]:
    """Seconds worth looking at: a third of the budget to the biggest motion peaks, the rest to the frames that
    differ most from those already chosen, stopping early when nothing new is left."""
    import numpy as np
    n = len(thumbs)
    flat = np.asarray(thumbs, np.float32).reshape(n, -1)
    chosen = [min(n - 1, n // 10)]
    for i in peaks(motion)[: max(1, cap // 3)]:
        if i not in chosen:
            chosen.append(i)
    while len(chosen) < min(cap, n):
        d = np.min([np.abs(flat - flat[c]).mean(1) for c in chosen], axis=0)
        j = int(d.argmax())
        if d[j] < SAME_FRAME and len(chosen) >= min(3, n):
            break
        if j in chosen:
            break
        chosen.append(j)
    return sorted(chosen)


def peaks(motion: list[float], gap: int = 3) -> list[int]:
    """Samples where the picture jumps, biggest first, at least `gap` samples apart."""
    import statistics
    if len(motion) < 3:
        return []
    floor = max(PEAK_MIN, PEAK_RATIO * statistics.median(motion[1:]))
    out: list[int] = []
    for i in sorted(range(1, len(motion)), key=lambda i: -motion[i]):
        if motion[i] < floor:
            break
        if all(abs(i - j) >= gap for j in out):
            out.append(i)
    return out


def look(p: Path, info: dict, frames_dir: Path) -> dict:
    """Tier 1 for one clip: keyframes at 1 fps (every frame at 2 fps under 10 s, where keyframes are too few), the
    chosen frames saved as t<ms>.jpg. Returns the measurements for the index."""
    import shutil
    import tempfile

    import cv2
    import numpy as np

    from wonhee.procenv import clean_env
    dur = info["duration"] or 0
    fps, skip = (2, []) if dur < 10 else (1, ["-skip_frame", "nokey"])
    with tempfile.TemporaryDirectory(prefix="wonhee-broll-") as tmp:
        subprocess.run(["ffmpeg", "-v", "error", *skip, "-i", str(p), "-an", "-vf",
                        f"fps={fps},scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)'", "-q:v", "3",
                        f"{tmp}/%05d.jpg"], check=True, env=clean_env())
        files = sorted(Path(tmp).glob("*.jpg"))
        if not files:
            raise ValueError(f"no frames decoded from {p}")
        ims = [cv2.imread(str(f)) for f in files]
        thumbs = [cv2.resize(cv2.GaussianBlur(i, (9, 9), 0), (24, 24), interpolation=cv2.INTER_AREA) for i in ims]
        a = np.asarray(thumbs, np.float32)
        motion = [0.0] + [round(float(x), 1) for x in np.abs(np.diff(a, axis=0)).mean(axis=(1, 2, 3))]
        cap = 4 if dur <= 8 else 6 if dur <= 30 else 9 if dur <= 120 else 14
        chosen = picks(thumbs, motion, cap)
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True)
        for i in chosen:
            shutil.copyfile(files[i], frames_dir / f"t{round(i * 1000 / fps):07d}.jpg")
    return {"scanned": len(ims), "luma": round(float(a.mean())), "motion": round(float(np.median(motion[1:] or [0])), 1),
            "peaks": [round(i / fps, 1) for i in peaks(motion)[:8]], "looked_at": len(chosen)}


def broll_scan(index: dict, raw: Path, frames: Path, tz: str = "America/Toronto", progress=print) -> list[str]:
    """Tier 0/1 for every clip that has a local copy under `raw` (same relative path as on Drive) and no measurements
    yet. Returns the keys scanned; one bad file is recorded and does not stop the rest."""
    done = []
    for key, r in index["clips"].items():
        if r.get("look") or r.get("gone"):
            continue
        p = next((raw / f["path"] for f in r["files"] if (raw / f["path"]).is_file()), None)
        if p is None:
            continue
        try:
            info = probe(p)
            rot = abs(info["rotation"]) % 180 == 90
            r.update(duration=info["duration"], fps=info["fps"], w=info["h"] if rot else info["w"],
                     h=info["w"] if rot else info["h"], audio=info["has_audio"],
                     start_local=start_local(p.name, info, ZoneInfo(tz)))
            r["look"] = look(p, info, frames / key)
            r.pop("error", None)
        except (subprocess.CalledProcessError, ValueError) as e:
            r["error"] = str(e)[:200]
        done.append(key)
        progress(f"{p.name}: {r.get('error') or str(r['duration']) + ' s, ' + str(r['look']['looked_at']) + ' frames'}")
    return done


def contact_sheets(index: dict, frames: Path, out: Path, keys: list[str] | None = None, cell: int = 200,
                   cols: int = 8, page_h: int = 1700) -> list[Path]:
    """Pages of labelled strips, several clips to a page: what the describer looks at. The label is the first 8 of the
    key, so a description can be written straight off the page."""
    import cv2
    import numpy as np
    rows = []
    for key in keys if keys is not None else [k for k, r in index["clips"].items() if r.get("look") and not r.get("desc")]:
        r = index["clips"][key]
        fs = sorted((frames / key).glob("t*.jpg"))
        for start in range(0, len(fs), cols):
            ims = []
            for f in fs[start:start + cols]:
                im = cv2.imread(str(f))
                k = min(cell / im.shape[1], cell * 16 / 9 / im.shape[0])
                im = cv2.resize(im, (max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k))), interpolation=cv2.INTER_AREA)
                t = f"{int(f.stem[1:]) / 1000:.1f}s"
                cv2.rectangle(im, (0, 0), (70, 20), (0, 0, 0), -1)
                cv2.putText(im, t, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                ims.append(im)
            h = max(i.shape[0] for i in ims) + 26
            strip = np.zeros((h, cell * cols, 3), np.uint8)
            label = f"{key[:8]}  {r['files'][0]['path']}  {r['duration']:.0f}s" + ("  (cont.)" if start else "")
            cv2.putText(strip, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
            for i, im in enumerate(ims):
                strip[26:26 + im.shape[0], i * cell:i * cell + im.shape[1]] = im
            rows.append(strip)
    out.mkdir(parents=True, exist_ok=True)
    pages: list[list] = []
    for s in rows:
        if not pages or sum(x.shape[0] for x in pages[-1]) + s.shape[0] > page_h:
            pages.append([])
        pages[-1].append(s)
    paths = []
    for i, page in enumerate(pages):
        paths.append(out / f"p{i:02d}.jpg")
        cv2.imwrite(str(paths[-1]), np.vstack(page), [cv2.IMWRITE_JPEG_QUALITY, 84])
    return paths


def describe(index: dict, notes: dict[str, dict]) -> list[str]:
    """Merge written descriptions ({key or its first 8+ characters: desc}) into the index. Everything is checked first,
    so a bad note changes nothing. Returns the keys written."""
    found = {}
    for short, d in notes.items():
        hits = [k for k in index["clips"] if k.startswith(short)]
        if len(short) < 8 or len(hits) != 1:
            raise ValueError(f"{short}: {len(hits)} clips match (use 8 or more characters of the key)")
        r = index["clips"][hits[0]]
        if missing := [f for f in ("summary", "theme", "tags", "privacy") if not d.get(f)]:
            raise ValueError(f"{short}: missing {', '.join(missing)}")
        if d["privacy"] not in PRIVACY:
            raise ValueError(f"{short}: privacy is one of {', '.join(PRIVACY)}, not {d['privacy']!r}")
        for m in d.get("moments", []):
            if not 0 <= m["in"] < m["out"] <= (r.get("duration") or 0) + 0.5:
                raise ValueError(f"{short}: moment {m['in']}-{m['out']} is outside the {r.get('duration')} s clip")
        found[hits[0]] = d
    for k, d in found.items():
        index["clips"][k]["desc"] = d
    return list(found)


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        for end in ("ing", "es", "s"):
            if w.endswith(end) and len(w) - len(end) >= 3:
                w = w[: -len(end)]
                break
        out.append(w)
    return out


def find(index: dict, query: str, k: int = 10, clear_only: bool = False) -> list[tuple[float, str, dict | None]]:
    """(score, key, best moment) for described clips, best first. Plain word match over the description, rare words
    counting more; clips matching more of the query's words come first. No model, no GPU."""
    import math
    docs = {}
    for key, r in index["clips"].items():
        d = r.get("desc")
        if not d or r.get("gone") or d["privacy"] == "no" or (clear_only and d["privacy"] != "clear"):
            continue
        docs[key] = {"tags": set(_words(" ".join([*d["tags"], d["theme"]]))), "summary": set(_words(d["summary"])),
                     "moments": set(_words(" ".join(m["what"] for m in d.get("moments", [])))),
                     "use": set(_words(d.get("use", ""))), "path": set(_words(r["files"][0]["path"]))}
    want = set(_words(query))
    idf = {w: math.log(1 + len(docs) / (1 + sum(any(w in f for f in x.values()) for x in docs.values()))) for w in want}
    out = []
    for key, fields in docs.items():
        hit = {w: max((_WEIGHT[f] for f, ws in fields.items() if w in ws), default=0) for w in want}
        if not any(hit.values()):
            continue
        ms = index["clips"][key]["desc"].get("moments", [])
        best = max(ms, key=lambda m: len(want & set(_words(m["what"]))), default=None)
        out.append((round(sum(hit[w] * idf[w] for w in want) * sum(map(bool, hit.values())) / len(want), 2), key, best))
    return sorted(out, key=lambda x: (-x[0], x[1]))[:k]


def used_in(projects: Path) -> dict[str, list[str]]:
    """{clip file name: ["project v14 (last cut)", ...]} from every edit.json / *_beats.json under data/projects."""
    out: dict[str, dict[str, int]] = {}
    last: dict[str, int] = {}
    for f in [*projects.glob("*/work/**/edit*.json"), *projects.glob("*/work/**/*_beats.json")]:
        proj = f.relative_to(projects).parts[0]
        vs = re.findall(r"v(\d+)|edit(\d+)", str(f.relative_to(projects / proj)))
        v = max((int(a or b) for a, b in vs), default=1)
        last[proj] = max(last.get(proj, 0), v)
        for name in {Path(s).name for s in re.findall(r'"(?:src|clip)"\s*:\s*"([^"]+)"', f.read_text(errors="replace"))}:
            d = out.setdefault(name, {})
            d[proj] = max(d.get(proj, 0), v)
    return {n: [f"{p} v{v}" + (" (last cut)" if v == last[p] else "") for p, v in sorted(d.items())] for n, d in out.items()}


def _clock(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def index_md(index: dict, note: str = "") -> str:
    """INDEX.md: described clips grouped by theme, each linked to its file on Drive."""
    clips = {k: r for k, r in index["clips"].items() if not r.get("gone")}
    ok = {k: r for k, r in clips.items() if r.get("desc")}
    todo = [r for r in clips.values() if not r.get("desc")]
    mins = sum(r.get("duration") or 0 for r in ok.values()) / 60
    n = {p: sum(r["desc"]["privacy"] == p for r in ok.values()) for p in PRIVACY}
    lines = ["# B-roll index", "", f"{len(ok)} raw clips, {mins:.0f} minutes, described once so nobody has to watch them "
             f"again. Privacy: {n['clear']} clear, {n['check']} need a check or a crop, {n['no']} must not be shown.", ""]
    lines += [note, ""] if note else []
    lines += ["Search from a terminal: `wonhee shots find \"train window night\"`. `index.json` and `index.csv` hold "
              "everything below plus the measurements. `thumbs/` has one strip per clip, named by the clip's key. Written "
              "from about one frame in ten: moment times are good to about a second, small logos can be missed, and "
              "sound was not transcribed, so check the exact shot before it goes into an edit.", ""]
    themes: dict[str, list[str]] = {}
    for k, r in ok.items():
        themes.setdefault(r["desc"]["theme"], []).append(k)
    lines += ["| theme | clips | minutes |", "|---|---|---|"]
    for t in sorted(themes):
        lines.append(f"| {t} | {len(themes[t])} | {sum(ok[k].get('duration') or 0 for k in themes[t]) / 60:.1f} |")
    for t in sorted(themes):
        lines += ["", f"## {t}", ""]
        for k in sorted(themes[t], key=lambda k: (ok[k].get("start_local") or "~", ok[k]["files"][0]["path"])):
            r, d = ok[k], ok[k]["desc"]
            f = r["files"][0]
            shape = "portrait" if r["h"] > r["w"] else "landscape" if r["w"] > r["h"] else "square"
            lines.append(f"- **[{Path(f['path']).name}](https://drive.google.com/file/d/{f['id']}/view)** `{k[:8]}` · "
                         f"{r['duration']:.0f} s · {shape} {r['w']}x{r['h']} @{r['fps']:.0f} · {str(Path(f['path']).parent)}/")
            lines.append(f"  {d['summary']}")
            for m in d.get("moments", []):
                lines.append(f"  - {_clock(m['in'])} to {_clock(m['out'])}: {m['what']}")
            extra = [f"tags: {', '.join(d['tags'])}"]
            if d["privacy"] != "clear" or d.get("privacy_note"):
                extra.append(f"**privacy: {d['privacy']}** {d.get('privacy_note', '')}".rstrip())
            extra += [f"{lab}: {d[f]}" for f, lab in (("speed", "speed-up"), ("sound", "sound"), ("use", "good for")) if d.get(f)]
            if r.get("used"):
                extra.append("used in: " + ", ".join(r["used"]))
            if len(r["files"]) > 1:
                extra.append(f"{len(r['files'])} copies on Drive")
            lines.append("  " + " · ".join(extra))
    if todo:
        lines += ["", "## Not described yet", ""] + [f"- {r['files'][0]['path']}" + (f" ({r['error']})" if r.get("error") else "")
                                                     for r in todo]
    why: dict[str, list[str]] = {}
    for s in index.get("skipped", []):
        why.setdefault(s["why"], []).append(s["path"])
    lines += ["", "## Not b-roll", ""] + [f"- {w}: {len(ps)} files" + (": " + ", ".join(ps) if w == "still uploading" else "")
                                          for w, ps in sorted(why.items())]
    return "\n".join(lines) + "\n"


def index_csv(index: dict) -> str:
    import csv
    import io
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["key", "path", "drive_id", "start", "seconds", "w", "h", "fps", "theme", "summary", "tags", "moments",
                "privacy", "privacy_note", "speed", "sound", "use", "used_in"])
    for k, r in index["clips"].items():
        if (d := r.get("desc")) and not r.get("gone"):
            w.writerow([k, r["files"][0]["path"], r["files"][0]["id"], r.get("start_local"), r["duration"], r["w"], r["h"],
                        r["fps"], d["theme"], d["summary"], "; ".join(d["tags"]),
                        "; ".join(f"{m['in']}-{m['out']} {m['what']}" for m in d.get("moments", [])), d["privacy"],
                        d.get("privacy_note", ""), d.get("speed", ""), d.get("sound", ""), d.get("use", ""),
                        "; ".join(r.get("used", []))])
    return b.getvalue()
