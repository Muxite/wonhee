"""Multi-device session ingest: which file is which device, which take it belongs to, and how busy each screen is.

Why it exists: for the "day X of making Y" series Muk drops raw files from up to four devices flat into one day
folder (docs/production/dayx.md). Names like voice.m4a, ipad-2.mov say it all; when they don't, the device is
guessed from what the file is (no picture = the voice mic; a screen recording has whole regions that never change
between frames, a camera has sensor noise everywhere; 4:3-ish or portrait screens are the iPad, 16:9 screens the
laptop) and the guess is written into session.json for Muk to correct. His corrections survive re-ingest.

Takes: a `-N` name suffix is the take (voice-2 + face-2 = take 2). A guessed file joins the take whose voice track
it syncs to best. Activity (frame-difference motion per half second, plus faces on the face cam) is measured once
per file and cached, for the angle picker. Plain files and ffmpeg; no DB.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROLES = ("voice", "face", "ipad", "laptop")
AUDIO = {".wav", ".m4a", ".mp3", ".aac", ".flac", ".ogg", ".opus"}
VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
OUT_PREFIX = "dayx_"  # every file the pipeline writes into the folder starts with this, so ingest skips them
NAME = re.compile(r"^(voice|mic|audio|ipad|face|cam|webcam|laptop|screen|mac)(?:[\s_-]*(\d+))?\b", re.I)
ALIASES = {"mic": "voice", "audio": "voice", "cam": "face", "webcam": "face", "screen": "laptop", "mac": "laptop"}
RETAKE = re.compile(r"^retake[\s_-]*(\d+)", re.I)
ACT_FPS = 2.0


def probe(p: Path) -> dict:
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                                   str(p)], capture_output=True, text=True, check=True).stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video" and s.get("disposition", {}).get(
        "attached_pic", 0) == 0), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    dur = j["format"].get("duration")
    out = {"duration": round(float(dur), 3) if dur else None, "has_audio": a is not None, "has_video": v is not None}
    if v is not None:
        rot = 0
        for sd in v.get("side_data_list", []):
            if "rotation" in sd:
                rot = int(sd["rotation"])
        if not rot and "rotate" in v.get("tags", {}):
            rot = -int(v["tags"]["rotate"])
        w, h = v["width"], v["height"]
        if abs(rot) % 180 == 90:
            w, h = h, w
        num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").split("/")
        fps = round(int(num) / int(den), 3) if int(den) and int(num) else None
        out.update(w=w, h=h, rotation=rot, fps=fps)
    return out


def _gray_frames(p: Path, at: list[float], w: int = 160) -> list[np.ndarray]:
    """Small grey frames at the given times (one ffmpeg seek each; rotation applied as the player would)."""
    frames = []
    for t in at:
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1",
                            "-vf", f"scale={w}:-2,format=gray", "-f", "rawvideo", "-"], capture_output=True)
        if r.returncode or not r.stdout:
            continue
        n = len(r.stdout)
        h = n // w
        frames.append(np.frombuffer(r.stdout[: h * w], np.uint8).reshape(h, w).astype(np.int16))
    return frames


def screenlike(p: Path, dur: float) -> float:
    """Share of pixels that do not change at all between frames 0.5 s apart, averaged over a few points in the
    clip. Screen recordings sit far above 0.5 (UI is pixel-identical frame to frame); cameras near 0."""
    pts = [dur * f for f in (0.2, 0.4, 0.6, 0.8)] if dur and dur > 2 else [0.0]
    vals = []
    for t in pts:
        fr = _gray_frames(p, [t, t + 0.5])
        if len(fr) == 2 and fr[0].shape == fr[1].shape:
            vals.append(float((np.abs(fr[0] - fr[1]) <= 1).mean()))
    return round(float(np.mean(vals)), 3) if vals else 0.0


def guess_role(info: dict, still: float | None) -> tuple[str, str]:
    """(role, why) from what the file is, for files whose names don't say."""
    if not info.get("has_video"):
        return "voice", "audio only"
    ar = info["w"] / info["h"]
    if still is not None and still >= 0.45:
        if ar >= 1.5:
            return "laptop", f"screen-like ({still:.0%} still pixels), {info['w']}x{info['h']} wide"
        return "ipad", f"screen-like ({still:.0%} still pixels), {info['w']}x{info['h']} (4:3 or portrait)"
    return "face", f"camera-like ({(still or 0):.0%} still pixels), {info['w']}x{info['h']}"


def from_name(name: str) -> tuple[str | None, int | None, int | None]:
    """(role, take, retake) a file name says. 'retake-2-face.mp4' is a recording for retake 2 on the face cam."""
    stem = Path(name).stem
    retake = None
    m = RETAKE.match(stem)
    if m:
        retake = int(m.group(1))
        stem = stem[m.end():].lstrip(" _-")
    m = NAME.match(stem)
    if not m:
        return None, None, retake
    role = ALIASES.get(m.group(1).lower(), m.group(1).lower())
    return role, int(m.group(2)) if m.group(2) else None, retake


# a studio-rig session folder also holds the board render: a lane for `dayx rig`, never a recording device
RIG_FILES = {"board.mp4"}


def media_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith((".", OUT_PREFIX))
                  and p.name not in RIG_FILES and p.suffix.lower() in AUDIO | VIDEO)


def parse_folder(folder: Path) -> dict:
    """Series and day from the folder layout <root>/making-<y>/day-<NN>/ (None when the names don't follow it)."""
    m = re.match(r"day[\s_-]*(\d+)", folder.name, re.I)
    s = re.match(r"making[\s_-]+(.+)", folder.parent.name, re.I)
    return {"day": int(m.group(1)) if m else None,
            "making": s.group(1).replace("-", " ").replace("_", " ") if s else None}


def ingest(folder: Path, old: dict | None = None, progress=lambda m: None) -> dict:
    """The session manifest: one entry per raw file, its role, take, probe and how sure we are. An entry Muk edited
    (or any entry of a file that has not changed: same size and mtime) is kept as it was."""
    old_by = {f["file"]: f for f in (old or {}).get("files", [])}
    files = []
    for p in media_files(folder):
        st = p.stat()
        sig = [st.st_size, int(st.st_mtime)]
        prev = old_by.get(p.name)
        if prev and prev.get("sig") == sig:
            files.append(prev)
            continue
        progress(f"probe {p.name}")
        info = probe(p)
        role, take, retake = from_name(p.name)
        entry = {"file": p.name, "sig": sig, **info, "take": take or 1, "retake": retake}
        if role:
            entry.update(role=role, guessed=False, why="file name")
            entry["take_from"] = "name" if take else "default"
        else:
            still = screenlike(p, info.get("duration") or 0) if info.get("has_video") else None
            role, why = guess_role(info, still)
            entry.update(role=role, guessed=True, why=why, still=still, take_from="sync")
        if prev and prev.get("fixed"):
            entry.update({k: prev[k] for k in ("role", "take", "retake", "fixed") if k in prev})
        files.append(entry)
    meta = parse_folder(folder)
    for k in ("making", "day"):  # the folder name wins; a value typed into the manifest fills in when it says nothing
        if meta[k] is None and (old or {}).get(k):
            meta[k] = old[k]
    return {"version": 1, "folder": str(folder), **meta, "files": files}


def takes(session: dict) -> dict[str, dict[str, dict]]:
    """{take key: {role: entry}}. A take key is the take number, or 'r<N>' for a retake recording."""
    out: dict[str, dict[str, dict]] = {}
    for f in session["files"]:
        key = f"r{f['retake']}" if f.get("retake") else str(f.get("take", 1))
        out.setdefault(key, {})
        role = f["role"]
        k = role
        n = 2
        while k in out[key]:  # a second face cam etc. keeps its own slot
            k = f"{role}{n}"
            n += 1
        out[key][k] = f
    return out


# ---------------------------------------------------------------- activity

def activity(p: Path, models_dir: Path | None = None, faces: bool = False) -> dict:
    """Per half second: motion (mean absolute grey difference to the previous sample, 0-255) and, for the face
    cam, whether a face of a real size is in frame and how bright it is. One decode at 2 fps, 160 px wide."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(p), "-vf",
                        f"fps={ACT_FPS},scale=160:-2,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"activity: ffmpeg failed on {p}: {r.stderr.decode()[-300:]}")
    info = probe(p)
    w = 160
    h = int(round(info["h"] * 160 / info["w"] / 2) * 2) if info.get("w") else 90
    n = len(r.stdout) // (w * h)
    arr = np.frombuffer(r.stdout[: n * w * h], np.uint8).reshape(n, h, w).astype(np.int16)
    motion = [0.0] + [round(float(np.abs(arr[i] - arr[i - 1]).mean()), 2) for i in range(1, n)]
    luma = [round(float(a.mean()), 1) for a in arr]
    out = {"fps": ACT_FPS, "motion": motion, "luma": luma, "face": None}
    if faces and models_dir is not None and (models_dir / "face_detection_yunet_2023mar.onnx").is_file():
        out["face"] = face_track(p, models_dir, n)
    return out


def face_track(p: Path, models_dir: Path, n: int) -> list[int | None]:
    """Faces per half second on the face cam (YuNet from wonhee.edit.vfx, CPU). Every other sample is measured and
    held, which is plenty to know whether Muk is in frame."""
    from wonhee.edit.vfx import faces

    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(p), "-vf", "fps=1,scale=480:-2,format=rgb24",
                        "-f", "rawvideo", "-"], capture_output=True)
    info = probe(p)
    w = 480
    h = int(round(info["h"] * 480 / info["w"] / 2) * 2)
    m = len(r.stdout) // (w * h * 3)
    frames = np.frombuffer(r.stdout[: m * w * h * 3], np.uint8).reshape(m, h, w, 3)
    per_s = [faces(f, models_dir) for f in frames]
    return [per_s[min(i // 2, m - 1)] if m else None for i in range(n)]


def span_stats(act: dict | None, t0: float, t1: float) -> dict:
    """Mean motion, luma and face share over device seconds t0..t1 (None where unmeasured)."""
    if not act:
        return {"motion": None, "luma": None, "face": None}
    fps = act["fps"]
    a, b = max(0, int(t0 * fps)), max(int(t0 * fps) + 1, int(np.ceil(t1 * fps)))
    mo = act["motion"][a:b]
    lu = act["luma"][a:b]
    fc = [f for f in (act.get("face") or [])[a:b] if f is not None]
    return {"motion": round(float(np.mean(mo)), 2) if mo else None,
            "luma": round(float(np.mean(lu)), 1) if lu else None,
            "face": round(sum(1 for f in fc if f) / len(fc), 2) if fc else None}
