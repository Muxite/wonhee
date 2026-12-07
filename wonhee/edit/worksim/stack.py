"""Stack a worksim top video into the POV reel layout of the posted ER reel (GOLDEN G1): top video, a black band for
the caption Muk types in Instagram, his sped-up webcam face below, keystrokes plus a continuous typing bed, mastered
loud. Defaults are G1's numbers (data/golden/G1-er-diagram/timeline.json); the `make timeline` renderer that built
G1 lives on the redesign branch (DESIGN drift D26), this keeps the POV family buildable from main."""
from __future__ import annotations

import re
import subprocess
import textwrap
import tempfile
from pathlib import Path

FACE = "data/plane/lastday/WIN_20261107_23_35_47_Pro.mp4"
BED = "data/lastday-project/out/lastday_v3_typing.wav"
# G1 used (405, 0, 1150, 800): about 1.35x on his face, centred right, so in a reel the like/share/repost rail
# (x > 920 below y ~760) sat on it. Muk, 2026-12-07: "why they kept my face so zoomed in and didn't mirror it so that
# I'm not blocked by the like share repost buttons". Same take and speed as G1; a wider crop (about 20% less zoom),
# mirrored, puts his face at ~40% of the width, clear of the rail. h=960 stops above the sweater crest and its text,
# which would read backwards once mirrored.
FACE_CROP = (194, 0, 1394, 960)


def stack(top: str, out: str, keys: str | None = None, secs: float = 14.0, top_h: int = 1000, band_h: int = 176,
          face: str = FACE, face_in: float = 0.3, face_speed: float = 4.45, face_crop=FACE_CROP,
          bed: str | None = BED, bed_in: float = 4.0, keys_db: float = -10, bed_db: float = -5,
          lufs: float = -3.5, caption: str | None = None, face_flip: bool = True) -> str:
    """face_crop is (x, y, w, h) in the source frame (before the mirror), not (x1, y1, x2, y2).
    face_flip: mirror the face so it sits left of Instagram's like/share column. On by default (see FACE_CROP).
    caption: burn a preliminary caption into the band (the preview variant); None = blank (Muk types it in IG)."""
    face_h = 1920 - top_h - band_h
    cw, ch = face_crop[2], face_crop[3]
    inputs = ["-i", top, "-ss", str(face_in), "-i", face]
    fc = [f"[0:v]scale=1080:{top_h}:force_original_aspect_ratio=increase,crop=1080:{top_h},setsar=1[t]",
          f"[1:v]setpts=PTS/{face_speed},crop={cw}:{ch}:{face_crop[0]}:{face_crop[1]}{',hflip' if face_flip else ''},"
          f"scale=1080:{face_h}:force_original_aspect_ratio=increase,crop=1080:{face_h},setsar=1[f]",
          f"color=black:s=1080x{band_h}:r=30:d={secs}[b]", "[t][b][f]vstack=3,fps=30,format=yuv420p[v0]"]
    vout = "[v0]"
    if caption:
        txt = caption.replace("\\", "").replace("'", "\u2019").replace(":", "\\:")
        # wrap long captions by width (44 px bold is ~24 px/char): one unwrapped line ran off both frame edges
        lines = [w for ln in txt.split("\n") for w in (textwrap.wrap(ln, 38) or [""])]
        draws = ",".join(f"drawtext=fontfile=/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf:text='{ln}':"
                         f"fontcolor=white:fontsize=44:x=(w-text_w)/2:y={top_h + band_h // 2 - 26 * len(lines) + 52 * i}"
                         for i, ln in enumerate(lines))
        fc.append(f"[v0]{draws}[v1]"); vout = "[v1]"
    audio = _master(keys, bed, bed_in, keys_db, bed_db, lufs, secs)
    if audio:
        inputs += ["-i", audio]
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(fc), "-map", vout,
           *(["-map", "2:a"] if audio else []), "-t", str(secs), "-c:v", "libx264", "-crf", "18", "-preset", "medium",
           "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    return f"stacked {out} (top {top_h}, band {band_h}, face {face_h}, {'caption burned' if caption else 'blank'})"


def _lufs(path: str) -> float:
    r = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)[-1])


def _master(keys, bed, bed_in, keys_db, bed_db, lufs, secs) -> str | None:
    """Two passes: mix and compress (keystrokes are all transients), measure, then exact gain into a limiter at
    -1.5 dBFS. One-pass loudnorm stalls near -13 LUFS on this material and overshoots the peak."""
    srcs = [(keys, 0.0, keys_db), (bed, bed_in, bed_db)]
    srcs = [x for x in srcs if x[0]]
    if not srcs:
        return None
    d = Path(tempfile.mkdtemp(prefix="worksim-audio-"))
    ins, fc = [], []
    for i, (src, ss, db) in enumerate(srcs):
        ins += ["-ss", str(ss), "-i", src]; fc.append(f"[{i}:a]aresample=48000,volume={db}dB[a{i}]")
    fc.append("".join(f"[a{i}]" for i in range(len(srcs))) + f"amix=inputs={len(srcs)}:normalize=0,"
              "acompressor=threshold=-24dB:ratio=6:attack=2:release=60:makeup=6[m]")
    mix = d / "mix.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(fc), "-map", "[m]",
                    "-t", str(secs), str(mix)], check=True)
    out = d / "master.wav"
    for _ in range(2):   # the limiter eats some gain; a second pass corrects it. 4x oversampled so it catches true peaks
        gain = lufs - _lufs(str(mix if not out.exists() else out)) + (0 if not out.exists() else 0)
        src = mix if not out.exists() else out
        tmp = d / "t.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af",
                        f"aresample=192000,volume={gain:.2f}dB,alimiter=limit=0.6:attack=1:release=40:level=false,"
                        "aresample=48000", str(tmp)],
                       check=True)
        tmp.replace(out)
    return str(out)


def face_strip(out: str, secs: float, top_h: int = 1000, band_h: int = 176, face: str = FACE, face_in: float = 0.3,
               face_speed: float = 4.45, face_crop=FACE_CROP, face_flip: bool = True) -> str:
    """Pre-render the face exactly as `stack` frames it (speed, crop, mirror, scale) as its own 1080 x face_h, 30 fps
    clip, so an effect can run on it. Feed it back to `stack` with face_in=0, face_speed=1, face_crop=(0, 0, 1080,
    face_h), face_flip=False: those filters are then no-ops. Near-lossless, since it is encoded twice."""
    face_h = 1920 - top_h - band_h
    vf = (f"setpts=PTS/{face_speed},crop={face_crop[2]}:{face_crop[3]}:{face_crop[0]}:{face_crop[1]}"
          f"{',hflip' if face_flip else ''},scale=1080:{face_h}:force_original_aspect_ratio=increase,"
          f"crop=1080:{face_h},setsar=1,fps=30")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(face_in), "-i", face, "-vf", vf, "-t", str(secs), "-an",
                    "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", out], check=True)
    return out
