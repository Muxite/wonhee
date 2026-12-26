"""Measure caption_loop outputs against a reference folder of the same-named reels.

Usage: uv run python scripts/measure_caption_loop.py NEW_DIR REF_DIR [--ref-suffix ...]
For every <name>-preview.mp4 / <name>-blank.mp4 in NEW_DIR that also exists in REF_DIR it prints one table: mean and worst
frame difference (0-255, 1080x1920 RGB, frame by frame), length in frames, and the caption box measured on each side
(pixels that differ between preview and blank on the frame at 1 s, threshold 90). Frames are streamed, never held."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 1080, 1920


def frames(p):
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt",
                           "rgb24", "-"], stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = pr.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8)
    pr.wait()


def nframes(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                        "stream=nb_read_frames", "-of", "json", str(p)], capture_output=True, text=True).stdout
    return int(json.loads(o)["streams"][0]["nb_read_frames"])


def frame_at(p, t):
    o = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(p), "-frames:v", "1", "-vf", f"scale={W}:{H}",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(o, np.uint8).reshape(H, W, 3).astype(np.int16)


def box(d, name):
    m = np.abs(frame_at(d / f"{name}-preview.mp4", 1) - frame_at(d / f"{name}-blank.mp4", 1)).max(axis=2) > 90
    ys, xs = np.where(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def main():
    new, ref = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"{'file':28} {'mean':>6} {'worst':>6} {'frames new/ref':>15}  box new | ref (x0 y0 x1 y1), max edge gap")
    ok = True
    for pv in sorted(new.glob("*-preview.mp4")):
        name = pv.name[:-len("-preview.mp4")]
        if not (ref / pv.name).exists():
            continue
        line = []
        for kind in ("preview", "blank"):
            a, b = new / f"{name}-{kind}.mp4", ref / f"{name}-{kind}.mp4"
            ds = [float(np.abs(x.astype(np.int16) - y.astype(np.int16)).mean()) for x, y in zip(frames(a), frames(b))]
            na, nb = nframes(a), nframes(b)
            line.append(f"{name + '-' + kind:28} {np.mean(ds):6.3f} {max(ds):6.3f} {na:>7}/{nb:<7}")
            ok &= np.mean(ds) <= 2.0 and max(ds) <= 5.0 and abs(na - nb) <= 1
        ba, bb = box(new, name), box(ref, name)
        gap = max(abs(p - q) for p, q in zip(ba, bb))
        ok &= gap <= 2
        print("\n".join(line), f"\n{'':28} box {ba} | {bb} gap {gap} px")
    print("verdict:", "all met (mean<=2.0, worst<=5.0, length +-1 frame, box <=2 px)" if ok else "MISSES")


main()
