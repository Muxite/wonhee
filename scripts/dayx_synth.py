#!/usr/bin/env python3
"""Build a synthetic "day X" session with KNOWN device offsets, to measure `wonhee dayx` sync end to end.

One master room timeline: room tone, three claps (~0.95 s apart), the talk (the audio of a real talking clip),
an end clap. Each device hears the room through its own mic colour and noise floor and starts at its own moment;
the laptop's clock also runs fast (drift). The face cam's picture is the talking clip, placed so the lips match the
room audio; the screens are any screen recordings, looped. Writes voice.wav, face.mp4, ipad.mp4, laptop.mp4 and
truth.json (offset and rate of each device against the voice clock, as dayx defines them) into OUT.

  scripts/dayx_synth.py --talk TALK.mp4 --ipad SCREEN.mp4 --laptop SCREEN.mp4 OUT/making-synth/day-01
  scripts/dayx_synth.py --check OUT/making-synth/day-01     # compare dayx_session.json against truth.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 48000
FPS = 30


def audio_of(p: Path) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, "<f4").astype(np.float64)


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(p)], capture_output=True, text=True, check=True).stdout)


def clap(x: np.ndarray, t: float, seed: int, amp: float = 0.8) -> None:
    rng = np.random.default_rng(seed)
    i, k = int(t * SR), int(0.08 * SR)
    b = rng.standard_normal(k) * np.exp(-np.arange(k) / (0.007 * SR)) * amp
    x[i:i + k] += b[: max(0, len(x) - i)]


def colour(x: np.ndarray, lo: float, hi: float, gain: float, noise: float, seed: int) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    y = sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), x) * gain
    return y + noise * np.random.default_rng(seed).standard_normal(len(y))


def device_track(master: np.ndarray, start: float, rate: float, length: float) -> np.ndarray:
    """What a device records: master time m appears at device time rate * (m - start)."""
    t_dev = np.arange(int(length * SR)) / SR
    m = t_dev / rate + start
    return np.interp(m, np.arange(len(master)) / SR, master, left=0, right=0)


def wav(p: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1).astype("<f4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-c:a", "pcm_s16le", str(p)], input=x.tobytes(), check=True)


def mux(video_graph: list[str], inputs: list[str], audio: np.ndarray, out: Path, length: float) -> None:
    tmp = out.with_suffix(".tmp.wav")
    wav(tmp, audio)
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-i", str(tmp), "-filter_complex", ";".join(video_graph),
           "-map", "[v]", "-map", f"{inputs.count('-i')}:a", "-t", f"{length:.3f}", "-c:v", "libx264", "-preset",
           "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", str(out)]
    subprocess.run(cmd, check=True)
    tmp.unlink()


def build(talk: Path, ipad_src: Path, laptop_src: Path, out: Path, talk_from: float, talk_dur: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    speech = audio_of(talk)[int(talk_from * SR): int((talk_from + talk_dur) * SR)]
    s0 = 5.0  # talk starts at master 5.0 s
    total = s0 + len(speech) / SR + 4.0
    master = 0.003 * rng.standard_normal(int(total * SR))  # room tone
    master[int(s0 * SR): int(s0 * SR) + len(speech)] += speech
    for k, t in enumerate((2.0, 2.95, 3.9)):
        clap(master, t, k)
    end = s0 + len(speech) / SR + 0.8
    for k, t in enumerate((end, end + 0.9, end + 1.8)):
        clap(master, t, 10 + k)
    # each device: (start on master clock, clock rate)
    dev = {"voice": (0.7, 1.0), "face": (1.3, 1.0), "ipad": (0.4, 1.0), "laptop": (1.6, 1.0008)}
    lens = {k: (total - st) * r - 0.2 for k, (st, r) in dev.items()}
    wav(out / "voice.wav", colour(device_track(master, *dev["voice"], lens["voice"]), 60, 12000, 1.0, 0.001, 1))
    # face: the talking clip's picture, its first frame held until the talk starts, so the lips match the room
    st, _ = dev["face"]
    hold = s0 - st
    mux([f"[0:v]trim=start={talk_from}:duration={talk_dur},setpts=PTS-STARTPTS,fps={FPS},"
         f"tpad=start_duration={hold:.3f}:start_mode=clone:stop_mode=clone:stop_duration=10,format=yuv420p[v]"],
        ["-i", str(talk)], colour(device_track(master, st, 1.0, lens["face"]), 150, 7000, 0.5, 0.004, 2),
        out / "face.mp4", lens["face"])
    st, _ = dev["ipad"]  # an iPad screen recording: 3:4 portrait, the screen clip looped
    mux(["[0:v]fps=30,scale=1200:1600:force_original_aspect_ratio=decrease,pad=1200:1600:(ow-iw)/2:(oh-ih)/2:"
         "color=0xf4f4f4,format=yuv420p[v]"],
        ["-stream_loop", "-1", "-i", str(ipad_src)],
        colour(device_track(master, st, 1.0, lens["ipad"]), 200, 6000, 0.4, 0.002, 3), out / "ipad.mp4", lens["ipad"])
    st, r = dev["laptop"]  # a laptop screen recording: 16:9, clock running 800 ppm fast
    mux(["[0:v]fps=30,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:"
         "color=0x1e1e1e,format=yuv420p[v]"],
        ["-stream_loop", "-1", "-i", str(laptop_src)],
        colour(device_track(master, st, r, lens["laptop"]), 120, 8000, 0.7, 0.003, 4), out / "laptop.mp4",
        lens["laptop"])
    v0 = dev["voice"][0]
    truth = {k: {"offset": round(-r * (st - v0), 6), "rate": r} for k, (st, r) in dev.items()}
    (out / "truth.json").write_text(json.dumps(truth, indent=1))  # not a recording: ingest only reads media files
    return truth


def check(folder: Path) -> int:
    truth = json.loads((folder / "truth.json").read_text())
    s = json.loads((folder / "dayx_session.json").read_text())
    worst = 0.0
    print(f"{'file':<12}{'role':<8}{'true off':>10}{'found':>11}{'err ms':>9}{'frames':>8}  conf  end-of-session err")
    for f in s["files"]:
        t = truth[f["file"].split(".")[0]]
        r = f["sync"]
        err = (r["offset"] - t["offset"]) * 1000
        span = f["duration"]
        err_end = ((r["offset"] + r["rate"] * span) - (t["offset"] + t["rate"] * span)) * 1000
        worst = max(worst, abs(err), abs(err_end))
        print(f"{f['file']:<12}{f['role']:<8}{t['offset']:>+10.4f}{r['offset']:>+11.4f}{err:>+9.2f}"
              f"{err / (1000 / FPS):>+8.3f}  {r['confidence']:.2f}  {err_end:+.2f} ms  ({r['method']}, "
              f"rate {r['rate']:.6f} vs {t['rate']:.6f})")
    print(f"worst error {worst:.2f} ms = {worst / (1000 / FPS):.3f} frames at {FPS} fps -> "
          f"{'PASS' if worst < 1000 / FPS else 'FAIL'} (within 1 frame)")
    return 0 if worst < 1000 / FPS else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--talk"), ap.add_argument("--ipad"), ap.add_argument("--laptop")
    ap.add_argument("--talk-from", type=float, default=0.0), ap.add_argument("--talk-dur", type=float, default=40.0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        return check(Path(a.out))
    t = build(Path(a.talk), Path(a.ipad), Path(a.laptop), Path(a.out), a.talk_from,
              min(a.talk_dur, duration(Path(a.talk)) - a.talk_from))
    print(json.dumps(t, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
