"""Audio side of a reel breakdown: onsets, beats, loudness, and how visual events line up with them.

Usage: python scripts/reel_audio.py VIDEO LEDGER_DIR

Reads LEDGER_DIR/frames.csv (from `wonhee breakdown --full`, formerly scripts/frame_ledger.py) and writes LEDGER_DIR/audio.json: tempo, beat and onset times,
RMS envelope at the video frame rate, and for each visual event (hard cut, start of a dip/fade, caption change) the
offset in frames to the nearest beat and nearest strong onset. Offsets are what tell you whether an editor cut on the
beat, a frame early (anticipation), or ignored the music.

Needs librosa, numpy (not wonhee dependencies yet: run from a scratch venv with python -I).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np

SR = 22050


def load(video: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def visual_events(ledger: Path, fps: float) -> list[dict]:
    rows = list(csv.DictReader(open(ledger / "frames.csv")))
    lu = np.array([float(r["luma"]) for r in rows])
    hd = np.array([float(r["hist_d"]) for r in rows])
    ev = []
    # transition starts: first frame of a run where luma moves monotonically by >40 over <=20 frames (dips) or hist jump
    i = 1
    while i < len(rows):
        if hd[i] > 0.25:
            j = i
            while j + 1 < len(rows) and hd[j + 1] > 0.2:
                j += 1
            ev.append({"frame": int(i), "kind": "hard_cut" if j == i else f"transition_{j - i + 1}f"})
            i = j + 1
            continue
        i += 1
    caps = ledger / "captions.csv"
    if caps.exists():
        prev = None
        for r in csv.DictReader(open(caps)):
            if int(r["frames"]) >= 3 and r["words"] != prev:
                ev.append({"frame": int(r["first_f"]), "kind": "text_in"})
                prev = r["words"]
    for e in ev:
        e["t"] = round(e["frame"] / fps, 3)
    return sorted(ev, key=lambda e: e["frame"])


def main(video: str, ledger_dir: str) -> None:
    ledger = Path(ledger_dir)
    rows = list(csv.DictReader(open(ledger / "frames.csv")))
    fps = round((len(rows) - 1) / float(rows[-1]["t"]), 2)
    y = load(video)
    hop = 256
    onset_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=SR, hop_length=hop)
    beat_t = librosa.frames_to_time(beats, sr=SR, hop_length=hop)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SR, hop_length=hop, backtrack=False)
    on_t = librosa.frames_to_time(onsets, sr=SR, hop_length=hop)
    strength = onset_env[onsets]
    strong = on_t[strength >= np.percentile(strength, 70)] if len(strength) else on_t
    rms = librosa.feature.rms(y=y, hop_length=int(SR / fps))[0]
    rms_db = (20 * np.log10(np.maximum(rms, 1e-6))).round(1)
    # spectral centroid per frame: risers climb, impacts spike, speech sits ~1-3 kHz
    cent = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=int(SR / fps))[0].round(0)

    def nearest(t: float, arr: np.ndarray):
        if len(arr) == 0:
            return None
        k = int(np.argmin(np.abs(arr - t)))
        return round((arr[k] - t) * fps, 1)  # +: the sound comes after the picture event, in frames

    events = visual_events(ledger, fps)
    for e in events:
        e["beat_off_f"] = nearest(e["t"], beat_t)
        e["onset_off_f"] = nearest(e["t"], strong)
    offs = [abs(e["onset_off_f"]) for e in events if e["onset_off_f"] is not None and e["kind"] != "text_in"]
    out = {
        "fps": fps, "duration_s": round(len(y) / SR, 3),
        "tempo_bpm": round(float(np.atleast_1d(tempo)[0]), 1),
        "beats_s": [round(float(t), 3) for t in beat_t],
        "strong_onsets_s": [round(float(t), 3) for t in strong],
        "all_onsets_s": [round(float(t), 3) for t in on_t],
        "loudness_db_per_frame": rms_db.tolist(),
        "centroid_hz_per_frame": cent.tolist(),
        "visual_events": events,
        "cut_onset_alignment": {
            "n": len(offs),
            "within_2f": int(sum(o <= 2 for o in offs)),
            "median_abs_off_f": float(np.median(offs)) if offs else None,
        },
    }
    (ledger / "audio.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("fps", "duration_s", "tempo_bpm", "cut_onset_alignment")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
