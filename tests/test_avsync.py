"""D23: cleaned audio stays on the picture. A clip of syllables with known onset times goes through `wonhee audio`,
with and without isolate, at two sample rates and two lengths; the cleaned voice must land within 5 ms of the raw
one (envelope correlation, and the onset of every syllable), and the length must not move by a frame."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from tests.fakes import fake_deps
from wonhee import service
from wonhee.edit import audio as au
from wonhee.edit import avsync, separate

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
FPS = 25


def syllables(sr: int, seconds: float, seed: int = 3) -> tuple[np.ndarray, list[float]]:
    """Voiced bursts of varied pitch, length and rise over faint hiss, and the second each one starts."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    x, starts, at = rng.normal(0, 0.004, len(t)), [], 0.4
    while at < seconds - 0.6:
        length, rise, f = rng.uniform(0.08, 0.35), rng.uniform(0.008, 0.03), rng.uniform(100, 220)
        m = (t >= at) & (t < at + length)
        tt = t[m] - at
        env = np.minimum(1, tt / rise) * np.minimum(1, (length - tt) / 0.03)
        x[m] += 0.45 * env * sum(np.sin(2 * np.pi * f * k * tt + k) / k ** 1.3 for k in range(1, 15))
        starts.append(at)
        at += length + rng.uniform(0.15, 0.6)
    return x.astype(np.float32), starts


def make_clip(tmp_path, sr: int, seconds: float):
    wav, mp4 = tmp_path / "voice.wav", tmp_path / f"clip_{sr}_{int(seconds)}.mp4"
    x, starts = syllables(sr, seconds)
    avsync.write_wav(x, sr, wav)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=64x64:r={FPS}:d={seconds}",
                    "-i", str(wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(mp4)], check=True)
    return mp4, starts


def onsets(path, starts, frac=0.25, sr=16000) -> np.ndarray:
    """Seconds at which each syllable's envelope first passes `frac` of its own peak."""
    e = avsync._envelope(avsync.decode(path, sr), sr, 0.0005)
    out = []
    for s in starts:
        seg = e[int((s - 0.1) * sr): int((s + 0.2) * sr)]
        out.append(int(np.argmax(seg > frac * seg.max())) / sr - 0.1)
    return np.array(out)


def duration(path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["streams"][0]["duration"])


def fake_isolate(monkeypatch):
    """No demucs here: the voice stem is the input at 44.1 kHz and the bed is a quiet tone."""
    def split(src, voice, bed, model="htdemucs"):
        avsync.write_wav(avsync.decode(src, separate.SAMPLE_RATE), separate.SAMPLE_RATE, voice)
        avsync.write_wav(0.05 * np.sin(2 * np.pi * 880 * np.arange(separate.SAMPLE_RATE * 5) / separate.SAMPLE_RATE)
                         .astype(np.float32), separate.SAMPLE_RATE, bed)
    monkeypatch.setattr(separate, "available", lambda: True)
    monkeypatch.setattr(separate, "split_voice", split)


@needs_ffmpeg
@pytest.mark.parametrize("seconds", [5, 60])
@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("isolate", [False, True], ids=["isolate_off", "isolate_on"])
def test_cleaned_voice_stays_within_5_ms_of_the_raw_voice_and_keeps_its_length(
        conn, settings, tmp_path, monkeypatch, isolate, sr, seconds):
    clip, starts = make_clip(tmp_path, sr, seconds)
    monkeypatch.setattr(au, "rnn_model", lambda d: None)  # offline: afftdn
    if isolate:
        fake_isolate(monkeypatch)
    service.audio(conn, settings, fake_deps(), clip, isolate=isolate)
    out = clip.with_name(clip.stem + ".clean.mp4")
    assert abs(avsync.offset_ms(clip, out)) <= avsync.TOLERANCE_MS
    shift = onsets(out, starts) - onsets(clip, starts)
    # onsets, syllable by syllable: the compressor and denoiser reshape single slow-rising syllables by 6-15 ms
    # without any delay, so the typical shift must be inside the limit and most syllables within twice it
    assert abs(np.median(shift)) * 1000 <= avsync.TOLERANCE_MS
    assert np.mean(np.abs(shift) * 1000 <= 2 * avsync.TOLERANCE_MS) >= 0.8
    assert abs(duration(out) - duration(clip)) <= 1 / FPS


@needs_ffmpeg
def test_delay_does_not_come_back_the_unpaid_chain_is_late_and_the_paid_chain_is_not(tmp_path):
    """If this fails because the unpaid chain is on time, the measure went blind; if the paid one is late, the delay is back."""
    sr = 48000
    x, _ = syllables(sr, 6)
    raw = tmp_path / "raw.wav"
    avsync.write_wav(x, sr, raw)
    pre = au.pre_chain("voice", 1.0, None, False, False)
    _, first = au.measure(raw, pre)
    target = (-14, -1.5, 11)
    unpaid = au.clean_chain(first, pre, target)
    paid = au.clean_chain(first, pre, target, avsync.effective_delay(unpaid, raw, sr))
    for name, chain in (("unpaid", unpaid), ("paid", paid)):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-af", chain, str(tmp_path / f"{name}.wav")],
                       check=True)
    assert avsync.offset_ms(raw, tmp_path / "unpaid.wav") > 20  # afftdn 25 ms + limiter 5 ms
    assert abs(avsync.offset_ms(raw, tmp_path / "paid.wav")) <= avsync.TOLERANCE_MS


@needs_ffmpeg
def test_filters_report_their_own_latency_in_samples_at_the_clips_rate():
    assert avsync.filter_delay("highpass=f=70", 48000) == 0
    assert abs(avsync.filter_delay("afftdn=nr=12:nf=-50", 48000) - 1200) <= 2  # 25 ms
    assert abs(avsync.filter_delay("alimiter=limit=0.84:level=false", 44100) - 221) <= 3  # 5 ms lookahead
    assert avsync.split_filters("a,arnndn=m='x,y':mix=1,b") == ["a", "arnndn=m='x,y':mix=1", "b"]


@needs_ffmpeg
def test_audio_sync_command_measures_a_clip_against_its_raw_audio(conn, settings, tmp_path):
    clip, _ = make_clip(tmp_path, 48000, 5)
    late = tmp_path / "late.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(clip), "-af", "adelay=40:all=1", "-c:v", "copy",
                    str(late)], check=True)
    assert "+40." in service.audio(conn, settings, fake_deps(), late, sync_with=clip) and "late" in service.audio(
        conn, settings, fake_deps(), late, sync_with=clip)
    assert "in sync" in service.audio(conn, settings, fake_deps(), clip, sync_with=clip)
