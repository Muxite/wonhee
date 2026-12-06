"""Keystroke and click audio locked to a worksim timeline, warped exactly like the video (ported from the ER reel's
tools/spy_audio.py). With a recording of real typing (`rec`), clean hits are cut from it and pitched into variants:
that is what the released reel used (data/posts/2026-11-26-er-diagram/tools/typing_raw.wav). Without one, keys are
synthesised. Fast bursts are thinned so 30x typing reads as a machine gun, not a buzz; the mix is soft-clipped loud."""
from __future__ import annotations

import wave

import numpy as np

from wonhee.edit.worksim import scene

SR = 48000


def events(tl, secs: float, start: float = 0.0, tail_v: float = 2.2, mod=None) -> list[tuple[float, str]]:
    from wonhee.edit.worksim import drawio
    vt = lambda s: (mod or drawio).video_time(tl, s, secs, start, tail_v)  # noqa: E731
    ev = []
    for a, b in tl.press:
        ev += [(vt(a), "down"), (vt(b), "up")]
    for a, _b, lab in tl.keys:
        ev.append((vt(a), "enter" if lab == "Enter" else "tab"))
    for a, b, _tgt, text in tl.types:
        n = len(text)
        for i, ch in enumerate(text):
            ev.append((vt(a + (b - a) * i / max(n, 1)), "space" if ch == " " else "key"))
    return sorted(e for e in ev if e[0] >= 0)


def _variants(rng, rec: str | None) -> dict:
    env = lambda n, tau: np.exp(-np.arange(n) / (tau * SR))  # noqa: E731

    def key_snd(f0, noise=0.8, tau=0.012, ln=0.09):
        n = int(ln * SR); t = np.arange(n) / SR
        thock = np.sin(2 * np.pi * f0 * t) * env(n, tau * 1.6)
        nz = np.convolve(rng.standard_normal(n), [1, -0.9], "same") * env(n, tau * 0.35)
        return thock + noise * nz
    synth = {"key": [key_snd(rng.uniform(170, 260)) for _ in range(8)],
             "space": [key_snd(rng.uniform(110, 150), 0.5, 0.02, 0.14) for _ in range(3)],
             "enter": [key_snd(120, 0.6, 0.025, 0.16) * 1.2], "tab": [key_snd(210, 0.7, 0.015, 0.1)],
             "down": [key_snd(90, 1.6, 0.006, 0.07) * 1.4], "up": [key_snd(140, 1.0, 0.004, 0.05) * 0.8]}
    if not rec:   # synth is built either way: it advances rng like the original, so renders stay identical
        return synth
    w = wave.open(rec)
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
    hp = np.diff(raw, prepend=0); e = np.convolve(hp ** 2, np.ones(96) / 96, "same")
    thr = max(np.percentile(e, 99) * 0.15, e.mean() * 8); on = []; i = 0
    while i < len(e):
        if e[i] > thr:
            on.append(i); i += int(0.06 * SR)
        else:
            i += 1
    L = int(0.075 * SR); snips = []
    for j, o in enumerate(on):
        if j + 1 < len(on) and on[j + 1] - o < L:
            continue  # doubled hit
        s = raw[max(o - 240, 0):max(o - 240, 0) + L].copy()
        s *= np.linspace(1, 0, len(s)) ** 0.7
        snips.append(s / (abs(s).max() + 1e-9))
    pitched = lambda s, r: np.interp(np.arange(0, len(s) - 1, r), np.arange(len(s)), s)  # noqa: E731
    return {"key": [pitched(s, r) for s in snips for r in (1.0, 1.25, 1.5)],
            "space": [pitched(s, 0.8) for s in snips[:8]], "enter": [pitched(s, 0.7) * 1.2 for s in snips[:8]],
            "tab": [pitched(s, 1.1) for s in snips], "down": [pitched(s, 1.8) * 1.3 for s in snips],
            "up": [pitched(s, 2.2) * 0.7 for s in snips]}


def render_keys(spec: dict, out_wav: str, secs: float = 14.0, start: float = 0.0, tail_v: float = 2.2,
                rec: str | None = None, pitch: float | None = None) -> str:
    """pitch < 1 lowers every hit (Muk, 2026-12-06: "you may make the pitch lower"), default spec["keys_pitch"] or 1.
    Each hit is resampled on its own, so onsets stay locked to the video."""
    mod = scene(spec)
    tl = mod.timeline(spec)
    ev = events(tl, secs, start, tail_v, mod)
    rng = np.random.default_rng(7)
    variants = _variants(rng, rec)
    pitch = pitch or spec.get("keys_pitch", 1.0)
    if pitch != 1.0:
        rs = lambda x: np.interp(np.arange(0, len(x) - 1, pitch), np.arange(len(x)), x)  # noqa: E731
        variants = {k: [rs(x) for x in v] for k, v in variants.items()}
    N = int((secs + 0.3) * SR); mix = np.zeros(N); last: dict = {}
    for t, k in ev:
        if t - last.get(k, -9) < 0.012 and k in ("key", "space"):
            continue
        last[k] = t
        s = variants[k][rng.integers(len(variants[k]))] * rng.uniform(0.8, 1.15)
        i = int(t * SR)
        if i < N:
            mix[i:i + len(s)] += s[:N - i]
    nz = np.abs(mix[mix != 0])
    if nz.size:
        mix = np.tanh(mix / np.percentile(nz, 90) * 1.6) * 0.95
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    return f"{len(ev)} key/click events -> {out_wav}"
