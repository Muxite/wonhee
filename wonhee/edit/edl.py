"""Timeline spec (EDL v1) -> one ffmpeg render. Times may name measured events: "beat:5", "drop", "gap:1.end".

Why this exists: every reel of Nov 2026 got its own build script (build_v2..v7.py, wake_loop.py, the lcs-snap build.py),
so a correction meant editing code. Here a reel is data and a correction is a number. Formats (wonhee/formats/*) write
these specs; this module only plays them. Design: docs/specs/2026-11-29-reel-engine-redesign.md › 3.3.

Spec (JSON), all times in seconds or event references, resolved against `clock` (a sound whose beats are measured):

    {"canvas": [1080, 1920], "fps": 30, "bg": "#111b1e", "duration": "beat:9", "loudness": {"lufs": -9, "tp": -1},  # loudness: searched soft-clip master
     "clock": "song.m4a",                        # optional; enables beat:N (1-based), drop (the first strong one), drop:K (in time order), gap:N.start/.end
     "video": [{"src": "take.mp4", "in": 0, "out": 2.2, "at": 0, "until": "drop", "speed": 1,   # or a curve: see edit/speedramp.py
               
                "fit": "cover", "box": [0, 700, 1080, 962], "crop": [x, y, w, h], "audio": "keep", "gain_db": 0,
                "loop": false,
                "fx": [{"technique": "punch_in", "purpose": "emphasis", "times": [[1.0, 1.6]]}]}],  # wonhee/fx, baked first
     "effects": [{"technique": "callout", "purpose": "clarity", "at": 1.0, "until": 2.5, "why": "..."}],  # done elsewhere: budget only
     "audio": [{"src": "song.m4a", "at": 0, "slices": [[1, 3], [3, 5], [3, 5]], "gain_db": 0}],
     "images": [{"src": "card.png", "at": 0, "until": "end", "xy": [0, 0]}],
     "text": [{"text": "hello", "style": "classic", "mode": "label_white", "at": 0, "until": "end",
               "y": 0.25, "x": "center", "scale": 1.0}]}   # or "cy": centre line; scale = IG pinch size

`make timeline spec.json` renders a raw spec like this one (one-off layouts that are not a reel kind yet).

`slices` are [from, to) in beat references of that audio's own beat map (re-sequencing: the never-drop loop);
"+0.1" / "-0.05" offsets work on any reference ("beat:4-0.026"). Draft renders at half size; `resolved` is written
next to the output so the log shows real seconds.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from wonhee.procenv import clean_env

_REF = re.compile(r"^(?P<name>[a-z]+)(?::(?P<arg>[0-9]+)(?:\.(?P<edge>start|end))?)?(?P<off>[+-][0-9.]+)?$")


def _loudness(p: Path) -> tuple[float, float]:
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null",
                          "-"], capture_output=True, text=True, env=clean_env()).stderr
    return (float(re.findall(r"I:\s+(-?[0-9.]+) LUFS", err)[-1]), float(re.findall(r"Peak:\s+(-?[0-9.]+) dBFS", err)[-1]))


def master(path: Path, lufs: float = -9.0, tp: float = -1.0) -> dict:
    """Make a render loud in place: gain, tanh soft clip at 4x oversampling, lowpass, limiter; video is copied.
    The gain is searched until the encoded file measures `lufs` (or its true peak would pass `tp`).

    Why not loudnorm: on transient material (typing, clicks) two-pass loudnorm cannot go linear and its dynamic
    fallback came out quieter; a bare limiter let AAC overshoot by 2-4 dB. Measured on the ER reel, 2026-11-30:
    lowpass before the limiter and a ceiling 2 dB under `tp` keep the encoded peak under it."""
    path = Path(path)
    before, _ = _loudness(path)
    tmp = path.with_suffix(".master" + path.suffix)

    def enc(g, ceiling):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "copy", "-af",
                        f"aresample=192000,volume={g:.2f}dB,asoftclip=type=tanh:threshold=0.5,aresample=48000,"
                        f"lowpass=f=15000,alimiter=limit={10 ** (ceiling / 20):.4f}:attack=1:release=40:level=0",
                        "-c:a", "aac", "-b:a", "256k", str(tmp)], check=True, env=clean_env())
        return _loudness(tmp)

    # loudness rises with gain (the clip and limiter only flatten it), so search gain for loudness alone. AAC overshoots
    # the limiter more the harder it is driven, so a lower ceiling just loses loudness; instead, if the encoded peak is
    # over tp, turn the encoded file down by exactly that much (a linear trim adds no new overshoot)
    lo, hi, g, i, pk = -24.0, 36.0, 0.0, before, 0.0
    for _ in range(9):
        g = (lo + hi) / 2
        i, pk = enc(g, tp - 2.0)
        if abs(i - lufs) <= 0.2:
            break
        lo, hi = (g, hi) if i < lufs else (lo, g)
    # driving less hard overshoots less, so a lower gain can end louder after its trim: try a few, keep the loudest
    best = (i - max(0.0, pk - tp + 0.1), g)
    for k in range(1, 6):
        gi = g - 2.0 * k
        ii, pki = enc(gi, tp - 2.0)
        best = max(best, (ii - max(0.0, pki - tp + 0.1), gi))
    g = best[1]
    i, pk = enc(g, tp - 2.0)
    trim = 0.0
    if pk > tp:
        trim = pk - tp + 0.1
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "copy", "-af", f"volume={-trim:.2f}dB",
                        "-c:a", "aac", "-b:a", "256k", str(path)], check=True, env=clean_env())
        tmp.unlink()
        i, pk = _loudness(path)
    else:
        tmp.replace(path)
    return {"before": before, "after": i, "true_peak": pk, "gain_db": round(g, 1), "trim_db": round(trim, 1)}


@lru_cache(maxsize=16)
def _beatmap(path: str):
    from wonhee.analyze.beats import analyze_beats
    return analyze_beats(path)


def resolve(ref, clock: str | None = None, duration: float | None = None) -> float:
    """A time: a number, or an event reference against the clock's beat map."""
    if ref is None:
        raise ValueError("missing time")
    if isinstance(ref, (int, float)):
        return float(ref)
    m = _REF.match(str(ref).strip())
    if not m:
        raise ValueError(f"bad time reference {ref!r}")
    name, arg, edge, off = m["name"], m["arg"], m["edge"], float(m["off"] or 0)
    if name == "end":
        if duration is None:
            raise ValueError("'end' needs a duration")
        return duration + off
    if clock is None:
        raise ValueError(f"{ref!r} needs a clock (a sound with measured beats)")
    bm = _beatmap(str(clock))
    if name == "beat":
        i = int(arg or 1)
        if not 1 <= i <= len(bm.beats):
            raise ValueError(f"beat {i} out of range (the clock has {len(bm.beats)} beats)")
        return bm.beats[i - 1] + off
    if name == "drop":   # drop = drop:1 = the first strong drop; drop:K counts strong drops in time order
        k = int(arg or 1)
        if len(bm.strong_drops) < k:
            raise ValueError(f"no drop {k} found in {clock}")
        return bm.strong_drops[k - 1] + off
    if name == "gap":
        k = int(arg or 1)
        gaps = bm.inner_gaps  # gaps inside the song, not the lead-in silence or an end screen
        if len(gaps) < k:
            raise ValueError(f"no gap {k} found inside the song in {clock}")
        a, b = gaps[k - 1]
        return (b if edge == "end" else a) + off
    raise ValueError(f"unknown time reference {ref!r}")


def _hex(c: str) -> str:
    return "0x" + c.lstrip("#") if c.startswith("#") else c


def _probe_dur(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, env=clean_env()).stdout.strip()
    return float(out) if out else 0.0


def _probe_fps(path: str) -> float | None:
    """Source frame rate (avg), for picking the source frame nearest a speed curve; None if unknown."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", path], capture_output=True, text=True, env=clean_env())
    try:
        a, b = p.stdout.strip().split("/")
        return float(a) / float(b)
    except (ValueError, ZeroDivisionError):
        return None


def _has_audio(path: str) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", path], capture_output=True, text=True, env=clean_env()).stdout.strip()
    return bool(out)


def _fx_render(src: Path, fx: list[dict], out: Path) -> Path:
    """A video entry's `fx` techniques (wonhee/fx) baked into a cached copy of its source, so the graph below stays
    one ffmpeg pass. Each fx item: {"technique": ..., "purpose": ..., params...}; `wonhee assure timeline` checks the
    purposes (the effect budget)."""
    from wonhee.config import get_settings
    from wonhee.fx import run as fxrun
    from wonhee.service import _gpu_lock, _gpu_release
    home = get_settings().home
    dst, _ = fxrun.apply_chain(src, fx, Path(out).parent / "fx-cache", home=home, lock=(_gpu_lock, _gpu_release))
    return dst


def render(spec: dict, out: Path, *, draft: bool = True, silent_copy: bool = False, base: Path | None = None,
           plan: bool = False) -> dict:
    """Render a spec to `out`. Returns the resolved spec (numbers only), also written to <out>.resolved.json.
    plan: resolve every time and build the ffmpeg command, but render and write nothing (catches "beat:5 vs 4")."""
    from wonhee.edit import igtext, speedramp

    base = Path(base) if base else Path(".")
    P = lambda s: str((base / s).resolve()) if not Path(s).is_absolute() else s  # noqa: E731
    W, H = spec.get("canvas", [1080, 1920])
    fps = spec.get("fps", 30)
    clock = P(spec["clock"]) if spec.get("clock") else None
    dur0 = spec.get("duration")
    R = lambda r, d=None: resolve(r, clock, d)  # noqa: E731
    dur = R(dur0) if dur0 is not None and not (isinstance(dur0, str) and dur0.startswith("end")) else None
    if dur is None:
        raise ValueError("spec needs a duration (seconds or an event like 'beat:9')")
    s = 0.5 if draft else 1.0
    w, h = int(W * s) // 2 * 2, int(H * s) // 2 * 2
    inputs: list[list[str]] = []
    fc: list[str] = [f"color=c={_hex(spec.get('bg', '#000000'))}:s={w}x{h}:r={fps}:d={dur:.4f},format=yuv420p[base]"]
    last = "base"
    audio_labels: list[str] = []
    resolved = {"canvas": [W, H], "fps": fps, "duration": round(dur, 4), "video": [], "audio": [], "text": [],
                "images": []}
    tmp = Path(tempfile.mkdtemp(prefix="edl-"))

    def add_input(args: list[str]) -> int:
        inputs.append(args)
        return len(inputs) - 1

    for k, v in enumerate(spec.get("video", [])):
        src = P(v["src"])
        if v.get("fx") and not plan:
            src = str(_fx_render(Path(src), v["fx"], out))
        at = R(v.get("at", 0), dur)
        until = R(v["until"], dur) if v.get("until") is not None else None
        speed = speedramp.parse(v.get("speed", 1))
        curve = speed if isinstance(speed, speedramp.Curve) else None
        i0 = R(v.get("in", 0))
        o0 = R(v["out"]) if v.get("out") is not None else None
        if curve:   # the plan length comes from the curve's integral, the same segments the render uses
            if until is None:
                until = min(dur, at + curve.output_for_source((o0 if o0 is not None else _probe_dur(src)) - i0))
            if o0 is None:
                o0 = i0 + curve.source_at(until - at)
        else:
            if until is None:
                until = min(dur, at + ((o0 if o0 is not None else _probe_dur(src)) - i0) / speed)
            if o0 is None:
                o0 = i0 + (until - at) * speed
        bx = v.get("box", [0, 0, W, H])
        bw, bh = int(bx[2] * s) // 2 * 2, int(bx[3] * s) // 2 * 2
        bxx, byy = int(bx[0] * s), int(bx[1] * s)
        loop = ["-stream_loop", "-1"] if v.get("loop") else []
        idx = add_input([*loop, "-i", src])
        fit = v.get("fit", "cover")
        scale = (f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh}" if fit == "cover" else
                 f"scale={bw}:{bh}:force_original_aspect_ratio=decrease,pad={bw}:{bh}:(ow-iw)/2:(oh-ih)/2:color=black")
        # crop = [x, y, w, h] in source pixels, before fitting: drop an app's sidebar, frame a face, hide a logo
        crop = "crop={}:{}:{}:{},".format(*[int(c) for c in (v["crop"][2], v["crop"][3], v["crop"][0], v["crop"][1])]) \
            if v.get("crop") else ""
        retime = (speedramp.video_filter(curve, at, fps, until - at, i0, _probe_fps(src)) if curve
                  else f"setpts=(PTS-STARTPTS)/{speed}+{at:.4f}/TB")
        fc.append(f"[{idx}:v]trim=start={i0:.4f}:end={o0:.4f},{retime},"
                  f"fps={fps},{crop}{scale},setsar=1[v{k}]")
        fc.append(f"[{last}][v{k}]overlay={bxx}:{byy}:eof_action=pass:enable='between(t,{at:.4f},{until - 1e-3:.4f})'"
                  f"[o{k}]")
        last = f"o{k}"
        if curve and curve.audio != "mute" and v.get("audio", "keep") == "keep" and _has_audio(src):
            g = 10 ** (float(v.get("gain_db", 0)) / 20)
            fc.extend(speedramp.audio_pieces(curve, idx, i0, until - at, f"vr{k}", k))
            fc.append(f"[vr{k}]atrim=end={until - at:.4f},afade=t=out:st={max(0.0, until - at - 0.01):.4f}:d=0.01,"
                      f"volume={g:.4f},adelay={int(at * 1000)}:all=1[va{k}]")
            audio_labels.append(f"va{k}")
        elif not curve and v.get("audio", "keep") == "keep" and _has_audio(src):
            g = 10 ** (float(v.get("gain_db", 0)) / 20)
            tempo = f",atempo={speed}" if speed != 1 and 0.5 <= speed <= 2 else ""
            fc.append(f"[{idx}:a]atrim=start={i0:.4f}:end={o0:.4f},asetpts=PTS-STARTPTS{tempo},"
                      f"atrim=end={until - at:.4f},afade=t=out:st={max(0.0, until - at - 0.01):.4f}:d=0.01,"
                      f"volume={g:.4f},adelay={int(at * 1000)}:all=1[va{k}]")
            audio_labels.append(f"va{k}")
        rv = {"src": src, "in": round(i0, 4), "out": round(o0, 4), "at": round(at, 4),
              "until": round(until, 4), "box": bx, "speed": speed if not curve else "curve"}
        if curve:
            segs = curve.segments(until - at)
            rv["length"] = round(until - at, 4)
            rv["frames"] = round((until - at) * fps)
            rv["curve"] = {"ease": curve.ease, "audio": curve.audio, "interp": curve.interp,
                           "segments": [[round(g.t0, 4), round(g.dur, 4), round(g.speed, 4), round(g.s0, 4)]
                                        for g in segs]}
            if min(g.speed for g in segs) < 0.5 and curve.interp == "repeat":
                rv["flags"] = [f"SPEED_REPEAT: speed {min(g.speed for g in segs):.2f}x is below 0.5x, source frames "
                               "repeat (interp: blend or mci fills them in)"]
        resolved["video"].append(rv)

    for k, a in enumerate(spec.get("audio", [])):
        src = P(a["src"])
        if not _has_audio(src):
            raise ValueError(f"audio[{k}]: {a['src']} has no audio stream")
        at = R(a.get("at", 0), dur)
        g = 10 ** (float(a.get("gain_db", 0)) / 20)
        idx = add_input(["-i", src])
        if a.get("slices"):
            own = src  # slices are measured on the audio's own beats
            parts = []
            for j, (fr, to) in enumerate(a["slices"]):
                t0 = resolve(f"beat:{fr}" if isinstance(fr, int) else fr, own)
                t1 = resolve(f"beat:{to}" if isinstance(to, int) else to, own) - 0.026  # stop before the next hit
                fc.append(f"[{idx}:a]atrim=start={t0:.4f}:end={t1:.4f},asetpts=PTS-STARTPTS,"
                          f"afade=t=in:d=0.004,afade=t=out:st={max(0.0, t1 - t0 - 0.006):.4f}:d=0.006,"
                          f"apad=pad_dur=0.026[as{k}_{j}]")
                parts.append(f"[as{k}_{j}]")
                resolved["audio"].append({"src": src, "slice": [round(t0, 4), round(t1 + 0.026, 4)]})
            fc.append(f"{''.join(parts)}concat=n={len(parts)}:v=0:a=1,volume={g:.4f},adelay={int(at * 1000)}:all=1"
                      f"[aa{k}]")
        else:
            i0 = R(a.get("in", 0))
            until = R(a["until"], dur) if a.get("until") is not None else dur
            fc.append(f"[{idx}:a]atrim=start={i0:.4f}:end={i0 + until - at:.4f},asetpts=PTS-STARTPTS,"
                      f"volume={g:.4f},adelay={int(at * 1000)}:all=1[aa{k}]")
            resolved["audio"].append({"src": src, "in": round(i0, 4), "at": round(at, 4), "until": round(until, 4)})
        audio_labels.append(f"aa{k}")

    overlays = []
    for k, im in enumerate(spec.get("images", [])):
        overlays.append((P(im["src"]), R(im.get("at", 0), dur), R(im.get("until", "end"), dur),
                         [int(c * s) for c in im.get("xy", [0, 0])], True))
        resolved["images"].append([overlays[-1][0], round(overlays[-1][1], 4), round(overlays[-1][2], 4)])
    for k, t in enumerate(spec.get("text", [])):
        # scale is Instagram's pinch size (1 = the size text gets when typed); "cy" centres the block on a line,
        # which is what a caption band wants, "y" puts its top edge there
        blk = igtext.render(t["text"], t.get("style", "classic"), t.get("mode", "label_white"), width=w,
                            scale=float(t.get("scale", 1.0)))
        png = tmp / f"text{k}.png"
        blk.image.save(png)
        x = (w - blk.image.width) // 2 if t.get("x", "center") == "center" else int(float(t["x"]) * w)
        y = (int(float(t["cy"]) * h - blk.image.height / 2) if t.get("cy") is not None
             else int(float(t.get("y", 0.14)) * h))
        at, until = R(t.get("at", 0), dur), R(t.get("until", "end"), dur)
        overlays.append((str(png), at, until, [x, y], False))  # already rendered at output size
        resolved["text"].append({"text": t["text"], "at": round(at, 4), "until": round(until, 4),
                                 "lines": blk.lines, "box": [round(v / s) for v in (x, y, blk.image.width,
                                                                                     blk.image.height)]})
    for k, (src, at, until, (x, y), rescale) in enumerate(overlays):
        idx = add_input(["-loop", "1", "-t", f"{dur:.4f}", "-i", src])
        if rescale:
            fc.append(f"[{idx}:v]scale=iw*{s}:ih*{s}[im{k}]")
            lbl = f"im{k}"
        else:
            lbl = f"{idx}:v"
        fc.append(f"[{last}][{lbl}]overlay={x}:{y}:enable='between(t,{at:.4f},{until - 1e-3:.4f})'[t{k}]")
        last = f"t{k}"

    if audio_labels:
        fc.append(f"{''.join(f'[{a}]' for a in audio_labels)}amix=inputs={len(audio_labels)}:normalize=0:"
                  f"dropout_transition=0,apad,atrim=end={dur:.4f}[aout]")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    for a in inputs:
        cmd += a
    cmd += ["-filter_complex", ";".join(fc), "-map", f"[{last}]"]
    if audio_labels:
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-t", f"{dur:.4f}", "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "28" if draft else "18", "-preset", "veryfast" if draft else "medium", "-movflags", "+faststart",
            str(out)]
    if plan:
        import shlex
        resolved["ffmpeg"] = shlex.join(cmd)
        return resolved
    p = subprocess.run(cmd, capture_output=True, text=True, env=clean_env())
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.strip()[-1500:]}")
    if spec.get("loudness") and audio_labels:
        resolved["loudness"] = master(out, **spec["loudness"])
    if silent_copy:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(out), "-an", "-c:v", "copy",
                        str(out.with_name(out.stem + ".silent.mp4"))], check=True, env=clean_env())
    out.with_name(out.stem + ".resolved.json").write_text(json.dumps(resolved, indent=1))
    return resolved
