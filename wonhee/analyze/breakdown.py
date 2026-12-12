"""Measured shot-by-shot breakdown of a reel, and a measured comparison of a draft against its golden.

Why it exists (2026-12-12): five codesweat follow-ups passed review at 8/10 while their top half was a static
dashboard, and the only golden check was a contact sheet a model eyeballed. Borrowed from rea-video
(github.com/JuneYaooo/rea-video): measure first, keep what is measured apart from what is inferred, give every cut
a time and a frame number, and show rhythm as a one-digit-per-half-second curve so an agent reads it in a few tokens.
Not borrowed: production-method forensics (live / AI / 3D), VLM fusion, remake planning; wonhee makes its own
pictures, so it needs to know how a reel *moves and sounds*, not how it was made.

CPU only, no model, no DB, about 2 s for a 14 s reel. Every number here is measured from the file; nothing is
guessed. The compare thresholds are calibrated on G1 against the 2026-12-05 misses (docs/playbooks/codesweat.md
§1 and `tests/test_breakdown.py`), so they are a development-set result, not a held-out one.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from wonhee.media import probe

STEP_FPS = 12              # analysis frame rate: cursor and typing still show, a 14 s reel decodes in ~1 s
THUMB_W = 108              # analysis width; height keeps the aspect
PIX_DELTA = 12             # grey levels a pixel must move to count as changed (above x264 shimmer)
ACTIVE = 0.0015            # a step counts as active when this share of the region changed
GRID = 6                   # spread: a GRID x GRID grid; a cell is touched when 0.2% of it changed
CURVE_STEP = 0.5           # seconds per curve digit
CURVE_FULL = 0.30          # change share that maps to digit 9
HOOK_S = 0.5               # Muk's half second (storyboard.md §5)
SILENT_DB = -50.0          # RMS dBFS under which a half second counts as silent
BLACK_LUMA = 16            # mean grey level under which a frame counts as black
STILL_P90 = 0.01           # a golden whose main region's p90 change is below this is a still shot (G2 measures ~0)

# Regions as (name, top, bottom) fractions of the height. `codesweat` is the G1 stack (worksim/stack.py:
# top 1000 px, band 176 px, face the rest of 1920).
LAYOUTS: dict[str, list[tuple[str, float, float]]] = {
    "full": [("frame", 0.0, 1.0)],
    "codesweat": [("top", 0.0, 1000 / 1920), ("band", 1000 / 1920, 1176 / 1920), ("face", 1176 / 1920, 1.0)],
}


@dataclass
class Region:
    name: str
    active: float          # share of steps where the region changed at all
    p90: float             # 90th percentile of the changed share per step: how hard it moves when it moves
    spread: float          # mean grid cells touched per active step (of GRID*GRID): one widget vs the whole screen
    hook: float            # largest changed share in the first HOOK_S seconds
    curve: str             # one digit per CURVE_STEP: 0 still, 9 = CURVE_FULL or more of the region changed


@dataclass
class Shot:
    n: int
    start: float
    end: float
    frame: int             # first frame number in the source (from 0)
    motion: dict[str, int] = field(default_factory=dict)   # mean curve digit per region over the shot
    loud_db: float | None = None
    onsets_s: float | None = None


@dataclass
class Breakdown:
    file: str
    sha256: str
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    layout: str
    regions: list[Region]
    shots: list[Shot]
    black_start: bool                      # the very first frame is black (a dead hook)
    black_runs: list[list[float]]          # [start, end] of >= 0.5 s black stretches
    audio: bool
    lufs: float | None = None              # integrated loudness
    true_peak: float | None = None         # dBTP
    onsets_s: float | None = None          # sharp audio onsets per second (keystrokes, clicks, hits)
    loud_curve: list[float] = field(default_factory=list)   # RMS dBFS per CURVE_STEP
    silent_runs: list[list[float]] = field(default_factory=list)

    def region(self, name: str) -> Region | None:
        return next((r for r in self.regions if r.name == name), None)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> Breakdown:
        d = json.loads(text)
        d["regions"] = [Region(**r) for r in d["regions"]]
        d["shots"] = [Shot(**s) for s in d["shots"]]
        return cls(**d)


# ------------------------------------------------------------------ measuring -------------------------------------

def _frames(path: Path, w: int, h: int) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                          f"fps={STEP_FPS},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    n = len(out) // (w * h)
    return np.frombuffer(out[:n * w * h], np.uint8).reshape(n, h, w).astype(np.int16)


def _pcm(path: Path, rate: int = 16000) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate),
                        "-f", "s16le", "-"], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        return np.zeros(0, np.float32)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0


def _ebur128(path: Path) -> tuple[float | None, float | None]:
    p = subprocess.run(["ffmpeg", "-nostats", "-v", "info", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    lufs = peak = None
    summary = p.stderr.rpartition("Summary:")[2]
    for line in summary.splitlines():
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            lufs = _num(s.split()[1])
        elif s.startswith("Peak:") and "dBFS" in s:
            peak = _num(s.split()[1])
    return lufs, peak


def _num(s) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    return round(20 * math.log10(rms), 1) if rms > 1e-6 else -90.0


def onset_times(pcm: np.ndarray, rate: int = 16000) -> np.ndarray:
    """Times (s) of sharp hits: on the first difference of the signal (a cheap high-pass, so clicks and keystrokes
    stand out over a mastered typing bed or music), a 5 ms frame at least 6 dB over the median of the 100 ms before
    it, and at least 40 ms after the previous hit. G1 measures about 11.6 hits/s."""
    x = np.diff(pcm)
    hop = rate // 200
    n = len(x) // hop
    if n < 30:
        return np.zeros(0)
    db = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-6)
    out, last = [], -99
    for i in range(20, n):
        if db[i] - float(np.median(db[i - 20:i])) >= 6 and db[i] > -70 and i - last >= 8:
            out.append(i / 200)
            last = i
    return np.array(out)


def _runs(flags: list[bool], step: float, min_s: float) -> list[list[float]]:
    runs, start = [], None
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if (i - start) * step >= min_s:
                runs.append([round(start * step, 2), round(i * step, 2)])
            start = None
    return runs


def _region(name: str, frames: np.ndarray) -> Region:
    if len(frames) < 2:
        return Region(name, 0.0, 0.0, 0.0, 0.0, "")
    d = np.abs(np.diff(frames, axis=0)) > PIX_DELTA
    ch = d.mean(axis=(1, 2))
    gh, gw = d.shape[1] // GRID, d.shape[2] // GRID
    act = ch > ACTIVE
    spread = 0.0
    if gh and gw and act.any():
        cells = d[:, :gh * GRID, :gw * GRID].reshape(len(d), GRID, gh, GRID, gw).mean(axis=(2, 4)) > 0.002
        spread = float(cells.sum(axis=(1, 2))[act].mean())
    k = max(1, round(CURVE_STEP * STEP_FPS))
    curve = "".join(str(min(9, int(ch[i:i + k].max() / CURVE_FULL * 9))) for i in range(0, len(ch), k))
    hook_n = max(1, round(HOOK_S * STEP_FPS))
    return Region(name, round(float(act.mean()), 3), round(float(np.percentile(ch, 90)), 4), round(spread, 1),
                  round(float(ch[:hook_n].max()), 4), curve)


def _cuts(path: Path) -> list[tuple[float, float]]:
    try:   # reuse wonhee's shot detector (PySceneDetect); one shot when it finds no cut
        from wonhee.analyze.scenes import detect_shots
        return [(s / 1000, e / 1000) for s, e in detect_shots(path)]
    except Exception:  # noqa: BLE001  scenedetect missing or the file is odd: fall back to one shot
        return []


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure(path: str | Path, layout: str = "full") -> Breakdown:
    """Measure `path`. `layout` names the regions to track (`full`, or `codesweat` for the G1 stack)."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: use one of {sorted(LAYOUTS)}")
    path = Path(path).expanduser()
    pr = probe(path)
    w0, h0 = pr.width or 1080, pr.height or 1920
    w = THUMB_W
    h = max(2, int(round(THUMB_W * h0 / w0 / 2)) * 2)
    fr = _frames(path, w, h)
    dur = (pr.duration_ms or 0) / 1000 or len(fr) / STEP_FPS
    regions = [_region(n, fr[:, int(a * h):max(int(a * h) + 1, int(b * h))]) for n, a, b in LAYOUTS[layout]]
    luma = fr.mean(axis=(1, 2)) if len(fr) else np.zeros(0)
    black = [bool(v < BLACK_LUMA) for v in luma]

    pcm = _pcm(path)
    has_audio = bool(pcm.size) and float(np.abs(pcm).max()) > 1e-4
    lufs = peak = rate_all = None
    loud_curve: list[float] = []
    on = np.zeros(0)
    if has_audio:
        lufs, peak = _ebur128(path)
        on = onset_times(pcm)
        rate_all = round(len(on) / dur, 2) if dur else None
        k = int(16000 * CURVE_STEP)
        loud_curve = [_db(pcm[i:i + k]) for i in range(0, len(pcm), k)]

    fps = pr.fps
    cuts = _cuts(path) or [(0.0, round(dur, 3))]
    shots = []
    for i, (s, e) in enumerate(cuts, 1):
        lo, hi = int(s / CURVE_STEP), max(int(s / CURVE_STEP) + 1, int(math.ceil(e / CURVE_STEP)))
        motion = {r.name: round(float(np.mean([int(c) for c in r.curve[lo:hi]] or [0]))) for r in regions}
        sh = Shot(i, round(s, 3), round(e, 3), int(round(s * fps)) if fps else int(s * STEP_FPS), motion)
        if has_audio:
            seg = pcm[int(s * 16000):int(e * 16000)]
            sh.loud_db = _db(seg)
            sh.onsets_s = round(float(((on >= s) & (on < e)).sum()) / max(e - s, 1e-3), 2)
        shots.append(sh)
    return Breakdown(
        file=str(path), sha256=_sha256(path), duration=round(dur, 3), width=pr.width, height=pr.height,
        fps=round(fps, 3) if fps else None, layout=layout, regions=regions, shots=shots,
        black_start=bool(black[0]) if black else False, black_runs=_runs(black, 1 / STEP_FPS, 0.5),
        audio=has_audio, lufs=lufs, true_peak=peak, onsets_s=rate_all, loud_curve=loud_curve,
        silent_runs=_runs([v <= SILENT_DB for v in loud_curve], CURVE_STEP, 1.0) if has_audio else [],
    )


# ------------------------------------------------------------------ comparing -------------------------------------

@dataclass
class Check:
    name: str
    serves: str            # the must-have or rule it stands in for
    golden: str
    draft: str
    status: str            # pass | warn | fail
    why: str


def _ratio_check(name, serves, g, d, fail_below, warn_below, why_fail, fmt="{:.3f}") -> Check:
    gs, ds = (fmt.format(g) if g is not None else "-"), (fmt.format(d) if d is not None else "-")
    if g is None or d is None:
        return Check(name, serves, gs, ds, "warn", "not measurable on one of the files")
    if g <= 0:
        return Check(name, serves, gs, ds, "n/a", "the golden has none of this, so it is not the bar")
    r = d / g
    if r < fail_below:
        return Check(name, serves, gs, ds, "fail", f"{r:.0%} of the golden; {why_fail}")
    if r < warn_below:
        return Check(name, serves, gs, ds, "warn", f"{r:.0%} of the golden")
    return Check(name, serves, gs, ds, "pass", f"{r:.0%} of the golden")


def compare(golden: Breakdown, draft: Breakdown) -> list[Check]:
    """Measured checks of `draft` against `golden`. They catch what a still frame hides (a top half that never
    moves, a dead first half second, quiet or sparse typing). They cannot judge scene fit (M0), legibility or the
    joke: a pass here is necessary, not sufficient."""
    out: list[Check] = []
    main = "top" if golden.region("top") and draft.region("top") else "frame"
    g, d = golden.region(main), draft.region(main)
    if g is None or d is None:
        raise ValueError(f"both files need the same layout (golden {golden.layout}, draft {draft.layout})")
    if g.p90 < STILL_P90:
        # A still golden (the plane skit, G2: one locked shot) makes stillness the bar, not motion. Motion ratios
        # against it would be noise, so they are reported, not judged; the eye check decides.
        out.append(Check(f"{main} motion", "format is a still shot", f"{g.p90:.3f}", f"{d.p90:.3f}", "n/a",
                         "the golden is a still shot; motion is not measured against it"))
        main_motion = False
    else:
        main_motion = True
    # Calibration: G1 top p90 0.136 / spread 17.3 / hook 0.062; the five 2026-12-05 static dashboards reach at most
    # p90 0.039 (29%), spread 7.1 (41%), hook 0.021 (33%); the six operated reels at least 0.136 / 14.3 / 0.046.
    motion = [] if not main_motion else [_ratio_check(f"{main} motion (p90 change)", "M1 operated software, M9 complexity", g.p90, d.p90,
                            0.4, 0.7, "the picture barely moves: the static-dashboard miss of 2026-12-05"),
        _ratio_check(f"{main} spread (cells touched)", "M1/M2 cursor, typing and camera across the screen",
                     g.spread, d.spread, 0.6, 0.8, "change stays in one small widget", "{:.1f}"),
        _ratio_check(f"hook: {main} change in first {HOOK_S}s", "storyboard §5 the half second",
                     g.hook, d.hook, 0.5, 0.75, "the first half second is still")]
    out += motion
    if draft.black_start:
        out.append(Check("first frame", "storyboard §5", "black" if golden.black_start else "picture", "black",
                         "fail", "the reel opens on black: no fade-ins"))
    ratio = draft.duration / golden.duration if golden.duration else 1
    out.append(Check("duration", "M5 speed (the arc fits the length)", f"{golden.duration:.1f}s",
                     f"{draft.duration:.1f}s", "pass" if 0.75 <= ratio <= 1.35 else "warn", f"{ratio:.0%} of the golden"))
    if not draft.audio:
        out.append(Check("audio", "M7 loud keyboard", "yes" if golden.audio else "no", "none",
                         "fail" if golden.audio else "n/a", "silent file" if golden.audio else "the golden is silent too"))
    else:
        if golden.lufs is not None and draft.lufs is not None:
            gap = draft.lufs - golden.lufs
            st = "pass" if abs(gap) <= 2 else "warn" if abs(gap) <= 4 else "fail"
            out.append(Check("loudness (LUFS)", "M7 keep it loud", f"{golden.lufs:.1f}", f"{draft.lufs:.1f}", st,
                             f"{gap:+.1f} LU vs the golden"))
        if draft.true_peak is not None:
            out.append(Check("true peak (dBTP)", "mastering", f"{golden.true_peak}", f"{draft.true_peak}",
                             "pass" if draft.true_peak <= -0.5 else "warn", "keep it under -0.5 dBTP"))
        out.append(_ratio_check("typing hits (onsets/s)", "M7 clicks and keystrokes match the video",
                                golden.onsets_s, draft.onsets_s, 0.4, 0.7, "keystrokes are sparse", "{:.2f}"))
        if draft.silent_runs:
            out.append(Check("silent stretches", "M7 never silent", str(golden.silent_runs), str(draft.silent_runs),
                             "fail", "audio drops out for 1 s or more"))
    return out


def side_by_side(golden: str | Path, draft: str | Path, out: str | Path, height: int = 960) -> Path:
    """Golden (left) and draft (right) playing in sync at `height` px, with the draft's audio, padded to the longer
    of the two. Instagram's overlay zones are outlined in red on both (header y<140, action rail x>920 from y 760 to 1530,
    caption y>=1530 of a 1080x1920 frame). This replaces the 6-frame still sheet for anything that moves: a still
    sheet cannot show that nothing moves, which is how the 2026-12-05 dashboards passed review."""
    out = Path(out).expanduser()
    zones = ("drawbox=x=0:y=0:w=iw:h=ih*140/1920:color=red@0.7:t=2,"
             "drawbox=x=iw*920/1080:y=ih*760/1920:w=iw*160/1080:h=ih*770/1920:color=red@0.7:t=2,"
             "drawbox=x=0:y=ih*1530/1920:w=iw:h=ih*390/1920:color=red@0.7:t=2")
    w = int(round(height * 9 / 16 / 2)) * 2
    lane = f"fps=30,scale={w}:{height}:force_original_aspect_ratio=decrease,pad={w}:{height}:(ow-iw)/2:(oh-ih)/2,{zones},setsar=1"
    fc = (f"[0:v]{lane},tpad=stop=-1:stop_mode=clone[g];[1:v]{lane},tpad=stop=-1:stop_mode=clone[d];"
          f"[g][d]hstack=inputs=2,pad=iw+16:ih:8:0:color=black[v]")
    dur = max((probe(Path(p)).duration_ms or 0) for p in (golden, draft)) / 1000 or None
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(golden), "-i", str(draft), "-filter_complex", fc,
           "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    subprocess.run(cmd + [str(out)], check=True)
    return out


def verdict(checks: list[Check]) -> str:
    if any(c.status == "fail" for c in checks):
        return "fail"
    return "warn" if any(c.status == "warn" for c in checks) else "pass"


def compare_md(golden: Breakdown, draft: Breakdown, checks: list[Check]) -> str:
    rows = ["| check | stands in for | golden | draft | result | why |", "|---|---|---|---|---|---|"]
    rows += [f"| {c.name} | {c.serves} | {c.golden} | {c.draft} | **{c.status}** | {c.why} |" for c in checks]
    gm, dm = golden.region("top") or golden.region("frame"), draft.region("top") or draft.region("frame")
    return "\n".join([
        f"# Measured compare: {verdict(checks)}", "",
        f"- golden: `{golden.file}`", f"- draft: `{draft.file}`", "",
        *rows, "",
        "Motion curves (one digit per 0.5 s, 0 still, 9 = 30% or more of the region changed):", "",
        f"    golden {gm.name:<5} {gm.curve}", f"    draft  {dm.name:<5} {dm.curve}", "",
        "Watch the side-by-side video (golden left, draft right, in sync, Instagram zones outlined) before deciding: "
        "a still frame cannot show rhythm, typing or camera. "
        "These are measured proxies. A pass does not mean the scene fits the caption (M0), reads on a phone, or is "
        "funny: still watch the golden, then the draft. A fail means a reviewer must not pass it without saying why.",
    ])


# ------------------------------------------------------------------ VIDEO.md package ------------------------------

def _tokens(text: str) -> int:
    return len(text) // 4 + 1


def _doc(meta: dict, body: str) -> str:
    import yaml
    meta = {**meta, "tokens": _tokens(body)}
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---\n\n" + body.rstrip() + "\n"


def _slug(stem: str) -> str:
    import re
    s = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return (re.sub(r"-{2,}", "-", s)[:64].strip("-")) or "video"


def timeline_line(s: Shot) -> str:
    parts = [f"#{s.n:02d} {s.start:.1f}-{s.end:.1f}", f"frame @{s.frame}",
             "motion " + " ".join(f"{k} {v}" for k, v in s.motion.items())]
    if s.loud_db is not None:
        parts.append(f"loud {s.loud_db:.0f} dBFS")
    if s.onsets_s is not None:
        parts.append(f"onsets {s.onsets_s:.1f}/s")
    return " | ".join(parts)


def write_package(bd: Breakdown, out: str | Path, name: str | None = None) -> Path:
    """Write `bd` as a VIDEO.md package (github.com/videomd/videomd, version 1) in `out`: the card, a map, one
    timeline line per shot, a rhythm file and one file per shot. All keys are measured, so none carries `~`."""
    root = Path(out).expanduser()
    (root / "video" / "shots").mkdir(parents=True, exist_ok=True)
    name = _slug(name or Path(bd.file).stem)
    top = bd.region("top") or bd.region("frame")
    desc = (f"Measured breakdown of {Path(bd.file).name}: {bd.duration:.1f}s, {len(bd.shots)} shot(s), "
            f"{bd.layout} layout; {top.name} moves in {top.active:.0%} of steps (p90 {top.p90:.3f})"
            + (f", {bd.lufs:.1f} LUFS, {bd.onsets_s:.1f} onsets/s." if bd.audio and bd.lufs is not None else
               ", no audio." if not bd.audio else "."))
    card = {"videomd": 1, "name": name, "description": desc,
            "source": {"file": Path(bd.file).name, "sha256": bd.sha256, "duration": bd.duration,
                       **({"size": f"{bd.width}x{bd.height}"} if bd.width and bd.height else {}),
                       **({"fps": bd.fps} if bd.fps else {})},
            "shots": len(bd.shots), "lang": "en", "readers": ["tools"], "x-wonhee-layout": bd.layout}

    tl_body = "\n".join([
        "# Timeline", "",
        "One shot per line: `#<n> start-end (s) | key value | ...`. Every key is measured (none ends in `~`).",
        "`frame` first source frame (from 0) · `motion` mean change digit per region (0 still - 9 heavy) · "
        "`loud` RMS level · `onsets` sharp audio hits per second (keystrokes, clicks).", "",
        "```videomd-timeline", *[timeline_line(s) for s in bd.shots], "```"])
    (root / "video" / "timeline.md").write_text(_doc({"videomd": 1, "part": "timeline", "shots": len(bd.shots)},
                                                     tl_body))
    rh = ["# Rhythm", "", f"Change curves, one digit per {CURVE_STEP}s (0 still, 9 = {CURVE_FULL:.0%} or more of the "
          "region changed since the previous analysis frame):", ""]
    for r in bd.regions:
        rh += [f"    {r.name:<6} {r.curve}"]
    rh += ["", "| region | active steps | p90 change | spread (of 36 cells) | first 0.5 s |", "|---|---|---|---|---|"]
    rh += [f"| {r.name} | {r.active:.0%} | {r.p90:.3f} | {r.spread:.1f} | {r.hook:.3f} |" for r in bd.regions]
    rh += ["", f"Cuts: {max(0, len(bd.shots) - 1)}; black first frame: {'yes' if bd.black_start else 'no'}; "
           f"black stretches: {bd.black_runs or 'none'}."]
    (root / "video" / "rhythm.md").write_text(_doc({"videomd": 1, "part": "x-rhythm"}, "\n".join(rh)))
    so = ["# Sound", ""]
    if bd.audio:
        so += [f"Integrated {bd.lufs} LUFS, true peak {bd.true_peak} dBTP, {bd.onsets_s} onsets/s.", "",
               f"Level per {CURVE_STEP}s (RMS dBFS): " + " ".join(f"{v:.0f}" for v in bd.loud_curve), "",
               f"Silent stretches (>= 1 s under {SILENT_DB:.0f} dBFS): {bd.silent_runs or 'none'}."]
    else:
        so += ["No audio stream, or the audio is silent."]
    (root / "video" / "sound.md").write_text(_doc({"videomd": 1, "part": "sound"}, "\n".join(so)))
    for s in bd.shots:
        body = "\n".join([f"# Shot {s.n:02d}", "", f"{s.start:.3f}s - {s.end:.3f}s, first frame @{s.frame}.",
                          "Motion per region: " + ", ".join(f"{k} {v}" for k, v in s.motion.items()) + "."]
                         + ([f"Level {s.loud_db} dBFS, {s.onsets_s} onsets/s."] if s.loud_db is not None else []))
        (root / "video" / "shots" / f"{s.n:02d}.md").write_text(_doc(
            {"videomd": 1, "part": "shot", "shot": s.n, "time": [s.start, s.end]}, body))
    (root / "breakdown.json").write_text(bd.to_json())

    def size(p: str) -> int:
        return _tokens((root / p).read_text())
    mp = [f"video/timeline.md | {size('video/timeline.md')} | one line per shot: cuts, frame numbers, motion, "
          "loudness · read first for any timing question",
          f"video/rhythm.md | {size('video/rhythm.md')} | change curves and motion stats per region · is it moving, "
          "where, how hard; the hook",
          f"video/sound.md | {size('video/sound.md')} | loudness, peak, typing-hit rate, silences · audio questions",
          "video/shots/*.md | - | one file per shot · only to cite one shot",
          f"breakdown.json | {size('breakdown.json')} | every number above as data · for code, not for reading"]
    body = "\n".join([
        f"# {Path(bd.file).name}", "", desc, "",
        "Read this card, then the map; open only the file a question needs. Numbers are measured by "
        "`wonhee breakdown` (CPU, no model). Compare a draft against a golden with `wonhee breakdown DRAFT --golden GOLDEN`.", "",
        "## Map", "", "```videomd-map", *mp, "```"])
    (root / "VIDEO.md").write_text("---\n" + __import__("yaml").safe_dump(card, sort_keys=False, allow_unicode=True)
                                   + "---\n\n" + body + "\n")
    return root
