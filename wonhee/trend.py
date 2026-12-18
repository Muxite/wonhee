"""Trend reels: pin the facts before cutting, then cap the rounds (docs/playbooks/trend.md).

Why: the wakeup-christmas trend reel (2026-12-13..18) took 21 versions because nothing was pinned before cutting.
The refs' timing relative to the drop was re-read by eye every round; the preview bed put the drop at 3.64 s instead
of ~6.0 s for seven versions (nobody aligned the bed to the refs); a stock clip was trusted by its file name ("O'Pry
snap.mp4" has no snap); and Muk's taste notes were asked one per round. So:

- `pin` measures everything once and writes `<project>/pin/`: per-ref drop (the existing beat map's gap-end drop),
  beat period (the beat grid), shot cuts (PySceneDetect), a 5 fps contact sheet; every ref's audio aligned to the
  first by FFT cross-correlation; a timing table relative to the drop with a median consensus; a contact sheet and
  probe of every input clip; the five taste questions for Muk in one file; `pin.json` with input hashes.
- `build` (`v1`) turns the pin into a `cut beats` spec on the consensus timeline with the bed placed so the drop
  lands where the refs put it, and renders it with the existing engine (wonhee/edit/beats.py). No new renderer.
- `reel.json` holds the project's versions and a cap of 3. Render 3 sets state `decide` and writes DECIDE.md (ship as
  a trial reel or drop it); render 4 needs `--over-cap "<Muk's reason>"`, which is recorded. `cut beats` honours the
  same gate, and refuses a `kind: "trend"` project with no pin unless `--no-pin "<why>"`.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wonhee.fsutil import write_atomic

CAP = 3
SR = 22050
SAME_SOUND = 0.3       # normalised xcorr peak under this: not the same recording of the sound
BEAT_OCTAVE = (0.4, 0.8)  # beat periods are folded into this range (75-150 BPM) before taking the median
CLUSTER_S = 0.15       # cuts from different refs within this of each other are the same edit beat
SHEET_FPS = 5.0        # refs are studied at 5 fps (1 fps misses 1-6 frame events)
DECIDE_MSG = "v3 = last version: ship as trial reel or drop; flag to Muk"


class TrendError(ValueError):
    pass


# ---- project state (reel.json) ---------------------------------------------------------------------------------

def find_project(start: Path, depth: int = 4) -> Path | None:
    """The nearest folder at or above `start` (a few levels) that holds a reel.json."""
    p = Path(start).resolve()
    p = p if p.is_dir() else p.parent
    for _ in range(depth):
        if (p / "reel.json").is_file():
            return p
        if p.parent == p:
            break
        p = p.parent
    return None


def load_reel(proj: Path) -> dict:
    f = Path(proj) / "reel.json"
    r = json.loads(f.read_text()) if f.is_file() else {}
    r.setdefault("kind", "trend")
    r.setdefault("versions", [])
    r.setdefault("cap", CAP)
    r.setdefault("state", "open")
    r.setdefault("log", [])
    return r


def save_reel(proj: Path, r: dict) -> None:
    write_atomic(Path(proj) / "reel.json", json.dumps(r, indent=1) + "\n")


def pinned(proj: Path) -> bool:
    f = Path(proj) / "pin" / "pin.json"
    try:
        return json.loads(f.read_text()).get("status") == "pinned"
    except (OSError, json.JSONDecodeError):
        return False


def gate(proj: Path, *, no_pin: str | None = None, over_cap: str | None = None) -> list[str]:
    """Raise TrendError when this project may not render now; return notes to print when it may."""
    r = load_reel(proj)
    notes = []
    if r["kind"] == "trend" and not pinned(proj):
        if not no_pin:
            raise TrendError(f"{proj}: trend reel with no pin/pin.json. Pin the facts first: "
                             f"wonhee trend pin {proj} --ref ... --clip ...  (or --no-pin \"<why>\")")
        notes.append(f"NO PIN: rendering a trend reel without a pin ({no_pin}); logged in reel.json")
    n = len(r["versions"]) + 1
    if n > r["cap"]:
        if not over_cap:
            raise TrendError(f"{proj}: v{n} refused, the cap is {r['cap']} versions (state {r['state']}). "
                             f"{DECIDE_MSG}. Only with Muk's reason: --over-cap \"<reason from Muk>\"")
        notes.append(f"OVER CAP: v{n} past the cap of {r['cap']} ({over_cap}); recorded in reel.json")
    return notes


def record(proj: Path, *, spec: Path | None, out: str | None, no_pin: str | None = None,
           over_cap: str | None = None, via: str = "cut beats") -> str:
    """Append the render that just finished; at the cap set state `decide` and write DECIDE.md."""
    r = load_reel(proj)
    n = len(r["versions"]) + 1
    v = {"n": n, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "via": via,
         "spec": str(spec) if spec else None, "out": out}
    if no_pin:
        v["no_pin"] = no_pin
        r["log"].append({"at": v["at"], "event": "no_pin", "why": no_pin, "version": n})
    if over_cap:
        v["over_cap"] = over_cap
        r["log"].append({"at": v["at"], "event": "over_cap", "why": over_cap, "version": n})
    r["versions"].append(v)
    msg = f"reel.json: v{n} of {r['cap']}"
    if n == r["cap"]:
        r["state"] = "decide"
        write_atomic(Path(proj) / "DECIDE.md",
                     f"# Decide: {Path(proj).name}\n\n**{DECIDE_MSG}.**\n\n"
                     f"- versions: {', '.join(str(x['out']) for x in r['versions'])}\n"
                     f"- latest: {out}\n- options: ship v{n} as a trial reel, or drop the reel.\n"
                     f"- a v{n + 1} renders only with `--over-cap \"<reason from Muk>\"` (recorded in reel.json).\n")
        bar = "!" * 72
        msg = f"{bar}\n!!! {DECIDE_MSG.upper()}\n!!! wrote {Path(proj) / 'DECIDE.md'}\n{bar}"
    elif n > r["cap"]:
        r["state"] = "over_cap"
    else:
        r["state"] = "building"
    save_reel(proj, r)
    return msg


# ---- measurements ----------------------------------------------------------------------------------------------

def load_audio(path: Path) -> np.ndarray:
    from wonhee.analyze.beats import load_audio as _load
    try:
        return _load(path, SR)
    except Exception:  # noqa: BLE001  no audio stream: an empty signal, reported as such
        return np.zeros(0, np.float32)


def detect_drop(y: np.ndarray) -> dict:
    """The drop of a trend sound: the end of the longest quiet gap inside the song (the pre-drop silence), taken as the
    best-scoring drop candidate at most 0.15 s after it; with no gap, the beat map's first strong drop. Plus the beat
    period from the beat grid (least-squares fit), falling back to the tracker's median beat."""
    from wonhee.analyze import beatgrid
    from wonhee.analyze.beats import analyze_beats
    bm = analyze_beats(y=y, sr=SR)
    drop, why, gap = None, "", None
    inner = bm.inner_gaps
    if inner:
        gap = max(inner, key=lambda g: g[1] - g[0])
        # the gap's end is an RMS frame (~23 ms early) and the beat map snaps drops to tracked beats (tens of ms off),
        # so the drop is the first sample near the gap's end that rises well over the gap's own level
        a, b = int(gap[0] * SR), int(gap[1] * SR)
        floor = float(np.sqrt(np.mean(y[a:b] ** 2))) if b > a else 0.0
        lo, hi = max(0, b - int(0.06 * SR)), min(len(y), b + int(0.25 * SR))
        seg = np.abs(y[lo:hi])
        drop = gap[1]
        if seg.size:
            thr = max(8 * floor, 0.2 * float(seg.max()))
            over = np.flatnonzero(seg > thr)
            if over.size:
                drop = (lo + int(over[0])) / SR
        why = f"attack after the quiet gap {gap[0]:.2f}-{gap[1]:.2f} s"
    elif bm.main_drop is not None:
        drop, why = bm.main_drop, "first strong energy step (no quiet gap)"
    period, grid_why = None, None
    try:
        g = beatgrid.measure("", y=y)
        period, grid_why = g.grid.period, g.why
    except ValueError as e:
        grid_why = str(e)
    if period is None and bm.period:
        period = bm.period
    return {"drop": None if drop is None else round(float(drop), 3), "why": why,
            "gap": None if gap is None else [round(gap[0], 3), round(gap[1], 3)],
            "candidates": bm.drops, "period": None if period is None else round(float(period), 4),
            "bpm": None if not period else round(60 / period, 2), "grid": grid_why, "duration": bm.duration}


def xcorr(ref: np.ndarray, sig: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """(offset s, peak) of `sig` against `ref` by FFT cross-correlation. offset > 0: the same sound comes `offset`
    seconds later in sig than in ref. peak is the normalised correlation at that lag (1 = identical over the overlap,
    under ~0.3 = probably not the same sound)."""
    if not len(ref) or not len(sig):
        return 0.0, 0.0
    a = (ref - ref.mean()).astype(np.float64)
    b = (sig - sig.mean()).astype(np.float64)
    n = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.concatenate([np.arange(0, n // 2), np.arange(-n // 2, 0)])
    ok = (lags > -len(a)) & (lags < len(b))
    i = int(np.flatnonzero(ok)[np.argmax(cc[ok])])
    lag = int(lags[i])
    shift = 0.0  # sub-sample by a parabola through the peak
    y0, y1, y2 = cc[(i - 1) % n], cc[i], cc[(i + 1) % n]
    den = y0 - 2 * y1 + y2
    if den < 0:
        shift = 0.5 * (y0 - y2) / den
    # peak: Pearson correlation over the overlap at that lag
    if lag >= 0:
        sa, sb = a[:max(0, min(len(a), len(b) - lag))], b[lag:lag + len(a)]
    else:
        sa, sb = a[-lag:-lag + len(b)], b[:max(0, min(len(b), len(a) + lag))]
    m = min(len(sa), len(sb))
    sa, sb = sa[:m], sb[:m]
    den2 = float(np.sqrt((sa ** 2).sum() * (sb ** 2).sum()))
    peak = float((sa * sb).sum() / den2) if den2 > 0 else 0.0
    return (lag + shift) / sr, peak


def shot_cuts(path: Path) -> list[float]:
    """Shot-cut times (s) from PySceneDetect (wonhee.analyze.scenes); [] when it finds none or cannot run."""
    try:
        from wonhee.analyze.scenes import detect_shots
        return [round(s / 1000, 3) for s, _ in detect_shots(path)][1:]
    except Exception:  # noqa: BLE001  scenedetect missing or an odd file: no cuts measured
        return []


def fold(period: float) -> float:
    lo, hi = BEAT_OCTAVE
    while period < lo:
        period *= 2
    while period >= hi:
        period /= 2
    return period


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def consensus(rel_cuts: list[list[float]], tol: float = CLUSTER_S) -> list[dict]:
    """Cluster every ref's cut times (relative to its drop) across refs; each cluster gets its median, its support
    (how many refs cut there) and whether at least half the refs agree (`consensus`)."""
    pts = sorted((t, k) for k, cuts in enumerate(rel_cuts) for t in cuts)
    groups: list[list[tuple[float, int]]] = []
    for t, k in pts:
        if groups and t - groups[-1][-1][0] <= tol and k not in {kk for _, kk in groups[-1]}:
            groups[-1].append((t, k))
        else:
            groups.append([(t, k)])
    need = max(1, math.ceil(len(rel_cuts) / 2))
    return [{"rel": round(float(np.median([t for t, _ in g])), 3), "support": len(g),
             "refs": sorted(k for _, k in g), "consensus": len(g) >= need} for g in groups]


# ---- pin -------------------------------------------------------------------------------------------------------

@dataclass
class Ref:
    src: str
    file: Path


def _fetch(src: str, dest: Path) -> Path:
    """A ref is a file, or a URL fetched with the study's yt-dlp fetch (no new downloader)."""
    if src.startswith(("http://", "https://")):
        from wonhee.analyze.study import _slug, fetch
        f, _ = fetch(src, dest / _slug(src))
        return f
    p = Path(src).expanduser()
    if not p.is_file():
        raise TrendError(f"no such ref: {p}")
    return p.resolve()


def _clip_info(path: Path, out: Path) -> dict:
    from wonhee import media, sponge
    pr = media.probe(path)
    sp = sponge.probe(path)
    dur = (pr.duration_ms or 0) / 1000
    fps = min(SHEET_FPS, max(0.5, 60 / dur)) if dur else 1.0
    sheets = [str(p) for p in sponge.sheets(path, out, fps=fps, cols=10, rows=6, tile_w=144)] if dur else []
    return {"file": str(path), "sha256": sha256(path), "duration": round(dur, 3), "fps": pr.fps and round(pr.fps, 3),
            "size": [pr.width, pr.height], "audio": sp["audio"], "sheets": sheets, "sheet_fps": round(fps, 3)}


def pin(proj: Path, refs: list[str], clips: list[str], bed: str | None = None, progress=None) -> dict:
    from wonhee import sponge
    say = progress or (lambda m: None)
    proj = Path(proj).expanduser().resolve()
    if not refs:
        raise TrendError("give at least one --ref (the trend's examples)")
    out = proj / "pin"
    out.mkdir(parents=True, exist_ok=True)
    rs = [Ref(s, _fetch(s, out / "refs")) for s in refs]
    clip_paths = [Path(c).expanduser().resolve() for c in clips]
    for c in clip_paths:
        if not c.is_file():
            raise TrendError(f"no such clip: {c}")
    audios = []
    rows = []
    for k, r in enumerate(rs):
        say(f"ref {k + 1}/{len(rs)}: {r.file.name}")
        y = load_audio(r.file)
        d = detect_drop(y) if len(y) > SR * 2 else {"drop": None, "why": "no audio", "period": None, "bpm": None,
                                                     "gap": None, "candidates": [], "duration": None}
        audios.append(y)
        off, peak = (0.0, 1.0) if k == 0 else xcorr(audios[0], y)
        sheet_dir = out / "sheets" / f"ref{k + 1:02d}"
        sheets = [str(p) for p in sponge.sheets(r.file, sheet_dir, fps=SHEET_FPS, cols=10, rows=6, tile_w=144)]
        cuts = shot_cuts(r.file)
        rows.append({"n": k + 1, "src": r.src, "file": str(r.file), "sha256": sha256(r.file),
                     "duration": d.get("duration") or sponge.probe(r.file)["duration"], **d,
                     "offset_to_ref1": round(off, 4), "xcorr_peak": round(peak, 3), "cuts": cuts, "sheets": sheets})
    # every pair, so an outlier first ref (another edit or speed of the sound) is visible: the anchor is the ref that
    # matches the others best; offsets to ref 1 are kept as asked, offsets to the anchor are the usable ones
    n = len(rows)
    mat = [[(0.0, 1.0) if i == j else xcorr(audios[i], audios[j]) for j in range(n)] for i in range(n)]
    med = [float(np.median([mat[i][j][1] for j in range(n) if j != i])) if n > 1 else 1.0 for i in range(n)]
    anchor = int(np.argmax(med))
    for j, r in enumerate(rows):
        r["offset_to_anchor"], r["xcorr_peak_anchor"] = round(mat[anchor][j][0], 4), round(mat[anchor][j][1], 3)
        r["same_sound"] = bool(mat[anchor][j][1] >= SAME_SOUND)
    d0 = rows[0]["drop"]
    for r in rows:  # the drop-implied offset is a check on the xcorr: the same song puts the drop at the same moment
        r["drop_offset_to_ref1"] = None if r["drop"] is None or d0 is None else round(r["drop"] - d0, 3)
        r["events"] = ([{"t": r["drop"], "kind": "drop"}]
                       + ([{"t": r["gap"][0], "kind": "gap_start"}] if r.get("gap") else [])
                       + [{"t": c, "kind": "cut"} for c in r["cuts"]])
        for e in r["events"]:
            e["rel"] = None if r["drop"] is None else round(e["t"] - r["drop"], 3)
        r["events"].sort(key=lambda e: e["t"])
    # the consensus comes from the refs that carry the same recording of the sound as the anchor
    good = [r for r in rows if r["drop"] is not None and r["same_sound"]]
    if not good:
        raise TrendError("no drop found in any ref's audio; pin by hand (see the sheets) before cutting")
    drop_at = round(float(np.median([r["drop"] for r in good])), 3)
    length = round(float(np.median([r["duration"] for r in good])), 3)
    # refs measure the beat at different multiples (0.5x / 2x): fold each into one octave before the median
    periods = [fold(r["period"]) for r in good if r["period"]]
    period = round(float(np.median(periods)), 4) if periods else None
    gaps = [r["gap"][0] - r["drop"] for r in good if r.get("gap")]
    timeline = consensus([[c - r["drop"] for c in r["cuts"]] for r in good])
    for k in timeline:  # cluster indices -> ref numbers as the table shows them
        k["refs"] = [good[i]["n"] for i in k["refs"]]
    cons = {"drop_at": drop_at, "length": length, "period": period, "bpm": period and round(60 / period, 2),
            "gap_start_rel": round(float(np.median(gaps)), 3) if gaps else None, "n_refs": len(good),
            "anchor": anchor + 1, "outliers": [r["n"] for r in rows if not r["same_sound"]],
            "xcorr_peaks": [[round(mat[i][j][1], 3) for j in range(n)] for i in range(n)],
            "cuts": timeline, "drop_spread": round(float(np.ptp([r["drop"] for r in good])), 3)}
    say("clips")
    clip_rows = [{"n": k + 1, **_clip_info(c, out / "clips" / f"{k + 1:02d}_{c.stem[:40]}")}
                 for k, c in enumerate(clip_paths)]
    # default bed: a ref with the shared recording that has enough lead-in to put its drop at drop_at (a bed can't
    # start before 0) and the most music after the drop; else the anchor
    lead = [r for r in good if r["drop"] >= drop_at - 1 / 60]
    ra = max(lead, key=lambda r: r["duration"] - r["drop"]) if lead else rows[anchor]
    bed_file = Path(bed).expanduser().resolve() if bed else Path(ra["file"])
    bd = detect_drop(load_audio(bed_file)) if bed else {"drop": ra["drop"], "why": f"ref {ra['n']}: {ra['why']}"}
    timing = {"refs": [{k: r[k] for k in ("n", "src", "file", "drop", "why", "gap", "period", "bpm", "duration",
                                           "offset_to_ref1", "drop_offset_to_ref1", "xcorr_peak", "offset_to_anchor",
                                           "xcorr_peak_anchor", "same_sound", "events")}
                       for r in rows], "consensus": cons}
    write_atomic(out / "timing.json", json.dumps(timing, indent=1) + "\n")
    write_atomic(out / "timing.md", timing_md(timing))
    write_atomic(out / "taste_questions.md", taste_questions(proj, timing, clip_rows))
    p = {"status": "pinned", "pinned_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "project": str(proj),
         "refs": rows, "clips": clip_rows, "consensus": cons,
         "bed": {"file": str(bed_file), "sha256": sha256(bed_file), "drop": bd["drop"], "why": bd["why"]},
         "inputs_sha256": hashlib.sha256("".join(sorted([r["sha256"] for r in rows] + [c["sha256"] for c in clip_rows]))
                                         .encode()).hexdigest()}
    write_atomic(out / "pin.json", json.dumps(p, indent=1) + "\n")
    r = load_reel(proj)
    r["kind"] = r.get("kind") or "trend"
    if r["state"] == "open":
        r["state"] = "pinned"
    r["log"].append({"at": p["pinned_at"], "event": "pinned", "inputs_sha256": p["inputs_sha256"]})
    save_reel(proj, r)
    return p


def timing_md(t: dict) -> str:
    c = t["consensus"]
    L = [f"# Trend timing (pinned)", "",
         f"Consensus: drop at **{c['drop_at']:.2f} s** of the reel (median of {c['n_refs']} refs, spread "
         f"{c['drop_spread']:.2f} s); beat {c['period']} s ({c['bpm']} BPM); reel length {c['length']:.2f} s"
         + (f"; quiet gap starts {c['gap_start_rel']:+.2f} s before the drop" if c["gap_start_rel"] is not None else "")
         + ".", "",
         "## Refs", "", f"Anchor (best match to the others): ref {c['anchor']}."
         + (f" **Not the same recording of the sound (xcorr peak < {SAME_SOUND}): ref "
            f"{', '.join(map(str, c['outliers']))}**: another edit or speed; trust its own drop, not its offset."
            if c["outliers"] else ""), "",
         "| # | ref | drop (s) | why | beat (s) | offset to ref 1 (xcorr, peak) | drop-implied | offset to anchor "
         "(xcorr, peak) | anchor drop-implied |", "|---|---|---|---|---|---|---|---|---|"]
    da = t["refs"][c["anchor"] - 1]["drop"]
    for r in t["refs"]:
        L.append(f"| {r['n']} | {Path(r['file']).name} | {r['drop']} | {r['why']} | {r['period']} | "
                 f"{r['offset_to_ref1']:+.3f} ({r['xcorr_peak']}) | {r['drop_offset_to_ref1']} | "
                 f"{r['offset_to_anchor']:+.3f} ({r['xcorr_peak_anchor']}) | "
                 f"{None if r['drop'] is None or da is None else round(r['drop'] - da, 3)} |")
    L += ["", "Offsets: + means the same sound comes later in that ref than in ref 1. When the xcorr offset and the "
          "drop-implied offset disagree by more than a frame (0.033 s), one of the two drops or a different edit of "
          "the sound is suspect: look at the sheets.", "", "## Events relative to each ref's drop (t - drop, s)", ""]
    for r in t["refs"]:
        ev = ", ".join(f"{e['kind']} {e['rel']:+.2f}" for e in r["events"] if e["rel"] is not None)
        L.append(f"- ref {r['n']} ({Path(r['file']).name}): {ev or 'no drop'}")
    L += ["", "## Consensus timeline (median per cluster; t in the reel = drop_at + rel)", "",
          "| rel (s) | reel t (s) | refs cutting here | consensus |", "|---|---|---|---|"]
    for k in c["cuts"]:
        L.append(f"| {k['rel']:+.2f} | {c['drop_at'] + k['rel']:.2f} | {k['support']} ({', '.join(map(str, k['refs']))}) "
                 f"| {'yes' if k['consensus'] else 'no'} |")
    return "\n".join(L) + "\n"


def taste_questions(proj: Path, t: dict, clips: list[dict]) -> str:
    c = t["consensus"]
    pre = [k for k in c["cuts"] if k["consensus"] and k["rel"] < 0]
    post = [k for k in c["cuts"] if k["consensus"] and k["rel"] >= 0]
    cl = "\n".join(f"  - clip {x['n']}: `{Path(x['file']).name}` {x['duration']} s, {x['size'][0]}x{x['size'][1]}, "
                   f"{x['fps']} fps, {'audio' if x['audio'] else 'NO audio'}; sheet `{x['sheets'][0] if x['sheets'] else '-'}`"
                   for x in clips) or "  - (no clips given)"
    return f"""# Taste questions for Muk: {Path(proj).name}

All five at once, answered before v1 is judged (not one per round). Prefilled with what the pin measured.

1. **Hook: what is on screen at 0.0 s?** The refs hold {len(pre)} agreed cut(s) before the drop at {c['drop_at']:.2f} s
   ({', '.join(f"{c['drop_at'] + k['rel']:.2f} s" for k in pre) or 'none: one held shot'}). Which shot opens, and is it
   face-down / the setup?
2. **Payoff: what lands on the drop ({c['drop_at']:.2f} s)?** After it the refs cut {len(post)} time(s) in agreement
   (beat {c['period']} s). Which clip is the payoff, and has it been checked on its contact sheet (not its file name)?
3. **Captions: text and length.** Exact words per caption, how many, and how long each stays (the refs' pre-drop cuts
   above are where a caption would swap).
4. **Ending: how does it end?** Reel length in the refs: {c['length']:.2f} s. Hold, loop back to the start, or a last
   beat card?
5. **Who films what / which clips are yours?** Clips given to the pin:
{cl}
   Which are yours, which are stock, and what still has to be filmed?
"""


# ---- build (v1) ------------------------------------------------------------------------------------------------

def plan_shots(p: dict, timing: dict) -> tuple[list[dict], list[str]]:
    """Segments on the consensus timeline, one per clip. Boundaries are the consensus cuts plus the drop; when there
    are more segments than clips, the least-supported boundaries go first (never the drop)."""
    c = timing["consensus"]
    D, L = c["drop_at"], c["length"]
    clips = p["clips"]
    if not clips:
        raise TrendError("the pin has no clips: pin again with --clip")
    bounds = {round(D, 3): 99}
    for k in c["cuts"]:
        t = round(D + k["rel"], 3)
        if 0.2 < t < L - 0.2 and all(abs(t - b) > 0.2 for b in bounds):
            bounds[t] = k["support"] + (0.5 if k["consensus"] else 0)
    while len(bounds) + 1 > len(clips) and len(bounds) > 1:
        weakest = min((b for b in bounds if bounds[b] != 99), key=lambda b: (bounds[b], -abs(b - D)))
        del bounds[weakest]
    edges = [0.0] + sorted(bounds) + [L]
    notes = []
    if len(edges) - 1 < len(clips):
        notes.append(f"{len(clips) - (len(edges) - 1)} clip(s) unused: the refs agree on only {len(edges) - 1} shots")
    shots = []
    for k in range(len(edges) - 1):
        cl = clips[k]
        dur = round(edges[k + 1] - edges[k], 4)
        if cl["duration"] and cl["duration"] < dur:
            notes.append(f"clip {cl['n']} ({Path(cl['file']).name}) is {cl['duration']} s for a {dur} s shot: "
                         f"its last frame holds")
        shots.append({"src": cl["file"], "in": 0.0, "dur": dur})
    return shots, notes


def build_spec(proj: Path, n: int) -> tuple[Path, list[str]]:
    proj = Path(proj).resolve()
    if not pinned(proj):
        raise TrendError(f"{proj}: no pin/pin.json. Run: wonhee trend pin {proj} --ref ... --clip ...")
    p = json.loads((proj / "pin" / "pin.json").read_text())
    timing = json.loads((proj / "pin" / "timing.json").read_text())
    c = timing["consensus"]
    shots, notes = plan_shots(p, timing)
    bed = p["bed"]
    if bed["drop"] is None:
        raise TrendError("the bed has no measured drop; pin with --bed <a file with the trend sound>")
    a_in = round(bed["drop"] - c["drop_at"], 4)
    length = c["length"]
    if a_in < -1 / 60:
        notes.append(f"WARN the bed's drop ({bed['drop']} s) is earlier than the refs' ({c['drop_at']} s): the reel "
                     f"starts {-a_in:.2f} s late in the song instead, so the drop lands at {bed['drop']} s. Pin a "
                     f"bed with more lead-in.")
    a_in = max(0.0, a_in)
    from wonhee.analyze.beats import load_audio as _la
    bed_len = len(_la(bed["file"])) / 22050
    if bed_len - a_in < length:
        notes.append(f"length cut to the bed: {bed_len - a_in:.2f} s of bed after its in point")
        length = round(bed_len - a_in, 3)
    spec = {"name": f"{proj.name}_v{n}", "version": f"v{n}", "size": [1080, 1920], "fps": 30,
            "length": length, "audio": {"src": bed["file"], "in": a_in, "loudnorm": -9, "fade_out": 0.3},
            "shots": shots, "_trend": {"drop_at": c["drop_at"], "bed_drop": bed["drop"],
                                       "drop_lands_at": round(bed["drop"] - a_in, 3)}}
    if c.get("period"):
        spec["beat"] = c["period"]
    dst = proj / "work" / f"v{n}_beats.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(dst, json.dumps(spec, indent=1) + "\n")
    return dst, notes
