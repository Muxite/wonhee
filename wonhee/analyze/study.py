"""`wonhee study`: the standard two-pass procedure for learning from a reference reel (Muk, 2026-12-13).

Pass 1 (`watch.py`): a Gemini video model watches the whole reel with its sound, through a frame strip that samples
it at 10 fps or more (default sampling, about 1 fps, saw 0 of 12 one-frame cards in calibration; the strip saw all
12). It names what happens: the story, the clips and where they come from, every caption, every edit.

Pass 2 (`ledger.py`): every decoded frame is measured. Cuts, jump cuts, dips (frames up / held / down), overlays,
reused footage and frame cadence come out with exact frame numbers.

Then the two are reconciled event by event (a model claim with a ledger event within a strip step is `both`; the
rest are `model only` or `ledger only`), and every event gets a close-look sheet: all frames around it at native
rate, numbered, so a reviewer (or the optional close-look model call) settles what the passes disagree on.

Output, in one folder per reel: source.mp4 + info.json (when downloaded), ledger/, watch/ (strip, sound copy,
watch.json), close/ (sheets), study.json and STUDY.md. Cost per study is written to study.json and appended to
data/logs/study.jsonl; the model call refuses to start over the cap (US$1 per study by default).
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from wonhee.analyze import ledger as L
from wonhee.analyze import watch as W

HARD_CAP_USD = 5.0          # above this a study needs confirm_over_5 (Muk: ask over $5)
SHEET_SPAN = 6              # frames either side of an event on its close-look sheet
LEDGER_KINDS = {"cut", "jump_cut", "dip_white", "dip_black", "overlay", "flash", "fast_motion", "reused_clip",
                "zoom_step"}


class StudyError(RuntimeError):
    pass


# ---- input ------------------------------------------------------------------------------------------------------

def _slug(url: str) -> str:
    m = re.search(r"/(?:reel|p|tv|shorts)/([A-Za-z0-9_-]+)", url)
    return m.group(1) if m else re.sub(r"[^A-Za-z0-9_-]+", "_", url)[-40:]


def fetch(url: str, dest: Path) -> tuple[Path, dict]:
    """Download a reel with yt-dlp (no keys, no paid service). Photo posts have no video: use `wonhee grab`."""
    from wonhee.procenv import clean_env
    dest.mkdir(parents=True, exist_ok=True)
    have = sorted(dest.glob("source.*"))
    vids = [p for p in have if p.suffix in (".mp4", ".mkv", ".webm", ".mov")]
    if vids:
        info = json.loads((dest / "source.info.json").read_text()) if (dest / "source.info.json").is_file() else {}
        return vids[0], info
    p = subprocess.run(["yt-dlp", "--no-playlist", "--write-info-json", "--merge-output-format", "mp4",
                        "-o", str(dest / "source.%(ext)s"), url], capture_output=True, text=True, env=clean_env())
    vids = [q for q in dest.glob("source.*") if q.suffix in (".mp4", ".mkv", ".webm", ".mov")]
    if p.returncode != 0 or not vids:
        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
        raise StudyError(f"yt-dlp could not get a video from {url}: {tail[0][:200]} (a photo post? use wonhee grab)")
    info_path = dest / "source.info.json"
    return vids[0], json.loads(info_path.read_text()) if info_path.is_file() else {}


# ---- sound ------------------------------------------------------------------------------------------------------

def sound(video: Path) -> dict:
    """Onsets (s) and tempo estimate from the audio, CPU, no new dependency (breakdown's onset detector)."""
    from wonhee.analyze.breakdown import onset_times
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le",
                        "-"], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        return {"audio": False, "onsets": [], "bpm": None}
    pcm = np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768
    on = onset_times(pcm)
    bpm = None
    if len(on) > 8:
        iv = np.diff(on)
        iv = iv[(iv > 0.25) & (iv < 1.2)]
        if len(iv) > 4:
            beat = float(np.median(iv))
            bpm = round(60 / beat, 1)
            while bpm < 80:
                bpm *= 2
            while bpm > 170:
                bpm /= 2
    return {"audio": True, "onsets": [round(float(x), 3) for x in on], "bpm": bpm}


# ---- reconcile --------------------------------------------------------------------------------------------------

_MODEL_TO_LEDGER = {
    "cut": {"cut", "jump_cut", "dip_white", "dip_black"}, "jump_cut": {"jump_cut", "cut"},
    "dip": {"dip_white", "dip_black"}, "fade": {"dip_white", "dip_black", "cut"}, "flash": {"flash", "dip_white"},
    "dissolve": {"cut", "dip_white", "dip_black"}, "whip": {"fast_motion", "cut", "jump_cut"},
    "zoom": {"zoom_step"}, "punch_in": {"zoom_step", "cut", "jump_cut"}, "overlay_in": {"overlay", "cut"},
    "overlay_out": {"overlay", "cut"}, "caption_swap": {"overlay", "dip_white", "dip_black", "cut"},
}


def reconcile(watch: W.Watch | None, led: L.Ledger, k: int) -> list[dict]:
    """One list of events, each tagged both / model / ledger, with the ledger's exact frame when it has one."""
    tol = k + 2
    ledger_ev = [e for e in led.events if e["kind"] in LEDGER_KINDS]
    for t in led.transitions:   # a dip's model frame is usually its peak, not its first ramp frame
        for e in ledger_ev:
            if e["kind"] == t.kind and e["frame"] == t.start:
                e["peak"] = t.peak_start
    used: set[int] = set()
    out: list[dict] = []
    for m in (watch.events if watch else []):
        f = m.frame if m.frame is not None else (round(m.t * led.fps) if m.t is not None else None)
        want = _MODEL_TO_LEDGER.get(m.kind, set())
        best, bd = None, tol + 1
        if f is not None and want:
            for idx, e in enumerate(ledger_ev):
                if idx in used or e["kind"] not in want:
                    continue
                d = min(abs(e["frame"] - f), abs(e.get("peak", e["frame"]) - f))
                if d < bd:
                    best, bd = idx, d
        row = {"frame": f, "kind": m.kind, "model": m.description, "on_sound": m.on_sound, "source": "model"}
        if best is not None:
            used.add(best)
            e = ledger_ev[best]
            row.update(source="both", frame=e["frame"], model_frame=f, ledger_kind=e["kind"], ledger=e["detail"])
        out.append(row)
    for idx, e in enumerate(ledger_ev):
        if idx not in used:
            out.append({"frame": e["frame"], "kind": e["kind"], "ledger": e["detail"], "source": "ledger"})
    out.sort(key=lambda r: (r["frame"] if r["frame"] is not None else 10 ** 9))
    for r in out:
        r["t"] = round(r["frame"] / led.fps, 3) if r["frame"] is not None else None
    return out


def nearest_onset(rows: list[dict], onsets: list[float], fps: float) -> None:
    if not onsets:
        return
    on = np.array(onsets)
    for r in rows:
        if r.get("t") is not None:
            i = int(np.argmin(np.abs(on - r["t"])))
            r["onset_off_f"] = round((r["t"] - float(on[i])) * fps, 1)


# ---- close-look sheets ------------------------------------------------------------------------------------------

def sheet(video: Path, frame: int, out: Path, span: int = SHEET_SPAN, frames: int | None = None) -> Path:
    """Every frame from frame-span to frame+span at native rate, numbered, tiled 2 rows high."""
    a = max(0, frame - span)
    b = frame + span if frames is None else min(frames - 1, frame + span)
    n = b - a + 1
    cols = (n + 1) // 2
    vf = (f"select='between(n\\,{a}\\,{b})',scale=200:-2,"
          f"drawtext=text='%{{eif\\:n+{a}\\:d}}':x=6:y=6:fontsize=22:fontcolor=yellow:box=1:boxcolor=black@0.6,"
          f"tile={cols}x2:padding=2")
    p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf", vf, "-frames:v", "1", "-vsync", "0",
                        str(out)], capture_output=True, text=True)
    if p.returncode != 0:
        raise StudyError(f"sheet at frame {frame} failed: {p.stderr.strip()[-200:]}")
    return out


# ---- the study --------------------------------------------------------------------------------------------------

def run(target: str, out_root: str | Path, context: str = "", target_fps: float = 10.0, model: str = W.DEFAULT_MODEL,
        max_usd: float = 1.0, confirm_over_5: bool = False, watch_pass: bool = True, sheets: bool = True,
        log: Path | None = None) -> dict:
    """Study one reel (URL or file). Returns the study record (also written to study.json and STUDY.md)."""
    if max_usd > HARD_CAP_USD and not confirm_over_5:
        raise StudyError(f"a cap over US${HARD_CAP_USD} needs Muk's OK (confirm_over_5)")
    t0 = time.time()
    is_url = target.startswith(("http://", "https://"))
    root = Path(out_root) / (_slug(target) if is_url else Path(target).stem)
    root.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    if is_url:
        video, info = fetch(target, root)
    else:
        video = Path(target).expanduser()
        if not video.is_file():
            raise StudyError(f"no such file: {video}")
    led = L.build(video)
    L.write(led, root / "ledger")
    snd = sound(video)
    w: W.Watch | None = None
    usage: dict = {"usd": 0.0, "skipped": True}
    k = 1
    if watch_pass:
        meta = {k2: info.get(k2) for k2 in ("uploader", "title", "description", "track", "artist") if info.get(k2)}
        ctx = (context + (" | post metadata: " + json.dumps(meta, ensure_ascii=False)[:1500] if meta else "")).strip()
        try:
            w, usage = W.watch(video, root / "watch", ctx, target_fps, model, max_usd)
        except W.WatchError as e:  # a failed watch still cost money: log it, then fail
            if log is not None and e.usage:
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "a") as fh:
                    fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "target": target,
                                         "root": str(root), "model": e.usage.get("model"), "failed": str(e)[:200],
                                         "tokens_in": e.usage.get("tokens_in"),
                                         "tokens_out": e.usage.get("tokens_out"),
                                         "usd": round(float(e.usage.get("usd") or 0.0), 4),
                                         "calls": e.usage.get("calls"), "call_ids": e.usage.get("call_ids", []),
                                         "unpriced": e.usage.get("unpriced", 0)}) + "\n")
            raise
        k = usage["k"]
    rows = reconcile(w, led, k)
    nearest_onset(rows, snd["onsets"], led.fps)
    if sheets:
        cdir = root / "close"
        cdir.mkdir(exist_ok=True)
        done: set[int] = set()
        for r in rows:
            f = r.get("frame")
            if f is None or any(abs(f - d) <= SHEET_SPAN // 2 for d in done):
                continue
            r["sheet"] = str(sheet(video, f, cdir / f"f{f:05d}.jpg", frames=led.frames).relative_to(root))
            done.add(f)
    rec = {"target": target, "video": str(video), "fps": led.fps, "frames": led.frames,
           "size": f"{led.width}x{led.height}", "seconds": round(time.time() - t0, 1),
           "cost_usd": round(float(usage.get("usd", 0.0)), 4), "usage": usage, "sound": {"bpm": snd["bpm"],
           "onsets": len(snd["onsets"])}, "ledger": L.summary(led),
           "transitions": [asdict(t) for t in led.transitions], "reuse": [asdict(r) for r in led.reuse],
           "events": rows, "watch": json.loads(w.model_dump_json()) if w else None}
    (root / "study.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (root / "STUDY.md").write_text(study_md(rec))
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "target": target, "root": str(root),
                                 "model": usage.get("model"), "tokens_in": usage.get("tokens_in"),
                                 "tokens_out": usage.get("tokens_out"), "usd": rec["cost_usd"],
                                 "calls": usage.get("calls"), "call_ids": usage.get("call_ids", []),
                                 "unpriced": usage.get("unpriced", 0)}) + "\n")
    rec["root"] = str(root)
    return rec


def study_md(rec: dict) -> str:
    w, lg = rec.get("watch"), rec["ledger"]
    out = [f"# Study: {Path(rec['video']).name}", "",
           f"{rec['frames']} frames at {round(rec['fps'], 3)} fps, {rec['size']}. Pass 1: "
           + (f"{rec['usage'].get('model')} at {rec['usage'].get('fps_eff')} fps of the reel "
              f"({rec['usage'].get('kept')} strip frames), US${rec['cost_usd']}." if w else "skipped.")
           + f" Pass 2: every frame measured, {lg['shots']} shots, {lg['transitions']} dips, {lg['reuse']} reuse runs. "
           f"Sound: {rec['sound']['onsets']} onsets, about {rec['sound']['bpm']} BPM (estimate).", ""]
    if w:
        out += ["## What it is", "", w["summary"], "", f"**Hook:** {w['hook']}", "", f"**Sound:** {w['sound']}", "",
                "## Structure", ""] + [f"- {s}" for s in w["structure"]]
        out += ["", "## Clips and where they come from", "", "| frames | what | source | identity | reused from | "
                "framing | grade |", "|---|---|---|---|---|---|---|"]
        out += [f"| {c.get('start_frame')}-{c.get('end_frame')} | {c['what']} | {c['source']} | {c.get('identity', '')} "
                f"| {c.get('reused_from_frame') or ''} | {c.get('framing', '')} | {c.get('grade', '')} |"
                for c in w["clips"]]
        out += ["", "## Captions", "", "| frames | text | position | size | font | colour | box | animation | swap |",
                "|---|---|---|---|---|---|---|---|---|"]
        out += [f"| {c.get('start_frame')}-{c.get('end_frame')} | {c['text']} | {c.get('position', '')} | "
                f"{c.get('size', '')} | {c.get('font', '')} | {c.get('colour', '')} | {c.get('box_or_stroke', '')} | "
                f"{c.get('animation', '')} | {c.get('swap', '')} |" for c in w["captions"]]
    out += ["", "## Dips (measured)", ""]
    out += [f"- f{t['start']}-{t['end']} {t['kind']}: up {t['up']} / hold {t['hold']} / down {t['down']} frames, "
            f"peak luma {t['peak_luma']}, vignette {t['vignette']}, ramp off-line {t['linear']}, "
            f"{'new footage after' if t['scene_change'] else 'same footage after'}" for t in rec["transitions"]] or ["none"]
    out += ["", "## Reused footage (measured)", ""]
    out += [f"- f{r['start']}-{r['end']} repeats f{r['source_start']}- ({r['kind']}, err {r['err']})"
            for r in rec["reuse"]] or ["none"]
    out += ["", "## Events, reconciled", "",
            "`both` = the model and the ledger agree (frame is the ledger's); `model` / `ledger` = only one saw it: "
            "open the sheet. Onset offset is in frames (negative = before the sound).", "",
            "| frame | t | kind | source | onset off | model says | ledger | sheet |", "|---|---|---|---|---|---|---|---|"]
    for r in rec["events"]:
        out.append(f"| {r.get('frame')} | {r.get('t')} | {r['kind']} | {r['source']} | {r.get('onset_off_f', '')} | "
                   f"{(r.get('model') or '').replace('|', '/')[:160]} | {(r.get('ledger') or '')[:80]} | "
                   f"{r.get('sheet', '')} |")
    if w:
        out += ["", "## Techniques (model, to check against the sheets)", ""] + [f"- {t}" for t in w["techniques"]]
    return "\n".join(out) + "\n"
