"""dayx: Muk's "day X of making Y" series, from a folder of raw multi-device recordings to a captioned 9:16 cut.

Why it exists: Muk records himself explaining what he is making while he uses his devices (a voice mic, an iPad
screen recording, a face cam, a laptop screen recording) and wants Wonhee to do the rest, fast: sync the devices,
cut his talk down editorially, pick the best angle per moment, find extra footage, and ask for a re-take with clear
guides when a part is weak (docs/production/dayx.md). The pieces under it already exist and are reused, not copied:

- sync: wonhee.analyze.sync (3-clap pattern, GCC-PHAT, drift); device and take detection: wonhee.analyze.session
- transcript: the Whisper engine (wonhee.analyze.speech), on the voice track only
- render: each beat's picture (layout of the synced devices + the voice audio) is pre-composed into one clip, then
  the cut engine (wonhee.edit.cut) draws the cards exactly as for dayinlife: one look, centred typed captions,
  hard cuts, preview and contact sheet. dayx adds only what multi-device needs.
- shot requests: retakes and b-roll asks use cut's request wording (`cut.request_line`) and `cut.needs_report`.

Everything is written into the day folder itself (inputs and outputs together), each output named `dayx_*` so
ingest never mistakes it for a recording; caches go in the hidden `.dayx/` beside them. No DB; the LLM is passed in.

Clock: every beat is a list of pieces (take, t0, t1) on that take's voice clock; a device's frame for voice time t is
at sync.offset + sync.rate * t in its own file.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from wonhee.analyze import session as sess
from wonhee.analyze import sync as syncer
from wonhee.edit import cut

W, H = cut.W, cut.H
FPS = cut.FPS
SESSION, TRANSCRIPT, PLAN = "dayx_session.json", "dayx_transcript.json", "dayx_plan.json"
RETAKES, BROLL = "dayx_retakes.md", "dayx_broll.md"
CACHE = ".dayx"
BEATS = ("hook", "what", "progress", "problem", "payoff", "next", "other")
NEEDED = (("hook",), ("what",), ("progress", "problem"), ("payoff", "next"))  # the story the cut must tell
DANGLING = {"i", "and", "the", "a", "an", "to", "so", "but", "of", "we", "it's", "i'm", "like", "or", "because",
            "that", "with", "my"}
FILLERS = {"um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "mm", "eh"}
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
SLATE = re.compile(r"\b(?:day\s+(\w+).{0,30}?)?\b(re-?take|take)\s+(\w+)", re.I)
CUES = {
    "ipad": r"\b(draw\w*|sketch\w*|writ\w*|pencil|ipad|diagram|note\w*|annotat\w*|doodl\w*|whiteboard|mock\w*|"
            r"wirefram\w*|page|here's the plan|layout)\b",
    "laptop": r"\b(cod\w*|terminal|run\w*|test\w*|bug\w*|error\w*|compil\w*|deploy\w*|commit\w*|screen|app|site|"
              r"website|browser|click\w*|button|ui|function|script|repo|build\w*|laptop|editor|vs ?code|demo)\b",
    "face": r"\b(i feel|honestly|i think|i realised|i realized|lesson|tomorrow|the problem is|stuck|frustrat\w*|"
            r"excit\w*|proud|tired|why)\b",
}


class DayxError(RuntimeError):
    pass


# ---------------------------------------------------------------- manifest i/o

def read_json(folder: Path, name: str) -> dict | None:
    p = folder / name
    return json.loads(p.read_text()) if p.is_file() else None


def write_json(folder: Path, name: str, data: dict) -> Path:
    p = folder / name
    tmp = p.with_name("." + p.name + ".part")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(p)
    return p


def cache(folder: Path) -> Path:
    d = folder / CACHE
    d.mkdir(exist_ok=True)
    return d


# ---------------------------------------------------------------- 1. ingest

def ingest(folder: Path, models_dir: Path | None = None, progress=lambda m: None) -> tuple[dict, str]:
    s = sess.ingest(folder, read_json(folder, SESSION), progress)
    if not s["files"]:
        raise DayxError(f"no recordings in {folder} (voice*, ipad*, face*, laptop*: audio or video files)")
    for f in s["files"]:  # activity for the angle picker, cached per file signature
        if not f.get("has_video"):
            continue
        ap = cache(folder) / f"act_{f['file']}.json"
        stale = not ap.is_file() or json.loads(ap.read_text()).get("sig") != f["sig"]
        if stale:
            progress(f"activity {f['file']}")
            act = sess.activity(folder / f["file"], models_dir, faces=f["role"] == "face")
            ap.write_text(json.dumps({"sig": f["sig"], **act}))
    write_json(folder, SESSION, s)
    rows = [f"{'?' if f.get('guessed') else ' '} {f['file']:<28} {f['role']:<7} take {f.get('take')}"
            f"{' retake ' + str(f['retake']) if f.get('retake') else ''}  {f.get('duration') or 0:7.1f}s"
            f"{'  ' + str(f.get('w')) + 'x' + str(f.get('h')) + ' @' + str(f.get('fps')) if f.get('has_video') else ''}"
            f"{'  (guess: ' + f['why'] + ')' if f.get('guessed') else ''}" for f in s["files"]]
    hint = ("\n? = guessed from the file: fix `role` / `take` in dayx_session.json and set \"fixed\": true"
            if any(f.get("guessed") for f in s["files"]) else "")
    return s, f"day {s.get('day')} of making {s.get('making')}: {len(s['files'])} files\n" + "\n".join(rows) + hint


def activity_of(folder: Path, f: dict) -> dict | None:
    p = folder / CACHE / f"act_{f['file']}.json"
    return json.loads(p.read_text()) if p.is_file() else None


# ---------------------------------------------------------------- 2. sync

def sync(folder: Path, s: dict, force: bool = False, progress=lambda m: None) -> str:
    """Sync every file to its take's voice track (or the face cam when a take has no voice). Files whose take was
    guessed join the take they sync to best."""
    groups = sess.takes(s)
    refs = {}
    for key, roles in groups.items():
        ref = roles.get("voice") or roles.get("face") or next(iter(roles.values()))
        refs[key] = ref
    audio = {}

    def aud(f):
        if f["file"] not in audio:
            progress(f"audio {f['file']}")
            audio[f["file"]] = syncer.load_audio(folder / f["file"]) if f.get("has_audio") else None
        return audio[f["file"]]

    claps = {}

    def clp(f):
        if f["file"] not in claps:
            a = aud(f)
            claps[f["file"]] = syncer.find_claps(a) if a is not None and len(a) else {"start": None, "end": None}
        return claps[f["file"]]

    lines = []
    for f in s["files"]:
        if f.get("sync") and not force:
            continue
        key = f"r{f['retake']}" if f.get("retake") else str(f.get("take", 1))
        cands = [key]
        if f.get("take_from") == "sync":
            cands = [k for k in refs if not k.startswith("r")] or [key]
        best = None
        for k in cands:
            ref = refs[k]
            if ref["file"] == f["file"]:
                c = clp(f)
                best = (k, ref, syncer.SyncResult(0.0, 1.0, 1.0, "reference", None, c["start"].t if c["start"]
                                                  else None, c["start"].t if c["start"] else None, 0.0, None, []))
                break
            a, r = aud(f), aud(ref)
            if a is None or r is None or not len(a) or not len(r):
                res = syncer.SyncResult(0.0, 1.0, 0.0, "none", None, None, None, None, None,
                                        ["no audio to sync by: record every device with its mic on"])
            else:
                res = syncer.sync_pair(r, a, ref_claps=clp(ref), dev_claps=clp(f))
            if best is None or res.confidence > best[2].confidence:
                best = (k, ref, res)
        k, ref, res = best
        if f.get("take_from") == "sync" and not f.get("fixed"):
            f["take"] = int(k)
        f["ref"] = ref["file"]
        f["sync"] = res.to_dict()
    for f in s["files"]:
        r = f["sync"]
        drift = f"drift {r['drift_ms']:+.1f} ms" if r.get("drift_ms") is not None else "drift n/a"
        lines.append(f"{f['file']:<28} -> {f['ref']:<20} offset {r['offset']:+9.4f}s rate {r['rate']:.6f} "
                     f"{drift:<16} {r['method']:<10} conf {r['confidence']:.2f} {syncer.label(r['confidence'])}"
                     + ("".join(f"\n    - {n}" for n in r.get("notes") or [])))
    write_json(folder, SESSION, s)
    return "\n".join(lines)


def dev_t(f: dict, voice_t: float) -> float:
    r = f["sync"]
    return r["offset"] + r["rate"] * voice_t


def covers(f: dict, t0: float, t1: float) -> bool:
    if not f.get("sync") or f.get("duration") is None:
        return False
    return dev_t(f, t0) >= -0.05 and dev_t(f, t1) <= f["duration"] + 0.05


def _font() -> Path:
    return cut.FONTS / "Inter-VF.ttf"


def mosaic(folder: Path, s: dict, take: str = "1", seconds: float = 10.0) -> Path:
    """2x2 check of ~10 s around the start clap: each device's picture with its OWN audio drawn as a waveform under
    a label (role, offset, confidence), all on the voice clock with the voice audio. Claps that line up across the
    tiles = in sync; hear and see it in one look."""
    g = sess.takes(s)[take]
    ref = g.get("voice") or next(iter(g.values()))
    clap_t = (ref.get("sync") or {}).get("clap_ref")
    t0 = max(0.0, (clap_t or 3.0) - 3.0)
    tiles = [f for k, f in g.items() if f.get("has_video")][:4]
    if not g.get("voice") is None and len(tiles) < 4:
        tiles.append(g["voice"])
    tiles = tiles[:4]
    out = folder / f"dayx_sync_{'retake' + take[1:] if take.startswith('r') else 'take' + take}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
    graph, k, waves = [], 0, []
    for i, f in enumerate(tiles):
        st = dev_t(f, t0)
        pad = max(0.0, -st)
        cmd += ["-ss", f"{max(0.0, st):.4f}", "-t", f"{seconds:.3f}", "-i", str(folder / f["file"])]
        r = f["sync"]
        lab = (f"{f['role']} {f['file']}  {r['offset']:+.3f}s  conf {r['confidence']:.2f}").replace(":", r"\:")
        font = str(_font()).replace(":", r"\:")
        if f.get("has_video"):
            graph.append(f"[{i}:v]tpad=start_duration={pad:.3f}:color=black,setpts=(PTS-STARTPTS)/{r['rate']},"
                         f"fps={FPS},scale=540:820:force_original_aspect_ratio=decrease,pad=540:820:(ow-iw)/2:"
                         f"(oh-ih)/2,trim=duration={seconds:.3f}[p{i}]")
        else:
            graph.append(f"color=c=0x101014:s=540x820:d={seconds:.3f}:r={FPS}[p{i}]")
        if f.get("has_audio"):  # the whole window's waveform, still, with a moving playhead: claps line up by eye
            png = cache(folder) / f"wave_{i}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-ss", f"{max(0.0, st):.4f}", "-t",
                            f"{seconds - pad:.3f}", "-i", str(folder / f["file"]), "-filter_complex",
                            f"[0:a]adelay={int(pad * 1000)}:all=1,aresample=16000,apad=whole_dur={seconds:.3f},"
                            "showwavespic=s=540x140:colors=white:scale=sqrt", "-frames:v", "1", str(png)],
                           capture_output=True)
            waves.append(png)
            graph.append(f"[W{len(waves) - 1}]format=yuv420p,trim=duration={seconds:.3f},"
                         f"drawbox=x='t/{seconds}*540':y=0:w=3:h=140:color=red:t=fill[w{i}]")
        else:
            graph.append(f"color=c=black:s=540x140:d={seconds:.3f}:r={FPS}[w{i}]")
        graph.append(f"[p{i}][w{i}]vstack,drawtext=fontfile='{font}':text='{lab}':fontsize=22:fontcolor=white:"
                     f"x=12:y=12:box=1:boxcolor=black@0.6,setsar=1[t{i}]")
        k += 1
    for i in range(k, 4):
        graph.append(f"color=c=black:s=540x960:d={seconds:.3f}:r={FPS},setsar=1[t{i}]")
    graph.append("[t0][t1][t2][t3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]")
    voice_i = next((i for i, f in enumerate(tiles) if f is ref and f.get("has_audio")), None)
    if voice_i is None:
        cmd += ["-ss", f"{t0:.4f}", "-t", f"{seconds:.3f}", "-i", str(folder / ref["file"])]
        voice_i = len(tiles)
    n_in = len(tiles) + (1 if voice_i == len(tiles) else 0)
    for j, png in enumerate(waves):
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{seconds:.3f}", "-i", str(png)]
        graph = [g.replace(f"[W{j}]", f"[{n_in + j}:v]") for g in graph]
    cmd += ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", f"{voice_i}:a?", "-t", f"{seconds:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise DayxError(f"sync mosaic failed: {r.stderr[-1500:]}")
    return out


# ---------------------------------------------------------------- 3. transcribe

def transcribe(folder: Path, s: dict, transcriber, progress=lambda m: None) -> tuple[dict, str]:
    """Words with times for each take's voice track (the reference clock). Cached per file signature."""
    old = read_json(folder, TRANSCRIPT) or {"takes": {}}
    out = {"takes": {}}
    for key, roles in sess.takes(s).items():
        ref = roles.get("voice") or roles.get("face")
        if ref is None or not ref.get("has_audio"):
            continue
        prev = old["takes"].get(key)
        if prev and prev.get("file") == ref["file"] and prev.get("sig") == ref["sig"]:
            out["takes"][key] = prev
            continue
        progress(f"transcribe {ref['file']}")
        tr = transcriber.transcribe(folder / ref["file"])
        words = []
        for seg in tr.segments:
            for w in seg.words or []:
                words.append({"s": w.start_ms / 1000, "e": w.end_ms / 1000, "w": w.text})
        out["takes"][key] = {"file": ref["file"], "sig": ref["sig"], "language": tr.language, "words": words}
    write_json(folder, TRANSCRIPT, out)
    n = sum(len(t["words"]) for t in out["takes"].values())
    return out, f"{len(out['takes'])} take(s), {n} words"


# ---------------------------------------------------------------- lines (the unit the editor picks)

@dataclass
class Line:
    id: str
    take: str
    words: list[dict]
    flags: list[str] = field(default_factory=list)
    retake_of: int | None = None

    @property
    def text(self) -> str:
        return " ".join(w["w"] for w in self.words).strip()

    @property
    def t0(self) -> float:
        return self.words[0]["s"]

    @property
    def t1(self) -> float:
        return self.words[-1]["e"]


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _num(tok: str) -> int | None:
    tok = _norm(tok)
    return int(tok) if tok.isdigit() else NUM.get(tok)


def lines_of(transcript: dict, gap: float = 0.7, max_words: int = 28) -> list[Line]:
    """Split each take's words into lines at sentence ends, pauses over `gap` s or `max_words`; flag fillers,
    restarts (the next line starts with the same words: the later one is the keeper), repeats and the slate."""
    out: list[Line] = []
    for key, t in sorted(transcript["takes"].items()):
        ws = t["words"]
        cur: list[dict] = []
        n = 0

        def flush():
            nonlocal cur, n
            if cur:
                n += 1
                out.append(Line(f"{key}.{n:02d}", key, cur))
            cur = []

        for i, w in enumerate(ws):
            if cur and w["s"] - cur[-1]["e"] > gap:
                flush()
            elif len(cur) >= max_words:  # too long: split at the longest pause in its second half, not mid-phrase
                k = max(range(len(cur) // 2, len(cur)), key=lambda j: cur[j]["s"] - cur[j - 1]["e"])
                rest = cur[k:]
                cur = cur[:k]
                flush()
                cur = rest
            cur.append(w)
            if re.search(r"[.?!]$", w["w"]):
                flush()
        flush()
    for i in range(len(out) - 1, -1, -1):  # "day 3 take 1 so today I ...": the slate is a line of its own
        ln = out[i]
        m = SLATE.search(ln.text)
        if m and ln.t0 < 20 and m.start() <= 2:
            k = len(ln.text[: m.end()].split())
            if 0 < k < len(ln.words):
                out.insert(i + 1, Line(ln.id + "b", ln.take, ln.words[k:]))
                ln.words = ln.words[:k]
    renum: dict[str, int] = {}
    for ln in out:
        renum[ln.take] = renum.get(ln.take, 0) + 1
        ln.id = f"{ln.take}.{renum[ln.take]:02d}"
    for i, ln in enumerate(out):
        toks = [_norm(w["w"]) for w in ln.words]
        nf = sum(t in FILLERS for t in toks)
        if nf:
            ln.flags.append(f"fillers {nf}")
        m = SLATE.search(ln.text)
        if m and ln.t0 < 20 and len(ln.words) <= 8:
            ln.flags.append("slate")
            if m.group(2).lower().startswith("re"):
                ln.retake_of = _num(m.group(3))
        nxt = out[i + 1] if i + 1 < len(out) and out[i + 1].take == ln.take else None
        if nxt:
            a = [t for t in toks if t and t not in FILLERS][:3]
            b = [_norm(w["w"]) for w in nxt.words if _norm(w["w"]) not in FILLERS][:3]
            if len(a) >= 2 and a == b[: len(a)]:
                ln.flags.append("restart")
        if re.search(r"-$", ln.words[-1]["w"]):
            ln.flags.append("cut off")
    for i in range(len(out) - 1):  # "... though I | think we got ...": a dangling word belongs to the next line
        a, b = out[i], out[i + 1]
        if "restart" in a.flags or "slate" in a.flags:  # an abandoned start keeps its words
            continue
        while a.take == b.take and len(a.words) > 1 and _norm(a.words[-1]["w"]) in DANGLING \
                and not re.search(r"[.?!,]$", a.words[-1]["w"]) and b.t0 - a.t1 < 2.5:
            b.words.insert(0, a.words.pop())
    seen: dict[str, str] = {}
    for ln in out:  # near-identical lines: an earlier attempt at the same sentence
        key = " ".join(t for t in (_norm(w["w"]) for w in ln.words) if t and t not in FILLERS)
        if len(key) > 12 and key in seen:
            prev = next(x for x in out if x.id == seen[key])
            prev.flags.append(f"repeated by {ln.id}")
        seen[key] = ln.id
    return out


def pieces_of(ln: Line, pad_in: float = 0.06, pad_out: float = 0.12, max_gap: float = 0.35) -> list[dict]:
    """The spoken spans of a line with fillers cut out and pauses over `max_gap` s closed up."""
    spans: list[list[float]] = []
    prev_kept = False
    for w in ln.words:
        if _norm(w["w"]) in FILLERS:
            prev_kept = False
            continue
        if spans and prev_kept and w["s"] - spans[-1][1] <= max_gap:
            spans[-1][1] = w["e"]
        else:
            spans.append([w["s"], w["e"]])
        prev_kept = True
    return [{"take": ln.take, "t0": round(max(0.0, a - pad_in), 3), "t1": round(b + pad_out, 3)} for a, b in spans]


def merge_pieces(ps: list[dict]) -> list[dict]:
    """Neighbouring pieces of the same take that touch or overlap become one (no needless jump cut)."""
    out: list[dict] = []
    for p in ps:
        if out and out[-1]["take"] == p["take"] and 0 <= p["t0"] - out[-1]["t1"] <= 0.05:
            out[-1]["t1"] = max(out[-1]["t1"], p["t1"])
        else:
            out.append(dict(p))
    return out


# ---------------------------------------------------------------- 4. editorial cut

SYSTEM = """You are the editor of Muk's short vertical video series "day X of making Y". Muk talks while he works
on his iPad, laptop and in front of a face cam. You get his transcript as numbered lines (id, seconds, text, flags)
and you cut it down to a tight, editorial story of {target}. Rules:
- Story order (reorder lines freely): hook (one punchy line, it must land in the first 0.5-1.5 s), what he is making,
  progress, the problem, the payoff or what is next. Not every beat needs a line; never pad.
- Use only lines and words Muk actually said. Never invent facts about his work.
- Drop slates ("day 3 take 1"), fillers, false starts, cut-off lines and repeats; when he said something twice,
  keep the better (usually the later, cleaner) version.
- Prefer short lines. A beat is 1-3 lines. Use enough lines to reach the target length when the transcript has
  them; if he talks about something other than the series title, that is still his day: cut what he said.
- caption: what the viewer reads on screen for that beat: editorial, not the transcript, 2-9 plain words, no hype,
  no emoji, no hashtags.
- look_at: which device the viewer should see: ipad (drawing, writing), laptop (code, UI), face (feelings, hooks,
  explanations), or auto.
- broll: 0-2 short search queries for extra footage that would make the beat clearer (e.g. "soldering iron close up").
- retakes: when the story misses a beat or a needed line is unclear, too long or mumbled, ask Muk to say it again.
  `say` is the exact short line for him to say (his own words, tightened, max 15 words); `show` is what should be on
  screen while he says it; devices from voice, face, ipad, laptop. To redo an existing beat set `beat` (its number in
  your list, from 1); for a missing beat leave `beat` empty, set `for_beat` (hook, what, ...) and `after` (the beat
  number it should follow, 0 = first) and a `caption` for it. At most 3 retakes."""


def plan_prompt(lines: list[Line], s: dict, target_s: tuple[int, int]) -> tuple[str, str]:
    from wonhee.llm import data_block

    devices = sorted({f["role"] for f in s["files"]})
    rows = [f"{ln.id} [{ln.t0:.1f}-{ln.t1:.1f}s]{' (' + ', '.join(ln.flags) + ')' if ln.flags else ''} {ln.text}"
            for ln in lines]
    prompt = (f"Series: day {s.get('day')} of making {s.get('making')}. Devices recorded: {', '.join(devices)}.\n"
              f"Target length: {target_s[0]}-{target_s[1]} s of speech.\n\n" + data_block("TRANSCRIPT", "\n".join(rows)))
    return SYSTEM.format(target=f"{target_s[0]}-{target_s[1]} seconds"), prompt


def heuristic_plan(lines: list[Line], s: dict) -> dict:
    """The no-model plan: every clean line in order, the first short one as the hook. Captions are drafts."""
    keep = [ln for ln in lines if not ({"slate", "restart", "cut off"} & set(ln.flags))
            and not any(f.startswith("repeated by") for f in ln.flags)]
    if not keep:
        return {"title": "", "beats": [], "retakes": []}
    hook = next((ln for ln in keep if ln.t1 - ln.t0 <= 4.0), keep[0])
    rest = [ln for ln in keep if ln is not hook]
    beats = [{"beat": "hook", "lines": [hook.id], "caption": " ".join(hook.text.split()[:7]), "look_at": "face"}]
    for ln in rest:
        beats.append({"beat": "other", "lines": [ln.id], "caption": " ".join(ln.text.split()[:7]), "look_at": "auto"})
    return {"title": f"day {s.get('day')} of making {s.get('making')}", "beats": beats, "retakes": [],
            "source": "heuristic"}


def build_plan(raw: dict, lines: list[Line], s: dict) -> dict:
    """The model's (or heuristic) picks made concrete: line ids checked, pieces with fillers and pauses removed,
    seconds counted, retakes numbered. Lines it named that don't exist are dropped and noted."""
    by_id = {ln.id: ln for ln in lines}
    notes = []
    beats = []
    idx: dict[int, int] = {}  # the editor's beat numbers -> ours (empty beats are dropped)
    for raw_n, b in enumerate(raw.get("beats", []), 1):
        ids = [i for i in b.get("lines", []) if i in by_id and "slate" not in by_id[i].flags]
        bad = [i for i in b.get("lines", []) if i not in by_id]
        if bad:
            notes.append(f"unknown line ids dropped: {bad}")
        if not ids:
            continue
        ps = merge_pieces([p for i in ids for p in pieces_of(by_id[i])])
        beats.append({"n": len(beats) + 1, "beat": b.get("beat") if b.get("beat") in BEATS else "other",
                      "lines": ids, "text": " ".join(by_id[i].text for i in ids),
                      "caption": (b.get("caption") or "").strip(), "look_at": b.get("look_at") or "auto",
                      "broll": list(b.get("broll") or [])[:3], "pieces": ps,
                      "flags": sorted({f for i in ids for f in by_id[i].flags if f != "slate"}),
                      "seconds": round(sum(p["t1"] - p["t0"] for p in ps), 2)})
        idx[raw_n] = len(beats)
    retakes = []
    for r in raw.get("retakes", [])[:3]:
        after = r.get("after")
        retakes.append({"id": len(retakes) + 1, "kind": "editor", "beat": idx.get(r.get("beat")),
                        "beat_n": None if after is None else max([v for k, v in idx.items() if k <= after] or [0]), "for_beat": r.get("for_beat"), "caption": r.get("caption"),
                        "why": r.get("why", ""), "say": r.get("say", ""),
                        "show": r.get("show", ""), "status": "open",
                        "devices": ["voice"] + [d for d in r.get("devices", []) if d in sess.ROLES and d != "voice"]})
    return {"version": 1, "title": raw.get("title") or f"day {s.get('day')} of making {s.get('making')}",
            "day": s.get("day"), "making": s.get("making"), "source": raw.get("source", "llm"),
            "beats": beats, "retakes": retakes, "notes": notes,
            "seconds": round(sum(b["seconds"] for b in beats), 2)}


def apply_retakes(plan: dict, lines: list[Line]) -> list[str]:
    """Slot recorded retakes into the plan. A take is a retake when its files are named retake-N-* or its slate
    says "retake N". Its clean lines replace the beat the retake was for, or go in as a new beat after beat_n."""
    msgs = []
    by_take: dict[str, list[Line]] = {}
    for ln in lines:
        by_take.setdefault(ln.take, []).append(ln)
    for take, lns in by_take.items():
        n = int(take[1:]) if take.startswith("r") else next((ln.retake_of for ln in lns if ln.retake_of), None)
        if n is None:
            continue
        rt = next((r for r in plan["retakes"] if r["id"] == n), None)
        if rt is None:
            msgs.append(f"take {take} is slated retake {n}, but the plan has no retake {n}: ignored")
            continue
        if rt.get("status") == "recorded" and rt.get("take") == take:
            continue
        good = [ln for ln in lns if "slate" not in ln.flags and "restart" not in ln.flags]
        if not good:
            continue
        ps = merge_pieces([p for ln in good for p in pieces_of(ln)])
        new = {"beat": None, "lines": [ln.id for ln in good], "text": " ".join(ln.text for ln in good), "pieces": ps,
               "seconds": round(sum(p["t1"] - p["t0"] for p in ps), 2), "retake": n}
        target = next((b for b in plan["beats"] if b["n"] == rt.get("beat")), None) if rt.get("beat") else None
        if target is not None:
            target.update({k: v for k, v in new.items() if k != "beat"})
            target.pop("layout", None)
            msgs.append(f"retake {n} (take {take}) replaces beat {target['n']}")
        else:
            at = max(0, min(len(plan["beats"]), int(rt.get("beat_n") or len(plan["beats"]))))
            beat = {**new, "beat": rt.get("for_beat") or "other", "caption": rt.get("caption") or "",
                    "look_at": "auto", "broll": []}
            plan["beats"].insert(at, beat)
            msgs.append(f"retake {n} (take {take}) inserted as a new beat after beat {at}")
        rt.update(status="recorded", take=take)
        for i, b in enumerate(plan["beats"]):
            b["n"] = i + 1
    plan["seconds"] = round(sum(b["seconds"] for b in plan["beats"]), 2)
    return msgs


# ---------------------------------------------------------------- 5. angle

LAYOUTS = ("face", "ipad", "laptop", "stack:ipad", "stack:laptop", "pip:ipad", "pip:laptop")


def angle(folder: Path, s: dict, plan: dict) -> list[str]:
    """Pick each beat's layout from the devices that cover all its pieces: the screen the talk is about (words such
    as draw / code), the screen that is busy (frame-difference motion), and the face for hooks and feelings. A
    screen with Muk's face in view becomes a stack (screen top, face bottom) for the 9:16 frame. A `layout` already
    set by hand in the plan is kept."""
    groups = sess.takes(s)
    out = []
    for b in plan["beats"]:
        if b.get("layout_fixed"):
            out.append(f"#{b['n']} {b['layout']} (fixed by hand)")
            continue
        have = {}
        for role in ("face", "ipad", "laptop"):
            fs = [groups.get(p["take"], {}).get(role) for p in b["pieces"]]
            if all(f and f.get("has_video") and covers(f, p["t0"], p["t1"]) for f, p in zip(fs, b["pieces"])):
                have[role] = fs
        stats = {}
        ws = [p["t1"] - p["t0"] for p in b["pieces"]]
        for role, fs in have.items():
            ms = [sess.span_stats(activity_of(folder, f), dev_t(f, p["t0"]), dev_t(f, p["t1"]))
                  for f, p in zip(fs, b["pieces"])]

            def avg(k):
                v = [(m[k], w) for m, w in zip(ms, ws) if m[k] is not None]
                return round(sum(a * w for a, w in v) / sum(w for _, w in v), 2) if v else None
            stats[role] = {"motion": avg("motion"), "luma": avg("luma"), "face": avg("face")}
        text = b.get("text", "").lower()
        cue = {r: len(re.findall(CUES[r], text)) for r in CUES}
        b["angle"] = {"have": sorted(have), "stats": stats, "cues": cue}
        if not have:
            b.update(layout=None, why="no video device covers this beat: voice over a b-roll or a retake")
            out.append(f"#{b['n']} NO PICTURE ({b['why']})")
            continue
        face_ok = "face" in have and (stats["face"]["face"] is None or stats["face"]["face"] >= 0.5)
        look = b.get("look_at", "auto")
        screens = [r for r in ("ipad", "laptop") if r in have]
        score = {r: cue[r] * 1.0 + min(2.0, (stats[r]["motion"] or 0) / 2.0) for r in screens}
        best = max(screens, key=lambda r: score[r], default=None)
        if look in screens:
            best, why = look, f"editor: look at the {look}"
        elif look == "face" and face_ok or b.get("beat") == "hook" and face_ok and look == "auto":
            best, why = None, "hook or feeling: face" if look == "auto" else "editor: look at the face"
        elif best is not None and score[best] >= 1.0:
            why = f"talk is about the {best} ({cue[best]} cue words) / it is busy (motion {stats[best]['motion']})"
        elif face_ok or "face" in have:
            best, why = None, "nothing busy on the screens: face"
        else:
            why = f"only {best} covers it"
        if best is None:
            layout = "face" if "face" in have else screens[0]
        else:
            layout = f"stack:{best}" if face_ok else best
        b.update(layout=layout, why=why)
        out.append(f"#{b['n']:>2} {b['beat']:<8} {layout:<13} {why}")
    return out


# ---------------------------------------------------------------- 6. source

def source(plan: dict, search=None) -> str:
    """The b-roll list: each beat's search queries as `needs`, run through the cut engine's needs report (covered
    by Muk's indexed footage when `search` is given, else asked for), plus stock search links to paste."""
    from urllib.parse import quote

    needs, links = [], []
    for b in plan["beats"]:
        for q in b.get("broll", []):
            needs.append({"id": f"b{b['n']}-{len(needs) + 1}", "want": q, "kind": "visual", "seconds": 2,
                          "why": f"show it while you say: \"{b['caption'] or b['text'][:60]}\"", "card": b["n"]})
            links.append(f"- beat {b['n']} `{q}`: [Pexels](https://www.pexels.com/search/videos/{quote(q)}/) · "
                         f"[Pixabay](https://pixabay.com/videos/search/{quote(q)}/) · "
                         f"[Openverse](https://openverse.org/search/?q={quote(q)})")
    for b in plan["beats"]:
        if b.get("layout") is None and b.get("pieces"):
            needs.append({"id": f"pic{b['n']}", "want": f"a picture for: {b['caption'] or b['text'][:60]}",
                          "kind": "film", "seconds": round(b["seconds"], 1), "framing": "any device, 9:16",
                          "why": "give beat %d a picture (no device recorded it)" % b["n"], "card": b["n"]})
    if not needs:
        return "# B-roll\n\nNothing asked: every beat has a device picture and no extra footage was suggested."
    rep = cut.needs_report({"name": plan["title"], "version": "", "needs": needs}, search)
    return rep + "\n\n## Stock search links (check the licence before use)\n" + "\n".join(links)


# ---------------------------------------------------------------- 7. retakes

FRAMING = {
    "face": "face cam at eye level, chest-up, eyes on the upper third, light in front of you (window or lamp), "
            "not behind",
    "ipad": "iPad screen recording ON with the microphone ON (long-press the record button > Microphone)",
    "laptop": "laptop screen recording with the microphone ON, the window you talk about full screen, "
              "bigger font than usual",
    "voice": "voice mic on, 15-20 cm from your mouth",
}


def weak_spots(folder: Path, s: dict, plan: dict, max_beat_s: float = 14.0) -> list[dict]:
    """Retakes the measurements call for: a story beat nobody said, a beat that runs too long, a mumbled one
    (fillers or restarts in it), the face out of frame or too dark / blown out. The editor's own asks come first."""
    asks = []
    have = {b["beat"] for b in plan["beats"]}
    names = {"hook": "a one-line hook", "what": "what you are making", "progress": "what you got done today",
             "problem": "what went wrong", "payoff": "what it adds up to", "next": "what is next"}
    editor_beats = {r.get("for_beat") or r.get("beat") for r in plan["retakes"]}
    for group in NEEDED:
        if not have & set(group) and group[0] not in editor_beats:
            at = 0 if group[0] == "hook" else len(plan["beats"])
            say = {"hook": f"Day {s.get('day')} of making {s.get('making')}, and today ...",
                   "what": f"I'm making {s.get('making')}: it ...",
                   "progress": "Today I got ... done.", "payoff": "Tomorrow I ..."}.get(group[0], "...")
            asks.append({"kind": "missing", "beat": None, "beat_n": at, "for_beat": group[0],
                         "why": f"the story is missing {names[group[0]]}", "say": say + " (fill in, one sentence)",
                         "show": "your face" if group[0] in ("hook", "payoff") else "the thing you are making",
                         "devices": ["voice", "face"]})
    face_lumas = [((b.get("angle") or {}).get("stats", {}).get("face") or {}).get("luma") for b in plan["beats"]]
    face_lumas = sorted(v for v in face_lumas if v is not None)
    session_luma = face_lumas[len(face_lumas) // 2] if face_lumas else None
    for b in plan["beats"]:
        lines_flags = b.get("flags", [])
        if b["n"] == 1 and b["seconds"] > 3.5:
            asks.append({"kind": "hook", "beat": 1, "why": f"the hook takes {b['seconds']:.1f} s; it should land in "
                         "the first 0.5-1.5 s", "say": b["caption"] or _say(b, 10),
                         "show": "your face, close", "devices": ["voice", "face"]})
        if b["seconds"] > max_beat_s:
            asks.append({"kind": "long", "beat": b["n"], "why": f"beat {b['n']} runs {b['seconds']:.0f} s "
                         f"(keep a beat under {max_beat_s:.0f} s)",
                         "say": b["caption"] or _say(b),
                         "show": "same as before", "devices": _devices(b)})
        if any(f.startswith("fillers") or f == "restart" for f in lines_flags):
            asks.append({"kind": "mumbled", "beat": b["n"], "why": f"beat {b['n']} stumbles ({', '.join(lines_flags)})",
                         "say": _say(b), "show": "same as before", "devices": _devices(b)})
        st = (b.get("angle") or {}).get("stats", {}).get("face")
        if st and (b.get("layout") or "").endswith("face") or st and str(b.get("layout", "")).startswith("stack"):
            if st.get("face") is not None and st["face"] < 0.5:
                asks.append({"kind": "framing", "beat": b["n"], "why": f"beat {b['n']}: your face is in frame only "
                             f"{st['face']:.0%} of the time", "say": _say(b),
                             "show": "your face, centred", "devices": ["voice", "face"]})
            elif st.get("luma") is not None and not 45 <= st["luma"] <= 215 and session_luma is not None and \
                    abs(st["luma"] - session_luma) > 25:  # a whole dark session is a style or a room: a note, not a retake
                asks.append({"kind": "exposure", "beat": b["n"], "why": f"beat {b['n']}: the face cam is "
                             f"{'too dark' if st['luma'] < 45 else 'blown out'} (mean luma {st['luma']:.0f})",
                             "say": _say(b), "show": "your face, lit from the front",
                             "devices": ["voice", "face"]})
    return asks


def _say(b: dict, max_words: int = 22) -> str:
    """The line to say again: what he said in that beat (fillers out), cut at a sentence end when it is long."""
    ws = [w for w in b["text"].split() if _norm(w) not in FILLERS]
    if len(ws) <= max_words:
        return " ".join(ws)
    head = ws[:max_words]
    ends = [i for i, w in enumerate(head) if re.search(r"[.?!,]$", w) and i >= 6]
    return " ".join(head[: ends[-1] + 1] if ends else head) + " ..."


def _devices(b: dict) -> list[str]:
    lay = b.get("layout") or "face"
    devs = ["voice"]
    for part in lay.replace("stack:", "face+").replace("pip:", "face+").split("+"):
        if part and part not in devs:
            devs.append(part)
    return devs


def retakes(folder: Path, s: dict, plan: dict) -> str:
    """Merge the measured weak spots into the plan's retakes (numbered, stable across runs) and write the
    instructions Muk reads: the exact line, which devices, framing, what to show, how to slate and name files."""
    known = {(r.get("kind"), r.get("beat"), r.get("for_beat")) for r in plan["retakes"]}
    for a in weak_spots(folder, s, plan):
        if (a["kind"], a.get("beat"), a.get("for_beat")) in known:
            continue
        if len([r for r in plan["retakes"] if r.get("status") == "open"]) >= 5:
            break  # more than five asks and Muk might as well re-record; the rest are in the notes
        plan["retakes"].append({"id": len(plan["retakes"]) + 1, "status": "open", **a})
    day = s.get("day") or "N"
    head = [f"# Re-takes for day {day} of making {s.get('making')}", "",
            "For each one: start every device (mic ON), clap 3 times in a steady ~1 s rhythm where the face cam sees "
            f"your hands, say **\"day {day}, retake <number>\"**, pause a beat, then say the line. Stop all devices.",
            "Name the files `retake-<number>-voice.m4a`, `retake-<number>-face.mp4`, `retake-<number>-ipad.mp4`, "
            "`retake-<number>-laptop.mp4` and drop them into the same day folder. Running `wonhee dayx run` again "
            "slots them in.", ""]
    body = []
    open_ = [r for r in plan["retakes"] if r.get("status") == "open"]
    for r in plan["retakes"]:
        where = f"beat {r['beat']}" if r.get("beat") else f"new beat after beat {r.get('beat_n') or 0}"
        nd = {"want": f"you saying \"{r['say']}\"", "framing": FRAMING.get("face") if "face" in r["devices"] else None,
              "seconds": None, "why": "fix this: " + (r["why"][0].lower() + r["why"][1:] if r["why"] else "clarity").rstrip(".")}
        body += [f"## Retake {r['id']} ({where}, {r['kind']}){' — done' if r.get('status') == 'recorded' else ''}",
                 "", f"- **Why:** {r['why']}", f"- **Say:** \"{r['say']}\"",
                 f"- **Show:** {r.get('show') or 'your face'}",
                 "- **Record on:** " + "; ".join(f"{d} ({FRAMING[d]})" for d in r["devices"] if d in FRAMING),
                 f"- **Slate:** 3 claps, then \"day {day}, retake {r['id']}\"",
                 f"- {cut.request_line(nd)}", ""]
    if not plan["retakes"]:
        body = ["Nothing to re-take: the cut has every beat and nothing measured weak."]
    lum = [((b.get("angle") or {}).get("stats", {}).get("face") or {}).get("luma") for b in plan["beats"]]
    lum = [v for v in lum if v is not None]
    if lum and sum(lum) / len(lum) < 45:
        body += ["", f"**Next time:** the face cam was dark all session (mean luma {sum(lum) / len(lum):.0f} of 255). "
                 "The render lifts it, but a lamp or window in front of you looks far better than any lift."]
    md = "\n".join(head + body)
    (folder / RETAKES).write_text(md)
    return f"{len(open_)} open retake(s), {len(plan['retakes']) - len(open_)} recorded -> {folder / RETAKES}"


# ---------------------------------------------------------------- 8. render

def _src_chain(i: int, f: dict, rate: float, w: int, h: int, mode: str) -> str:
    """One device input into a w x h box: `cover` fills and crops the centre; `fit` shows the whole frame over a
    blurred, darkened copy of itself (screens keep every pixel readable)."""
    base = f"[{i}:v]setpts=(PTS-STARTPTS)/{rate},fps={FPS},setsar=1"
    if mode == "cover":
        return f"{base},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    return (f"{base},split[a{i}][b{i}];[b{i}]scale={w // 8}:{h // 8}:force_original_aspect_ratio=increase,"
            f"crop={w // 8}:{h // 8},gblur=sigma=6,eq=brightness=-0.18,scale={w}:{h}[bg{i}];"
            f"[a{i}]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos[fg{i}];"
            f"[bg{i}][fg{i}]overlay=(W-w)/2:(H-h)/2")


def screen_box(f: dict) -> int:
    """Height of the top box a screen gets in a stack: its full width at 1080, at most 1000 px (52%)."""
    ar = (f.get("w") or 16) / (f.get("h") or 9)
    return int(min(1000, W / ar)) // 2 * 2  # 1000: the caption sits under it and stays inside the text band


def compose(folder: Path, s: dict, b: dict, gains: dict[str, float] | None = None) -> Path:
    """One beat's picture and sound as a 1080x1920 clip: every piece of the beat cut from each device of the layout
    at its synced time (drift corrected by the device's rate) and joined, with the voice track as the sound
    (5 ms fades at each join so jump cuts don't click). Cached by the beat's layout, pieces and sync."""
    import hashlib

    groups = sess.takes(s)
    lay = b.get("layout") or "face"
    kind, _, scr = lay.partition(":")
    roles = [scr, "face"] if kind in ("stack", "pip") else [kind]
    per = []
    for p in b["pieces"]:
        g = groups[p["take"]]
        voice = g.get("voice") or g.get("face")
        per.append(([g[r] for r in roles], voice))
    key = hashlib.sha1(json.dumps([lay, b["pieces"], [[d["sync"] for d in ds] for ds, _ in per],
                                   [v["file"] for _, v in per], gains], sort_keys=True).encode()).hexdigest()[:12]
    out = cache(folder) / f"beat_{key}.mp4"
    if out.is_file():
        return out
    cmd = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
    graph, cat = [], []
    i = 0
    gains = gains or {}
    for k, p in enumerate(b["pieces"]):
        devs, voice = per[k]
        gain_db = gains.get(voice["file"], 0.0)
        d = p["t1"] - p["t0"]
        ins = []
        for f in devs:
            r = f["sync"]["rate"]
            cmd += ["-ss", f"{max(0.0, dev_t(f, p['t0'])):.4f}", "-t", f"{d * r + 0.2:.4f}", "-i", str(folder / f["file"])]
            ins.append((i, f, r))
            i += 1
        cmd += ["-ss", f"{p['t0']:.4f}", "-t", f"{d:.4f}", "-i", str(folder / voice["file"])]
        ai = i
        i += 1
        if kind in ("face", "ipad", "laptop"):
            j, f, r = ins[0]
            graph.append(_src_chain(j, f, r, W, H, "cover" if kind == "face" else "fit") +
                         f",trim=duration={d:.4f},setpts=PTS-STARTPTS[v{k}]")
        elif kind == "stack":
            (j1, f1, r1), (j2, f2, r2) = ins
            hs = screen_box(f1)
            graph.append(_src_chain(j1, f1, r1, W, hs, "fit") + f",trim=duration={d:.4f},setpts=PTS-STARTPTS[s{k}]")
            graph.append(_src_chain(j2, f2, r2, W, H - hs, "cover") + f",trim=duration={d:.4f},setpts=PTS-STARTPTS[f{k}]")
            graph.append(f"[s{k}][f{k}]vstack[v{k}]")
        else:  # pip: the screen full, Muk small in the lower right, above the caption-free bottom strip
            (j1, f1, r1), (j2, f2, r2) = ins
            graph.append(_src_chain(j1, f1, r1, W, H, "fit") + f",trim=duration={d:.4f},setpts=PTS-STARTPTS[s{k}]")
            graph.append(_src_chain(j2, f2, r2, 360, 480, "cover") + f",trim=duration={d:.4f},setpts=PTS-STARTPTS[f{k}]")
            graph.append(f"[s{k}][f{k}]overlay={W - 360 - 48}:{H - 480 - 380}[v{k}]")
        graph.append(f"[{ai}:a]aresample=48000,aformat=channel_layouts=stereo,highpass=f=70,volume={gain_db:.2f}dB,"
                     f"afade=t=in:d=0.005,afade=t=out:st={max(0, d - 0.005):.4f}:d=0.005,"
                     f"apad,atrim=duration={d:.4f}[a{k}]")
        cat.append(f"[v{k}][a{k}]")
    graph.append(f"{''.join(cat)}concat=n={len(cat)}:v=1:a=1[v][a]")
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset",
            "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise DayxError(f"compose beat {b['n']} ({lay}) failed: {r.stderr[-1500:]}")
    tmp.replace(out)
    return out


def loudness_gain(path: Path, target: float = -16.0) -> float:
    """dB to bring the voice track to about `target` LUFS (integrated, measured once), capped at ±18 dB."""
    r = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-i", str(path), "-vn", "-af", "ebur128", "-f", "null",
                        "-"], capture_output=True, text=True)
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    if not m or float(m[-1]) < -70:
        return 0.0
    return round(max(-18.0, min(18.0, target - float(m[-1]))), 2)


STYLE = {"font_time": "Figtree-VF.ttf", "size_time": 67, "time_weight": 700, "font_caption": "Figtree-VF.ttf",
         "size_caption": 62, "caption_weight": 600, "text_y": 520, "gap": 8, "line_gap": 8, "box": 0,
         "max_w": 900, "type_on_s": 0.5, "time_line": False, "shadow": 0.9, "shadow_r": 7, "ambient_volume": 1.0,
         "looks": {"clean": {"about": "talking at a desk: neutral-clean, a touch of contrast, skin kept",
                             "knobs": {"exposure": 0.04, "contrast": 0.1, "shadows": 0.08, "highlights": -0.1,
                                       "vibrance": 0.08, "skin_protect": 0.85},
                             "texture": {"sharpen": 0.3}, "intensity": 1.0}}}


def edit_of(folder: Path, s: dict, plan: dict, progress=lambda m: None) -> dict:
    """The cut engine's edit for this plan: one card per beat that has a picture, its pre-composed clip as the only
    shot, the voice at full volume, the beat's caption centred (on stacks, just under the seam: on the top of the
    face frame, never over the screen)."""
    gains = {}
    segs = []
    for b in plan["beats"]:
        if not b.get("layout") or not b.get("pieces"):
            continue
        g = sess.takes(s)[b["pieces"][0]["take"]]
        for p in b["pieces"]:
            gp = sess.takes(s)[p["take"]]
            voice = gp.get("voice") or gp.get("face")
            if voice["file"] not in gains:
                gains[voice["file"]] = loudness_gain(folder / voice["file"])
        progress(f"compose beat {b['n']} {b['layout']}")
        clip = compose(folder, s, b, gains)
        dur = sum(p["t1"] - p["t0"] for p in b["pieces"])
        seg = {"n": b["n"], "time": "", "caption": b.get("caption", ""), "volume": 1.0,
               "shots": [{"src": f"pre/{clip.name}", "in": 0.0, "out": round(dur, 3)}]}
        if b["layout"].startswith("stack:"):
            hs = screen_box(g[b["layout"].split(":")[1]])
            seg["style"] = {"text_y": max(cut.BAND_Y + 20, min(cut.BAND_Y + cut.BAND_H - 200, hs + 28))}
        segs.append(seg)
    day = plan.get("day")
    return {"name": f"dayx_day{day:02d}" if isinstance(day, int) else "dayx_cut", "version": plan.get("render_version",
            "v1"), "default_look": "clean", "style": STYLE, "segments": segs}


def render(folder: Path, s: dict, plan: dict, progress=lambda m: None) -> Path:
    edit = edit_of(folder, s, plan, progress)
    if not edit["segments"]:
        raise DayxError("nothing to render: no beat has a picture (run angle, or record the retakes)")
    work = cache(folder)
    pre = work / "pre"
    pre.mkdir(exist_ok=True)
    for seg in edit["segments"]:  # cut reads pre/<name> under its work folder
        name = seg["shots"][0]["src"].split("/", 1)[1]
        link = pre / name
        if not link.exists():
            link.symlink_to(work / name)
    paths = cut.Paths(footage=folder, work=work, out=folder)
    # cut's exposure match on cards that show Muk's face; screens keep their own brightness
    faces = {b["n"] for b in plan["beats"] if b.get("layout") and ("face" == b["layout"]
                                                                   or b["layout"].startswith(("stack", "pip")))}
    for line in cut.match_exposure(edit, paths, keep=tuple(sg["n"] for sg in edit["segments"] if sg["n"] not in faces)):
        progress(line)
    write_json(folder, "dayx_edit.json", edit)
    return cut.render(edit, paths, progress=progress)


# ---------------------------------------------------------------- the editor's reply (LLM schema)

from typing import Literal  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402


class PlanBeat(BaseModel):
    beat: Literal["hook", "what", "progress", "problem", "payoff", "next", "other"]
    lines: list[str] = Field(description="transcript line ids in play order")
    caption: str = Field(description="2-9 plain words, editorial, not the transcript")
    look_at: Literal["face", "ipad", "laptop", "auto"] = "auto"
    broll: list[str] = Field(default_factory=list, description="0-2 short footage search queries")


class PlanRetake(BaseModel):
    beat: int | None = Field(None, description="the beat (1-based, in your list) to redo; empty for a missing beat")
    for_beat: Literal["hook", "what", "progress", "problem", "payoff", "next", "other"] | None = None
    after: int | None = Field(None, description="missing beat: the beat number it follows (0 = first)")
    caption: str | None = None
    why: str
    say: str = Field(description="the exact short line for Muk to say, max 15 words, his own words")
    show: str = ""
    devices: list[Literal["voice", "face", "ipad", "laptop"]] = Field(default_factory=lambda: ["voice", "face"])


class DayxPlan(BaseModel):
    title: str
    beats: list[PlanBeat]
    retakes: list[PlanRetake] = Field(default_factory=list)
