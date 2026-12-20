"""dayx rig lanes: a Forge studio session folder (term*.cast, telemetry.jsonl, board.mp4, redaction.json,
session.json) -> lanes the dayx editor can cut, and a rough 9:16 preview in the series layout.

Why it exists: the fastest-agent series (Drive content/stage/fastest-agent/SERIES.md, 2026-12-20) is filmed in the
studio rig (automax services/studio). Its day folders hold no camera files yet, only terminal casts, telemetry and a
board video, so the voice-clap sync of dayx.py does not apply: everything here is on the session clock.

Rules:
- Leak gate first. A cast is used only if redaction.json says `clean`, its residual re-scan is empty, the canary test
  (if present) passed, and our own scan of its screens finds no canary or secret shape. Anything else is refused.
- Sync: cast time -> session clock from session.json's measured cast start (not the whole-second header); a cast
  whose measured error is over 0.5 s, or that has no measurement, is refused for timed use. Board frame i shows
  t0 + i/fps.
- Scoreboard values come only from logged `scoreboard` telemetry rows; with none, the chip says `receipt needed`.
- Outputs are new files beside the inputs (dayx_rig_plan_vN.json, dayx_rig_preview_vN.mp4); nothing is overwritten.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from wonhee.edit import vt

W, H, FPS = 1080, 1920, 30
MAX_SYNC_ERR_S = 0.5
MONO = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
MONO_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
TITLE = "fastest agent on one GPU"   # SERIES.md s4 banner, after the 12-20 claim-scope change

# SERIES.md s3: the spine every episode follows (seconds of the finished cut).
BEATS = (("hook", 0.0, 1.5), ("intro", 1.5, 4.0), ("concept", 4.0, 22.0), ("receipt", 22.0, 32.0),
         ("tonight", 32.0, 40.0))
INSERTS = ("agents", "scoreboard", "waterfall")
# Board sections in order (automax studio board.py frame()): header, AGENTS, FILES, RESEARCH TASKS, GPU/LLM, LOG.
SECTION_ORDER = ("agents", "files", "waterfall", "gpu", "log")

# Our scan of every cast screen, independent of the rig's redactor (defence in depth, not a replacement).
SECRET_SHAPES = [re.compile(p) for p in (
    r"CANARY-[A-Za-z0-9_-]{4,}", r"-----BEGIN [A-Z ]*PRIVATE KEY", r"\bsk-[A-Za-z0-9_-]{16,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}", r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\btskey-[A-Za-z0-9-]{10,}", r"\bAKIA[0-9A-Z]{16}\b", r"\bxox[abpr]-[A-Za-z0-9-]{10,}", r"\bAIza[0-9A-Za-z_-]{30,}",
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",
    r"(?i)[A-Z0-9_]*(?:TOKEN|SECRET|PASSW(?:OR)?D|API_?KEY|PRIVATE_KEY)[A-Z0-9_]*[\"']?\s*[=:]\s*[\"']?[^\s*'\"]{6,}", r"https?://[^\s/:@]+:[^\s/@*]{4,}@",
    r"(?i)--?(?:api[-_]?key|token|secret|passw(?:or)?d|auth)[ =]+\S", r"\$'[^'*]{6,}'",   # flag value; $'..' quoting
    r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")]

# xterm 16-colour palette, close to the board's colours.
PALETTE = [(10, 10, 10), (248, 81, 73), (63, 185, 80), (214, 160, 40), (88, 150, 230), (190, 110, 220),
           (80, 190, 200), (220, 220, 220), (110, 110, 110), (255, 120, 110), (110, 220, 120), (240, 200, 90),
           (130, 180, 255), (220, 150, 240), (120, 220, 230), (250, 250, 250)]
BG = (10, 10, 10)
# Instagram 9:16 safe area at 1080x1920: the top 220 px sit under the Reels header, the bottom 450 under the caption
# and username, and below y=1000 the right 120 px under the like/comment/share rail. Text stays inside.
SAFE = (60, 220, 1020, 1470)
RAIL_X, RAIL_Y = 960, 1000
TOP = 390        # content starts under the banner band (SAFE top .. TOP)
WHITE, GREY, GREEN, AMBER = (240, 240, 240), (150, 155, 160), (63, 185, 80), (214, 160, 40)


class RigError(RuntimeError):
    pass


@dataclass
class Cast:
    name: str
    header: dict
    events: list
    start: float | None          # session-clock (unix) time of cast t=0, measured
    sync_err: float | None
    refused: str = ""

    def abs_t(self, t: float) -> float:
        return (self.start or 0.0) + t


@dataclass
class Session:
    folder: Path
    meta: dict
    redaction: dict
    canary: dict | None
    telemetry: list[dict]
    casts: dict[str, Cast] = field(default_factory=dict)
    board_refused: str = ""

    @property
    def t0(self) -> float:
        return float(self.meta["started_at"])

    @property
    def duration(self) -> float:
        return float(self.meta.get("stopped_at", self.t0) - self.t0)

    @property
    def day(self):
        """Only a plain day number reaches the frame or the plan; anything else shows as '?'."""
        d = self.meta.get("day")
        return d if isinstance(d, int) and not isinstance(d, bool) and 0 <= d < 10000 else "?"

    @property
    def name(self):
        n = str(self.meta.get("name", ""))
        return n if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", n) and not secret_hits(n) else "held"


def _read(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def read_cast(path: Path) -> tuple[dict, list]:
    lines = path.read_text().splitlines()
    if not lines:
        raise RigError(f"{path.name}: empty cast")
    header = json.loads(lines[0])
    return header, [json.loads(l) for l in lines[1:] if l.strip()]


def scan_cast(header: dict, events: list) -> list[str]:
    """Secret shapes found in the stream or on any screen state. Masked text (****) never matches."""
    hits = set()
    stream = vt.TOKEN_RE.sub(lambda m: m.group(7) or "", "".join(e[2] for e in events if len(e) > 2 and e[1] == "o"))
    for rx in SECRET_SHAPES:
        if rx.search(stream):
            hits.add(rx.pattern)
    for _t, scr in vt.replay(header, events):
        text = scr.text()
        for rx in SECRET_SHAPES:
            if rx.pattern not in hits and rx.search(text):
                hits.add(rx.pattern)
    return sorted(hits)


def secret_hits(text: str) -> list[str]:
    return [rx.pattern for rx in SECRET_SHAPES if rx.search(text or "")]


HELD = "receipt needed: caption held (secret shape in the source)"


def safe_caption(text: str, seen: str | None = None) -> str:
    """A caption drawn from telemetry (a typed command) is shown only if no secret shape is in it and, when the
    gated cast's text is given, the same words were on that (redaction-checked) screen."""
    if secret_hits(text):
        return HELD
    if seen is not None and " ".join(text.split()) not in seen:
        return "receipt needed: caption not on the checked screen"
    return text


def gate(folder: Path, s: Session) -> list[str]:
    """Refuse every cast the rig's own gate or our scan does not clear. Returns one line per decision."""
    out = []
    red = s.redaction
    if red is None:
        reason = "no redaction.json"
    elif red.get("verdict") != "clean":
        reason = "redaction verdict is not clean"
    elif s.canary is not None and s.canary.get("verdict") != "PASS":
        reason = "canary test did not PASS"
    else:
        reason = ""
    for name, c in s.casts.items():
        if reason:
            c.refused = reason
        elif name not in (red.get("residual") or {}):
            c.refused = "not re-scanned in redaction.json residual"
        elif (red.get("residual") or {}).get(name):
            c.refused = "residual hits in redaction.json"   # fixed text: the details never reach the plan
        elif name not in (red.get("artifacts") or {}):
            c.refused = "not listed in redaction.json"
        else:
            hits = scan_cast(c.header, c.events)
            if hits:
                c.refused = f"own scan found {len(hits)} secret shape(s)"
        out.append(f"{name}: {'REFUSED: ' + c.refused if c.refused else 'ok'}")
    return out


def load(folder: Path) -> Session:
    folder = Path(folder)
    meta = _read(folder / "session.json")
    if not meta or "started_at" not in meta:
        raise RigError(f"{folder}: no studio session.json")
    tel = []
    tp = folder / "telemetry.jsonl"
    if tp.is_file():
        for line in tp.read_text().splitlines():
            if line.strip():
                tel.append(json.loads(line))
    tel.sort(key=lambda e: e.get("t", 0))
    s = Session(folder, meta, _read(folder / "redaction.json"), _read(folder / "canary-test.json"), tel)
    sync = (meta.get("sync") or {}).get("casts") or {}
    for p in sorted(folder.glob("term*.cast")):   # only termN.cast names are used (a name is shown in the plan)
        if not re.fullmatch(r"term[0-9]{1,3}\.cast", p.name):
            continue
        header, events = read_cast(p)
        m = sync.get(p.name) or (meta.get("casts", {}).get(p.name) or {}).get("sync")
        start = float(m["start"]) if m and "start" in m else None
        err = float(m["max_err_s"]) if m and "max_err_s" in m else None
        s.casts[p.name] = Cast(p.name, header, events, start, err)
    gate(folder, s)
    bt = folder / "board-text.txt"
    s.board_refused = ""
    if s.redaction is None or s.redaction.get("verdict") != "clean":
        s.board_refused = "redaction not clean"
    elif not bt.is_file() or "board-text.txt" not in (s.redaction.get("residual") or {}):
        s.board_refused = "board-text.txt missing or not re-scanned in redaction.json"
    elif (s.redaction.get("residual") or {}).get("board-text.txt"):
        s.board_refused = "residual hits in board text"
    elif bt.is_file() and secret_hits(bt.read_text(errors="replace")):
        s.board_refused = "own scan found a secret shape in board-text.txt"
    else:   # board frame i must show t0 + i/fps: refuse footage whose measured timecode error is unknown or > 0.5 s
        tc = (meta.get("sync") or {}).get("board_video_timecode") or {}
        err = tc.get("max_err_ms")
        if not isinstance(err, (int, float)) or not math.isfinite(err) or err < 0 or tc.get("undecodable"):
            s.board_refused = "board timecode not measured"
        elif err / 1000 > MAX_SYNC_ERR_S:
            s.board_refused = f"board timecode error {err} ms"
    for c in s.casts.values():
        good = (c.start is not None and c.sync_err is not None and math.isfinite(c.start)
                and math.isfinite(c.sync_err) and 0 <= c.sync_err <= MAX_SYNC_ERR_S)
        if not c.refused and not good:
            c.refused = ("no measured sync" if c.start is None or c.sync_err is None
                         else "sync measurement invalid or over 0.5 s")
    return s


def usable(s: Session) -> list[Cast]:
    return [c for c in s.casts.values() if not c.refused]


def screen_at(c: Cast, abs_t: float) -> vt.Screen:
    """The cast's screen as it stood at session-clock time abs_t."""
    want = abs_t - (c.start or 0.0)
    scr = vt.Screen(int(c.header.get("width", 80)), int(c.header.get("height", 24)))
    for ev in c.events:
        if len(ev) < 3 or ev[1] != "o":
            continue
        if float(ev[0]) > want:
            break
        scr.feed(ev[2])
    return scr


def cmd_sync(s: Session, c: Cast) -> tuple[list[float], int]:
    """For each logged command (telemetry `cmd`, preexec time on the session clock), find that command's text in the
    cast stream, in order, and the first Enter after it; the error is |Enter time - preexec time|. Returns (errors,
    commands not found in the cast). Measured, not assumed: an unrelated newline cannot stand in for the Enter."""
    newlines, stream = [], ""   # (stream offset of each newline character, its event's session time)
    for e in c.events:
        if len(e) > 2 and e[1] == "o":
            piece = vt.TOKEN_RE.sub(lambda m: m.group(7) or ("\n" if m.group(6) == "\n" else ""), e[2])
            t = c.abs_t(float(e[0]))
            newlines += [(len(stream) + i, t) for i, ch in enumerate(piece) if ch == "\n"]
            stream += piece
    errs, missing, cursor = [], 0, 0
    for e in s.telemetry:
        if e.get("type") != "cmd":
            continue
        text = " ".join(str(e.get("cmd", "")).split())
        k = stream.find(text, cursor) if text else -1
        if k < 0:
            missing += 1
            continue
        end = k + len(text)
        enter = next((t for p, t in newlines if p >= end), None)
        if enter is None:
            missing += 1
            continue
        cursor = end
        # `t` is the preexec hook's $EPOCHREALTIME; `at` is when the collector read the spool (later, up to ~0.5 s)
        errs.append(abs(enter - float(e["t"])))
    return errs, missing

def board_frame(s: Session, abs_t: float) -> int:
    fps = float((s.meta.get("board") or {}).get("fps", 10))
    frames = int((s.meta.get("board") or {}).get("frames", 0)) or 1
    return max(0, min(frames - 1, int(round((abs_t - s.t0) * fps))))


def chip_view(sb: dict | None) -> dict | None:
    """What the chip may draw from one logged scoreboard row: its value, metric, percentage and the set it was
    measured on. A row that names no set draws nothing (receipts rule: a number never shows without its set);
    agent-hours are not drawn, since no ledger row backs them."""
    sb = sb or {}
    name, metric, value = sb.get("set"), sb.get("metric"), sb.get("value")
    if not (isinstance(name, str) and name and isinstance(metric, str) and metric
            and isinstance(value, (int, float)) and not isinstance(value, bool) and value == value):
        return None
    pct = sb.get("pct")
    pct = pct if isinstance(pct, (int, float)) and not isinstance(pct, bool) and pct == pct else None
    per = metric[6:] if metric.startswith("s per ") else metric
    ws = per.split()
    word = ws[0] if len(ws) > 1 else ""        # "correct answer" -> "90% correct", "per answer"
    return {"value": value, "per": per, "pct": pct, "word": word, "noun": ws[-1] if ws else "", "set": name,
            "row": sb.get("row")}


def scoreboard_at(s: Session, abs_t: float) -> dict | None:
    """The last logged `scoreboard` row at or before abs_t (the pinned, ledger-backed value)."""
    best = None
    for e in s.telemetry:
        if e.get("type") == "scoreboard" and e["t"] <= abs_t:
            best = e
    return best


# ---------- the plan ----------
def _cmds(s: Session) -> list[dict]:
    return [e for e in s.telemetry if e.get("type") == "cmd"]


def default_plan(s: Session, hook: str = "") -> dict:
    """Pick a source moment for each beat of SERIES.md s3 from what the session logged. Rough on purpose: the
    lead or the LLM cut can edit the plan file and re-render."""
    cmds = _cmds(s)
    t_end = s.t0 + s.duration
    # Everything the usable casts ever showed, whitespace-normalised: a command caption must be in it.
    seen = " ".join(" ".join(scr.text().split()) for c in usable(s) for _t, scr in vt.replay(c.header, c.events))
    asks = [e for e in cmds if re.match(r"\s*(ask|research|run)\b", e["cmd"])]
    live = [e for e in s.telemetry if e.get("type") == "research_task" and not e.get("backfill")]
    tonight = [e for e in cmds if re.search(r"overnight|tonight|queue|nohup|schedule", e["cmd"])]
    notes = {k: [e for e in s.telemetry if e.get("type") == k and isinstance(e.get(f), str) and e[f].strip()]
             for k, f in (("overnight", "what"), ("tomorrow", "line"))}
    first = cmds[0]["t"] if cmds else s.t0
    concept_t = (asks[0]["t"] if asks else first) - 1.0
    beats = []
    for name, a, b in BEATS:
        dur = b - a
        if name == "hook":
            src = {"lane": "term", "at": (asks[0]["t"] if asks else first) - 0.2, "speed": 1.0}
            # The hook is the episode brief's line (written by the lead/owner, not session data), so it is not
            # required on screen; it still passes the secret scan.
            caption = safe_caption(hook) if hook else "receipt needed: the hook line (ep brief, hook 1)"
        elif name == "intro":
            src = {"lane": "term", "at": s.t0 + 0.5, "speed": 1.0}
            caption = f"I'm 19, I build inference engines. Day {s.day} of building the fastest research agent on one gaming GPU."
        elif name == "concept":
            # The ask and its answer play at 2x; the second half cuts to the timing waterfall when a live task finished.
            src = {"lane": "term", "at": concept_t, "speed": 2.0}
            caption = safe_caption(asks[0]["cmd"].strip(), seen) if asks else "the concept: receipt needed"
        elif name == "receipt":
            sb = [e for e in s.telemetry if e.get("type") == "scoreboard"]
            at = (live[-1]["t"] if live else (sb[-1]["t"] if sb else t_end - dur))
            src = {"lane": "board", "insert": "waterfall" if live else "scoreboard", "at": min(at, t_end - dur)}
            caption = "the scoreboard: logged, not typed"
        else:
            # `studio overnight` and `studio tomorrow` notes are the logged rows for these lines; without them, the
            # last overnight-looking command. With a tomorrow tease the beat splits in two halves.
            on, tm = notes["overnight"], notes["tomorrow"]
            at = ((on[-1]["t"] if on else tonight[-1]["t"] if tonight else t_end - dur) - 0.5)
            src = {"lane": "board", "insert": "agents", "at": min(at, t_end - dur)}
            caption = (safe_caption("tonight: " + on[-1]["what"].strip()) if on
                       else safe_caption(tonight[-1]["cmd"].strip(), seen) if tonight else "tonight's run: receipt needed")
            if tm:
                mid = (a + b) / 2
                beats.append({"beat": name, "start": a, "end": mid, "caption": caption, **src})
                beats.append({"beat": "tomorrow", "start": mid, "end": b,
                              "caption": safe_caption("tomorrow: " + tm[-1]["line"].strip()), "lane": "board",
                              "insert": "agents", "at": min(src["at"] + (mid - a), t_end - (b - mid))})
                continue
        beats.append({"beat": name, "start": a, "end": b, "caption": caption, **src})
    for bt in beats:   # every chip row the beat can show, for the reviewer's exact receipts check
        t_a = float(bt["at"])
        t_b = t_a + (bt["end"] - bt["start"]) * float(bt.get("speed", 1.0))
        rows = [scoreboard_at(s, t_a)] + [e for e in s.telemetry if e.get("type") == "scoreboard" and t_a < e["t"] <= t_b]
        views = [v for v in (chip_view(r) for r in rows) if v]
        bt["chip"] = [v for i, v in enumerate(views) if v not in views[:i]]
    return {"session": s.name, "day": s.day, "fps": FPS, "beats": beats,
            "casts": {(n if re.fullmatch(r"term[0-9]{1,3}\.cast", n) else f"cast-{i}"): ("refused: " + c.refused if c.refused
                      else "ok") for i, (n, c) in enumerate(s.casts.items())}}


def source_time(beat: dict, out_t: float) -> float:
    """Session-clock time shown at output time out_t (seconds into the cut) inside this beat."""
    return float(beat["at"]) + (out_t - float(beat["start"])) * float(beat.get("speed", 1.0))


# ---------- drawing ----------
def _font(size: int, bold: bool = False):
    p = MONO_BOLD if bold and MONO_BOLD.exists() else MONO
    return ImageFont.truetype(str(p), size)


class Terminal:
    """Draws a vt.Screen crisp at full 1080 width (80 columns -> 13 px cells)."""

    def __init__(self, cols: int, rows: int, width: int = W - 40):
        self.cols, self.rows = cols, rows
        size = 30
        while size > 8 and _font(size).getlength("M" * cols) > width:
            size -= 1
        self.f = _font(size)
        self.fb = _font(size, bold=True)
        self.cw = self.f.getlength("M")
        self.lh = int(size * 1.25)
        self.size = (int(self.cw * cols) + 1, self.lh * rows)

    def draw(self, scr: vt.Screen) -> Image.Image:
        im = Image.new("RGB", self.size, BG)
        d = ImageDraw.Draw(im)
        for y in range(min(self.rows, scr.rows)):
            row, fg = scr.grid[y], scr.fg[y]
            x = 0
            while x < len(row):   # one draw call per run of equal colour
                j = x
                while j < len(row) and fg[j] == fg[x]:
                    j += 1
                text = "".join(row[x:j])
                if text.strip():
                    col = PALETTE[fg[x] % 16]
                    d.text((x * self.cw, y * self.lh), text, fill=col, font=self.fb if fg[x] >= 8 else self.f)
                x = j
        return im


def board_sections(im: Image.Image) -> dict[str, tuple[int, int, int, int]]:
    """Find the board's section rules (the grey 2 px lines) and return each section's crop box."""
    g = im.convert("RGB")
    px = g.load()
    rows = []
    for y in range(160, g.height - 40):
        # video frames are lossy: the rule's (40, 40, 40) arrives as roughly that, not exactly
        n = sum(1 for x in range(700, 1050, 7) if all(abs(px[x, y][k] - 40) <= 10 for k in range(3)))
        if n > 40 and (not rows or y - rows[-1] > 8):
            rows.append(y)
    boxes = {}
    for i, name in enumerate(SECTION_ORDER):
        if i < len(rows):
            y0 = rows[i] - 16
            y1 = rows[i + 1] - 18 if i + 1 < len(rows) else g.height - 40
            boxes[name] = (0, max(0, y0), g.width, y1)
    return boxes


def board_png(board: Path, frame: int, fps: float, out: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{frame / fps:.3f}", "-i", str(board), "-frames:v", "1",
                    str(out)], check=True)
    return out


def board_segment(board: Path, start_frame: int, n_frames: int, fps: float, tmp: Path) -> list[Image.Image]:
    """Decode n board frames from start_frame (source fps) as PIL images."""
    pat = tmp / "b%05d.png"
    for p in tmp.glob("b*.png"):
        p.unlink()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start_frame / fps:.3f}", "-i", str(board),
                    "-frames:v", str(max(1, n_frames)), str(pat)], check=True)
    return [Image.open(p).convert("RGB") for p in sorted(tmp.glob("b*.png"))]


def _wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def chrome(im: Image.Image, day, sb: dict | None, caption: str) -> Image.Image:
    """SERIES.md s4 layout: top banner, scoreboard chip top-right, captions centred."""
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, TOP - 8], fill=BG)
    d.text((SAFE[0], SAFE[1] + 12), f"Day {day}", fill=WHITE, font=_font(56, True))
    d.text((SAFE[0], SAFE[1] + 84), TITLE, fill=GREY, font=_font(28))
    x0, y0, x1, y1 = 600, SAFE[1] + 8, SAFE[2], SAFE[1] + 150
    d.rectangle([x0, y0, x1, y1], outline=WHITE, width=2, fill=BG)
    v = chip_view(sb)
    if v:
        d.text((x0 + 16, y0 + 8), f"{v['value']:g}s", fill=WHITE, font=_font(58, True))
        d.text((x0 + 16, y0 + 78), f"per {v['noun']}", fill=GREY, font=_font(22))
        d.text((x0 + 210, y0 + 18), f"{v['pct']:g}% {v['word']}" if v["pct"] is not None else "",
               fill=GREEN, font=_font(24, True))
        d.text((x0 + 210, y0 + 54), v["set"][:16], fill=AMBER, font=_font(24, True))
    else:
        d.text((x0 + 16, y0 + 40), "receipt needed", fill=AMBER, font=_font(30, True))
    if caption:
        f = _font(40, True)
        left, right = SAFE[0] + 14, RAIL_X - 14          # the caption band is below RAIL_Y: keep off the rail
        lines = _wrap(d, caption, f, right - left)[:3]
        y = SAFE[3] - 62 * len(lines)
        cx = (left + right) / 2
        for ln in lines:
            w = d.textlength(ln, font=f)
            d.rectangle([cx - w / 2 - 14, y - 6, cx + w / 2 + 14, y + 52], fill=(0, 0, 0))
            d.text((cx - w / 2, y), ln, fill=WHITE, font=f)
            y += 62
    return im


def compose_chip(sb: dict | None) -> Image.Image:
    """The scoreboard insert, drawn large from the logged row only (never cropped from the board, whose chip can
    show computed fallbacks such as agent-hours or 0.0)."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 80, 560, W - 80, 1260
    d.rectangle([x0, y0, x1, y1], outline=WHITE, width=4)
    v = chip_view(sb)
    if v:
        d.text((x0 + 50, y0 + 50), f"{v['value']:g}s", fill=WHITE, font=_font(200, True))
        d.text((x0 + 60, y0 + 290), f"per {v['per']}", fill=GREY, font=_font(48))
        d.text((x0 + 60, y0 + 400), f"{v['pct']:g}% {v['word']}" if v["pct"] is not None else "",
               fill=GREEN, font=_font(64, True))
        d.text((x0 + 60, y0 + 500), f"set: {v['set'][:24]}", fill=AMBER, font=_font(64, True))
    else:
        d.text((x0 + 60, y0 + 300), "receipt needed", fill=AMBER, font=_font(90, True))
    return im


def compose_term(term_img: Image.Image) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    im.paste(term_img, ((W - term_img.width) // 2, TOP))
    return im


def compose_board(crop: Image.Image, insert: str) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    room = SAFE[3] - TOP - 200       # leave the caption band clear
    scale = min((W - 40) / crop.width, room / crop.height, 2.2)
    c = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    im.paste(c, ((W - c.width) // 2, TOP + max(0, (room - c.height) // 2)))
    return im


def render(s: Session, plan: dict, out_mp4: Path, progress=lambda m: None) -> Path:
    """Write the rough 9:16 preview: one frame per 1/FPS of the cut, every pixel from the session's own lanes."""
    casts = usable(s)
    term = next((c for c in casts if c.name == "term1.cast"), casts[0] if casts else None)
    board = s.folder / "board.mp4"
    fps_b = float((s.meta.get("board") or {}).get("fps", 10))
    total = max(b["end"] for b in plan["beats"])
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw = tmp / "out.mp4"
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                              "-movflags", "+faststart", str(raw)], stdin=subprocess.PIPE)
        tdraw = Terminal(int(term.header.get("width", 80)), int(term.header.get("height", 24))) if term else None
        for b in plan["beats"]:
            n = int(round((b["end"] - b["start"]) * FPS))
            progress(f"{b['beat']}: {b['lane']} {b.get('insert', '')} at session +{b['at'] - s.t0:.1f}s")
            frames = None
            if b["lane"] == "board" and b.get("insert") == "scoreboard":
                frames = None
            elif b["lane"] == "board" and board.is_file() and not s.board_refused:
                f0 = board_frame(s, float(b["at"]))
                span = int(round((b["end"] - b["start"]) * float(b.get("speed", 1.0)) * fps_b)) + 1
                frames = board_segment(board, f0, span, fps_b, tmp)
                boxes = board_sections(frames[0]) if frames else {}
                box = boxes.get(b.get("insert", "agents"))
                if box is None:   # never the whole board: its header chip can hold unlogged values
                    progress(f"  no {b.get('insert')} section found; showing the logged scoreboard instead")
                    frames = None
            last_key, last_img = None, None
            for i in range(n):
                out_t = b["start"] + i / FPS
                src_t = source_time(b, out_t)
                if b["lane"] == "term" and term is not None:
                    scr = screen_at(term, src_t)
                    key = scr.text()
                    if key != last_key:
                        last_img, last_key = compose_term(tdraw.draw(scr)), key
                    base = last_img
                elif b["lane"] == "board" and (b.get("insert") == "scoreboard" or not frames):
                    base = compose_chip(scoreboard_at(s, src_t))
                elif frames:
                    k = min(len(frames) - 1, int((src_t - float(b["at"])) * fps_b))
                    fr = frames[k]
                    base = compose_board(fr.crop(box), b.get("insert", ""))
                else:
                    base = Image.new("RGB", (W, H), BG)
                im = chrome(base.copy(), s.day, scoreboard_at(s, src_t), b.get("caption", ""))
                p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():
            raise RigError("ffmpeg failed writing the preview")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw, out_mp4)
    return out_mp4


def next_free(folder: Path, stem: str, ext: str) -> Path:
    """Reserve the next free versioned name by creating it exclusively (O_EXCL), so two runs never share one."""
    v = 1
    while True:
        p = folder / f"{stem}_v{v}{ext}"
        try:
            with open(p, "x"):
                return p
        except FileExistsError:
            v += 1


def run(folder: Path, hook: str = "", progress=lambda m: None, render_video: bool = True) -> tuple[bool, str]:
    s = load(folder)
    out = [f"session {s.name} day {s.day}, {s.duration:.0f} s"]
    for n, c in s.casts.items():
        out.append(f"{n}: " + (f"REFUSED: {c.refused}" if c.refused else f"ok (sync err {c.sync_err} s)"))
    out.append("board.mp4: " + (f"REFUSED: {s.board_refused}" if s.board_refused else "ok"))
    ok = usable(s)
    if not ok:
        return False, "\n".join(out + ["no usable cast: nothing rendered"])
    for c in ok:
        errs, missing = cmd_sync(s, c)
        if errs:
            out.append(f"{c.name}: command Enter vs preexec, max {max(errs):.3f} s over {len(errs)} commands"
                       + (f" ({missing} not found in the cast)" if missing else ""))
            if max(errs) > MAX_SYNC_ERR_S:
                c.refused = f"measured command sync {max(errs):.3f} s > {MAX_SYNC_ERR_S} s"
                out.append(f"{c.name}: REFUSED: {c.refused}")
    ok = usable(s)
    if not ok:
        return False, "\n".join(out + ["no usable cast after the sync check: nothing rendered"])
    plan = default_plan(s, hook=hook)
    pp = next_free(Path(folder), "dayx_rig_plan", ".json")
    pp.write_text(json.dumps(plan, indent=1))
    out.append(f"plan: {pp}")
    if render_video:
        mp4 = render(s, plan, next_free(Path(folder), "dayx_rig_preview", ".mp4"), progress=progress)
        import hashlib
        plan["render"] = {"file": mp4.name, "sha256": hashlib.sha256(mp4.read_bytes()).hexdigest()}
        pp.write_text(json.dumps(plan, indent=1))     # binds the plan to the exact cut the reviewer will read
        out.append(f"preview: {mp4}")
    return True, "\n".join(out)
