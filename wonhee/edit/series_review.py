"""Series review: is a Day N cut postable? Six checks, two of them strict, and a ready pack for a cut that passes.

Why it exists: the fastest-agent series lives on receipts. Every number on screen must come from a logged row (the
gains ledger, revealed by this episode or earlier, or the set's baseline; or the session's own logs), and nothing
secret may show. Those two checks are strict: a failure exits non-zero and blocks the pack. The others (hook by
1.5 s, length, captions inside the 9:16 safe area and readable muted, banner and chip present) are craft checks that
the review lists for a fix but do not block. A cheap model may add subjective notes; it never decides a check.

Layout knowledge comes from the rig (wonhee/edit/rig.py): the banner band is y < rig.TOP, the caption band is the
bottom of the safe area, and the content between them is the recorded terminal or board. Text in the two chrome
bands is what the episode claims; the content is a recording, receipted by construction (rendered from the casts
and telemetry that passed the studio gate). OCR runs on the chrome bands at REVIEW_FPS for numbers and on whole
frames for secret shapes; the render plan gives the exact caption and chip text as well.

Series config: `series.json` in the cut's folder or a parent (ledger path, facts, target length, ready-to-post root).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from wonhee.edit import rig

REVIEW_FPS = 5.0
HOOK_S = 1.5
# Every digit run on screen is a number, inside words too ("p99", "3x", "Qwen3"): names with digits are receipted
# through series.json facts. Signs, grouping, decimals and exponents stay part of the number they belong to.
NUM_RE = re.compile(r"(?<!\d)(?<!\d\.)((?:(?<![\w])[-+−])?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)")
REVEALED_RE = re.compile(r"^(?:day|ep)\s*(\d+)$", re.I)
# a speed claim: a number with a time unit ("38.8 s", "78 SECONDS", "3.1 min", "780 ms") and its denominator if
# said ("per correct answer", "/task"). Hours count only with a denominator: "9 hours" alone is a run length.
SPEED_RE = re.compile(NUM_RE.pattern + r"\s*(ms|milliseconds?|msecs?|s|sec|secs|seconds?|min|mins|minutes?|h|hr|hrs|hours?)"
                      r"(?![a-z])(?=(?:\s*(?:/|\bper\b|\ba\b|\ban\b|\beach\b)\s*([^.,;:!?()\[\]|·—\n]{1,40}))?)", re.I)
# (the denominator is read in a lookahead, so it never swallows a second speed that follows it)
# words that may follow a complete denominator ("per correct answer ON one gaming GPU")
DENOM_END = {"on", "in", "with", "at", "from", "for", "using", "by", "via", "over"}
UNITS = {"ms": "ms", "millisecond": "ms", "milliseconds": "ms", "msec": "ms", "msecs": "ms", "s": "s", "sec": "s",
         "secs": "s", "second": "s", "seconds": "s", "min": "min", "mins": "min", "minute": "min", "minutes": "min",
         "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h"}
OLD_SET_RE = re.compile(r"\bold\s+set\b", re.I)
CANARY_RE = re.compile(r"CANARY-?[A-Za-z0-9_-]{3,}", re.I)


class ReviewError(Exception):
    pass


@dataclass
class Check:
    name: str
    ok: bool
    strict: bool
    detail: str
    items: list[str] = field(default_factory=list)


# ---------- config and inputs ----------
def find_config(start: Path) -> tuple[dict, Path | None]:
    for d in [start, *start.parents]:
        p = d / "series.json"
        if p.is_file():
            return json.loads(p.read_text()), p
    return {}, None


def plan_for(cut: Path) -> Path | None:
    m = re.search(r"_v(\d+)\.mp4$", cut.name)
    if m:
        p = cut.with_name(f"dayx_rig_plan_v{m.group(1)}.json")
        if p.is_file():
            return p
    return None


def read_jsonl(p: Path) -> list[dict]:
    out = []
    if p.is_file():
        for line in p.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(e, dict):
                out.append(e)
    return out


def probe(cut: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", str(cut)], capture_output=True, text=True)
    if r.returncode:
        raise ReviewError(f"ffprobe failed on {cut}: {r.stderr.strip()[-200:]}")
    j = json.loads(r.stdout)
    st = (j.get("streams") or [{}])[0]
    return {"w": st.get("width"), "h": st.get("height"), "duration": float(j["format"]["duration"])}


# ---------- numbers and the ledger ----------
def norm(n: str) -> str:
    """'1,487' -> '1487', '38.80' -> '38.8', '07' -> '7', '.5' -> '0.5', '1e9' stays '1e9', '-3' stays '-3'
    (a sign is part of the claim: -38.8 is not 38.8)."""
    n = n.replace(",", "").replace("−", "-").lstrip("+")
    sign = "-" if n.startswith("-") else ""
    n = n.lstrip("-")
    exp = ""
    m = re.search(r"[eE][-+]?\d+$", n)
    if m:
        n, exp = n[:m.start()], m.group(0).lower()
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    n = n.lstrip("0") or "0"
    if n.startswith("."):
        n = "0" + n
    return sign + n + exp


def numbers_in(text: str) -> list[str]:
    out = [norm(m.group(1)) for m in NUM_RE.finditer(text or "")]
    # a dotted run ("Qwen3.0.999", "1.2.3") hides its later parts from NUM_RE: each part is a number too
    for m in re.finditer(r"\d+(?:\.\d+){2,}", text or ""):
        out += [norm(x) for x in m.group(0).split(".") if norm(x) not in out]
    return out


def ledger_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """Header and rows of the first markdown table with a `revealed` column."""
    header, rows = [], []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not (s.startswith("|") and s.endswith("|")):
            if header and rows:
                break
            continue
        if re.fullmatch(r"\|[\s|:-]+\|", s):
            continue
        cells = [c.strip() for c in s[1:-1].split("|")]
        if not header:
            if "revealed" in [c.lower() for c in cells]:
                header = [c.lower() for c in cells]
            continue
        if len(cells) == len(header):
            rows.append(cells)
    return header, rows


def allowed_numbers(ep: int, cfg: dict, telemetry: list[dict], day: int | None) -> dict[str, str]:
    """number -> its receipt. Ledger rows count once revealed in day <= ep or when they are a baseline/reference;
    session scoreboard rows count when they name their set; facts and the day number count as themselves."""
    ok: dict[str, str] = {}
    if day is not None:
        ok.setdefault(norm(str(day)), "the episode's day number")
    for k, why in (cfg.get("facts") or {}).items():      # "19": age, or a name with digits: "Qwen3-30B-A3B"
        for x in numbers_in(str(k)):
            ok.setdefault(x, f"fact: {k} ({why})")
    lp = cfg.get("ledger")
    if lp:
        p = Path(lp).expanduser()
        if not p.is_file():
            raise ReviewError(f"ledger {p} not found")
        header, rows = ledger_rows(p)
        ri = header.index("revealed")
        skip = {header.index(c) for c in ("date", "trial") if c in header}
        basis = header.index("n / basis") if "n / basis" in header else None
        for n, cells in enumerate(rows, 1):
            m = REVEALED_RE.match(cells[ri])
            # a baseline is said exactly, in the factor or verdict cell ("baseline" / "reference"), never inferred
            base = any(cells[header.index(h)].strip().lower() in ("baseline", "reference")
                       for h in ("factor", "verdict") if h in header)
            if not ((m and int(m.group(1)) <= ep) or base):
                continue
            src = (f"ledger row {n} ({'revealed ' + cells[ri] if m else 'baseline'}; set: "
                   f"{cells[basis] if basis is not None else '?'})")
            for i, c in enumerate(cells):
                if i in skip or i == ri:
                    continue
                for x in numbers_in(c):
                    ok.setdefault(x, src)
    for e in telemetry:
        if e.get("type") in ("scoreboard", "scoreboard_live") and rig.chip_view(e):
            v = rig.chip_view(e)
            for x in (v["value"], v["pct"]):
                if isinstance(x, (int, float)):
                    ok.setdefault(norm(f"{x:g}"), f"session scoreboard row (set {v['set']})")
            for x in numbers_in(v["set"]):
                ok.setdefault(x, f"the set's name {v['set']}")
    return ok


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def set_re(name: str) -> re.Pattern:
    """The set's name as a whole token, hyphens optional, an optional version: SimpleQA-50 matches "simpleqa-50-v1"
    and "SimpleQA50", never "SimpleQA-500"."""
    parts = [re.escape(x) for x in re.split(r"[^a-z0-9]+", name.lower()) if x]
    return re.compile(r"(?<![a-z0-9])" + r"[-_ ]?".join(parts) + r"(?:[-_ ]?v\d+)?(?![a-z0-9])", re.I)


def same_set(a: str, series_set: str) -> bool:
    return bool(set_re(series_set).fullmatch(str(a).strip()))


def series_metric(cfg: dict, telemetry: list[dict]) -> tuple[str, str] | None:
    """(set, metric) the series is scored on: series.json "metric" {"set", "unit"}, else the session's static
    scoreboard row. None when neither names one."""
    m = cfg.get("metric")
    if isinstance(m, dict) and m.get("set") and m.get("unit"):
        return str(m["set"]), str(m["unit"])
    for e in telemetry:
        if e.get("type") == "scoreboard" and e.get("mode", "static") == "static" and e.get("set") and e.get("metric"):
            return str(e["set"]), str(e["metric"])
    return None


def series_speeds(pair: tuple[str, str], cfg: dict, telemetry: list[dict]) -> dict[str, str]:
    """speed number -> source, for numbers measured on the series' own (set, metric): session scoreboard rows with
    that set and metric, and ledger rows whose metric cell is that metric and that name the set."""
    srx, mk = set_re(pair[0]), _key(pair[1])
    out: dict[str, str] = {}
    for e in telemetry:
        if e.get("type") in ("scoreboard", "scoreboard_live") and isinstance(e.get("value"), (int, float)) \
                and same_set(e.get("set", ""), pair[0]) and _key(e.get("metric", "")) == mk:
            out.setdefault(norm(f"{e['value']:g}"), f"session scoreboard ({e.get('set')}, {e.get('metric')})")
    lp = cfg.get("ledger")
    if lp and Path(lp).expanduser().is_file():
        header, rows = ledger_rows(Path(lp).expanduser())
        if "metric" in header and "before → after" in header:
            mi, bi = header.index("metric"), header.index("before → after")
            for n, cells in enumerate(rows, 1):
                if _key(cells[mi]) == mk and any(srx.search(c) for c in cells):
                    for x in numbers_in(cells[bi]):
                        out.setdefault(x, f"ledger row {n} ({pair[0]}, {pair[1]})")
    return out


def speed_claims(text: str) -> list[str]:
    return [norm(m.group(1)) for m in SPEED_RE.finditer(text)
            if not (UNITS.get(m.group(2).lower()) == "h" and not m.group(3))]


def off_metric(text: str, pair: tuple[str, str], speeds: dict[str, str]) -> list[str]:
    """Speeds in text that are not the series metric: wrong value, wrong unit (ms / min / h for a seconds metric) or
    a different denominator ("per task" when the series is "per correct answer"). A bare value with the series'
    unit and no denominator is the series number (the chip beside it names the set)."""
    m = re.match(r"\s*(\S+)(?:\s+per\s+(.+))?$", pair[1].lower())
    unit = UNITS.get(m.group(1), m.group(1)) if m else "s"
    denom = (m.group(2) or "").split() if m else []
    bad = []
    for sm in SPEED_RE.finditer(text):
        x, u, d = norm(sm.group(1)), UNITS.get(sm.group(2).lower(), "?"), (sm.group(3) or "").lower().split()
        if u == "h" and not d:
            continue                                   # "9 hours": a run length
        if x not in speeds:
            bad.append(f"{x} is not a {pair[0]} '{pair[1]}' number")
        elif u != unit:
            bad.append(f"{x} {sm.group(2)} is not in the series unit ({unit})")
        elif d and (d[:len(denom)] != denom or (len(d) > len(denom) and d[len(denom)] not in DENOM_END)):
            bad.append(f"{x} {sm.group(2)} per {' '.join(d[:len(denom) or 2])} is not per {' '.join(denom)}")
    return bad


def logged_texts(telemetry: list[dict]) -> list[str]:
    out = []
    for e in telemetry:
        for k in {"cmd": ("cmd",), "overnight": ("what", "measures"), "tomorrow": ("line",)}.get(e.get("type"), ()):
            if isinstance(e.get(k), str):
                out.append(" ".join(e[k].split()))
    return out


def receipts_for_text(text: str, allowed: dict[str, str], logged: list[str]) -> tuple[list[str], list[str]]:
    """(receipted lines, unreceipted numbers) for one piece of on-screen text. A caption that quotes a logged row
    verbatim (after a 'tonight:' / 'tomorrow:' label) is receipted by that row; otherwise each number needs one."""
    body = " ".join(re.sub(r"^(tonight|tomorrow):\s*", "", text.strip(), flags=re.I).split())
    nums = numbers_in(text)
    if not nums:
        return [], []
    if body and any(body == t for t in logged):          # the whole logged field, not a piece of it
        return [f"{text!r}: quotes a logged session row"], []
    good, bad = [], []
    for x in nums:
        (good if x in allowed else bad).append(x)
    return [f"{x}: {allowed[x]}" for x in good], bad


# ---------- frames and OCR ----------
def frames(cut: Path, fps: float, out: Path) -> list[tuple[float, Path]]:
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(cut), "-vf", f"fps={fps},scale={rig.W}:{rig.H}",
                    str(out / "f%05d.png")], check=True)
    return [((i + 0.5) / fps, p) for i, p in enumerate(sorted(out.glob("f*.png")))]


def ocr_words(img: Path, box: tuple[int, int, int, int] | None = None, psm: int = 11) -> list[dict]:
    """Words with boxes (frame coordinates) and confidence, from tesseract TSV."""
    from PIL import Image
    src = img
    tmp = None
    if box:
        tmp = img.with_name(img.stem + f"_{box[1]}.png")
        Image.open(img).crop(box).save(tmp)
        src = tmp
    r = subprocess.run(["tesseract", str(src), "-", "--psm", str(psm), "tsv"], capture_output=True, text=True)
    if r.returncode or not r.stdout.startswith("level"):
        raise ReviewError(f"OCR failed on {img.name}: {r.stderr.strip()[-160:]}")
    words = []
    for line in r.stdout.splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 12 or not p[11].strip():
            continue
        try:
            conf = float(p[10])
        except ValueError:
            continue
        x, y, w, h = (int(v) for v in p[6:10])
        ox, oy = (box[0], box[1]) if box else (0, 0)
        words.append({"text": p[11].strip(), "conf": conf, "box": (x + ox, y + oy, x + ox + w, y + oy + h),
                      "line": tuple(p[1:5])})
    return words


def ocr_lines(words: list[dict], min_conf: float = 60) -> list[tuple[str, dict]]:
    """Words joined into lines. Pieces with a gap under a third of the glyph height are glued (OCR splits "38.8s"
    into "38" + ".8s"; read apart, the halves look like two unreceipted numbers)."""
    lines: dict[tuple, list[dict]] = {}
    for w in words:
        if w["conf"] >= min_conf:
            lines.setdefault(w["line"], []).append(w)
    out = []
    for ws in lines.values():
        ws.sort(key=lambda w: w["box"][0])
        text, prev = "", None
        for w in ws:
            if prev is not None:
                gap = w["box"][0] - prev["box"][2]
                # a lone "." / "," token is a split decimal point: glue both sides ("38" "." "8s");
                # a dot stuck to a number ("19." then "38.8") ends a sentence: never glue across it
                lone = prev["text"] in (".", ",") or (w["text"] in (".", ",") and text[-1:].isdigit())
                tight = gap < (prev["box"][3] - prev["box"][1]) / 3 and not re.search(r"\d[.,]$", prev["text"])
                text += "" if lone or tight else " "
            text += w["text"]
            prev = w
        text = re.sub(r"(\d)\s+([.,]\d)", r"\1\2", text)    # "38 .8s" -> "38.8s"; "19. 38" stays two numbers
        out.append((text, ws[0]))
    return out


def ocr_text(img: Path) -> str:
    r = subprocess.run(["tesseract", str(img), "-", "--psm", "11"], capture_output=True, text=True)
    if r.returncode:
        raise ReviewError(f"OCR failed on {img.name}: {r.stderr.strip()[-160:]}")
    return r.stdout


def secret_scan(text: str) -> list[str]:
    """Secret-shape patterns found in OCR text, also with each line's spaces removed (OCR reads "sk-abc" as
    "sk- abc", and a split token matches no pattern)."""
    found = []
    variants = [text, re.sub(r"([-_:=/])\s+", r"\1", text),                # "sk- abc" -> "sk-abc", word edge kept
                re.sub(r"\s*([-_:=/])\s*", r"\1", text),                     # "sk - abc" -> "sk-abc"
                "\n".join(re.sub(r"\s+", "", ln) for ln in text.splitlines()), re.sub(r"\s+", "", text)]
    for pat in rig.SECRET_SHAPES + [CANARY_RE]:
        if any(pat.search(v) for v in variants):
            found.append(pat.pattern[:40])
    return found


def bands() -> dict[str, tuple[int, int, int, int]]:
    """Chrome bands of a rig frame: banner (with the chip) above the content, captions below it."""
    cap_top = rig.SAFE[3] - 62 * 3 - 20
    return {"banner": (0, 0, rig.W, rig.TOP - 8), "captions": (0, cap_top, rig.W, rig.H)}


def in_safe(b: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = b
    sx0, sy0, sx1, sy1 = rig.SAFE
    if x0 < sx0 or y0 < sy0 or x1 > sx1 or y1 > sy1:
        return False
    return not (y1 > rig.RAIL_Y and x1 > rig.RAIL_X)


# ---------- the review ----------
def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def review(cut: Path, ep: int | None = None, target: tuple[float, float] | None = None, notes_fn=None,
           progress=lambda m: None, fps: float = REVIEW_FPS) -> dict:
    cut = cut.resolve()
    if not cut.is_file():
        raise ReviewError(f"no such cut: {cut}")
    if fps < REVIEW_FPS:
        raise ReviewError(f"strict review needs OCR at >= {REVIEW_FPS:g} fps")
    folder = cut.parent
    cfg, cfg_path = find_config(folder)
    pp = plan_for(cut)
    plan = json.loads(pp.read_text()) if pp else None
    tel = read_jsonl(folder / "telemetry.jsonl")
    day = plan.get("day") if plan else None
    if plan is not None and ep is not None and day is not None and int(ep) != int(day):
        raise ReviewError(f"--ep {ep} disagrees with the plan's day {day}")
    ep = ep if ep is not None else day
    if ep is None:
        raise ReviewError("no episode number: pass --ep (no render plan beside the cut)")
    lo, hi = target or tuple(cfg.get("target_s", (25, 45)))
    info = probe(cut)
    checks: list[Check] = []

    # 1. hook by 1.5 s
    beats = (plan or {}).get("beats", [])
    hook = beats[0] if beats else None
    hook_ok = bool(hook and float(hook["start"]) == 0 and float(hook["end"]) <= HOOK_S + 1e-6
                   and hook.get("caption") and "receipt needed" not in hook["caption"])
    # 2. length
    checks_len = Check("length", lo <= info["duration"] <= hi, False,
                       f"{info['duration']:.1f} s (target {lo:g}-{hi:g} s)")

    allowed = allowed_numbers(int(ep), cfg, tel, day)
    logged = logged_texts(tel)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        progress(f"frames at {fps:g} fps")
        fr = frames(cut, fps, tdp)
        if not fr:
            raise ReviewError("no frames decoded from the cut")
        bx = bands()
        progress(f"OCR of chrome bands and full frames, {len(fr)} frames")

        def one(item):
            t, p = item
            return (t, {k: ocr_words(p, b) for k, b in bx.items()}, ocr_text(p))
        with ThreadPoolExecutor(max_workers=4) as ex:
            ocr = list(ex.map(one, fr))

    # hook seen on screen in the first 1.5 s
    if hook_ok:
        want = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", hook["caption"])}
        seen = {w["text"].lower().strip(".,!?\"'") for t, b, _ in ocr if t <= HOOK_S for w in b["captions"]
                if w["conf"] >= 50}
        frac = len(want & seen) / max(1, len(want))
        hook_ok = frac >= 0.5
        hook_detail = f"hook caption {hook['caption']!r}, {frac:.0%} of its words read by OCR before {HOOK_S} s"
    else:
        hook_detail = "no hook beat ending by 1.5 s with a real caption in the render plan" if plan else "no render plan"
    checks.append(Check("hook", hook_ok, False, hook_detail))
    checks.append(checks_len)

    # 3. captions inside the safe area, readable muted
    outside, small, read_frac = [], [], []
    for b in beats:
        want = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", b.get("caption", ""))}
        got = [w for t, bands_, _ in ocr if b["start"] <= t < b["end"] for w in bands_["captions"] if w["conf"] >= 50]
        names = {w["text"].lower().strip(".,!?\"':") for w in got}
        read_frac.append((b["beat"], len(want & names) / max(1, len(want))))
    for t, bands_, _ in ocr:
        for k in ("banner", "captions"):
            for w in bands_[k]:
                if w["conf"] < 60 or len(w["text"]) < 2:
                    continue
                if not in_safe(w["box"]):
                    outside.append(f"{t:.1f}s {k} {w['text']!r} at {w['box']}")
        # text size per line: the tallest word (a lowercase "on" is only x-height tall, its line is not)
        lines: dict = {}
        for w in bands_["captions"]:
            if w["conf"] >= 60 and len(w["text"]) >= 2:
                lines.setdefault(w["line"], []).append(w)
        for ws in lines.values():
            h = max(w["box"][3] - w["box"][1] for w in ws)
            if h < 24:
                small.append(f"{t:.1f}s {' '.join(w['text'] for w in ws)!r} {h} px tall")
    unread = [f"{n}: {f:.0%} of caption words read" for n, f in read_frac if f < 0.6]
    checks.append(Check("captions", not outside and not unread and not small, False,
                        f"{len(outside)} text boxes outside the 9:16 safe area, {len(unread)} beats hard to read muted, "
                        f"{len(small)} caption lines under 24 px", (outside[:8] + unread + small[:5])))

    # 4. banner and chip present
    miss = []
    for b in beats:
        mid = [x for x in ocr if b["start"] <= x[0] < b["end"]]
        if not mid:
            continue
        words = " ".join(w["text"] for _, bands_, _ in mid for w in bands_["banner"] if w["conf"] >= 40)
        if not re.search(rf"\bDay\s*{day if day is not None else ''}", words):
            miss.append(f"{b['beat']}: banner 'Day {day}' not read")
        if not re.search(r"\d+(\.\d+)?s|receipt", words):
            miss.append(f"{b['beat']}: chip not read")
    checks.append(Check("banner+chip", not miss and bool(beats), False,
                        "banner and chip read in every beat" if not miss else f"{len(miss)} beats missing one", miss))

    # 5. receipts (strict): exact text from the plan, then OCR numbers in the chrome bands
    rec_ok, rec_bad = [], []
    for b in beats:
        good, bad = receipts_for_text(b.get("caption", ""), allowed, logged)
        rec_ok += [f"{b['beat']} caption: {g}" for g in good]
        rec_bad += [f"{b['beat']} caption {b.get('caption')!r}: {x} has no revealed/baseline ledger row or session row"
                    for x in bad]
        for v in b.get("chip", []):
            for x in (v.get("value"), v.get("pct")):
                if isinstance(x, (int, float)):
                    k = norm(f"{x:g}")
                    (rec_ok.append(f"{b['beat']} chip {k}: {allowed[k]}") if k in allowed
                     else rec_bad.append(f"{b['beat']} chip {k} ({v.get('set')}): no receipt"))
    # OCR: a number read in a chrome band must be receipted, or be in the caption of the beat on screen at that
    # moment when that caption passed (a quoted logged row). Every digit counts, at any OCR confidence.
    def beat_at(t):
        return next((b for b in beats if b["start"] <= t < b["end"]), None)
    passed = {id(b) for b in beats if not receipts_for_text(b.get("caption", ""), allowed, logged)[1]}
    ocr_bad = {}
    for t, bands_, _ in ocr:
        b = beat_at(t)
        own = set(numbers_in(b.get("caption", ""))) if b is not None and id(b) in passed else set()
        for k in ("banner", "captions"):
            for text, _w in ocr_lines(bands_[k], min_conf=0):
                for x in numbers_in(text):
                    # a quoted caption's own numbers are exempt only in the caption band (the cut is the plan's
                    # render, bound by sha256, so that band shows only the plan's caption)
                    if x not in allowed and not (k == "captions" and x in own):
                        ocr_bad.setdefault(x, f"{t:.1f}s {k} {text!r}")
    rec_bad += [f"on screen {x} ({where}): not in the plan and no receipt" for x, where in ocr_bad.items()]
    if not plan:
        rec_bad.append("no render plan: the exact caption and chip text cannot be checked")
    elif (plan.get("render") or {}).get("sha256") != sha256(cut):
        rec_bad.append("the render plan does not name this cut (render.sha256 differs or is missing): re-render")
    checks.append(Check("receipts", not rec_bad, True,
                        f"{len(rec_ok)} numbers receipted, {len(rec_bad)} not", rec_bad + rec_ok[:12]))

    # 6. one metric (strict): every speed on screen is on the series' (set, metric), or sits beside an "old set"
    # label in the same caption or band. Two speeds from different sets read as one number to a viewer.
    pair = series_metric(cfg, tel)
    one_bad, one_ok = [], []
    claims = [(f"{b['beat']} caption", b.get("caption", "")) for b in beats]
    claims += [(f"{b['beat']} chip", f"{v.get('value')} s per {v.get('per')} ({v.get('set')})")
               for b in beats for v in b.get("chip", []) if isinstance(v.get("value"), (int, float))]
    if pair is None:
        if any(speed_claims(t) for _, t in claims):
            one_bad.append("speeds on screen but no series metric (series.json \"metric\" or a static scoreboard row)")
    else:
        speeds = series_speeds(pair, cfg, tel)
        for b in beats:                       # chips are typed: their set and metric must be the series' own
            for v in b.get("chip", []):
                if v.get("set") and (not same_set(v["set"], pair[0])
                                     or _key(f"s per {v.get('per', '')}") != _key(pair[1])):
                    one_bad.append(f"{b['beat']} chip shows {v.get('set')} s per {v.get('per')}, series is "
                                   f"{pair[0]} {pair[1]}")
        seen = set()
        for where, text in claims + [(f"{t:.1f}s {k}", " ".join(x for x, _ in ocr_lines(bands_[k], min_conf=0)))
                                     for t, bands_, _ in ocr for k in ("banner", "captions")]:
            if text in seen:
                continue
            seen.add(text)
            if OLD_SET_RE.search(text):
                continue
            for why in off_metric(text, pair, speeds):
                one_bad.append(f"{where} {text[:80]!r}: {why}; label it 'old set' or cut it")
            one_ok += [f"{x} s: {speeds[x]}" for x in speed_claims(text) if x in speeds]
    checks.append(Check("one metric", not one_bad, True,
                        (f"series metric {pair[0]}, {pair[1]}: " if pair else "") +
                        f"{len(set(one_ok))} speeds on it, {len(one_bad)} off it", one_bad[:10] + sorted(set(one_ok))[:4]))

    # 7. leak gate (strict): the studio gate's verdict, the canary test, and a secret scan of every reviewed frame
    leak = []
    red = folder / "redaction.json"
    try:
        verdict = json.loads(red.read_text()).get("verdict")
    except (OSError, json.JSONDecodeError):
        verdict = None
    if verdict != "clean":
        leak.append(f"redaction.json verdict {verdict!r} (needs 'clean')")
    ct = folder / "canary-test.json"
    try:
        rj = json.loads(red.read_text())
        planted = rj["canaries_caught"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        planted = None
    if planted is None:
        leak.append("redaction.json has no canaries_caught list (not a studio gate report)")
    elif planted and not ct.is_file():       # canaries were planted and seen: their test result must be here
        leak.append("canaries were planted in this session but canary-test.json is missing")
    if ct.is_file():
        try:
            cv = json.loads(ct.read_text()).get("verdict")
        except json.JSONDecodeError:
            cv = None
        if cv not in ("pass", "clean"):
            leak.append(f"canary-test.json verdict {cv!r}")
    for n, st in ((plan or {}).get("casts") or {}).items():
        if st != "ok" and not str(st).startswith("refused"):
            leak.append(f"plan cast {n}: {st}")
    hits = set()
    for t, bands_, text in ocr:
        joined = text + "\n" + "\n".join(ln for k in bands_ for ln, _ in ocr_lines(bands_[k], min_conf=0))
        for pat in secret_scan(joined):
            hits.add(f"{t:.1f}s: {pat}")
    leak += sorted(hits)[:20]
    for b in beats:
        if rig.secret_hits(b.get("caption", "")) or CANARY_RE.search(b.get("caption", "")):
            leak.append(f"{b['beat']} caption has a secret shape")
    checks.append(Check("leak", not leak, True,
                        f"studio gate {verdict!r}, {len(fr)} frames OCR-scanned for secret shapes, {len(hits)} hits",
                        leak))

    strict_fail = [c.name for c in checks if c.strict and not c.ok]
    soft_fail = [c.name for c in checks if not c.strict and not c.ok]
    verdict_s = "FAIL" if strict_fail else ("FIX" if soft_fail else "PASS")
    notes = []
    if notes_fn:
        try:
            notes = notes_fn(plan, info)
        except Exception as e:    # subjective notes are optional
            notes = [f"(no notes: {type(e).__name__}: {str(e)[:120]})"]
    return {"cut": str(cut), "cut_sha256": sha256(cut), "plan": str(pp) if pp else None, "config": str(cfg_path) if cfg_path else None,
            "ep": int(ep), "day": day, "duration": info["duration"], "size": [info["w"], info["h"]],
            "verdict": verdict_s, "strict_fail": strict_fail, "soft_fail": soft_fail,
            "checks": [c.__dict__ for c in checks], "notes": notes, "fps": fps}


def to_markdown(r: dict) -> str:
    lines = [f"# Review: {Path(r['cut']).name}", "",
             f"**Verdict: {r['verdict']}**" + (f" (strict: {', '.join(r['strict_fail'])})" if r["strict_fail"] else "")
             + (f" (fix: {', '.join(r['soft_fail'])})" if r["soft_fail"] else ""), "",
             f"Episode {r['ep']}, {r['duration']:.1f} s, {r['size'][0]}x{r['size'][1]}; plan `{Path(r['plan']).name if r['plan'] else 'none'}`; "
             f"OCR at {r['fps']:g} fps. Strict checks (receipts, leak) block the pack; the rest list fixes.", "",
             "| check | result | strict | detail |", "|---|---|---|---|"]
    for c in r["checks"]:
        lines.append(f"| {c['name']} | {'pass' if c['ok'] else 'FAIL'} | {'yes' if c['strict'] else 'no'} | "
                     f"{c['detail'].replace('|', '/')} |")
    for c in r["checks"]:
        if c["items"]:
            lines += ["", f"## {c['name']}", ""] + [f"- {x}" for x in c["items"][:30]]
    if r["notes"]:
        lines += ["", "## Notes (cheap model, subjective, decide nothing)", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(lines) + "\n"


def next_free(folder: Path, stem: str, ext: str) -> Path:
    p, n = folder / f"{stem}{ext}", 2
    while True:
        try:
            with open(p, "x"):
                return p
        except FileExistsError:
            p = folder / f"{stem}-{n}{ext}"
            n += 1


def write_review(r: dict) -> tuple[Path, Path]:
    cut = Path(r["cut"])
    md = next_free(cut.parent, f"{cut.stem}.review", ".md")
    md.write_text(to_markdown(r))
    js = md.with_suffix(".json")
    js.write_text(json.dumps(r, indent=1))
    return md, js


# ---------- subjective notes and hooks (cheap model) ----------
def llm_json(system: str, user: str) -> dict:
    from wonhee import reel_cards
    try:
        return reel_cards.call_flash(system, user)[0]
    except Exception:
        return reel_cards.call_intern(system, user)[0]


def model_notes(plan: dict | None, info: dict) -> list[str]:
    from wonhee.llm import data_block
    caps = "\n".join(f"{b['start']:.1f}-{b['end']:.1f}s {b['beat']}: {b.get('caption', '')}" for b in (plan or {}).get("beats", []))
    j = llm_json("You review a 9:16 'Day N of building the fastest research agent on one GPU' reel for young CS viewers. "
                 "Give at most 3 short subjective notes on hook strength, pacing and clarity. Never comment on numbers' "
                 "truth. Reply JSON {\"notes\": [..]}.",
                 data_block("BEATS", caps) + f"\nlength {info['duration']:.1f} s")
    return [str(n)[:240] for n in (j.get("notes") or [])][:3]


# ---------- ready pack ----------
def pack(review_json: Path, out_root: Path, transcript: str = "", brief: str = "", hook_fn=None,
         keyword: str = "") -> Path:
    """A ready-to-post folder for a cut whose review passed the strict checks: the cut, caption (hook + keyword),
    hashtags, hook options (each one receipts-checked) and the review. Never overwrites: <root>/<name>-vK/."""
    r = json.loads(review_json.read_text())
    if r["strict_fail"]:
        raise ReviewError(f"review failed strict checks {r['strict_fail']}: no pack")
    cut = Path(r["cut"])
    if not r.get("cut_sha256") or sha256(cut) != r["cut_sha256"]:
        raise ReviewError("the cut changed since its review: review it again")
    cfg, _ = find_config(cut.parent)
    tel = read_jsonl(cut.parent / "telemetry.jsonl")
    allowed = allowed_numbers(r["ep"], cfg, tel, r.get("day"))
    logged = logged_texts(tel)
    plan = json.loads(Path(r["plan"]).read_text()) if r.get("plan") else {"beats": []}
    base_hook = plan["beats"][0]["caption"] if plan["beats"] else ""
    keyword = keyword or cfg.get("keyword", "AGENT")
    options = [base_hook] if base_hook else []
    notes = []
    if hook_fn:
        try:
            options += [h for h in hook_fn(transcript, brief, allowed, plan) if h not in options]
        except Exception as e:
            notes.append(f"hook drafts unavailable: {type(e).__name__}")
    pair = series_metric(cfg, tel)
    speeds = series_speeds(pair, cfg, tel) if pair else {}
    checked = []
    for h in options:
        if rig.secret_hits(h) or secret_scan(h):      # never written anywhere, not even as a held option
            checked.append(("(a drafted hook held: secret shape)", ["secret"]))
            continue
        _, bad = receipts_for_text(h, allowed, logged)
        # a hook is never an old-set number: the series' one metric only (the 'old set' label is for later beats)
        bad += off_metric(h, pair, speeds) if pair else [f"{x}: no series metric" for x in speed_claims(h)]
        checked.append((h, bad))
    usable = [h for h, bad in checked if not bad and not h.startswith("(")]
    hook = usable[0] if usable else ""
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.get('slug', 'series')}-day-{int(r['day'] if r.get('day') is not None else r['ep']):02d}"
    k = 1
    while True:
        out = out_root / f"{stem}-v{k}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            k += 1
    shutil.copyfile(cut, out / f"{stem}.mp4")
    tags = cfg.get("hashtags") or ["#buildinpublic", "#ai", "#computerscience", "#llm", "#coding"]
    cta = cfg.get("cta", "comment {kw} and I'll send the setup").replace("{kw}", keyword)
    (out / "caption.txt").write_text((hook.lower() if hook else "receipt needed: no receipted hook") + "\n\n"
                                     + cta + "\n")
    (out / "hashtags.txt").write_text(" ".join(tags) + "\n")
    (out / "hooks.md").write_text("# Hook options (receipts-checked)\n\n" + "\n".join(
        f"- {'ok' if not bad and not h.startswith('(') else 'HELD (no receipt for ' + ', '.join(bad) + ')'}: {h}"
        for h, bad in checked) + "\n" + "".join(f"\n_{n}_\n" for n in notes))
    shutil.copyfile(review_json.with_suffix(".md"), out / "review.md")
    (out / "pack.json").write_text(json.dumps({"cut": r["cut"], "review": str(review_json), "verdict": r["verdict"],
                                               "hook": hook, "keyword": keyword, "ep": r["ep"]}, indent=1))
    return out


def draft_hooks(transcript: str, brief: str, allowed: dict[str, str], plan: dict) -> list[str]:
    from wonhee.llm import data_block
    nums = "\n".join(f"{k}: {v}" for k, v in list(allowed.items())[:40])
    j = llm_json("Write 3 hooks (each under 12 words, said in the first 1.5 s) for a 'Day N of building the fastest "
                 "research agent on one gaming GPU' reel. Use only numbers from RECEIPTS, or none. A speed is only "
                 "ever the scoreboard's seconds per correct answer, with its unit. Never name or compare with Claude, "
                 "ChatGPT or any other product. "
                 "Reply JSON {\"hooks\": [..]}.",
                 data_block("EPISODE BRIEF", brief[:3000]) + "\n" + data_block("TRANSCRIPT", transcript[:3000]) + "\n"
                 + data_block("RECEIPTS (number: source)", nums) + "\n"
                 + data_block("PLAN CAPTIONS", "\n".join(b.get("caption", "") for b in plan.get("beats", []))))
    return [str(h).strip()[:120] for h in (j.get("hooks") or []) if str(h).strip()][:3]
