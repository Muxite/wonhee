"""stage: one folder per reel on Drive content/stage/<slug>/, from brief to posted, and the BOARD.md that lists them.

Why it exists: Muk, 2026-12-19: "create staging grounds ... a place to stage our work and review analysis and have a
vision clear for the head agent". The four cores (content/stage/_vision/) are made one trial at a time; each reel gets a
brief Muk reviews before anything renders. Flow: reel-cards -> stage/<slug> -> ready-to-post -> Muk posts -> analysis.

Staging only, no new engine: `new` writes a brief template, `board` reads what the existing tools already leave behind
(trend's pin/pin.json and reel.json, `outputs/vN` as ready reads them, the ready catalog) and writes BOARD.md. Nothing
renders or posts. The state in brief.md is the floor; evidence on disk can only move it forward (killed always wins).
Feature freeze note (docs/PROCESS.md section 6): staging for the four-core posts Muk asked for on 2026-12-19."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from wonhee.fsutil import write_atomic

STATES = ["idea", "brief", "pinned", "v1", "v2", "v3-decide", "ready", "posted", "killed"]
CORES = {
    "counter": {
        "name": "The Counter", "rank": 1, "role": "the proof that never stops",
        "hooks": ["every second your laptop isn't on is costing you",
                  "Every second your laptop isn't on, someone else's is.",
                  "Your agents did nothing last night. Mine worked [hours]."],
        "image": "a counter ticking over real queue footage, timestamps rolling; end on the withheld image "
                 "(the counter, the dark room, one blinking light)",
        "voice": "remonbiz flat: said once, then silence",
        "keyword": "HOURS", "payload": "receipt needed: the logged-hours query and what it counts, as a pinned comment",
    },
    "consumer": {
        "name": "The Consumer", "rank": 2, "role": "the enemy, named and priced",
        "hooks": ["You pay $200 a month to stay behind.",
                  "Three subscriptions, a closed lid, and the nerve to call it a stack.",
                  "Your stack is three subscriptions and a closed lid."],
        "image": "the closed lid, the bill, the idle queue; change every 2-3 s",
        "voice": "kuracreates direct address: second person, no softening",
        "keyword": "SERVER", "payload": "receipt needed: the routing setup (LiteLLM aliases + node list) as a DM doc",
    },
    "ladder": {
        "name": "The Ladder", "rank": 3, "role": "the framework people save",
        "hooks": ["Every day you spend comparing benchmarks, someone with a worse model ships.",
                  "The best model is the one that's awake. Yours is asleep right now.",
                  "You're optimizing benchmarks. I'm optimizing hours."],
        "image": "five rungs, one insert each: benchmark brain, hours brain, fleet, rental burst, cloud survival; "
                 "the cost-per-agent-hour ledger stays in the drawer",
        "voice": "remonbiz flat",
        "keyword": "LADDER", "payload": "receipt needed: the cost-per-agent-hour ledger",
    },
    "research": {
        "name": "The Research Team", "rank": 4, "role": "the flex, demonstrated",
        "hooks": ["I don't prompt anymore. My agents research, fail, and fix themselves while you're still typing "
                  "your first prompt of the day.",
                  "I run a research team. They're not people and they don't sleep.",
                  "They research all night and fix their own mistakes in the morning. I read the report."],
        "image": "the laptop closes, the fleet keeps draining, the mistake ledger; the fleet/tailnet list in frame one",
        "voice": "near silence over the process (catherinee)",
        "keyword": "UPTIME", "payload": "receipt needed: how it's wired (rota + scout + intern), as a DM doc",
    },
}
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_VER = re.compile(r"^v(\d+)[a-z]?$")
_FM = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def front_matter(text: str) -> dict[str, str]:
    """The `key: value` lines between the leading --- fences (flat, no YAML types)."""
    m = _FM.match(text)
    out: dict[str, str] = {}
    for line in (m[1].splitlines() if m else []):
        if ":" in line and not line.startswith((" ", "#")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def brief_md(slug: str, core: str, *, card: str = "", today: str = "") -> str:
    c = CORES[core]
    today = today or datetime.now().date().isoformat()
    hooks = "\n".join(f"{i}. {h}" for i, h in enumerate(c["hooks"], 1))
    return f"""---
slug: {slug}
core: {core}
state: brief
owner: wonhee-lead
next: Muk reviews this brief (notes.md); no render until he says go
project:
card: {card}
created: {today}
---
# {slug}: {c['name']} (core #{c['rank']}, {c['role']})

Vision: `content/stage/_vision/VISION.md`. Muk reviews this brief, not just the render. Write notes in `notes.md`.

## Hook variants (caption = the line they screenshot; one claim, readable muted)
{hooks}

## Receipts (file paths only; a line with no real file says `receipt needed:`)
- receipt needed: <what, and where it would come from>

## Image plan (the receipt or the demo, changing every 2-3 s; muted test: caption + image tell it alone)
{c['image']}

## Voice
{c['voice']}

## Keyword + payload (one per post, only with a real payload)
- keyword: {c['keyword']}
- payload: {c['payload']}

## Prediction (written before posting; a guess to be scored, with its basis)
- follows/1K: ? (rule: >=3.4 serialize + keyword; 1.0-3.4 fix last 2 s, retrial once; <1.0 twice: kill the core)
- views: ? (basis: ?)
"""


def new(stage: Path, slug: str, core: str, *, card: str = "", today: str = "", state: str = "brief") -> Path:
    """Create stage/<slug>/ with brief.md, notes.md and review.md. Refuses an existing brief (never overwrites)."""
    if not _SLUG.match(slug):
        raise ValueError(f"slug {slug!r}: lowercase letters, digits and dashes")
    if core not in CORES:
        raise ValueError(f"core {core!r}: one of {', '.join(CORES)}")
    d = Path(stage) / slug
    if (d / "brief.md").exists():
        raise FileExistsError(f"{d / 'brief.md'} exists; edit it instead")
    d.mkdir(parents=True, exist_ok=True)
    if state not in ("idea", "brief"):
        raise ValueError("a new reel starts as idea or brief")
    write_atomic(d / "brief.md", brief_md(slug, core, card=card, today=today).replace("state: brief", f"state: {state}", 1))
    for name, body in (("notes.md", f"# Muk's notes: {slug}\n\n"),
                       ("review.md", f"# Review: {slug}\n\nReviewer verdicts (pass/fix, timestamps) and analyst "
                                     f"notes, newest first. Analysis after posting goes to content/analysis/.\n")):
        if not (d / name).exists():
            write_atomic(d / name, body)
    return d


def _versions(*dirs: Path) -> int:
    n = 0
    for d in dirs:
        out = d / "outputs"
        if out.is_dir():
            n = max(n, len([p for p in out.iterdir() if p.is_dir() and _VER.match(p.name)]))
        r = d / "reel.json"
        if r.is_file():
            try:
                n = max(n, len(json.loads(r.read_text()).get("versions", [])))
            except (OSError, json.JSONDecodeError):
                pass
    return n


def _pinned(*dirs: Path) -> bool:
    for d in dirs:
        try:
            if json.loads((d / "pin" / "pin.json").read_text()).get("status") == "pinned":
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def receipts(text: str, content: Path) -> tuple[int, int, int]:
    """(found, missing, needed) over the Receipts section: a backticked path that exists under content/'s parent
    (or absolute / ~) is found; one that doesn't is missing; a `receipt needed:` line is needed."""
    m = re.search(r"^## Receipts.*?\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    found = missing = needed = 0
    for line in (m[1].splitlines() if m else []):
        if not line.strip().startswith("-"):
            continue
        if "receipt needed" in line:
            needed += 1
            continue
        for p in re.findall(r"`([^`]+)`", line)[:1]:
            q = Path(p).expanduser()
            q = q if q.is_absolute() else Path(content).parent / p
            found, missing = (found + 1, missing) if q.exists() else (found, missing + 1)
    return found, missing, needed


def state_of(fm: dict, d: Path, project: Path | None, ready: dict[str, str]) -> str:
    """brief.md's state as the floor, moved forward by evidence: pin, version count, the ready catalog."""
    base = fm.get("state", "brief")
    if base == "killed":
        return "killed"
    idx = STATES.index(base) if base in STATES else 0
    dirs = [d] + ([project] if project else [])
    ev = 0
    if _pinned(*dirs):
        ev = 2
    n = _versions(*dirs)
    if n:
        ev = max(ev, min(n, 3) + 2)  # v1=3, v2=4, v3-decide=5
    st = ready.get(fm.get("slug", d.name))
    if st in ("ready", "held"):
        ev = max(ev, 6)
    elif st in ("posted", "reported_posted"):
        ev = 7
    return STATES[max(idx, ev)]


def ready_states(catalog: Path | None) -> dict[str, str]:
    """slug -> status for ready-catalog items whose drive folder is stage/<slug>."""
    if not catalog or not Path(catalog).is_file():
        return {}
    try:
        items = json.loads(Path(catalog).read_text()).get("items", [])
    except (OSError, json.JSONDecodeError):
        return {}
    out = {}
    for it in items:
        drive = str(it.get("drive", ""))
        if drive.startswith("stage/"):
            out[drive.split("/", 1)[1].strip("/")] = it.get("status", "ready")
    return out


SERIES_RANK = 0  # a named series Muk approved outranks the single-trial cores (fastest-agent, 2026-12-20)


def series_briefs(stage: Path) -> list[Path]:
    """Every stage/<slug>/brief.md, plus the briefs inside a series folder (one holding SERIES.md): its episodes
    (<series>/<ep>/brief.md) and one level more for groups such as trials (<series>/trials/<t>/brief.md)."""
    stage = Path(stage)
    found = set(stage.glob("*/brief.md"))
    for s in stage.glob("*/SERIES.md"):
        found |= set(s.parent.glob("*/brief.md")) | set(s.parent.glob("*/*/brief.md"))
    return sorted(found)


def board(stage: Path, *, projects: Path | None = None, catalog: Path | None = None, mode: str = "STAGING ONLY",
          now: datetime | None = None) -> str:
    """BOARD.md text: one row per brief (series_briefs), series first, then core rank order."""
    stage = Path(stage)
    ready = ready_states(catalog)
    rows = []
    for b in series_briefs(stage):
        d = b.parent
        name = d.relative_to(stage).as_posix()
        if any(part.startswith("_") for part in d.relative_to(stage).parts):
            continue
        text = b.read_text()
        fm = front_matter(text)
        proj = None
        if fm.get("project"):
            p = Path(fm["project"]).expanduser()
            proj = p if p.is_absolute() else (Path(projects) / p if projects else None)
        st = state_of(fm, d, proj, ready)
        f, m, n = receipts(text, stage.parent)
        core = fm.get("core", "?")
        rank = SERIES_RANK if "/" in name else CORES.get(core, {}).get("rank", 9)
        rows.append((st == "killed", rank, name,
                     f"| {name} | {core} | {st} | {fm.get('next', '?')} | {fm.get('owner', '?')} | "
                     f"{f} ok" + (f", {m} missing" if m else "") + (f", {n} needed" if n else "") + " |"))
    rows.sort()
    stamp = (now or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M %Z").strip()
    head = (f"# Stage board\n\nGenerated by `wonhee stage board` at {stamp}; do not edit (edit each reel's brief.md "
            f"front matter: state, next, owner). Mode: **{mode}**. Vision: `_vision/VISION.md`.\n\n"
            f"States: {', '.join(STATES)}. Evidence moves a state forward: `pin/pin.json` -> pinned, "
            f"`outputs/vN` or reel.json versions -> v1/v2/v3-decide, a ready-catalog item -> ready/posted.\n\n"
            "| reel | core | state | next action | owner | receipts |\n|---|---|---|---|---|---|\n")
    return head + ("\n".join(r[-1] for r in rows) if rows else "| (none yet) | | | | | |") + "\n"


def write_board(stage: Path, **kw) -> Path:
    path = Path(stage) / "BOARD.md"
    write_atomic(path, board(stage, **kw))
    return path
