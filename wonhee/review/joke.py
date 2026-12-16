"""Joke card: the joke written down before footage or render work, so a misread premise costs one message, not a
render (spec 2026-11-29 › 3.5; "misread the premise or the joke" drew about 8 owner corrections).

A card is joke.json in the post folder. The agent fills it from the idea and the reference, the owner says OK once
(`approved`), then building starts. `check` says what is missing, whether the format exists, whether the moment it lands
on is a time the timeline can resolve, and runs the caption through the voice rules.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FIELDS = {
    "premise": "the situation in one line (\"bro asleep while every new model drops\")",
    "kind": "which of the content map it is: trend | subvert | hook_explain | absurd",
    "expectation": "what the viewer expects (the trend, the sound, the setup promises ...)",
    "subversion": "what happens instead; for a straight trend post, the twist on the trend",
    "lands_at": "the moment it lands: a time or a timeline reference (beat:4, drop, gap:1.end, 1.2)",
    "format": "the kind of reel (`wonhee make list`) or \"timeline\"",
    "footage": "what has to be filmed or found, and how (one locked shot, same pose at start and end ...)",
    "caption": "the on-screen line(s) exactly as they will read",
    "sound": "the sound and its role (trend sound, own audio, none: added in the app)",
}
OPTIONAL = {"reference": "the reel it answers or copies the shape of (url or content:id)",
            "post_caption": "the caption under the post, if any",
            "open_question": "the one thing to ask the owner before building, if anything is ambiguous",
            "approved": "set by the owner's OK: the date"}
KINDS = ("trend", "subvert", "hook_explain", "absurd")
TIME_REF = re.compile(r"^(beat:\d+|drop(:\d+)?|gap:\d+\.(start|end)|end|lib:[\w.-]+@anchor)([+-][0-9.]+)?$|^[0-9.]+$")


def new(folder: Path, **known) -> Path:
    """Write joke.json with every field present: known values filled, the rest as their prompts in angle brackets."""
    p = Path(folder) / "joke.json"
    if p.exists():
        raise FileExistsError(f"{p} exists; edit it")
    card = {k: known.get(k) or f"<{v}>" for k, v in FIELDS.items()}
    card.update({k: known[k] for k in OPTIONAL if known.get(k)})
    card.setdefault("approved", None)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load(path: Path) -> dict:
    p = Path(path)
    return json.loads((p / "joke.json" if p.is_dir() else p).read_text(encoding="utf-8"))


def check(card: dict, formats: list[str], rules=None) -> list[tuple[str, str, str]]:
    """(level, field, message) for everything a builder would trip on. Levels: fail, warn, ok."""
    from wonhee.review import voice

    out = []
    for k in FIELDS:
        v = card.get(k)
        if not v or (isinstance(v, str) and v.startswith("<")):
            out.append(("fail", k, "not filled"))
    if card.get("kind") and not str(card["kind"]).startswith("<") and card["kind"] not in KINDS:
        out.append(("fail", "kind", f"{card['kind']!r} is not one of {', '.join(KINDS)}"))
    f = card.get("format")
    if f and not str(f).startswith("<") and f != "timeline" and f not in formats:
        out.append(("warn", "format", f"no format {f!r} yet (have: {', '.join(formats)}); a raw timeline works"))
    la = str(card.get("lands_at") or "")
    if la and not la.startswith("<") and not TIME_REF.match(la.replace(" ", "")):
        out.append(("warn", "lands_at", f"{la!r} is not a time the timeline can resolve (beat:N, drop, gap:N.end, "
                                        "seconds, lib:<name>@anchor)"))
    cap = card.get("caption")
    if cap and not str(cap).startswith("<"):
        rules = voice.load() if rules is None else rules
        for fd in voice.lint(str(cap), rules, scopes=(card.get("kind", ""),)):
            out.append((fd.level, "caption", f"[{fd.rule}] {fd.message}"))
    if card.get("open_question"):
        out.append(("warn", "open_question", f"ask the owner first: {card['open_question']}"))
    if not card.get("approved"):
        out.append(("warn", "approved", "not approved yet: show the card, build after the owner's OK"))
    return out


def render(card: dict) -> str:
    """The card as the owner reads it."""
    w = max(len(k) for k in (*FIELDS, *OPTIONAL)) + 2
    lines = [f"{k + ':':<{w}}{card.get(k)}" for k in FIELDS]
    lines += [f"{k + ':':<{w}}{card[k]}" for k in OPTIONAL if card.get(k)]
    return "\n".join(lines)
