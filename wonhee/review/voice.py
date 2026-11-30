"""Voice rules: the owner's corrections, kept as lines a program checks on every caption (spec 2026-11-29 › 3.5).

Why: caption wording and voice drew about 15 corrections in 15 sessions, most of them restating a preference from an
earlier project. The rules live in docs/production/voice.md, a page the owner can read and edit; the checkable ones
sit in a ```rules block there (JSON lines), the rest are prose a model reads before writing. Each rule names where it
came from, so a rule nobody remembers asking for can be traced or dropped.

Kinds of check:
  forbid     regex (case-insensitive) that must not match
  require    regex that must match
  max_words  at most n words          max_lines  at most n lines
  script     no letters outside Latin (catches CJK, Hangul, Thai, Cyrillic ... in an English-only caption)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from wonhee.config import REPO_ROOT

DOC = REPO_ROOT / "docs" / "production" / "voice.md"
BLOCK = re.compile(r"```rules\n(.*?)\n```", re.S)


@dataclass
class Rule:
    id: str
    check: str
    why: str
    scope: str = "all"          # "all", or a kind of post ("larp", "meme", ...) the rule applies to
    level: str = "fail"         # "fail" breaks the caption; "warn" asks for a second look
    pattern: str | None = None
    n: int | None = None
    source: str = ""


@dataclass
class Finding:
    rule: str
    level: str
    message: str


def load(path: Path = DOC) -> list[Rule]:
    """The checkable rules: one JSON object per line inside the ```rules block(s) of the voice page."""
    rules = []
    for block in BLOCK.findall(Path(path).read_text(encoding="utf-8")):
        for k, line in enumerate(block.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                rules.append(Rule(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as e:
                raise ValueError(f"{path}: rules line {k}: {e}: {line[:80]}") from None
    return rules


def _non_latin(text: str) -> list[str]:
    bad = []
    for ch in text:
        if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN"):
            bad.append(ch)
    return bad


def lint(text: str, rules: list[Rule], scopes: tuple[str, ...] = ()) -> list[Finding]:
    """Check one caption. scopes: the kinds this post is (rules scoped elsewhere are skipped)."""
    out = []
    for r in rules:
        if r.scope != "all" and r.scope not in scopes:
            continue
        hit = None
        if r.check == "forbid" and r.pattern and (m := re.search(r.pattern, text, re.I)):
            hit = f"has {m.group(0)!r}"
        elif r.check == "require" and r.pattern and not re.search(r.pattern, text, re.I):
            hit = "missing"
        elif r.check == "max_words" and r.n is not None and len(text.split()) > r.n:
            hit = f"{len(text.split())} words (max {r.n})"
        elif r.check == "max_lines" and r.n is not None and len(text.strip().splitlines()) > r.n:
            hit = f"{len(text.strip().splitlines())} lines (max {r.n})"
        elif r.check == "script" and (bad := _non_latin(text)):
            hit = f"non-Latin letters {''.join(dict.fromkeys(bad))[:12]!r}"
        elif r.check not in ("forbid", "require", "max_words", "max_lines", "script"):
            raise ValueError(f"rule {r.id}: unknown check {r.check!r}")
        if hit:
            out.append(Finding(r.id, r.level, f"{hit}: {r.why}"))
    return out


def judge_rules(path: Path = DOC) -> str:
    """The prose part of the page (everything outside the rules blocks): what a model reads before writing."""
    return BLOCK.sub("", Path(path).read_text(encoding="utf-8")).strip()
