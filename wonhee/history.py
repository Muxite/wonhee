"""Mine Muk's own words to Wonhee so agents stop making him repeat himself.

Three sources hold what Muk asked for and how he reacted: Claude Code transcripts of his Wonhee chats, his comments
on Paperclip tasks in the Wonhee project, and (for dates) the git log. `collect` pulls only his turns, each with a
short excerpt of what the agent had just shown him, because a revision request means nothing without what it
revised. `mine` sends new turns, in chunks, to a cheap model that writes a structured digest per chunk (cached in
`<home>/history/`, so re-runs only pay for new turns). `distill` gives every digest, plus the current taste guide,
to a strong analyst model that rewrites `docs/taste/LEARNED.md`: Muk's shorthand, the revisions he keeps asking for
(with counts), the quality bar and the techniques that worked. The hand-written guide (`docs/taste/MUK.md`) and the
format playbooks outrank LEARNED.md; this module only keeps the evidence current. DESIGN.md > Taste memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from wonhee import llm
from wonhee.config import REPO_ROOT, Settings

# OpenRouter, not the direct claude-* routes: the prepaid API credit is held back (owner, 2026-12-21).
MINER_MODEL = "openrouter/anthropic/claude-haiku-5.5"
ANALYST_MODEL = "openrouter/anthropic/claude-opus-5.5"
# List prices per million tokens, used only for the pre-flight estimate; the gateway's reported cost is what counts.
PRICES = {MINER_MODEL: (0.1, 0.5), ANALYST_MODEL: (4.0, 20.0)}
CHUNK_CHARS = 40_000
CONTEXT_CHARS = 600
LEARNED = REPO_ROOT / "docs" / "taste" / "LEARNED.md"
GUIDE = REPO_ROOT / "docs" / "taste" / "MUK.md"

# Transcript lines that are not Muk talking: harness and skill injections, compaction summaries, relayed reports.
_NOT_MUK = ("<", "This session is being continued", "Base directory for this skill", "Another Claude session",
            "[Request interrupted", "[Image", "Agent instructions for this run", "Caveat:", "# ")
# Paperclip writes some comments under the board user's name; they are the platform, not Muk.
_PLATFORM = ("Paperclip tried to start", "The automatic review-path repair", "Paperclip has blocked")
# A Claude session steering a project for Muk posts under his board account and marks it (AUT-261, 2026-12-13).
# Only the quote blocks in such a comment are his own words; the rest is the stand-in and must never become taste.
_PROXY = ("written by Claude for Muk", "[for Muk]")


def muk_words(body: str) -> str:
    """The part of a board comment that is Muk's: all of it, or only the quoted lines of a stand-in's comment."""
    if not any(m in body for m in _PROXY):
        return body
    quoted = [ln[1:].strip() for ln in body.splitlines() if ln.lstrip().startswith(">")]
    return "\n".join(q for q in quoted if q).strip()


@dataclass
class Turn:
    id: str
    source: str        # "claude:<session>" or "paperclip:<issue>"
    ts: str
    context: str       # what the agent had just said or shown (truncated)
    text: str          # Muk's words


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


_WAKE_MSG = re.compile(r'<message[^>]*from="human"[^>]*>(.*?)</message>', re.S)
_CITED = re.compile(r'<cited author="user">(.*?)</cited>', re.S)
_IMG = re.compile(r"^\[Image[^\]]*\]\s*", re.M)


def _unwrap(text: str) -> str:
    """Muk's words inside project-thread wakes and relays (his message is wrapped in a tag there); image
    placeholders dropped. Other tagged text (command caveats, notifications) comes back unchanged and is skipped."""
    found = _WAKE_MSG.findall(text) + _CITED.findall(text)
    if found:
        text = "\n".join(f.strip() for f in found)
    return _IMG.sub("", text).strip()


def transcript_dirs(pattern: str = r"wonhee|slopcut") -> list[Path]:
    base = Path(os.path.expanduser("~/.claude/projects"))
    return sorted(d for d in base.iterdir() if d.is_dir() and re.search(pattern, d.name)) if base.is_dir() else []


def turns_from_transcript(path: Path) -> list[Turn]:
    """Muk's turns in one Claude Code session. Paperclip agent runs (first prompt is the run's instructions) are
    skipped whole: Muk does not type there, his Paperclip words come from the API."""
    out: list[Turn] = []
    last_said = ""
    first = True
    for line in path.open(errors="ignore"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        kind = d.get("type")
        if kind == "assistant":
            said = _text_of(d.get("message", {}).get("content")).strip()
            if said:
                last_said = said
            continue
        if kind != "user":
            continue
        text = _text_of(d.get("message", {}).get("content")).strip()
        if not text:
            continue
        if first:
            first = False
            if text.startswith("Agent instructions for this run"):
                return []
        text = _unwrap(text)
        if not text or text.startswith(_NOT_MUK) or "<task-notification>" in text:
            continue
        out.append(Turn(id=d.get("uuid") or hashlib.sha1(text.encode()).hexdigest()[:16],
                        source=f"claude:{path.stem[:8]}", ts=d.get("timestamp", ""),
                        context=last_said[-CONTEXT_CHARS:], text=text[:4000]))
    return out


def _paperclip_api(path: str):
    token_file = Path(os.path.expanduser("~/.config/automax/paperclip-board.env"))
    base = os.environ.get("PAPERCLIP_URL") or "http://127.0.0.1:3100"
    token = token_file.read_text().split("=", 1)[1].strip()
    req = urllib.request.Request(base + path, headers={"authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.load(f)


def _rows(x, *keys):
    if isinstance(x, list):
        return x
    for k in keys + ("items", "data"):
        if isinstance(x, dict) and k in x:
            return x[k]
    return []


def turns_from_paperclip(project: str = "wonhee") -> list[Turn]:
    """Muk's task briefs and comments in the Wonhee Paperclip project. Empty when Paperclip or the board token is
    not reachable (the miner then runs on transcripts alone)."""
    try:
        cid = next(c["id"] for c in _rows(_paperclip_api("/api/companies"), "companies")
                   if c["name"].lower() == "automax")
        pid = next(p["id"] for p in _rows(_paperclip_api(f"/api/companies/{cid}/projects"), "projects")
                   if p["name"].lower() == project)
        issues = _rows(_paperclip_api(f"/api/companies/{cid}/issues?projectId={pid}&limit=500"), "issues")
    except (OSError, StopIteration, ValueError, IndexError):
        return []
    out: list[Turn] = []
    for i in issues:
        ref = i.get("identifier") or i["id"][:8]
        desc = muk_words((i.get("description") or "").strip())
        if i.get("createdByUserId") and desc:
            out.append(Turn(id=f"pc-issue-{i['id']}", source=f"paperclip:{ref}", ts=i.get("createdAt", ""),
                            context=f"(new task) {i['title']}", text=desc[:4000]))
        try:
            comments = sorted(_rows(_paperclip_api(f"/api/issues/{i['id']}/comments"), "comments"),
                              key=lambda c: c.get("createdAt", ""))
        except OSError:
            continue
        prev = f"(task) {i['title']}"
        for c in comments:
            body = (c.get("body") or "").strip()
            mine = muk_words(body)
            if c.get("authorUserId") and not c.get("authorAgentId") and mine and not body.startswith(_PLATFORM):
                out.append(Turn(id=f"pc-comment-{c['id']}", source=f"paperclip:{ref}", ts=c.get("createdAt", ""),
                                context=prev[-CONTEXT_CHARS:], text=mine[:4000]))
            prev = body or prev
    return out


def collect(dirs: list[Path] | None = None, paperclip: bool = True) -> list[Turn]:
    turns: list[Turn] = []
    for d in dirs if dirs is not None else transcript_dirs():
        for f in sorted(d.glob("*.jsonl")):     # top level only: subagents/ hold Claude-to-Claude prompts
            turns += turns_from_transcript(f)
    if paperclip:
        turns += turns_from_paperclip()
    seen, uniq = set(), []
    for t in sorted(turns, key=lambda t: (t.source, t.ts)):
        if t.id not in seen:
            seen.add(t.id)
            uniq.append(t)
    return uniq


# ---- mining (cheap model) ----

class Revision(BaseModel):
    shown: str = Field(description="what the agent had made or said, in a few words")
    asked: str = Field(description="what Muk asked to change, in a few words")
    category: str = Field(description="one of: pacing, caption, layout, audio, realism, joke, density, look, "
                                      "process, communication, other")
    rule: str = Field(description="the general instruction that would have avoided this request next time")
    quote: str = Field(description="Muk's words, verbatim, at most 25 words")


class Digest(BaseModel):
    projects: list[str] = Field(description="content pieces discussed (short names)")
    revisions: list[Revision]
    preferences: list[str] = Field(description="things Muk liked, approved or posted, with why if he said")
    dislikes: list[str] = Field(description="things Muk rejected or called worse")
    techniques: list[str] = Field(description="concrete tools, scripts, parameters or numbers that worked")
    frustrations: list[str] = Field(description="where Muk had to repeat himself or the agent missed the point")
    shorthand: list[str] = Field(description="Muk's terms or phrasings and what he means by them")


MINER_SYSTEM = """You read excerpts of chats between Muk (a content creator who makes short Instagram reels about
software and student life) and his AI video-making assistant. Each turn shows what the assistant had just said
(AGENT) and Muk's reply (MUK). Extract what a new assistant must know so Muk never has to ask for the same thing
twice: every revision request (what was shown, what he asked, the general rule), what he liked and disliked,
concrete techniques and parameters that worked, where he had to repeat himself, and his shorthand. Be specific and
concrete (numbers, speeds, sizes, file or tool names). Skip anything that is not about how he wants work done.
Never invent; leave a list empty when the excerpt has nothing for it."""


def _chunks(turns: list[Turn]) -> list[list[Turn]]:
    out, cur, size, src = [], [], 0, None
    for t in turns:
        n = len(t.text) + len(t.context) + 80
        if cur and (size + n > CHUNK_CHARS or t.source.split(":")[0] != src):
            out.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += n
        src = t.source.split(":")[0]
    if cur:
        out.append(cur)
    return out


def _render(chunk: list[Turn]) -> str:
    parts = []
    for t in chunk:
        parts.append(f"[{t.ts[:16]} {t.source}]\nAGENT: {t.context.strip() or '-'}\nMUK: {t.text.strip()}")
    return "\n\n".join(parts)


def _est(model: str, chars_in: int, tokens_out: int) -> float:
    pin, pout = PRICES.get(model, (5.0, 25.0))
    return chars_in / 4 / 1e6 * pin + tokens_out / 1e6 * pout


def history_dir(settings: Settings) -> Path:
    d = Path(settings.home) / "history"
    (d / "digests").mkdir(parents=True, exist_ok=True)
    return d


def _intent(conn, what: str) -> int:
    """llm_call rows need an owner; one intent per mine/distill run groups its spend (`wonhee db sql`)."""
    from wonhee.db import repo
    return repo.create_intent(conn, what, "history", 1, {})


def _with_model(settings: Settings, model: str) -> Settings:
    pin, pout = PRICES.get(model, (5.0, 25.0))
    return settings.model_copy(update={"llm_model": model, "llm_price_in_per_mtok": pin,
                                       "llm_price_out_per_mtok": pout})


def mine(conn, settings: Settings, turns: list[Turn], max_usd: float = 1.0, dry_run: bool = False,
         model: str = MINER_MODEL) -> str:
    """Digest every turn not yet mined. Stops before the estimated spend passes max_usd."""
    hd = history_dir(settings)
    state_f = hd / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"mined": []}
    done = set(state["mined"])
    new = [t for t in turns if t.id not in done]
    chunks = _chunks(new)
    est = sum(_est(model, len(_render(c)) + 2000, 2500) for c in chunks)
    head = f"{len(turns)} turns from Muk, {len(new)} new, {len(chunks)} chunks, est ${est:.2f} with {model}"
    if dry_run or not chunks:
        return head + ("" if chunks else " (nothing to mine)")
    s = _with_model(settings, model)
    spent, wrote, iid = 0.0, 0, _intent(conn, "history mine")
    for c in chunks:
        if spent + _est(model, len(_render(c)) + 2000, 2500) > max_usd:
            head += f"\nstopped at the ${max_usd:.2f} cap; run again to continue"
            break
        res = llm.call_json(conn, s, Digest, schema_name="history_digest", system=MINER_SYSTEM,
                            prompt=llm.data_block("CHAT EXCERPTS", _render(c)), max_tokens=6000,
                            intent_id=iid)
        spent += res.cost_usd or _est(model, len(_render(c)) + 2000, 2500)
        key = hashlib.sha1("".join(t.id for t in c).encode()).hexdigest()[:12]
        rec = {"from": c[0].ts, "to": c[-1].ts, "sources": sorted({t.source for t in c}), "turns": len(c),
               "model": model, "digest": res.value.model_dump()}
        (hd / "digests" / f"{c[0].ts[:10]}-{key}.json").write_text(json.dumps(rec, indent=1))
        state["mined"] += [t.id for t in c]
        state_f.write_text(json.dumps(state))
        wrote += 1
    return head + f"\nmined {wrote} chunk(s), spent ~${spent:.3f}; digests in {hd / 'digests'}"


# ---- distilling (analyst model) ----

class TasteDoc(BaseModel):
    markdown: str = Field(description="the full new docs/taste/LEARNED.md")
    changes: list[str] = Field(description="what changed versus the previous LEARNED.md, one line each")


ANALYST_SYSTEM = """You are the analyst for Wonhee, the AI team that makes Muk's Instagram reels. You get digests of
everything Muk has said to the team (revision requests, likes, dislikes, techniques, frustrations, shorthand),
the current hand-written taste guide, and the previous LEARNED.md. Rewrite LEARNED.md so a new agent that reads
only it (plus the guide) would make what Muk wants on the first try. Sections, in order:
1. How Muk talks: his shorthand and terse phrasings and what each means; when he expects action vs a question.
2. Revisions he keeps asking for: ranked by how often they recur (give a count of digests where each appears),
   each as a pre-flight rule the maker applies BEFORE showing work, with one verbatim quote.
3. The quality bar: what his approved and posted pieces had that rejected ones lacked.
4. Techniques that worked: tools, scripts, parameters and numbers, with where they live if known.
5. Where agents fail him: recurring misunderstandings and how to avoid them.
6. Reviewer checks: concrete, checkable items a reviewer should verify on every cut (and per format).
Be concrete and short; bullets, not essays. Do not repeat the hand-written guide; add to it, and say where the
evidence contradicts it. Never invent numbers or quotes; everything must trace to a digest."""


def distill(conn, settings: Settings, max_usd: float = 1.0, dry_run: bool = False, model: str = ANALYST_MODEL,
            out: Path | None = None) -> str:
    hd = history_dir(settings)
    digests = [json.loads(p.read_text()) for p in sorted((hd / "digests").glob("*.json"))]
    if not digests:
        return "no digests yet: run `wonhee history mine` first"
    body = json.dumps([{"from": d["from"][:10], "to": d["to"][:10], **d["digest"]} for d in digests],
                      separators=(",", ":"))
    guide = GUIDE.read_text() if GUIDE.exists() else "(none yet)"
    prev = LEARNED.read_text() if LEARNED.exists() else "(none yet)"
    prompt = "\n\n".join([llm.data_block("TASTE GUIDE (hand-written, outranks you)", guide),
                          llm.data_block("PREVIOUS LEARNED.md", prev),
                          llm.data_block(f"DIGESTS ({len(digests)})", body)])
    est = _est(model, len(prompt) + len(ANALYST_SYSTEM), 9000)
    head = f"{len(digests)} digests, {len(prompt) // 1000}k chars, est ${est:.2f} with {model}"
    if dry_run:
        return head
    if est > max_usd:
        return head + f"\nover the ${max_usd:.2f} cap; raise --max-usd (over $5 needs Muk's ok)"
    res = llm.call_json(conn, _with_model(settings, model), TasteDoc, schema_name="taste_doc",
                        system=ANALYST_SYSTEM, prompt=prompt, max_tokens=16000,
                        intent_id=_intent(conn, "history distill"))
    target = out or LEARNED
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = (f"<!-- generated by `wonhee history distill` from {len(digests)} digests "
             f"({digests[0]['from'][:10]} to {digests[-1]['to'][:10]}); edit MUK.md, not this file -->\n")
    target.write_text(stamp + res.value.markdown.strip() + "\n")
    (hd / "last_changes.json").write_text(json.dumps(res.value.changes, indent=1))
    return head + f"\nwrote {target} (~${res.cost_usd or est:.3f})\nchanges:\n" + \
        "\n".join(f"- {c}" for c in res.value.changes)


def show(settings: Settings, turns: list[Turn], grep: str | None = None, limit: int = 40) -> str:
    """Muk's raw turns (newest last), optionally filtered by a regex: the way to pull up old chat history."""
    pat = re.compile(grep, re.I) if grep else None
    hits = [t for t in sorted(turns, key=lambda t: t.ts) if not pat or pat.search(t.text) or pat.search(t.context)]
    lines = [f"[{t.ts[:16]} {t.source}]\n  agent: {t.context.strip()[-200:]!r}\n  muk: {t.text.strip()[:600]}"
             for t in hits[-limit:]]
    return f"{len(hits)} matching turns (showing {min(limit, len(hits))})\n\n" + "\n\n".join(lines)


def turns_json(turns: list[Turn]) -> str:
    return json.dumps([asdict(t) for t in turns])
