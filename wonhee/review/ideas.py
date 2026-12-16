"""Idea matrix: many joke cards for a topic across (kind × format × premise × closer), ranked, the best few shown
(spec 2026-11-29 › 3.5; the owner's "make the best 50%" ask).

Two calls, on purpose: one model writes the variants, a second call ranks them seeing only the cards, the voice page
and past results, so it isn't grading its own argument. The voice rules are applied by code between the two: a caption
that breaks a fail rule is marked down whatever the model thinks of it.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from wonhee.review import joke, voice

CONTENT_MAP = """The owner's content map (2026-11-30): posts land somewhere between
- trend: do the trend ("when bro calls me twin ...", courtside eats)
- subvert: subvert the trend (the plane skit, the never-waking sleep loop)
- hook_explain: a hook, then explain or shill a tool (longer)
- absurd: absurdity (courtside eats, "when bro ..." escalations)"""


class Idea(BaseModel):
    premise: str
    kind: str = Field(description="trend | subvert | hook_explain | absurd")
    expectation: str
    subversion: str
    lands_at: str = Field(description="beat:N, drop, gap:N.end, seconds, or lib:<name>@anchor")
    format: str
    footage: str
    caption: str
    sound: str
    closer: str = Field(default="", description="the last beat or line, if the idea has one")


class IdeaList(BaseModel):
    ideas: list[Idea]


class Score(BaseModel):
    i: int = Field(description="index of the idea in the list, from 0")
    score: float = Field(description="1 to 10")
    why: str = Field(description="one line")


class Ranking(BaseModel):
    scores: list[Score]


def _context(formats: dict[str, str], results: str | None) -> str:
    fm = "\n".join(f"- {k}: {v}" for k, v in formats.items()) + "\n- timeline: a raw timeline for anything else"
    out = [CONTENT_MAP, "Formats (kinds of reel the kit builds):\n" + fm, "Voice page:\n" + voice.DOC.read_text()]
    if results:
        out.append("Past posts and results:\n" + results[:6000])
    return "\n\n".join(out)


def generate(conn, settings, topic: str, n: int, formats: dict[str, str], results: str | None, intent_id=None):
    from wonhee import llm

    system = ("You write joke cards for short vertical reels for a CS-student creator. Follow the voice page exactly; "
              "it is the owner's own corrections. Ideas must be filmable by one person in a dorm or campus in one take "
              "or two, with real footage (no generated video).")
    prompt = (f"{_context(formats, results)}\n\nTopic:\n{llm.data_block('TOPIC', topic)}\n\n"
              f"Write {n} different joke cards. Spread them across all four kinds and across formats; vary the premise "
              "and the closer, not just the wording. caption is the exact on-screen text. lands_at is the moment the "
              "joke lands, written exactly as one of: beat:N, drop, gap:N.end, a number of seconds like 1.2 (no words). "
              "format must be one of the listed formats or timeline, and fit the idea: list_loop is captions on beats, "
              "switch_cut is own take then a meme clip; anything else is timeline.")
    return llm.call_json(conn, settings, IdeaList, schema_name="IdeaList", system=system, prompt=prompt,
                         max_tokens=12000, intent_id=intent_id)


def rank(conn, settings, ideas: list[Idea], results: str | None, intent_id=None):
    from wonhee import llm

    cards = "\n\n".join(f"[{i}]\n{joke.render(x.model_dump())}" for i, x in enumerate(ideas))
    system = ("You rank reel ideas for one creator. Score each 1-10 on: the joke reads in 2 seconds without "
              "explanation; it fits the voice page; it isn't a repeat of a past post; one person can film it cheaply. "
              "Be harsh: most ideas are 4-6.")
    prompt = (f"Voice page:\n{voice.DOC.read_text()}\n\n"
              + (f"Past posts and results:\n{results[:6000]}\n\n" if results else "")
              + f"Ideas:\n{llm.data_block('IDEAS', cards)}\n\nScore every idea by its index.")
    return llm.call_json(conn, settings, Ranking, schema_name="IdeaRanking", system=system, prompt=prompt,
                         max_tokens=6000, intent_id=intent_id)


def matrix(conn, settings, topic: str, *, n: int = 24, formats: dict[str, str], results: str | None = None,
           rules=None) -> tuple[list[dict], float]:
    """All ideas, best first: each with its score, the ranker's why, and any voice findings. Returns (ideas, cost)."""
    from wonhee.db.repo.work import create_intent

    rules = voice.load() if rules is None else rules
    iid = create_intent(conn, topic, "IdeaMatrix", 1, {"topic": topic, "n": n})   # the calls' cost is logged on it
    g = generate(conn, settings, topic, n, formats, results, iid)
    r = rank(conn, settings, g.value.ideas, results, iid)
    by_i = {s.i: s for s in r.value.scores}
    out = []
    for i, idea in enumerate(g.value.ideas):
        fs = voice.lint(idea.caption, rules, scopes=(idea.kind,))
        card = [(lv, k, m) for lv, k, m in joke.check(idea.model_dump(), list(formats), rules=[])
                if k not in ("approved", "open_question")]      # a card a builder would trip on ranks lower
        s = by_i.get(i)
        fails = sum(f.level == "fail" for f in fs) + sum(lv == "fail" for lv, _, _ in card)
        warns = sum(f.level == "warn" for f in fs) + sum(lv == "warn" for lv, _, _ in card)
        score = (s.score if s else 0.0) - 3.0 * fails - 0.5 * warns
        out.append({**idea.model_dump(), "score": round(score, 2), "why": s.why if s else "not ranked",
                    "voice": [f"{f.level} [{f.rule}] {f.message}" for f in fs]
                    + [f"{lv} [card:{k}] {m}" for lv, k, m in card]})
    out.sort(key=lambda x: -x["score"])
    return out, g.cost_usd + r.cost_usd


def write(ideas: list[dict], out: Path, top: int, topic: str, cost: float) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    js = out / "ideas.json"
    js.write_text(json.dumps({"topic": topic, "cost_usd": round(cost, 4), "ideas": ideas}, indent=1,
                             ensure_ascii=False), encoding="utf-8")
    md = [f"# Ideas: {topic}", "", f"{len(ideas)} ideas, best {min(top, len(ideas))} shown, ${cost:.3f}. "
          f"Make one a card: `wonhee joke new <post folder> --idea {js}:<n>`.", ""]
    for k, x in enumerate(ideas[:top]):
        md += [f"## {k}. {x['score']:.1f} · {x['kind']} · {x['format']}", "", f"> {x['caption']}", "",
               "```", joke.render(x), "```", "", f"Ranker: {x['why']}"]
        md += [f"Voice: {v}" for v in x["voice"]] + [""]
    p = out / "ideas.md"
    p.write_text("\n".join(md), encoding="utf-8")
    return js, p
