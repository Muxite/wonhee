"""audience_card: the machine-readable content card (Muk's audience-block contract, 2026-12-15) and its hard gates.

Why it exists: every content card carries its psychology explicitly (segment, one fear, move, a real cure, the signal it
is judged on and a written prediction), so the network can be audited and scored, and can't drift into insult farming.
The contract is docs/audience/README.md § 7; this module is the code side of it: the schema (exported as JSON Schema
2020-12 to docs/audience/content-card.schema.json), the gates that reject a card, and the prediction-ledger row that
scores it after posting.

Gates reject, they don't warn: a draft fails gate 3 until its claims are checked and Muk signs off. Two of the contract's eight need a person and are listed, not checked: pressure aimed at
a viewer's worth (gate 5, Muk's review) and transactional-only auto-replies (gate 7, an operating rule). The persona
panel is a simulated viewer (an agent pretending to be an audience member), optional and off (Muk, 2026-12-15:
he reviews; see docs/audience/README.md § Terms): a card may carry scores, nothing requires
them and no gate reads them. human_signoff is Muk's review.

Engine only: dicts and files in, text out, no DB. Unknown actuals are None, never 0."""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "docs" / "audience" / "content-card.schema.json"
SCHEMA_ID = "https://github.com/Muxite/wonhee/docs/audience/content-card.schema.json"

Segment = Literal["P1_20yo_cs_south_asia", "P2_24_waterloo_coop", "P3_29_backend_dev", "P4_22_woman_cs"]
Move = Literal["relief", "personal_serial", "pressure_cure", "satire", "insult_challenge"]
Signal = Literal["sends_per_reach", "saves", "follows_per_1k_reach", "profile_visit_rate", "keyword_comments"]

# Units, so a prediction and its actual are the same number: rates are percent of reach, follows per 1,000 reach.
SIGNAL_UNITS = {"sends_per_reach": "sends per 100 reach (%)", "saves": "count", "follows_per_1k_reach":
                "follows per 1,000 reach", "profile_visit_rate": "profile visits per 100 reach (%)",
                "keyword_comments": "count"}
# The signal each move is graded on (contract § 3). Never grade one quadrant by another's metric.
MOVE_SIGNALS = {"relief": {"sends_per_reach"}, "personal_serial": {"follows_per_1k_reach", "profile_visit_rate"},
                "pressure_cure": {"follows_per_1k_reach"}, "satire": {"saves"}, "insult_challenge": {"keyword_comments"}}
# Calibration points from one clean measurement each (larp-economy report § 9.1), not guarantees.
BASELINES = {"relief": "0.14 follows/1K reach", "personal_serial": "3.4 follows/1K reach, 5.8% profile visits",
             "pressure_cure": "judged against 3.4 follows/1K (the serial), not 0.14"}

_EMPTY_CURE = re.compile(r"^\s*(|-+|none|n/?a|tbd|todo|tba|\?+|later|placeholder|coming soon)\s*$", re.I)
# One fear per card; stacked fears blur the cure. A joiner inside the fear means it names more than one.
_FEAR_JOINERS = re.compile(r"[;+|&,/]| and | or | plus ", re.I)
_DIGIT = re.compile(r"\d")


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Prediction(_M):
    """Written before posting, scored after; the units are SIGNAL_UNITS[metric]."""
    metric: str = Field(description="the target signal's name, e.g. follows_per_1k_reach")
    value: float = Field(description="the predicted value, in the signal's unit (rates in %, follows per 1,000 reach)")
    window_hours: float = Field(gt=0, description="when it is scored, hours after posting (e.g. 72)")


class AudienceBlock(_M):
    segment: Segment
    moment: str = Field(min_length=1, description="when it lands, e.g. interview season, post-layoff headline")
    fear: str = Field(min_length=1, description="exactly one fear from the fear map in AUDIENCE.md")
    move: Move
    cure: str = Field(description="the real artifact or recognition that closes (or deliberately leaves open) the "
                                  "loop; never invented")
    target_signal: Signal
    predicted_outcome: Prediction


class Serial(_M):
    """Required when move = personal_serial."""
    episode_number: int = Field(ge=1)
    season_question: str = Field(min_length=1, description='e.g. "does the specialized agent beat the baseline, '
                                                           'and by how much"')
    loop_opened: str = Field(min_length=1, description="what this episode leaves unresolved")
    loop_closed: str = Field(min_length=1, description="the small loop resolved here: today's decision or number")
    explanation: Literal["voiceover", "on_camera", "on_screen_text"]


class PersonaScores(_M):
    """Simulated-viewer scores: optional and off. Carried if someone scored it, read by no gate."""
    P1: float | None = Field(None, ge=0, le=10)
    P2: float | None = Field(None, ge=0, le=10)
    P3: float | None = Field(None, ge=0, le=10)
    P4: float | None = Field(None, ge=0, le=10)


class Credibility(_M):
    claims: list[str] = Field(default_factory=list, description="every factual or numeric claim the piece makes")
    claims_checked: bool
    numeric_claims_have_sources: bool = Field(description="each number traces to a source or Muk's own measurement")
    human_signoff: bool = Field(description="Muk's review (~5 minutes of fact-check). Not overhead; it is the product")


class Originality(_M):
    own_pixels: bool
    own_caption: bool
    own_edit: bool
    borrowed: str = Field("", description="idea or structure borrowed, if any; pixels never are")


class FreshEvidence(_M):
    format_examples_last_14d: int = Field(ge=0)
    format_status: Literal["alive", "cooling", "dead", "unknown"]


class ContentCard(_M):
    card_id: str = Field(min_length=1)
    status: Literal["draft", "panel_scored", "approved", "posted", "scored", "rejected"] = "draft"
    format: Literal["reel", "carousel", "photo", "story"] = "reel"
    audience_block: AudienceBlock
    serial: Serial | None = None
    persona_panel: PersonaScores | None = None
    credibility: Credibility
    originality: Originality
    fresh_evidence: FreshEvidence | None = None

    @model_validator(mode="after")
    def _metric_is_the_target(self):
        a = self.audience_block
        if a.predicted_outcome.metric != a.target_signal:
            raise ValueError(f"predicted_outcome.metric '{a.predicted_outcome.metric}' must be the target_signal "
                             f"'{a.target_signal}': a prediction on another metric can't claim the win")
        return self


def json_schema() -> dict:
    s = ContentCard.model_json_schema()
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": SCHEMA_ID, **s}


def write_schema(path: Path = SCHEMA_PATH) -> Path:
    path.write_text(json.dumps(json_schema(), indent=1) + "\n")
    return path


# ---- gates -------------------------------------------------------------------------------------------------------

HUMAN_GATES = ["5: pressure aimed at the viewer's worth, not the situation, is insult_challenge (Muk's review)",
               "7: automated replies stay transactional: deliver, confirm, stop (operating rule)"]


def gates(card: dict | ContentCard) -> list[str]:
    """The reasons this card is rejected; empty means it passes every machine gate."""
    if isinstance(card, dict):
        if not isinstance(card.get("audience_block"), dict):
            return ["1: no audience block"]
        try:
            card = ContentCard.model_validate(card)
        except ValidationError as e:
            return [f"schema: {'.'.join(str(p) for p in er['loc'])}: {er['msg']}" for er in e.errors()]
    a, cr, o = card.audience_block, card.credibility, card.originality
    out = []
    if _FEAR_JOINERS.search(a.fear):
        out.append(f"1: more than one fear ('{a.fear}'); stacked fears blur the cure, pick one")
    if a.move == "pressure_cure" and _EMPTY_CURE.match(a.cure):
        out.append("2: pressure_cure with no real cure is insult farming")
    numeric = [c for c in cr.claims if _DIGIT.search(c)]
    if not cr.claims_checked:
        out.append(f"3: claims not checked ({len(cr.claims)} listed; an empty list still has to be confirmed)")
    if numeric and not cr.numeric_claims_have_sources:
        out.append(f"3: numeric claim(s) without a source or Muk's measurement: {numeric[:3]}")
    if not cr.human_signoff:
        out.append("3: waiting on Muk's signoff (his fact-check is the product)")
    if missing := [k for k in ("own_pixels", "own_caption", "own_edit") if not getattr(o, k)]:
        out.append(f"4: not ours: {', '.join(missing)} (originality classifier cuts reach)")
    if a.target_signal not in MOVE_SIGNALS[a.move]:
        out.append(f"grading: {a.move} is judged on {' or '.join(sorted(MOVE_SIGNALS[a.move]))}, "
                   f"not {a.target_signal}")
    if a.move == "personal_serial" and card.serial is None:
        out.append("8: personal_serial without a serial block")
    if a.move != "personal_serial" and card.serial is not None:
        out.append("8: a serial block on a non-serial move")
    return out


def notes(card: ContentCard) -> list[str]:
    """Not rejections: things Muk should see next to a passing card."""
    a, out = card.audience_block, []
    if a.move == "pressure_cure" and a.target_signal == "follows_per_1k_reach" and a.predicted_outcome.value < 3.4:
        out.append(f"predicts {a.predicted_outcome.value:g} follows/1K, below the serial's 3.4: as drawn it doesn't "
                   "justify itself as a second engine")
    if card.fresh_evidence and card.fresh_evidence.format_status in ("cooling", "dead"):
        out.append(f"format is {card.fresh_evidence.format_status} "
                   f"({card.fresh_evidence.format_examples_last_14d} examples in 14 days)")
    return out


def series_gates(cards: list[ContentCard]) -> list[str]:
    """Gates that need the other cards: the pressure+cure ratio (6) and serial continuity (8)."""
    out = []
    live = [c for c in cards if c.status in ("approved", "posted", "scored")]
    pc = sum(c.audience_block.move == "pressure_cure" for c in live)
    if live and pc * 3 > len(live):
        out.append(f"6: hold: pressure_cure is {pc} of {len(live)} approved or posted pieces (cap about 1 in 3)")
    seasons: dict[str, list[int]] = {}
    for c in cards:
        if c.serial and c.status != "rejected":
            seasons.setdefault(c.serial.season_question.strip().lower(), []).append(c.serial.episode_number)
    for q, eps in seasons.items():
        eps.sort()
        if len(set(eps)) != len(eps):
            out.append(f"8: season '{q[:50]}' repeats an episode number: {eps}")
        elif eps != list(range(1, len(eps) + 1)):
            out.append(f"8: season '{q[:50]}' has gaps in its episodes: {eps} (a loop no episode tracks)")
    return out


def load(path: Path) -> list[dict]:
    """A card file holds one card, a list, or {"cards": [...]}."""
    d = json.loads(Path(path).read_text())
    return d["cards"] if isinstance(d, dict) and "cards" in d else d if isinstance(d, list) else [d]


def check(paths: list[str]) -> tuple[str, bool]:
    """Every gate on every card in the files; returns (report, all passed)."""
    raw = [c for p in paths for c in load(Path(p))]
    lines, ok, valid = [], True, []
    for c in raw:
        why = gates(c)
        cid = c.get("card_id", "?") if isinstance(c, dict) else "?"
        if why:
            ok = False
            lines += [f"REJECT {cid}"] + [f"  {w}" for w in why]
            try:
                lines += [f"  note: {x}" for x in notes(ContentCard.model_validate(c))]
            except ValidationError:
                pass
        else:
            m = ContentCard.model_validate(c)
            valid.append(m)
            a = m.audience_block
            lines.append(f"pass   {cid}  {a.move} · {a.segment} · {a.target_signal} "
                         f"{a.predicted_outcome.value:g} in {a.predicted_outcome.window_hours:g} h")
            lines += [f"  note: {x}" for x in notes(m)]
    if sg := series_gates(valid):
        ok = False
        lines += ["SERIES"] + [f"  {w}" for w in sg]
    lines.append("needs Muk: " + "; ".join(HUMAN_GATES))
    return "\n".join(lines), ok


# ---- prediction ledger ---------------------------------------------------------------------------------------------

LEDGER_COLUMNS = ["card_id", "posted_at", "move", "segment", "fear", "target_signal", "predicted_value", "window_hours",
                  "reach", "sends", "saves", "follows", "keyword_comments", "actual_target_value", "prediction_error",
                  "profile_visits", "episode_number", "notes"]


def actual_value(signal: str, reach: int | None, sends: int | None = None, saves: int | None = None,
                 follows: int | None = None, profile_visits: int | None = None,
                 keyword_comments: int | None = None) -> float | None:
    """The target signal's real value in SIGNAL_UNITS; None when an input is unknown (never 0)."""
    per = lambda n, k: None if n is None or not reach else round(n / reach * k, 4)  # noqa: E731
    return {"sends_per_reach": per(sends, 100), "follows_per_1k_reach": per(follows, 1000),
            "profile_visit_rate": per(profile_visits, 100), "saves": saves,
            "keyword_comments": keyword_comments}[signal]


def ledger_row(card: ContentCard, posted_at: str = "", reach: int | None = None, sends: int | None = None,
               saves: int | None = None, follows: int | None = None, keyword_comments: int | None = None,
               profile_visits: int | None = None, notes: str = "") -> dict:
    """One ledger row. prediction_error = actual - predicted on the target signal only: no other metric can claim a
    win after the fact. Without actuals the row is the written prediction."""
    a = card.audience_block
    act = actual_value(a.target_signal, reach, sends, saves, follows, profile_visits, keyword_comments)
    return {"card_id": card.card_id, "posted_at": posted_at, "move": a.move, "segment": a.segment, "fear": a.fear,
            "target_signal": a.target_signal, "predicted_value": a.predicted_outcome.value,
            "window_hours": a.predicted_outcome.window_hours, "reach": reach, "sends": sends, "saves": saves,
            "follows": follows, "keyword_comments": keyword_comments, "actual_target_value": act,
            "prediction_error": None if act is None else round(act - a.predicted_outcome.value, 4),
            "profile_visits": profile_visits, "episode_number": card.serial.episode_number if card.serial else None,
            "notes": notes}


def append_ledger(path: Path, row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, LEDGER_COLUMNS)
    if new:
        w.writeheader()
    w.writerow({k: "" if v is None else v for k, v in row.items()})
    with path.open("a", newline="") as f:
        f.write(buf.getvalue())


def captured_by_insult(rows: list[dict]) -> bool:
    """The contract's stop signal: comment volume is the only number growing. True when, across the last 6 scored
    rows, keyword comments rose while follows per 1K reach did not."""
    def f(r, k):
        try:
            return float(r[k])
        except (KeyError, TypeError, ValueError):
            return None
    pts = [(f(r, "keyword_comments"), f(r, "follows"), f(r, "reach")) for r in rows[-6:]]
    pts = [(c, fo / re * 1000) for c, fo, re in pts if None not in (c, fo, re) and re]
    if len(pts) < 4:
        return False
    h = len(pts) // 2
    avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return avg([c for c, _ in pts[h:]]) > avg([c for c, _ in pts[:h]]) and \
        avg([x for _, x in pts[h:]]) <= avg([x for _, x in pts[:h]])
