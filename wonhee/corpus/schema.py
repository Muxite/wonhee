"""The fixed per-post schema and the seed format catalog.

Enums wherever a word list will do: a small model choosing from a list is reliable, a small model writing analysis
is not. Free text is short and capped. Metrics (plays, likes) are never in the prompt and never in this schema:
they come from the snapshot table, so a format label can't be picked because a post did well."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_V = 2   # 2: lever + fear (audience psychology track, Muk 2026-12-16)

HookType = Literal["question", "bold_claim", "number_list", "pov", "relatable_situation", "challenge",
                   "tutorial_promise", "story_open", "shock_visual", "meme_template", "reveal", "other"]
BeatRole = Literal["hook", "setup", "body", "demo", "proof", "list_item", "twist", "payoff", "cta", "other"]
CtaType = Literal["none", "comment_keyword", "follow", "save", "share", "link_in_bio", "comment_question",
                  "part_two", "other"]
CaptionPattern = Literal["comment_keyword_funnel", "question", "one_liner", "story", "list", "hashtags_only",
                         "empty", "other"]
Speech = Literal["none", "voiceover", "on_camera", "both", "unknown"]
Density = Literal["none", "low", "high"]
Lever = Literal["fear", "fomo", "curiosity", "relatability", "status", "aspiration", "outrage", "humor", "relief",
                "belonging", "novelty", "utility", "none"]
Flag = Literal["income_claim", "unverifiable_number", "screenshot_as_proof", "ragebait", "engagement_bait",
               "sponsored", "repost"]


def _cap(s: str, words: int) -> str:
    w = (s or "").split()
    return " ".join(w[:words])


class Beat(BaseModel):
    model_config = ConfigDict(extra="ignore")
    t_s: float = Field(ge=0, description="second the beat starts")
    role: BeatRole
    text: str = Field(description="what happens or is said, under 20 words")

    @field_validator("text")
    @classmethod
    def _short(cls, v: str) -> str:
        return _cap(v, 25)


class Anatomy(BaseModel):
    model_config = ConfigDict(extra="ignore")
    format: str = Field(description="exact catalog name, or 'new: <2-4 word name>' when nothing fits")
    format_new_definition: str = Field("", description="only for a new format: one sentence")
    hook_text: str = Field(description="the hook's words, verbatim from on-screen text or speech in the first 3 s; "
                                       "empty if the hook is purely visual")
    hook_source: Literal["on_screen", "spoken", "both", "visual_only"]
    hook_type: HookType
    method: str = Field(description="how the body delivers on the hook, under 25 words")
    beats: list[Beat] = Field(default_factory=list, description="3-10 beats in time order")
    cta: str = Field("", description="the call to action, verbatim if any")
    cta_type: CtaType = "none"
    caption_pattern: CaptionPattern
    speech: Speech
    on_screen_text: Density
    topic: str = Field(description="what it is about, under 8 words")
    lever: Lever = Field("none", description="the main emotional lever the hook pulls")
    lever_2: Lever = Field("none", description="a second lever, if clearly present")
    fear: str = Field("", description="if lever is fear or fomo: the specific fear in under 8 words "
                                      "(e.g. 'AI takes junior dev jobs'), else empty")
    language: str = Field("en", description="ISO code of the main language")
    series: bool = Field(False, description="true if it is a numbered part of a series")
    flags: list[Flag] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"]

    @field_validator("method")
    @classmethod
    def _m(cls, v: str) -> str:
        return _cap(v, 30)

    @field_validator("topic")
    @classmethod
    def _t(cls, v: str) -> str:
        return _cap(v, 10)

    @field_validator("beats")
    @classmethod
    def _b(cls, v: list[Beat]) -> list[Beat]:
        return sorted(v, key=lambda b: b.t_s)[:12]

    @field_validator("format")
    @classmethod
    def _f(cls, v: str) -> str:
        return norm_format(v)


def norm_format(v: str) -> str:
    v = (v or "").strip().lower()
    new = v.startswith("new:")
    core = v[4:].strip() if new else v
    core = "-".join(core.replace("_", " ").replace("/", " ").split())[:40]
    return f"new:{core}" if new else core


# Seed catalog for the short-form tech / CS / builder niche. Names are kebab-case; definitions are one line so the
# whole catalog fits in every prompt. `rank` promotes a proposed 'new:' format once 3+ posts use the same name.
SEED_FORMATS: dict[str, str] = {
    "pov-skit": "acted scenario framed by a 'POV:' or role caption, one actor, no dialogue partner",
    "dialogue-skit": "two or more characters acting out an exchange (can be one person playing both)",
    "relatable-meme": "a meme template, reaction clip or caption-over-footage joke about a shared situation",
    "day-in-the-life": "vlog of a day or part of a day, time stamps or sequential routine shots",
    "tutorial": "teaches a skill or process step by step so the viewer can do it",
    "tool-reveal": "shows an app, AI tool, site or gadget and what it does, usually with a screen demo",
    "listicle": "N tips, resources, tools or mistakes, counted on screen",
    "story-time": "one person telling a personal story to camera or in voiceover",
    "build-in-public": "progress update on the creator's own project, product or experiment, often with numbers",
    "hot-take": "an opinion or claim argued to camera",
    "reaction-commentary": "reacting to news, a post, a screenshot or another video (green screen, stitch, duet)",
    "street-interview": "asking people questions on camera",
    "aesthetic-montage": "b-roll set to music: desk setups, campus, city, lifestyle, little or no talking",
    "before-after": "a transformation or comparison shown as then vs now",
    "money-flex": "income, salary, offers or lifestyle shown as proof of success",
    "challenge-series": "a recurring challenge or numbered series with a fixed premise ('part x', 'day x of')",
    "explainer": "explains how something works or why something happened, with visuals or diagrams",
    "carousel-slides": "a photo post or carousel of text or image slides",
}
