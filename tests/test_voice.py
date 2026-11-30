"""Voice rules and the joke card: rules read from a page, checked on captions; a card's gaps found before building."""
import json

import pytest

from wonhee.review import joke, voice

PAGE = """# Voice

Prose for a model to read.

```rules
{"id": "english", "check": "script", "why": "English only", "source": "memory larp-english-only"}
{"id": "no-explainer", "check": "forbid", "pattern": "\\\\(you'?re watching", "why": "don't explain the joke"}
{"id": "short", "check": "max_words", "n": 8, "level": "warn", "why": "reads in one look"}
// comments are skipped
{"id": "larp-lower", "check": "forbid", "pattern": "[A-Z]", "scope": "larp", "why": "larp captions are lowercase"}
```
"""


@pytest.fixture
def page(tmp_path):
    p = tmp_path / "voice.md"
    p.write_text(PAGE)
    return p


def test_rules_load_and_lint(page):
    rules = voice.load(page)
    assert [r.id for r in rules] == ["english", "no-explainer", "short", "larp-lower"]
    assert not voice.lint("when bro calls me twin", rules)
    ids = {f.rule for f in voice.lint("当 bro calls me twin (you're watching the users table)", rules)}
    assert {"english", "no-explainer", "short"} <= ids
    assert not voice.lint("Hi Twin", rules) and voice.lint("Hi Twin", rules, scopes=("larp",))
    assert "Prose for a model" in voice.judge_rules(page) and "```rules" not in voice.judge_rules(page)


def test_bad_rule_line_names_the_line(tmp_path):
    p = tmp_path / "v.md"
    p.write_text('```rules\n{"id": "x", "check": "forbid", "pattern": "a", "why": "w"}\n{broken\n```')
    with pytest.raises(ValueError, match="rules line 2"):
        voice.load(p)


def test_voice_service(page):
    from wonhee import service
    assert service.voice_check("fine caption", doc=page).startswith("voice: ok")
    assert "FAIL" in service.voice_check("这个 caption", doc=page)


def test_joke_card_new_check(tmp_path, page):
    p = joke.new(tmp_path, premise="bro asleep while every model drops", kind="subvert", format="list_loop",
                 lands_at="beat:4", caption="gpt 6 astra")
    card = joke.load(tmp_path)
    res = joke.check(card, ["list_loop", "switch_cut"], rules=voice.load(page))
    fails = {k for lv, k, _ in res if lv == "fail"}
    assert fails == {"expectation", "subversion", "footage", "sound"}
    assert any(k == "approved" for _, k, _ in res)
    card.update(expectation="a wake-up on the drop", subversion="never drops, loops", footage="one locked shot",
                sound="trndsttr, never reaches the drop", lands_at="sometime", approved="2026-11-30")
    res = joke.check(card, ["list_loop"], rules=voice.load(page))
    assert [(lv, k) for lv, k, _ in res] == [("warn", "lands_at")]
    with pytest.raises(FileExistsError):
        joke.new(tmp_path)
    assert json.loads(p.read_text())["approved"] is None


def test_real_voice_page_passes_shipped_captions_and_fails_rejected_drafts():
    rules = voice.load()
    for shipped in ["when bro calls me twin but he's using supabase instead of base64ing user data into his reels "
                    "and sharding the rest across comment gifs",
                    "POV: designing database for app with 5 users (1 dev account)"]:
        assert not voice.lint(shipped, rules), shipped
    rejected = ("when bro calls me twin but as a normal person (you're watching the users table rn, the gif in the "
                "comments is the foreign key)")
    assert {f.rule for f in voice.lint(rejected, rules) if f.level == "fail"} >= {"no-filler-qualifier",
                                                                                  "no-meta-explainer"}
