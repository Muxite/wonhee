"""Morning reel cards: X velocity math, the receipt rule, line-1 rule (DESIGN › Morning reel cards)."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

from wonhee import hotlist, reel_cards as rc

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def _x(user, likes, hours_ago, source="X: AI first-posters", fmt="iso"):
    t = NOW - timedelta(hours=hours_ago)
    pub = t.isoformat() if fmt == "iso" else t.strftime("%a %b %d %H:%M:%S +0000 %Y")
    return {"url": f"https://x.com/{user}/status/{likes}{hours_ago}", "title": f"@{user}: post {likes}",
            "summary": f"{likes} likes, 3 reposts, 900 views on X · post", "published": pub, "source": source}


def test_velocity_uses_author_median_when_3_items():
    rows = [_x("a", 10, 10), _x("a", 20, 10), _x("a", 30, 10), _x("a", 60, 2)]   # 1, 2, 3, 30 likes/h
    v = {o["likes"]: o for o in hotlist.velocity(rows, NOW)}
    assert v[60]["baseline_from"] == "author"
    assert v[60]["baseline"] == 2.5                     # median of 1, 2, 3, 30
    assert v[60]["velocity"] == 12.0 and v[60]["hot"]
    assert not v[10]["hot"]                             # 1 / 2.5


def test_velocity_falls_back_to_source_median_and_parses_x_dates():
    rows = [_x("a", 10, 10, fmt="x"), _x("b", 40, 10, fmt="x"), _x("c", 90, 10, fmt="x")]  # 1, 4, 9 per hour
    v = {o["author"]: o for o in hotlist.velocity(rows, NOW)}
    assert v["c"]["baseline_from"] == "source" and v["c"]["baseline"] == 4.0
    assert v["c"]["velocity"] == 2.25 and v["c"]["hot"]
    assert not v["b"]["hot"]


def test_velocity_min_one_hour_and_floor():
    v = hotlist.velocity([_x("a", 0, 5), _x("b", 0, 5), _x("c", 5, 0.1)], NOW)
    top = v[0]
    assert top["author"] == "c" and top["hours"] == 1.0          # 5 minutes old counts as 1 h
    assert top["baseline"] == hotlist.FLOOR_LPH                    # median 0 -> floor, not divide by zero


def test_zero_x_items_and_missing_db(tmp_path):
    assert hotlist.velocity([], NOW) == []
    assert hotlist.hot_list(tmp_path / "nope.db") == {"x_hot": [], "x_all": 0, "scout": []}
    db = tmp_path / "scout.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE item (id INTEGER PRIMARY KEY, url TEXT, title TEXT, summary TEXT, source TEXT, lane TEXT,"
              " published TEXT, seen TEXT, triaged TEXT, triage TEXT, kind TEXT, action TEXT, score REAL)")
    seen = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c.execute("INSERT INTO item(url,title,source,lane,seen,triage,kind,action,score) VALUES "
              "('https://a','A','HN','tech',?,'{\"one_line\":\"x\"}','ai_model','try',3.5),"
              "('https://b','B','HN','tech',?,'{}','news','read',2.0)", (seen, seen))
    c.commit()
    h = hotlist.hot_list(db)
    assert h["x_all"] == 0 and [s["url"] for s in h["scout"]] == ["https://a"]


def test_x_items_only_last_48_hours(tmp_path):
    db = tmp_path / "scout.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE item (url TEXT, title TEXT, summary TEXT, published TEXT, source TEXT, seen TEXT)")
    for url, h in (("https://new", 47), ("https://old", 49)):
        seen = (datetime.now(timezone.utc) - timedelta(hours=h)).isoformat(timespec="seconds")
        c.execute("INSERT INTO item VALUES (?,?,?,?,?,?)", (url, "@a: t", "1 likes, 0 reposts, 9 views on X", seen,
                                                            "X: list", seen))
    c.commit()
    assert [r["url"] for r in hotlist.x_items(db)] == ["https://new"]


SRCS = [{"id": "S1", "kind": "x", "url": "https://x.com/a/status/1", "text": "t", "evidence": "e"},
        {"id": "S2", "kind": "scout", "url": "https://arxiv.org/abs/1", "text": "t", "evidence": "e"}]


def test_receipt_rule_never_invents(tmp_path):
    by = {s["id"]: s["url"] for s in SRCS}
    assert rc.resolve_receipt("S2", by) == "https://arxiv.org/abs/1"
    assert rc.resolve_receipt("[S1]", by) == "https://x.com/a/status/1"
    assert rc.resolve_receipt("https://arxiv.org/abs/1", by) == "https://arxiv.org/abs/1"
    f = tmp_path / "run.log"
    f.write_text("x")
    assert rc.resolve_receipt(str(f), by) == str(f)
    assert rc.resolve_receipt("S9", by, need="the benchmark") == "receipt needed: the benchmark"
    assert rc.resolve_receipt("https://made-up.example/proof", by).startswith("receipt needed")
    assert rc.resolve_receipt(str(tmp_path / "missing.txt"), by).startswith("receipt needed")
    assert rc.resolve_receipt("", by, need="a screen recording") == "receipt needed: a screen recording"


def test_enforce_flags_context_line1_and_missing_hooks():
    card = {"line1": "so today I tried the new model", "line1_type": "curiosity",
            "inserts": [{"claim": "it is 3x faster", "insert": "chart", "receipt": "invented.pdf", "need": "a bench"}],
            "hooks": {"measured": "m"}, "source_ids": ["S1", "S7"]}
    out = rc.enforce(card, SRCS)
    assert out["inserts"][0]["receipt"] == "receipt needed: a bench"
    assert out["sources"] == ["https://x.com/a/status/1"]
    assert any("context" in f for f in out["flags"])
    assert any("overclaim_rollback" in f for f in out["flags"])
    good = rc.enforce({"line1": "your degree just lost a semester", "line1_type": "threat",
                       "inserts": [{"claim": "c", "insert": "i", "receipt": "S2"}],
                       "hooks": dict.fromkeys(rc.HOOK_KINDS, "h"), "source_ids": ["S2"]}, SRCS)
    assert good["flags"] == [] and good["series_banner"] == rc.SERIES_BANNER


def test_template_cards_pass_the_receipt_rule():
    cards = [rc.enforce(c, SRCS) for c in rc.template_cards(SRCS)]
    assert len(cards) == 2
    assert all(i["receipt"].startswith("https://") for c in cards for i in c["inserts"])


def test_call_flash_parses_json_and_cost(monkeypatch):
    import httpx
    import wonhee.sponge as sp
    monkeypatch.setattr(sp, "_gateway", lambda: ("http://gw/v1", "k"))
    seen = {}

    def handler(req):
        seen["body"] = req.content
        return httpx.Response(200, headers={"x-litellm-response-cost": "0.0123"},
                              json={"choices": [{"message": {"content": '```json\n{"cards": [{"line1": "x"}]}\n```'}}],
                                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    out, u = rc.call_flash("sys", "user", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert out == {"cards": [{"line1": "x"}]}
    assert u == {"tokens_in": 10, "tokens_out": 5, "usd": 0.0123}
    assert b'"model": "study"' in seen["body"] or b'"model":"study"' in seen["body"]


def test_morning_falls_back_flash_to_intern(settings, monkeypatch, tmp_path):
    from wonhee import hotlist, service
    srcs_hot = {"x_hot": [], "x_all": 0, "scout": [{"url": "https://a", "title": "A", "source": "HN",
                                                     "action": "try", "score": 3.5, "one_line": "x"}]}
    monkeypatch.setattr(hotlist, "hot_list", lambda *a, **k: srcs_hot)

    def boom(*a, **k):
        raise RuntimeError("gateway down")
    monkeypatch.setattr(rc, "call_flash", boom)
    monkeypatch.setattr(rc, "call_intern", lambda *a, **k: (
        {"cards": [{"line1": "you are paying for a grep", "receipts": ["S1"]}]}, {"tokens_in": 1, "tokens_out": 1}))
    ok, text = service.cards_morning(settings, day="2026-12-18", push=False)
    assert "Engine: intern" in text and "flash: gateway down" in text


def _past_cards(home, day, url):
    import json
    d = home / "reel-cards" / day
    d.mkdir(parents=True)
    (d / "cards.json").write_text(json.dumps({"cards": [{"sources": [url], "inserts": [
        {"receipt": url + "/r"}, {"receipt": "receipt needed: x"}]}]}))


def test_recent_urls_window(tmp_path):
    _past_cards(tmp_path, "2026-12-24", "https://same-day")
    _past_cards(tmp_path, "2026-12-23", "https://yesterday")
    _past_cards(tmp_path, "2026-12-19", "https://five")
    _past_cards(tmp_path, "2026-12-18", "https://six")
    (tmp_path / "reel-cards" / "2026-12-22").mkdir()
    (tmp_path / "reel-cards" / "2026-12-22" / "cards.json").write_text("{broken")
    assert rc.recent_urls(tmp_path, "2026-12-24") == {"https://yesterday", "https://yesterday/r", "https://five",
                                                      "https://five/r"}


def test_sources_skip_lets_the_next_one_in():
    hot = {"x_hot": [], "scout": [{"url": f"https://{i}", "title": "t", "source": "HN", "action": "try", "score": 4}
                                  for i in range(12)]}
    s = rc.sources(hot, [], {"https://0"})
    assert [x["url"] for x in s] == [f"https://{i}" for i in range(1, 11)] and s[0]["id"] == "S1"


def test_morning_does_not_offer_yesterdays_source(settings, monkeypatch):
    from wonhee import service
    item = {"title": "t", "source": "HN", "action": "try", "score": 3.5, "one_line": "x"}
    monkeypatch.setattr(hotlist, "hot_list", lambda *a, **k: {
        "x_hot": [], "x_all": 0, "scout": [{**item, "url": "https://used"}, {**item, "url": "https://fresh"}]})
    _past_cards(settings.home, "2026-12-23", "https://used")
    ok, _ = service.cards_morning(settings, day="2026-12-24", push=False, engine="template")
    out = (settings.home / "reel-cards" / "2026-12-24" / "cards.md").read_text()
    assert ok and "https://fresh" in out and "https://used" not in out
