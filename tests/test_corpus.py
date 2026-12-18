"""The niche corpus: queue + counter, pull ingest, extraction validation, median ranking rules, priors, page."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from wonhee.corpus import extract, page, pull, rank, store, worker
from wonhee.corpus.schema import Anatomy, norm_format


def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat(timespec="seconds")


def _item(code, owner, plays, days_ago, kind="Video"):
    return {"shortCode": code, "ownerUsername": owner, "ownerId": owner, "timestamp": _iso(days_ago),
            "caption": "comment CONTENT", "type": kind, "videoUrl": f"https://scontent.cdninstagram.com/{code}.mp4",
            "videoPlayCount": plays, "likesCount": plays // 10, "commentsCount": 3, "videoDuration": 20.0}


class FakeApify:
    def __init__(self, items):
        self.items, self.calls = items, []

    def run(self, actor, run_input, *, max_total_charge_usd=None, max_items=None):
        self.calls.append((actor, run_input, max_total_charge_usd))
        return self.items, len(self.items) / 1000 * 2.3


def _anat(fmt="pov-skit", conf="high"):
    return Anatomy(format=fmt, hook_text="POV: your PR got merged", hook_source="on_screen", hook_type="pov",
                   method="acted reaction", beats=[{"t_s": 0, "role": "hook", "text": "pov caption"}],
                   caption_pattern="one_liner", speech="none", on_screen_text="low", topic="code review",
                   confidence=conf)


def _seed(home, rows):
    c = store.connect(home)
    (store.root(home) / "niches.yaml").write_text("cs:\n  accounts: [a]\n")
    items = [_item(code, owner, plays, age) for code, owner, plays, age, _ in rows]
    pull.pull(home, force=True, apify=FakeApify(items), log=lambda s: None)
    for code, _, _, _, fmt in rows:
        if fmt:
            a = _anat(fmt)
            c.execute("INSERT INTO anatomy VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (code, a.model_dump_json(), a.format, a.hook_type, "fake", 1.0, 10, 5, 1, store.now()))
    return c


def test_queue_claim_finish_counts_hours(tmp_path):
    c = store.connect(tmp_path)
    assert store.enqueue(c, "prep", "A")
    assert not store.enqueue(c, "prep", "A")          # no duplicates
    r = store.claim(c, "prep", "w1")
    store.finish(c, r["id"], 3600, True, "ok")
    cnt = store.counter(c)
    assert cnt["agent_hours"] == 1.0 and cnt["queue_depth"] == 0


def test_failed_rows_retry_then_stop(tmp_path):
    c = store.connect(tmp_path)
    store.enqueue(c, "extract", "A")
    for _ in range(store.MAX_ATTEMPTS):
        r = store.claim(c, "extract", "w")
        store.finish(c, r["id"], 1, False, "boom")
    assert store.claim(c, "extract", "w") is None
    assert c.execute("SELECT state FROM work").fetchone()[0] == "failed"


def test_pull_ingests_snapshots_and_queues_prep(tmp_path):
    c = _seed(tmp_path, [("A1", "a", 1000, 10, None), ("A2", "a", 50, 10, None)])
    assert c.execute("SELECT COUNT(*) FROM post").fetchone()[0] == 2
    assert c.execute("SELECT COUNT(*) FROM work WHERE kind='prep' AND state='queued'").fetchone()[0] == 2
    assert c.execute("SELECT COUNT(*) FROM spend WHERE what LIKE 'apify:cs:%'").fetchone()[0] == 1


def test_pull_respects_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(pull, "CYCLE_CAP_USD", 0.01)
    store.connect(tmp_path)
    (store.root(tmp_path) / "niches.yaml").write_text("cs:\n  accounts: [a]\n  per_account: 30\n")
    fa = FakeApify([])
    pull.pull(tmp_path, force=True, apify=fa, log=lambda s: None)
    assert fa.calls == []


def test_medians_need_n_and_age(tmp_path):
    rows = [(f"P{i}", "a" if i % 2 else "b", 100 * (i + 1), 10, "pov-skit") for i in range(6)]
    rows += [("T1", "a", 10_000_000, 1, "pov-skit")]                 # too young: out of the median
    rows += [(f"L{i}", "b", 999_999, 10, "listicle") for i in range(3)]  # n=3: listed, never ranked
    c = _seed(tmp_path, rows)
    fm = {f["format"]: f for f in rank.formats(c)}
    assert fm["pov-skit"]["n"] == 6 and fm["pov-skit"]["ranked"]
    assert fm["pov-skit"]["median_plays"] == 350
    assert not fm["listicle"]["ranked"]
    assert rank.formats(c)[0]["format"] == "pov-skit"                # unranked sorts after ranked


def test_outlier_is_vs_creator_median(tmp_path):
    c = _seed(tmp_path, [("A1", "a", 100, 10, "x"), ("A2", "a", 100, 10, "x"), ("A3", "a", 1000, 10, "x")])
    r = {x["code"]: x for x in rank.rows(c)}
    assert r["A3"]["outlier"] == 10.0


def test_promote_new_format(tmp_path):
    c = _seed(tmp_path, [(f"N{i}", "a", 100, 10, "new: desk tour") for i in range(3)])
    assert rank.promote(c) == ["desk-tour"]
    assert c.execute("SELECT COUNT(*) FROM anatomy WHERE format='desk-tour'").fetchone()[0] == 3


def test_priors_and_prior_for(tmp_path):
    c = _seed(tmp_path, [(f"P{i}", "a", 100, 2 + i, "pov-skit") for i in range(8)])
    rank.priors(tmp_path, c)
    p = rank.prior_for(tmp_path, "pov-skit", "cs")
    assert p["n"] == 7 and p["fresh_evidence"]["format_status"] in ("alive", "cooling")
    assert rank.prior_for(tmp_path, "nope")["n"] == 0


def test_norm_format():
    assert norm_format(" New: Desk_Tour ") == "new:desk-tour"
    assert norm_format("POV Skit") == "pov-skit"


def test_extract_validates_and_retries(tmp_path):
    c = _seed(tmp_path, [("A1", "a", 100, 10, None)])
    c.execute("INSERT INTO prep VALUES ('A1', '', 20, '[]', '[0.0] hello', 'en', 1, ?)", (store.now(),))
    replies = iter(["<think>x</think>{\"bad\": 1}", "```json\n" + _anat().model_dump_json() + "\n```"])

    def handler(req):
        body = json.loads(req.content)
        assert "plays" not in json.dumps(body["messages"][1]).lower().replace("displays", "")
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 50}})
    note = extract.extract(tmp_path, c, "A1", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert "pov-skit" in note
    assert c.execute("SELECT tokens_in FROM anatomy WHERE code='A1'").fetchone()[0] == 200


def test_quiet_window():
    tz = worker.TZ
    assert worker.quiet_now("03:20-06:45", datetime(2026, 12, 16, 4, 0, tzinfo=tz))
    assert not worker.quiet_now("03:20-06:45", datetime(2026, 12, 16, 12, 0, tzinfo=tz))
    assert worker.quiet_now("23:00-02:00", datetime(2026, 12, 16, 1, 0, tzinfo=tz))


def test_filler_queues_unextracted(tmp_path):
    c = _seed(tmp_path, [("A1", "a", 100, 10, None)])
    c.execute("INSERT INTO prep VALUES ('A1', '', 20, '[]', '', 'en', 1, ?)", (store.now(),))
    assert worker.filler(c, "extract") == 1


def test_page_builds(tmp_path):
    _seed(tmp_path, [(f"P{i}", "a", 100 * (i + 1), 10, "pov-skit") for i in range(6)])
    p = page.build(tmp_path)
    html = p.read_text()
    assert "agent-hours" in html and "queue depth" in html and '"pov-skit"' in html
    assert (store.root(tmp_path) / "counter.json").exists()


@pytest.mark.parametrize("day,expect", [(16, "2026-12-15"), (3, "2026-11-15")])
def test_cycle_start(day, expect):
    assert pull.cycle_start(datetime(2026, 12, day, tzinfo=timezone.utc)).startswith(expect)


def test_levers_table(tmp_path):
    c = _seed(tmp_path, [(f"P{i}", "a", 100 * (i + 1), 10, "pov-skit") for i in range(6)])
    for i in range(6):
        a = json.loads(c.execute("SELECT json FROM anatomy WHERE code=?", (f"P{i}",)).fetchone()[0])
        a.update(lever="fear", fear="AI takes junior jobs")
        c.execute("UPDATE anatomy SET json=? WHERE code=?", (json.dumps(a), f"P{i}"))
    lv = rank.levers(c)
    assert lv[0]["lever"] == "fear" and lv[0]["n"] == 6 and lv[0]["top_fears"][0] == ("AI takes junior jobs", 6)
    assert "emotional lever" in page.build(tmp_path).read_text()


def test_pull_feed_posts_when_asked(tmp_path):
    store.connect(tmp_path)
    (store.root(tmp_path) / "niches.yaml").write_text("cs:\n  accounts: [a, b]\n  posts_per_account: 4\n")
    item = _item("C1", "a", 0, 10, kind="Sidecar")
    item["childPosts"] = [{"type": "Image", "displayUrl": "https://scontent.cdninstagram.com/1.jpg"}]
    fa = FakeApify([item])
    pull.pull(tmp_path, force=True, apify=fa, log=lambda s: None)
    actors = [a for a, _, _ in fa.calls]
    assert "apify/instagram-scraper" in actors
    c = store.connect(tmp_path)
    assert c.execute("SELECT post_type FROM post WHERE code='C1'").fetchone()[0] == "Sidecar"


def test_photo_posts_rank_on_likes_separately(tmp_path):
    c = _seed(tmp_path, [(f"P{i}", "a", 100, 10, "explainer") for i in range(5)])
    store.connect(tmp_path)
    items = [_item(f"S{i}", "b", 0, 10, kind="Sidecar") | {"likesCount": 50 + i} for i in range(5)]
    pull.pull(tmp_path, force=True, apify=FakeApify(items), log=lambda s: None)
    for i in range(5):
        a = _anat("carousel-slides")
        c.execute("INSERT INTO anatomy VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (f"S{i}", a.model_dump_json(), a.format, a.hook_type, "fake", 1.0, 10, 5, 2, store.now()))
    reel = {f["format"]: f for f in rank.formats(c)}
    photo = {f["format"]: f for f in rank.formats(c, kind="photo")}
    assert "carousel-slides" not in reel and photo["carousel-slides"]["median_plays"] == 52
    assert "median likes" in page.build(tmp_path).read_text()


def test_extract_lane_obeys_the_intern_governor(tmp_path):
    """Filler must let the intern unload when its RAM is wanted (2026-12-17); no or stale governor state = run."""
    import json as _json
    import time as _time

    from wonhee.corpus import worker as w
    p = tmp_path / "gov.json"
    assert w.intern_filler_ok(p)[0] is True                         # no governor installed
    p.write_text(_json.dumps({"ts": _time.time(), "filler_ok": False, "reason": "pressure"}))
    assert w.intern_filler_ok(p) == (False, "pressure")
    p.write_text(_json.dumps({"ts": _time.time() - 3600, "filler_ok": False}))
    assert w.intern_filler_ok(p)[0] is True                         # stale: the governor is not running


def test_low_confidence_redo_only_when_another_model_made_it(tmp_path):
    """Same model + same schema gives the same low answer; redoing it forever kept the intern loaded 24/7."""
    from wonhee.corpus import extract as ex
    from wonhee.corpus.schema import SCHEMA_V
    c = _seed(tmp_path, [("L1", "a", 100, 10, None)])
    c.execute("INSERT INTO prep VALUES ('L1', '', 20, '[]', '', 'en', 1, ?)", (store.now(),))
    low = json.dumps({"confidence": "low"}, separators=(",", ":"))
    c.execute("INSERT OR REPLACE INTO anatomy (code, json, model, schema_v, created) VALUES ('L1', ?, ?, ?, ?)",
              (low, ex.MODEL, SCHEMA_V, store.now()))
    assert worker.filler(c, "extract") == 0
    c.execute("UPDATE anatomy SET model='older-model' WHERE code='L1'")
    assert worker.filler(c, "extract") == 1


def test_extract_lane_resumes_after_a_governor_wait(tmp_path, monkeypatch):
    """Regression (12-18): the wait log reused the lane variable, so after one wait the lane claimed nothing."""
    import wonhee.corpus.worker as w
    answers = iter([(False, "cooling down 600 s"), (True, ""), (True, "")])
    monkeypatch.setattr(w, "intern_filler_ok", lambda: next(answers))
    monkeypatch.setattr(w, "quiet_now", lambda: False)
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    kinds = []
    monkeypatch.setattr(w, "step", lambda home, c, kind, worker, log: kinds.append(kind) or True)
    assert w.run(tmp_path, "extract", forever=True, limit=2, log=lambda m: None) == 2
    assert kinds == ["extract", "extract"]
