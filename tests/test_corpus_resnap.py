"""Corpus day 1/3/7 re-snapshots and the monthly spend cap (DESIGN › Corpus, Muk 2026-12-18)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import yaml

from wonhee.corpus import pull, store

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def _at(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat(timespec="seconds")


def test_mark_selection_day_1_3_7():
    fs = _at(1.2)
    assert pull.resnap_mark(fs, [fs], NOW) == 1                    # crossed day 1, only the first sighting
    assert pull.resnap_mark(fs, [fs, _at(0.1)], NOW) is None       # already snapshotted after the mark
    assert pull.resnap_mark(_at(0.5), [_at(0.5)], NOW) is None     # not a day old yet
    fs3 = _at(3.5)
    assert pull.resnap_mark(fs3, [fs3, _at(2.4)], NOW) == 3        # day-1 snap exists, day 3 missing
    fs7 = _at(7.1)
    assert pull.resnap_mark(fs7, [fs7, _at(6), _at(4)], NOW) == 7
    assert pull.resnap_mark(_at(9.5), [_at(9.5)], NOW) is None     # past day 7 + grace: given up
    assert pull.resnap_mark(_at(5.5), [_at(5.5)], NOW) is None     # day 3 missed past its grace, day 7 not yet


class FakeApify:
    def __init__(self, items, usd=0.01):
        self.items, self.calls, self.usd = items, [], usd

    def run(self, actor, run_input, *, max_total_charge_usd=None, max_items=None):
        self.calls.append((actor, run_input))
        return self.items, self.usd


def _home(tmp_path, cfg):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "niches.yaml").write_text(yaml.safe_dump({"creators": cfg}))
    c = store.connect(tmp_path)
    return c


def _post(c, code, first_seen):
    c.execute("INSERT INTO post(code, niche, owner, url, first_seen) VALUES (?,?,?,?,?)",
              (code, "creators", "remonbiz", f"https://www.instagram.com/p/{code}/", first_seen))
    c.execute("INSERT INTO snapshot VALUES (?,?,?,?,?,?)", (code, first_seen, 100, 10, 1, None))


def test_resnap_fetches_only_due_posts(tmp_path):
    c = _home(tmp_path, {"accounts": ["remonbiz"], "resnap": [1, 3, 7]})
    now = datetime.now(timezone.utc)
    _post(c, "DUE1", (now - timedelta(days=1.3)).isoformat(timespec="seconds"))
    _post(c, "FRESH", (now - timedelta(hours=3)).isoformat(timespec="seconds"))
    item = {"shortCode": "DUE1", "ownerUsername": "remonbiz", "timestamp": now.isoformat(), "type": "Video",
            "videoPlayCount": 500, "likesCount": 50, "commentsCount": 2}
    fake = FakeApify([item])
    out = pull.resnap(tmp_path, apify=fake, log=lambda s: None)
    assert out["creators"]["due"] == 1
    assert fake.calls[0][1]["directUrls"] == ["https://www.instagram.com/p/DUE1/"]
    assert c.execute("SELECT COUNT(*) FROM snapshot WHERE code='DUE1'").fetchone()[0] == 2
    assert c.execute("SELECT what FROM spend").fetchone()[0] == "apify:creators:resnap"


def test_monthly_cap_skips_the_run(tmp_path, monkeypatch):
    c = _home(tmp_path, {"accounts": ["remonbiz"], "per_account": 10})
    store.add_spend(c, "llm:cards:intern", 0.0, 100)
    store.add_spend(c, "apify:cs-tech:instagram-reel-scraper", 34.99, 10)
    monkeypatch.setattr(pull, "MONTHLY_CAP_USD", 35.0)
    monkeypatch.setattr(pull, "CYCLE_CAP_USD", 1000.0)
    fake = FakeApify([])
    pull.pull(tmp_path, "creators", force=True, apify=fake, log=lambda s: None)
    assert fake.calls == []
    assert c.execute("SELECT note FROM spend WHERE what='apify:creators:skipped'").fetchone()[0].endswith("monthly cap")


def test_cap_counts_only_this_month(tmp_path):
    c = _home(tmp_path, {})
    c.execute("INSERT INTO spend VALUES (?,?,?,?,?)", ("2026-11-30T23:00:00+00:00", "apify:x", 30.0, 1, ""))
    c.execute("INSERT INTO spend VALUES (?,?,?,?,?)", ("2026-12-02T00:00:00+00:00", "llm:cards:intern", 2.0, 1, ""))
    assert pull.month_spent(c, NOW) == 2.0
    assert pull.cap_allows(c, 30.0, cap=35, today=NOW)
    assert not pull.cap_allows(c, 33.5, cap=35, today=NOW)


def test_run_budget_stops_the_niche(tmp_path, monkeypatch):
    c = _home(tmp_path, {"accounts": [f"a{i}" for i in range(10)], "per_account": 20, "run_budget_usd": 0.3})
    monkeypatch.setattr(pull, "CYCLE_CAP_USD", 1000.0)
    fake = FakeApify([], usd=0.2)
    pull.pull(tmp_path, "creators", force=True, apify=fake, log=lambda s: None)
    assert len(fake.calls) == 1          # spent 0.2 + next est 0.23 would pass 0.3
    assert "run budget" in c.execute("SELECT note FROM spend WHERE what LIKE '%skipped'").fetchone()[0]


def _spend(c, what, hours_ago, note=""):
    at = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
    c.execute("INSERT INTO spend VALUES (?,?,?,?,?)", (at, f"apify:{what}", 0.0, 0, note))


def test_due_clock_ignores_resnaps_and_skips(tmp_path):
    c, cfg = _home(tmp_path, {}), {"every_hours": 72}
    assert pull.due(c, "creators", cfg)                                 # never pulled
    _spend(c, "creators:instagram-reel-scraper", 100)
    _spend(c, "creators:resnap", 1)
    _spend(c, "creators:skipped", 1, "acct:a budget")
    _spend(c, "creators:error", 1, "resnap:d1: boom")
    _spend(c, "cs-tech:instagram-reel-scraper", 1)
    assert pull.due(c, "creators", cfg)
    _spend(c, "creators:instagram-scraper", 71)
    assert not pull.due(c, "creators", cfg)


def test_due_backs_off_after_a_failed_pull(tmp_path):
    c, cfg = _home(tmp_path, {}), {"every_hours": 72}
    _spend(c, "creators:instagram-reel-scraper", 100)
    _spend(c, "creators:error", 23, "acct:a: boom")
    assert not pull.due(c, "creators", cfg)
    c.execute("DELETE FROM spend WHERE what LIKE '%:error'")
    _spend(c, "creators:error", 25, "acct:a: boom")
    assert pull.due(c, "creators", cfg)
