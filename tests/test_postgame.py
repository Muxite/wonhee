"""postgame: snapshot validation, derived rates, PGA section writing (idempotent), registry row, CLI."""
import json

import pytest

from wonhee import postgame as pg
from wonhee.cli import main

BASE = {"slug": "2026-11-10-demo-post", "posted": "2026-11-10", "taken": "2026-11-16 18:08", "clip_seconds": 10,
        "summary": {"views": 1000, "viewers": 500, "avg_watch_s": 6, "follows": 2},
        "interactions": {"likes": 50, "comments": 5, "shares": 20},
        "actions": {"profile_visits": 40}}

PGA = "# PGA: demo\n\n## 1. What we expected\nx\n\n## 2. Result (owner-reported)\n\n### Earlier\nold\n\n## 3. Why\n"
REG = "| content | posted | what | plays | analysis | PGA |\n|---|---|---|---|---|---|\n" \
      "| 1 | 2026-11-10 | demo | 10 views | none | draft: [PGA](2026-11-10-demo-post.md) |\n"


def snap(**over):
    d = json.loads(json.dumps(BASE)); d.update(over)
    return pg.Snapshot.model_validate(d)


def test_rejects_unknown_keys_and_bad_slug():
    with pytest.raises(Exception):
        snap(extra_key=1)
    with pytest.raises(Exception):
        snap(slug="Not A Slug")


def test_unknown_is_not_recorded_never_zero():
    s = snap()
    md = pg.render(s)
    assert "| reposts | not recorded |" in md and "| saves | not recorded |" in md
    assert "bio link taps | not recorded" in md
    assert pg.derived(s)["saves_per_view"] is None


def test_derived_rates():
    d = pg.derived(snap())
    assert d["views_per_viewer"] == "2.00" and d["likes_per_view"] == "5.00%"
    assert d["follows_per_viewer"] == "0.4000%" and d["follows_per_profile_visit"] == "5.00%"
    assert d["shares_per_comment"] == "4" and d["watch_vs_clip"] == "0.60"


def test_delta_against_previous():
    prev = snap(taken="2026-11-12 12:55", summary={"views": 800, "viewers": 400})
    md = pg.render(snap(), prev)
    assert "+200 (+25.0%)" in md and "change since 2026-11-12" in md


def test_write_pga_inserts_then_replaces_same_date(tmp_path):
    f = tmp_path / "p.md"; f.write_text(PGA)
    s = snap()
    assert pg.write_pga(f, pg.render(s), s) == "inserted"
    first = f.read_text()
    assert first.index("Snapshot 2026-11-16") < first.index("### Earlier") and "old" in first
    s2 = snap(summary={"views": 1100, "viewers": 500})
    assert pg.write_pga(f, pg.render(s2), s2) == "replaced"
    out = f.read_text()
    assert out.count("Snapshot 2026-11-16") == 1 and "1,100" in out and "### Earlier\nold" in out and "## 3. Why" in out


def test_registry_row(tmp_path):
    r = tmp_path / "REGISTRY.md"; r.write_text(REG)
    assert pg.update_registry(r, snap())
    assert "1,000 views / 50 likes, 2 follows (insights, day 6)" in r.read_text()
    assert not pg.update_registry(r, snap(slug="2026-11-10-other"))


def test_add_end_to_end_and_deltas(tmp_path):
    pga_dir, snaps = tmp_path / "pga", tmp_path / "snaps"; pga_dir.mkdir()
    (pga_dir / "2026-11-10-demo-post.md").write_text(PGA); (pga_dir / "REGISTRY.md").write_text(REG)
    a = tmp_path / "a.json"; a.write_text(json.dumps({**BASE, "taken": "2026-11-12 12:00", "summary": {"views": 800}}))
    b = tmp_path / "b.json"; b.write_text(json.dumps(BASE))
    pg.add(a, pga_dir=pga_dir, snap_dir=snaps)
    out = pg.add(b, pga_dir=pga_dir, snap_dir=snaps)
    assert "previous snapshot: 2026-11-12 12:00" in out and "registry row updated" in out and "PGA §3" in out
    assert "+200 (+25.0%)" in (pga_dir / "2026-11-10-demo-post.md").read_text()


def test_add_accepts_json_text_and_needs_a_pga(tmp_path):
    with pytest.raises(FileNotFoundError):
        pg.add(json.dumps(BASE), pga_dir=tmp_path, snap_dir=tmp_path / "s")
    assert "Snapshot 2026-11-16" in pg.add(json.dumps(BASE), write=False)


def test_cli_dry_run_and_schema(settings, capsys, tmp_path):
    f = tmp_path / "s.json"; f.write_text(json.dumps(BASE))
    assert main(["postgame", "add", str(f), "--dry-run"]) == 0
    assert "Snapshot 2026-11-16" in capsys.readouterr().out
    assert main(["postgame", "schema"]) == 0
    json.loads(capsys.readouterr().out)
    f.write_text("{\"slug\": 1}")
    assert main(["postgame", "add", str(f), "--dry-run"]) == 2
    assert "invalid snapshot" in capsys.readouterr().err


def test_schema_example_is_valid():
    pg.Snapshot.model_validate(pg.SCHEMA_EXAMPLE)


READING = {"clip_seconds": 19, "header_counts": {"likes": 193, "comments": 3, "reposts": 6, "shares": 76, "saves": 6},
           "summary": {"views": 4439, "viewers": 3472, "avg_watch_s": 6, "follows": 3},
           "interactions": {"likes": 193, "comments": 3, "reposts": 6, "shares": 76, "saves": 6},
           "actions": {"profile_visits": 22, "follows": 3},
           "rates": {"skip": {"pct": 48.3, "label": "typical"}, "share": {"pct": 2.1, "label": "higher"}},
           "sources": {"Reels tab": 65.2, "Feed": 22.2},
           "audience": {"followers_pct": 7.4, "non_followers_pct": 92.6, "age": {"13-17": 4.9, "18-24": 60.1}},
           "retention": [[0, 100], [4, 51], [19, 5]], "likes_curve": [[0, 2.5], [0.9, 29.5], [19, 1]]}


def test_typical_label_and_partial_age_list_are_fine():
    r = pg.Reading.model_validate(READING)
    assert r.rates["skip"].label == "typical" and pg.check(r) == []


@pytest.mark.parametrize("edit,needle", [
    (lambda d: d["summary"].update(viewers=9999), "more than views"),
    (lambda d: d["audience"].update(non_followers_pct=50), "is not 100%"),
    (lambda d: d["interactions"].update(shares=99), "shares: 99 on the Engagement tab but 76"),
    (lambda d: d["sources"].update(Explore=40), "sources add up"),
    (lambda d: d.update(retention=[[0, 40], [4, 30]]), "should start near 100%"),
    (lambda d: d.update(likes_curve=[[5, 3], [1, 9]]), "not in order"),
])
def test_check_catches_misreads(edit, needle):
    d = json.loads(json.dumps(READING)); edit(d)
    assert any(needle in w for w in pg.check(pg.Reading.model_validate(d)))


def test_check_tolerates_abbreviated_header_counts():
    d = json.loads(json.dumps(READING)); d["interactions"]["likes"] = 80886; d["header_counts"]["likes"] = 80800
    assert pg.check(pg.Reading.model_validate(d)) == []


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Point the module's PGA and snapshot directories at a temp dir so nothing touches the real docs/ or data/."""
    pga_dir, snaps = tmp_path / "pga", tmp_path / "snaps"; pga_dir.mkdir()
    (pga_dir / "2026-11-11-weekend.md").write_text(PGA)
    (pga_dir / "REGISTRY.md").write_text(REG.replace("2026-11-10-demo-post", "2026-11-11-weekend"))
    monkeypatch.setattr(pg, "PGA_DIR", pga_dir); monkeypatch.setattr(pg, "SNAP_DIR", snaps)
    return pga_dir, snaps


@pytest.fixture
def shot(tmp_path):
    import cv2, numpy as np
    p = tmp_path / "s.png"; cv2.imwrite(str(p), np.full((40, 30, 3), 90, np.uint8))
    return p


def test_ingest_reads_checks_and_writes(conn, settings, fake_llm, home, shot):
    from wonhee import service
    pga_dir, snaps = home
    fake_llm.queue(PostgameReading=[READING])
    out = service.postgame_ingest(conn, settings, [str(shot)], "2026-11-11-weekend", "2026-11-11", "2026-11-16 18:13")
    assert "read 1 screenshots" in out and "inserted the day-5 snapshot" in out
    assert "docs/taste/TRAITS.md" in out and "No shares: closer (26)" in out  # prompts for section 3, never writes it
    text = (pga_dir / "2026-11-11-weekend.md").read_text()
    assert "Traits" not in text
    assert "| views | 4,439 |" in text and "skip **48.3%** (typical)" in text
    assert (snaps / "inbox" / "2026-11-11-weekend-2026-11-16.json").exists()
    assert (snaps / "2026-11-11-weekend" / "2026-11-16.json").exists()
    assert "4,439 views" in (pga_dir / "REGISTRY.md").read_text()
    call = fake_llm.calls()[0]
    assert len(call["images"]) == 1 and call["images"][0].endswith(".jpg") and call["response_format"]["json_schema"]["name"] == "PostgameReading"


def test_ingest_same_screenshots_are_cached(conn, settings, fake_llm, home, shot):
    from wonhee import service
    fake_llm.queue(PostgameReading=[READING])
    service.postgame_ingest(conn, settings, [str(shot)], "2026-11-11-weekend", "2026-11-11", "2026-11-16")
    service.postgame_ingest(conn, settings, [str(shot)], "2026-11-11-weekend", "2026-11-11", "2026-11-16")   # no second reply queued
    assert len(fake_llm.calls()) == 1


def test_ingest_refuses_to_write_a_contradictory_reading(conn, settings, fake_llm, home, shot):
    from wonhee import service
    pga_dir, snaps = home
    bad = json.loads(json.dumps(READING)); bad["summary"]["viewers"] = 99999
    fake_llm.queue(PostgameReading=[bad])
    out = service.postgame_ingest(conn, settings, [str(shot)], "2026-11-11-weekend", "2026-11-11", "2026-11-16")
    assert "WARNING: viewers" in out and "Nothing written" in out
    assert "Snapshot" not in (pga_dir / "2026-11-11-weekend.md").read_text()
    assert (snaps / "inbox" / "2026-11-11-weekend-2026-11-16.json").exists()   # kept, so it can be fixed and re-added


def test_ingest_missing_screenshot_and_model_failure(conn, settings, fake_llm, home, shot, tmp_path):
    from wonhee import service
    with pytest.raises(FileNotFoundError):
        service.postgame_ingest(conn, settings, [str(tmp_path / "nope.png")], "2026-11-11-weekend", "2026-11-11")
    fake_llm.queue(PostgameReading=["Error: provider down"])
    with pytest.raises(ValueError, match="reading the screenshots failed"):
        service.postgame_ingest(conn, settings, [str(shot)], "2026-11-11-weekend", "2026-11-11", "2026-11-17")


def test_schema_example_is_valid():
    pg.Snapshot.model_validate(pg.SCHEMA_EXAMPLE)


def test_commit_logs_a_postgame_trial(tmp_path, trial_log):
    """design: Trial ledger hooks (wonhee-postgame): plays over the median of the other posts, baseline 1.0, hold."""
    pga_dir, snaps = tmp_path / "pga", tmp_path / "snaps"; pga_dir.mkdir()
    for slug, views in (("2026-11-01-a", 400), ("2026-11-02-b", 600), ("2026-11-03-c", 500)):
        pg.save(snap(slug=slug, summary={"views": views}), snaps)
    (pga_dir / "2026-11-10-demo-post.md").write_text(PGA); (pga_dir / "REGISTRY.md").write_text(REG)
    pg.add(json.dumps(BASE), pga_dir=pga_dir, snap_dir=snaps)
    [row] = trial_log()
    assert row["loop"] == "wonhee-postgame" and row["decision"] == "hold" and row["metric"] == "plays_vs_own_median"
    assert row["value"] == "2.0" and row["baseline"] == "1.0" and row["n"] == "3"
    assert "500" in row["note"] and row["evidence"] == str(pga_dir / "2026-11-10-demo-post.md") and row["ref"]


def test_postgame_hook_never_fails_the_command(tmp_path, trial_log, capsys):
    """A bad snapshot of another post breaks the median, not the write (design: Trial ledger hooks)."""
    pga_dir, snaps = tmp_path / "pga", tmp_path / "snaps"; pga_dir.mkdir()
    (snaps / "2026-11-01-a").mkdir(parents=True); (snaps / "2026-11-01-a" / "2026-11-02.json").write_text("{bad")
    (pga_dir / "2026-11-10-demo-post.md").write_text(PGA); (pga_dir / "REGISTRY.md").write_text(REG)
    out = pg.add(json.dumps(BASE), pga_dir=pga_dir, snap_dir=snaps)
    assert "registry row updated" in out and "trial not logged" in capsys.readouterr().err and trial_log() == []


def test_first_post_logs_without_a_value(tmp_path, trial_log):
    pga_dir = tmp_path / "pga"; pga_dir.mkdir()
    (pga_dir / "2026-11-10-demo-post.md").write_text(PGA); (pga_dir / "REGISTRY.md").write_text(REG)
    pg.add(json.dumps(BASE), pga_dir=pga_dir, snap_dir=tmp_path / "snaps")
    [row] = trial_log()
    assert row["n"] == "0" and "value" not in row and "baseline" not in row and row["decision"] == "hold"
