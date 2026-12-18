"""ready: the daily ready-to-post pack (design: DESIGN.md Stage 6 "Ready pack"). Fixtures only, no network, no Drive."""
import csv
import json
from datetime import date, datetime, timezone

import pytest

from wonhee import postgame as pg
from wonhee import ready as rd
from wonhee import service

NOW = datetime(2026, 12, 18, 8, 0, tzinfo=timezone.utc)   # 03:00 ET: today's 10 AM slot is still open


def _touch(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture
def world(tmp_path):
    content = tmp_path / "drive" / "content"
    reel = content / "codesweat" / "bench" / "outputs"
    for v in ("v2", "v9", "v10"):                     # v10 is newest, not v9 (natural order)
        _touch(reel / v / "blank.mp4"); _touch(reel / v / "preview.mp4")
    _touch(reel / "v10-preview-fix" / "preview.mp4")  # a preview fix replaces the version's preview
    deck = content / "board" / "chaos" / "outputs" / "v2"
    for n in (1, 2, 10):
        _touch(deck / f"deck-{n}.png")
    projects = tmp_path / "home" / "projects"
    _touch(projects / "2026-12-05-bench" / "STATUS.md",
           b"# bench\n\n## v10 current\nCaption (Muk types it in IG): `benchmarking until no gain` / `is left`\n"
           b"Caption (old): `older caption`\n")
    _touch(projects / "2026-12-12-stray" / "STATUS.md", b"# stray\n**Current version: v3, final**\n")
    _touch(projects / "2026-12-13-notapost" / "STATUS.md", b"# x\nfinal render. Not a post; Muk publishes.\n")
    cat = rd.Catalog.model_validate({"items": [
        {"id": "bench", "title": "Bench reel", "drive": "codesweat/bench", "project": "2026-12-05-bench", "rank": 2},
        {"id": "chaos", "title": "Chaos carousel", "format": "carousel", "bucket": "carousel",
         "drive": "board/chaos", "caption": "27 clips, 1 reel", "caption_source": "drafted", "stale_after": "2026-12-25",
         "why": "making-of the christmas reel"},
        {"id": "osi", "title": "OSI layer v13", "drive": "codesweat/osi", "status": "posted", "posted": "2026-12-07"},
        {"id": "xmas", "title": "wakeup christmas v21", "drive": "wakeup-christmas", "status": "reported_posted",
         "posted": "2026-12-18", "note": "unconfirmed by Muk"},
        {"id": "gone", "title": "No files", "drive": "nowhere"},
    ]})
    return {"content": content, "projects": projects, "cat": cat, "pred": tmp_path / "home" / "audience" / "p.csv"}


def _build(w, **kw):
    return rd.build(w["cat"], content=w["content"], projects=w["projects"], predictions=w["pred"], now=NOW, **kw)


def test_latest_version_is_numeric_and_preview_fix_wins(world):
    f = rd.resolve_files(world["content"], world["cat"].items[0])
    assert f["version"] == "v10"
    assert f["blank"] == "content/codesweat/bench/outputs/v10/blank.mp4"
    assert f["preview"] == "content/codesweat/bench/outputs/v10-preview-fix/preview.mp4"
    deck = rd.resolve_files(world["content"], world["cat"].items[1])["slides"]
    assert [s.rsplit("/", 1)[1] for s in deck] == ["deck-1.png", "deck-2.png", "deck-10.png"]


def test_caption_from_status_first_line_joined():
    assert rd.caption_from_status("x\nCaption (IG): `a b` / `c`\nCaption: `old`") == "a b c"
    assert rd.caption_from_status("no caption here") is None


def test_ready_listing_slots_and_exclusions(world):
    pack = _build(world)
    slotted = [i for i in pack["items"] if "slot" in i]
    # most time-sensitive first, one a day from today 10 AM ET
    assert [i["id"] for i in slotted] == ["chaos", "bench"]
    assert slotted[0]["slot"]["local"] == "2026-12-18 10:00 ET" and slotted[1]["slot"]["local"] == "2026-12-19 10:00 ET"
    assert "stale after 2026-12-25" in slotted[0]["why_this_slot"]
    assert slotted[1]["caption"] == "benchmarking until no gain is left" and "STATUS.md" in slotted[1]["caption_source"]
    assert slotted[1]["hashtags"] == rd.HASHTAGS
    assert [i["id"] for i in pack["items"] if "skipped" in i] == ["gone"]
    statuses = {o["id"]: o["status"] for o in pack["not_slotted"]}
    assert statuses == {"osi": "posted", "xmas": "reported_posted"}
    assert pack["unlisted"] == ["2026-12-12-stray"]     # "not a post" projects are not flagged
    md = rd.readme(pack)
    assert "reported posted 2026-12-18" in md
    assert "Nothing here is posted by an agent" in md


def test_after_ten_et_the_first_slot_is_tomorrow():
    assert rd.first_slot_day(datetime(2026, 12, 18, 16, 0, tzinfo=timezone.utc)) == date(2026, 12, 19)


def test_prediction_written_once_and_honest_about_n(world):
    _build(world)
    rows = list(csv.DictReader(world["pred"].open()))
    assert {r["item"] for r in rows} == {"chaos", "bench"}
    bench = next(r for r in rows if r["item"] == "bench")
    assert bench["basis_n"] == "5" and "n=5" in bench["note"]
    assert int(bench["views_low"]) <= int(bench["views_point"]) <= int(bench["views_high"])
    chaos = next(r for r in rows if r["item"] == "chaos")
    assert "under 5" in chaos["note"] and "borrowed" in chaos["note"]
    assert chaos["actual_views"] == ""                    # unknown is empty, never 0
    _build(world)                                         # a second pack reuses the prediction
    assert len(list(csv.DictReader(world["pred"].open()))) == 2
    _build(world, repredict=True)
    assert len(list(csv.DictReader(world["pred"].open()))) == 4


def test_score_round_trip(world):
    _build(world)
    snap = pg.Snapshot.model_validate({"slug": "2026-12-19-bench", "posted": "2026-12-19", "taken": "2026-12-25 10:00",
                                       "summary": {"views": 5000}, "actions": {"follows": 2}})
    row = rd.score(world["pred"], "bench", snap, now=NOW)
    assert row["actual_views"] == 5000 and row["actual_follows_per_1k"] == 0.4
    back = next(r for r in csv.DictReader(world["pred"].open()) if r["item"] == "bench")
    assert back["actual_views"] == "5000" and back["views_in_range"] == "True" and back["snapshot"].endswith("(day 6)")
    other = next(r for r in csv.DictReader(world["pred"].open()) if r["item"] == "chaos")
    assert other["scored_at"] == ""
    with pytest.raises(ValueError):
        rd.score(world["pred"], "nope", snap)


def test_score_unknown_follows_stay_empty(world):
    _build(world)
    snap = pg.Snapshot.model_validate({"slug": "2026-12-18-chaos", "posted": "2026-12-18", "taken": "2026-12-20",
                                       "summary": {"views": 100}})
    row = rd.score(world["pred"], "chaos", snap)
    assert row["actual_follows"] is None and row["actual_follows_per_1k"] is None and row["views_in_range"] is False


def test_service_writes_pack_and_pushes_only_through_the_pusher(world, settings, monkeypatch):
    aud = settings.home / "audience"
    aud.mkdir(parents=True, exist_ok=True)
    (aud / "ready-catalog.json").write_text(world["cat"].model_dump_json())
    monkeypatch.setattr(settings, "drive_content", world["content"])
    calls = []
    text = service.ready(settings, now=NOW, pusher=lambda s, local, dest, now: calls.append(dest) or f"drive: {dest}")
    assert calls == ["ready-to-post/2026-12-18"] and "drive: ready-to-post/2026-12-18" in text
    pack = json.loads((aud / "ready" / "2026-12-18" / "index.json").read_text())
    assert [i["id"] for i in pack["items"] if "slot" in i] == ["chaos", "bench"]
    assert (aud / "ready" / "2026-12-18" / "README.md").is_file()
    out = service.ready_posted(settings, "chaos", "2026-12-18")
    assert "posted" in out and rd.load_catalog(aud / "ready-catalog.json").items[1].status == "posted"


def test_predict_buckets():
    m = rd.predict("meme_reel")
    assert m["basis_n"] == 5 and m["follows_per_1k_point"] > 0       # pooled, not a median of zeros
    c = rd.predict("carousel")
    assert c["basis_n"] == 1 and c["views_low"] < c["views_point"] < c["views_high"] and "x0.5-x2" in c["note"]
    assert c["follows_per_1k_point"] == rd.MEME_FOLLOWS_PER_1K and "borrowed" in c["note"]
    assert rd.predict("photo")["basis_n"] == 4
