"""The b-roll index (wonhee/analyze/footage.py, `wonhee shots scan|describe|find|publish`)."""
import json
import shutil

import pytest

from wonhee import service
from wonhee.analyze import footage as fs

A, B, C = "a" * 32, "b" * 32, "c" * 32


def listed(path, md5, size=10):
    return {"Path": path, "ID": f"id-{path}", "Size": size, "Hashes": {"md5": md5} if md5 else {}}


def desc(summary, tags, theme="commute", privacy="clear", moments=(), **kw):
    return {"summary": summary, "theme": theme, "tags": list(tags), "privacy": privacy, "moments": list(moments), **kw}


def index_with(*descs):
    ix = fs.merge_listing(None, [listed(f"day/{i}.mp4", k) for i, k in zip(range(len(descs)), (A, B, C))])
    for r, d in zip(ix["clips"].values(), descs):
        r.update(duration=20.0, w=1080, h=1920, fps=30.0, desc=d)
    return ix


def test_listing_keeps_descriptions_through_moves_and_collapses_copies():
    ix = fs.merge_listing(None, [listed("day/x.mp4", A), listed("day/y.mp4", B)])
    ix["clips"][A]["desc"] = desc("train", ["train"])
    ix = fs.merge_listing(ix, [listed("new home/z.mp4", A), listed("day/x copy.mp4", A)])
    assert ix["clips"][A]["desc"]["summary"] == "train"
    assert [f["path"] for f in ix["clips"][A]["files"]] == ["day/x copy.mp4", "new home/z.mp4"]
    assert ix["clips"][B]["gone"]  # deleted on Drive: kept, marked
    assert "gone" not in fs.merge_listing(ix, [listed("day/y.mp4", B)])["clips"][B]


def test_listing_skips_renders_and_unfinished_uploads_and_says_why():
    ix = fs.merge_listing(None, [listed("day/outputs/v1/cut.mp4", A), listed("ref/x.mp4", B), listed("day/up.mp4", None),
                                 listed("day/photo.jpg", C)])
    assert ix["clips"] == {}
    assert {s["path"]: s["why"] for s in ix["skipped"]} == {
        "day/outputs/v1/cut.mp4": "our render", "ref/x.mp4": "someone else's reel", "day/up.mp4": "still uploading"}


def test_peaks_need_a_real_jump_and_keep_their_distance():
    assert fs.peaks([0, 2, 2, 40, 38, 2, 2, 30, 2]) == [3, 7]
    assert fs.peaks([0, 3, 4, 3, 5, 4]) == []  # quiet clip: no peak just because one value is the largest
    assert fs.peaks([0, 20, 21, 20, 22, 21, 20]) == []  # a walk is busy all along, that is not a peak


def test_scan_measures_once_and_describe_checks_before_writing(tmp_path, tiny_video):
    (tmp_path / "raw" / "day").mkdir(parents=True)
    shutil.copy(tiny_video, tmp_path / "raw" / "day" / "20261217_093245.mp4")
    (tmp_path / "raw" / "day" / "broken.mp4").write_bytes(b"nope")
    ix = fs.merge_listing(None, [listed("day/20261217_093245.mp4", A), listed("day/broken.mp4", B)])
    say = lambda m: None  # noqa: E731
    assert fs.broll_scan(ix, tmp_path / "raw", tmp_path / "frames", progress=say) == [A, B]
    r = ix["clips"][A]
    assert r["start_local"] == "2026-12-17T09:32:45-05:00" and r["look"]["looked_at"] >= 3  # three colour segments
    assert ix["clips"][B]["error"] and "look" not in ix["clips"][B]
    assert fs.broll_scan(ix, tmp_path / "raw", tmp_path / "frames", progress=say) == [B]  # A cached, the bad one retried
    assert len(fs.contact_sheets(ix, tmp_path / "frames", tmp_path / "sheets")) == 1
    with pytest.raises(ValueError, match="outside"):
        fs.describe(ix, {A[:8]: desc("x", ["y"], moments=[{"in": 1, "out": 99, "what": "z"}])})
    with pytest.raises(ValueError, match="privacy"):
        fs.describe(ix, {A[:8]: desc("x", ["y"], privacy="maybe")})
    with pytest.raises(ValueError, match="0 clips match"):
        fs.describe(ix, {"ffffffff": desc("x", ["y"])})
    assert "desc" not in ix["clips"][A]
    assert fs.describe(ix, {A[:8]: desc("x", ["y"])}) == [A]
    assert fs.contact_sheets(ix, tmp_path / "frames", tmp_path / "sheets2") == []  # nothing left to look at


def test_find_ranks_by_words_matched_and_never_offers_a_private_clip():
    ix = index_with(desc("Platform at night", ["train", "night"], moments=[
                        {"in": 1, "out": 3, "what": "doors close"}, {"in": 5, "out": 8, "what": "lights pass the window"}]),
                    desc("Trains by day", ["trains"], privacy="check"),
                    desc("Train window at night, faces", ["train", "night", "window"], privacy="no"))
    hits = fs.find(ix, "train window night")
    assert [k for _, k, _ in hits] == [A, B]
    assert hits[0][2]["in"] == 5  # the moment that matches the words, not the first one
    assert [k for _, k, _ in fs.find(ix, "train", clear_only=True)] == [A]
    assert fs.find(ix, "sushi") == []


def test_used_in_knows_the_last_cut(tmp_path):
    for v, src in ((13, "old.mp4"), (14, "new.mp4")):
        d = tmp_path / "dayinlife" / "work" / f"v{v}"
        d.mkdir(parents=True)
        (d / "edit.json").write_text(json.dumps({"segments": [{"shots": [{"src": f"sub/{src}"}]}]}))
    assert fs.used_in(tmp_path) == {"old.mp4": ["dayinlife v13"], "new.mp4": ["dayinlife v14 (last cut)"]}


def test_publish_writes_index_grouped_by_theme(settings, tmp_path):
    ix = index_with(desc("Snow on cars", ["snow"], theme="weather", privacy="check", privacy_note="plates"),
                    desc("Bus stop", ["bus"], moments=[{"in": 61, "out": 63.5, "what": "bus arrives"}]))
    ix["clips"][C] = {"files": [{"path": "day/new.mp4", "id": "n"}], "size": 1}
    home = settings.home / "broll"
    home.mkdir(parents=True)
    (home / "index.json").write_text(json.dumps(ix))
    ok, text = service.broll(settings, "publish", out=str(tmp_path / "out"))
    assert ok, text
    md = (tmp_path / "out" / "INDEX.md").read_text()
    assert md.index("## commute") < md.index("## weather") < md.index("## Not described yet")
    assert "1:01.0 to 1:03.5: bus arrives" in md and "**privacy: check** plates" in md and "day/new.mp4" in md
    assert "https://drive.google.com/file/d/id-day/0.mp4/view" in md
    assert (tmp_path / "out" / "index.csv").read_text().count("\n") == 3
    assert json.loads((tmp_path / "out" / "index.json").read_text())["clips"][A]["desc"]["privacy_note"] == "plates"
