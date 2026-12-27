"""Darkroom: the agent's way in (service.darkroom), and that its CLI and MCP twins reach the same place.

design: docs/specs/2026-12-26-darkroom-design.md (Surfaces)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.darkroom_kit import developed, jpeg, raw_stub, textured_jpeg
from wonhee import service
from wonhee.darkroom import book, raw


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed())


@pytest.fixture
def photo(tmp_path):
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    return jpeg(shoot / "a.jpg")


def test_open_on_a_fresh_photo_has_no_edit_yet(photo):
    ok, text = service.darkroom("open", str(photo))
    assert ok
    d = json.loads(text)
    assert d["size"] == [144, 96] and d["rev"] == 0 and d["names"] == []


def test_new_then_set_then_open_round_trips(photo):
    ok, _ = service.darkroom("new", str(photo))
    assert ok
    ok, text = service.darkroom("set", str(photo), changes={"exposure": 0.4, "contrast": "+=8"})
    assert ok and "rev 2" in text
    ok, text = service.darkroom("open", str(photo))
    d = json.loads(text)
    assert d["sliders"] == {"exposure": 0.4, "contrast": 8.0} and d["rev"] == 2


def test_set_makes_the_edit_if_it_does_not_exist(photo):
    ok, text = service.darkroom("set", str(photo), changes={"exposure": 0.2})
    assert ok and "rev 1" in text
    assert book.path_of(photo).exists()


def test_set_refuses_a_locked_slider_and_force_overrides(photo):
    service.darkroom("set", str(photo), changes={"exposure": 0.5}, by="person")
    ok, text = service.darkroom("set", str(photo), changes={"exposure": 1.0})
    assert not ok and "locked" in text
    ok, text = service.darkroom("set", str(photo), changes={"exposure": 1.0}, force=True)
    assert ok


def test_edits_lists_every_edit_with_who_touched_it(photo):
    service.darkroom("new", str(photo), name="main")
    service.darkroom("new", str(photo), name="moody")
    ok, text = service.darkroom("edits", str(photo))
    assert ok and "main: rev 1" in text and "moody: rev 1" in text


def test_preview_writes_a_jpeg(photo, tmp_path):
    out = tmp_path / "p.jpg"
    ok, text = service.darkroom("preview", str(photo), out=str(out), long=80)
    assert ok and text == str(out) and out.exists() and out.stat().st_size > 100


def test_preview_without_out_is_refused(photo):
    ok, text = service.darkroom("preview", str(photo))
    assert not ok and "give out" in text


def test_check_reports_clean_on_an_unedited_photo(tmp_path):
    # `jpeg()`'s smooth test gradient trips the known false positive below; real photo texture does not
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    textured = textured_jpeg(shoot / "a.jpg")
    ok, text = service.darkroom("check", str(textured))
    assert ok and "clean" in text


def test_prime_writes_into_primes_and_can_be_traced_by_origin(photo):
    service.darkroom("set", str(photo), changes={"exposure": 0.3})
    ok, path = service.darkroom("prime", str(photo))
    assert ok and path.endswith("primes/a--main.jpg")
    ok, text = service.darkroom("origin", path=path)
    assert ok and "sourceSha256" in text


def test_crop_saves_the_box_and_exports_the_file(photo):
    ok, path = service.darkroom("crop", str(photo), ratio="1x1")
    assert ok and path.endswith("crops/a--main--1x1.jpg")
    ok, text = service.darkroom("open", str(photo))
    assert "1x1" in json.loads(text)["crops"]


def test_crop_without_ratio_is_refused(photo):
    ok, text = service.darkroom("crop", str(photo))
    assert not ok and "give ratio" in text


def test_undo_goes_back_a_version(photo):
    service.darkroom("set", str(photo), changes={"exposure": 0.2})
    service.darkroom("set", str(photo), changes={"exposure": 0.5})
    ok, text = service.darkroom("undo", str(photo))
    assert ok and "rev 3" in text
    ok, text = service.darkroom("open", str(photo))
    assert json.loads(text)["sliders"]["exposure"] == 0.2


def test_undo_with_no_edit_is_refused(photo):
    ok, text = service.darkroom("undo", str(photo))
    assert not ok and "no edit yet" in text


def test_origin_of_a_file_with_none_says_so(tmp_path):
    f = jpeg(tmp_path / "plain.jpg")
    ok, text = service.darkroom("origin", path=str(f))
    assert not ok and "no origin" in text


def test_origin_without_path_is_refused():
    ok, text = service.darkroom("origin")
    assert not ok and "give path" in text


def test_a_bad_action_is_refused(photo):
    ok, text = service.darkroom("delete", str(photo))
    assert not ok and "open, edits, new" in text


def test_photo_must_exist(tmp_path):
    ok, text = service.darkroom("open", str(tmp_path / "gone.jpg"))
    assert not ok and "not a file" in text


def test_two_agents_setting_at_once_one_is_told_to_reload(photo):
    """service.darkroom does not pass a base version, so each set reads fresh; this is the contract that protects
    against it: two full round trips in sequence still end on one coherent version, never a lost update silently."""
    service.darkroom("new", str(photo))
    ok1, t1 = service.darkroom("set", str(photo), changes={"exposure": 0.1})
    ok2, t2 = service.darkroom("set", str(photo), changes={"contrast": 10})
    assert ok1 and ok2
    ok, text = service.darkroom("open", str(photo))
    d = json.loads(text)
    assert d["sliders"] == {"exposure": 0.1, "contrast": 10.0} and d["rev"] == 3


def test_cli_darkroom_round_trips(photo):
    from wonhee.cli import _cmd_darkroom

    photo_str = str(photo)

    class A:
        action = "set"; photo = photo_str; name = "main"; folder = None; changes = ["exposure=0.3"]
        force = False; by = "agent"; why = ""; ratio = None; at = None; zoom = 1.0; crop_name = None
        long = None; out = None; path = None; to = None
    assert _cmd_darkroom(A(), None) == 0
    A.action = "open"
    assert _cmd_darkroom(A(), None) == 0
    A.action = "delete"
    assert _cmd_darkroom(A(), None) == 1


def test_cli_set_parses_key_value_pairs():
    from wonhee.cli import _darkroom_changes
    assert _darkroom_changes(["exposure=0.3", "mask.sky.exposure=+=0.2"]) == {"exposure": "0.3", "mask.sky.exposure": "+=0.2"}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        _darkroom_changes(["exposure"])


def test_mcp_darkroom_tool_matches_the_service(monkeypatch, photo):
    from wonhee import mcp_server

    calls = []
    monkeypatch.setattr(service, "darkroom", lambda *a, **k: (calls.append((a, k)), (True, "ok"))[1])
    monkeypatch.setattr(mcp_server, "_in_path", lambda p: Path(p))  # path-guard behaviour is test_infra's job
    out = mcp_server.darkroom("open", str(photo))
    assert out == "ok" and calls[0][0][0] == "open"


def test_check_false_positive_on_a_very_smooth_unedited_frame(photo):
    """Known limitation, not fixed here (check.py's fitted numbers are left alone; AGENTS.md "write down the case"):
    `plastic` floors the unedited frame's fine-detail reading at 0.3 before dividing, so a frame with less real detail
    than that (a smooth sky, a flat wall, this test's own smooth gradient) reads as if an edit had smoothed it, even
    with no edit at all. Real photo texture does not trigger it (see `test_check_reports_clean_on_an_unedited_photo`).
    design: docs/specs/2026-12-26-darkroom-design.md Not done."""
    ok, text = service.darkroom("check", str(photo))
    assert ok and "plastic" in text  # locks in the known behaviour so a future fix to check.py updates this test, not silently


# ---- AUT-675: crop --long on a portrait can come out narrower than `long` itself ------------------------------

@pytest.fixture
def portrait_photo(tmp_path):
    """A 4:5 portrait source (1000x1250): a `4x5` crop keeps the whole frame, so `long` (which caps the LONG
    side, the height here) can give a width well under 1080 -- the AUT-617 bug."""
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    return jpeg(shoot / "p.jpg", w=1000, h=1250)


def test_crop_long_under_1080_wide_warns(portrait_photo):
    ok, path = service.darkroom("crop", str(portrait_photo), ratio="4x5", long=1080)
    assert ok and "WARNING" in path and "864" in path


def test_crop_long_at_source_width_does_not_warn(tmp_path):
    """A photo already >=1080 wide (no shrink needed, or a `long` that doesn't shrink past 1080) never warns."""
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    big = jpeg(shoot / "big.jpg", w=1200, h=1500)
    ok, path = service.darkroom("crop", str(big), ratio="4x5", long=1500)
    assert ok and "WARNING" not in path


def test_crop_with_no_long_does_not_warn(portrait_photo):
    ok, path = service.darkroom("crop", str(portrait_photo), ratio="4x5")
    assert ok and "WARNING" not in path
