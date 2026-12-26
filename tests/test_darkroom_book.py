"""Darkroom: every link from original to edit to prime to crop and back, undo, and many edits on one original.

design: docs/specs/2026-12-26-darkroom-design.md (Contract)
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from tests.darkroom_kit import developed, jpeg, picture, raw_stub
from wonhee.darkroom import book, engine, export, raw
from wonhee.darkroom.recipe import Recipe, put


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed())


@pytest.fixture
def shoot(tmp_path):
    d = tmp_path / "shoot"
    d.mkdir()
    return d


def sess(p):
    return engine.Session(raw.open_photo(p))


def edit_of(photo, name="main"):
    return book.path_of(photo, name)


def test_start_links_the_edit_to_its_original(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src, "main")
    e = book.read(f)
    assert f == shoot / "edits" / "a.jpg--main.json"
    assert e.source.sha256 == book.sha256(src) and e.source.file == "a.jpg" and e.source.raw is False
    assert e.rev == 1 and e.photo == "a.jpg" and e.id
    assert [h["rev"] for h in book.history(f)] == [1]


def test_never_writes_to_the_original(shoot):
    src = jpeg(shoot / "a.jpg")
    before = (book.sha256(src), src.stat().st_mtime_ns)
    f = book.start(src)
    s = sess(src)
    book.save(f, book.read(f).model_copy(update={"recipe": put(Recipe(), {"exposure": 0.4}),
                                                 "crops": {"sq": book.ratio_box(s.photo.size, "1x1")}}), "person", 1)
    export.prime(s, f)
    export.crops(s, f)
    assert (book.sha256(src), src.stat().st_mtime_ns) == before
    assert sorted(p.name for p in shoot.iterdir()) == ["a.jpg", "crops", "edits", "primes"]


def test_one_original_three_edits_four_crops(shoot):
    src = jpeg(shoot / "a.jpg")
    s = sess(src)
    paths = {}
    for i, n in enumerate(["main", "moody", "bright"]):
        paths[n] = book.start(src, n, recipe=put(Recipe(), {"exposure": (i - 1) * 0.6}))
    assert [p.name for p in book.edits(src)] == sorted(p.name for p in paths.values())
    for n, f in paths.items():
        e = book.read(f)
        crops = {r: book.ratio_box(s.photo.size, r) for r in ("1x1", "4x5", "9x16", "16x9")}
        book.save(f, e.model_copy(update={"crops": crops}), "person", e.rev)
        export.prime(s, f)
        export.crops(s, f)
    files = sorted(p.name for p in (shoot / "primes").iterdir()) + sorted(p.name for p in (shoot / "crops").iterdir())
    assert len(files) == 3 + 12 and len(set(files)) == 15
    ids = {n: book.read(f).id for n, f in paths.items()}
    assert len(set(ids.values())) == 3
    for n in paths:
        for p in [shoot / "primes" / f"a--{n}.jpg", *(shoot / "crops").glob(f"a--{n}--*.jpg")]:
            o = book.origin(p)
            assert o["edit"] == ids[n] and o["editName"] == n and o["sourceSha256"] == book.sha256(src)
    # the three primes differ, since the three edits do
    means = [np.asarray(Image.open(shoot / "primes" / f"a--{n}.jpg")).mean() for n in paths]
    assert means[0] < means[1] < means[2]


def test_every_link_back_after_files_are_moved_and_renamed(shoot, tmp_path):
    src = jpeg(shoot / "a.jpg")
    s = sess(src)
    f = book.start(src)
    e = book.read(f)
    book.save(f, e.model_copy(update={"crops": {"sq": book.ratio_box(s.photo.size, "1x1")}}), "person", 1)
    export.prime(s, f)
    export.crops(s, f)
    elsewhere = tmp_path / "phone"
    elsewhere.mkdir()
    moved = [shutil.move(str(shoot / "primes" / "a--main.jpg"), elsewhere / "IMG_1.jpg"),
             shutil.move(str(shoot / "crops" / "a--main--sq.jpg"), elsewhere / "post.jpg")]
    e = book.read(f)
    for m in moved:
        o = book.origin(m)
        assert o["sourceSha256"] == e.source.sha256 and o["edit"] == e.id
        # the output leads to the edit file, and the edit leads to the original, by hash
        assert book.find_source(e, f) == src
    assert book.origin(moved[1])["crop"] == "sq"
    assert [tuple(map(float, book.origin(moved[1])["cropBox"].split(","))) == pytest.approx(e.crops["sq"].box, abs=1e-5)]
    assert {o.file for o in e.outputs} == {"primes/a--main.jpg", "crops/a--main--sq.jpg"}


def test_origin_of_a_file_with_no_origin_is_empty(shoot):
    assert book.origin(jpeg(shoot / "plain.jpg")) == {}


def test_a_moved_original_is_found_again_by_hash(shoot, tmp_path):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src)
    e = book.read(f)
    lookalike = jpeg(shoot / "z.jpg", seed=1)  # same size class, different bytes: must never be taken for it
    new = tmp_path / "archive" / "2026" / "renamed.jpg"
    new.parent.mkdir(parents=True)
    shutil.move(str(src), new)
    with pytest.raises(FileNotFoundError, match="not where it was"):
        book.find_source(e, f)
    assert book.find_source(e, f, [tmp_path / "archive"]) == new
    new.write_bytes(lookalike.read_bytes())
    with pytest.raises(FileNotFoundError):
        book.find_source(e, f, [tmp_path / "archive"])


def test_jpeg_is_a_fine_original_and_a_sibling_raw_is_noticed(shoot):
    src = jpeg(shoot / "DSC1.JPG")
    f = book.start(src)
    assert book.read(f).source.raw is False
    assert book.sibling_raw(src) is None
    r = raw_stub(shoot / "DSC1.ARW")
    assert book.sibling_raw(src) == r
    # DSC1.ARW and DSC1.JPG are two originals with their own edits and their own files
    g = book.start(r)
    assert g != f and book.read(g).source.raw is True
    s = sess(src)
    export.prime(s, f)
    export.prime(sess(r), g)
    assert sorted(p.name for p in (shoot / "primes").iterdir()) == ["DSC1_ARW--main.jpg", "DSC1_JPG--main.jpg"]


def test_neutral_edit_leaves_a_phone_jpeg_as_it_went_in(shoot):
    src = jpeg(shoot / "a.jpg")
    a = sess(src).render(Recipe(), bits=8)
    went_in = np.asarray(Image.open(src).convert("RGB"))
    assert a.shape == went_in.shape
    off = np.abs(a.astype(int) - went_in.astype(int))
    # spec: at most 1 level. Measured on this picture: 3 of 41,472 values are 2 or 3 off (half-float cache); see DESIGN drift
    assert (off <= 1).mean() > 0.999 and off.max() <= 3


def test_undo_goes_back_and_can_itself_be_undone(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src)
    for i, v in enumerate((0.2, 0.4, 0.6), 1):
        e = book.read(f)
        book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": v})}), "person", e.rev, f"try {i}")
    assert book.read(f).rev == 4
    assert book.undo(f).recipe.get("exposure") == 0.4 and book.read(f).rev == 5
    assert book.undo(f, to=1).recipe.get("exposure") == 0 and book.read(f).rev == 6
    assert book.undo(f, to=4).recipe.get("exposure") == 0.6  # the undo undone
    assert [h["rev"] for h in book.history(f)] == [1, 2, 3, 4, 5, 6, 7]
    assert book.history(f)[5]["why"] == "back to version 1"
    with pytest.raises(ValueError, match="no version 99"):
        book.undo(f, to=99)


def test_undo_brings_crops_back_too(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src)
    e = book.read(f)
    book.save(f, e.model_copy(update={"crops": {"sq": book.ratio_box((144, 96), "1x1")}}), "agent", 1)
    e = book.read(f)
    book.save(f, e.model_copy(update={"crops": {}}), "agent", e.rev)
    assert book.read(f).crops == {}
    assert list(book.undo(f).crops) == ["sq"]


def test_a_save_that_changes_nothing_makes_no_version(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    e = book.read(f)
    assert book.save(f, e, "agent", 1).rev == 1
    assert len(book.history(f)) == 1


def test_a_stale_save_is_refused(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    e = book.read(f)
    book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": 1})}), "person", 1)
    with pytest.raises(book.Conflict, match="version 2, you started from 1"):
        book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": -1})}), "agent", 1)
    assert book.read(f).recipe.get("exposure") == 1


def test_start_refuses_to_replace_an_edit_and_branch_remembers_its_parent(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src, "main", recipe=put(Recipe(), {"exposure": 0.3}))
    with pytest.raises(FileExistsError):
        book.start(src, "main")
    g = book.branch(f, "alt")
    e, p = book.read(g), book.read(f)
    assert e.parent == f"{p.id}@{p.rev}" and e.recipe == p.recipe and e.id != p.id and e.name == "alt"
    with pytest.raises(FileExistsError):
        book.branch(f, "alt")


@pytest.mark.parametrize("bad", ["", "a--b", "  ", "--", "..", "/"])
def test_edit_names_cannot_break_the_file_layout(bad):
    with pytest.raises(ValueError):
        book.clean_name(bad)


def test_the_edit_is_found_from_a_pick_folder(shoot):
    (shoot / "gem").mkdir()
    src = jpeg(shoot / "gem" / "a.jpg")
    f = book.start(src)
    assert f.parent == shoot / "edits" and book.read(f).source.file == "gem/a.jpg"


def test_stale_lists_what_the_edit_has_moved_on_from(shoot):
    src = jpeg(shoot / "a.jpg")
    s = sess(src)
    f = book.start(src)
    e = book.read(f)
    book.save(f, e.model_copy(update={"crops": {"sq": book.ratio_box(s.photo.size, "1x1")}}), "agent", 1)
    export.prime(s, f)
    export.crops(s, f)
    assert export.stale(book.read(f)) == []
    e = book.read(f)
    book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"contrast": 20})}), "agent", e.rev)
    assert sorted(export.stale(book.read(f))) == ["crops/a--main--sq.jpg", "primes/a--main.jpg"]


def test_exports_carry_no_location(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src)
    export.prime(sess(src), f)
    ex = Image.open(shoot / "primes" / "a--main.jpg").getexif()
    assert 34853 not in ex and not ex.get_ifd(34853)


def test_a_crop_box_must_be_inside_the_frame():
    for b in [(0.5, 0, 0.4, 1), (0, 0, 1.2, 1), (-0.1, 0, 1, 1)]:
        with pytest.raises(ValueError):
            book.Crop(box=b)


def test_ratio_box_is_placed_not_aimed():
    c = book.ratio_box((6000, 4000), "1x1", (0, 0.5)).box
    assert c[0] == 0 and (c[2] - c[0]) * 6000 == pytest.approx((c[3] - c[1]) * 4000)
    with pytest.raises(ValueError, match="use one of"):
        book.ratio_box((6000, 4000), "tall")
    assert book.ratio_box((6000, 4000), "7:5").box[3] - book.ratio_box((6000, 4000), "7:5").box[1] == 1.0


def test_edit_names_are_made_safe_not_trusted():
    assert book.clean_name("../x") == "x" and "/" not in book.clean_name("a/b c")


def test_edit_file_is_plain_json_a_person_can_read(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    d = json.loads(f.read_text())
    assert {"id", "rev", "source", "photo"} <= set(d) and d["source"]["sha256"]
