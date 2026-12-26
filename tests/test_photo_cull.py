import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wonhee import photo_cull as pc


def _day(tmp_path, stems="ABCD"):
    day = tmp_path / "day"
    day.mkdir()
    for s in stems:
        (day / f"{s}.ARW").write_bytes(b"raw" + s.encode())
        (day / f"{s}.JPG").write_bytes(b"jpg" + s.encode())
    return day


DEC = {"A": {"tier": "top", "why": "x"}, "B": {"tier": "gem", "why": "x"}, "C": {"tier": "keep", "why": "x"},
       "D": {"tier": "cut", "why": "x"}}


def _names(p):
    return sorted(f.name for f in p.iterdir() if f.is_file()) if p.exists() else []


# ---- filing

def test_apply_files_every_top_in_gem_and_undo_restores(tmp_path):
    day = _day(tmp_path)
    before = {n: (day / n).read_bytes() for n in _names(day)}
    pc.apply(day, DEC)
    assert _names(day / "top") == ["A.ARW", "A.JPG"]
    assert _names(day / "gem") == ["A.ARW", "A.JPG", "B.ARW", "B.JPG"]
    assert _names(day / "pruned") == ["D.ARW", "D.JPG"]
    assert _names(day) == ["A.ARW", "A.JPG", "B.ARW", "B.JPG", "C.ARW", "C.JPG", pc.LOG]
    pc.undo(day)
    assert {n: (day / n).read_bytes() for n in _names(day)} == before


def test_apply_again_refiles_after_the_owner_changes_their_mind(tmp_path):
    day = _day(tmp_path)
    before = {n: (day / n).read_bytes() for n in _names(day)}
    pc.apply(day, DEC)
    p = tmp_path / "decisions.json"
    p.write_text(json.dumps({**DEC, "A": {"tier": "cut", "why": "no"}, "D": {"tier": "gem", "why": "yes"}}))
    pc.apply(day, pc.load(day, p))   # load must still accept D, which sits in pruned/
    assert _names(day / "top") == [] and _names(day / "pruned") == ["A.ARW", "A.JPG"]
    assert _names(day / "gem") == ["B.ARW", "B.JPG", "D.ARW", "D.JPG"]
    pc.undo(day)
    assert {n: (day / n).read_bytes() for n in _names(day)} == before


def test_an_edited_gem_copy_survives_undo_and_filing_again(tmp_path):
    day = _day(tmp_path)
    pc.apply(day, DEC)
    (day / "gem" / "B.JPG").write_bytes(b"edited")
    pc.apply(day, DEC)
    assert (day / "gem" / "B.JPG").read_bytes() == b"edited"
    pc.undo(day)
    assert (day / "gem" / "B.JPG").read_bytes() == b"edited"


def test_apply_stops_before_touching_a_stranger_file_in_pruned(tmp_path):
    day = _day(tmp_path)
    (day / "pruned").mkdir()
    (day / "pruned" / "D.ARW").write_bytes(b"someone else's")
    with pytest.raises(FileExistsError):
        pc.apply(day, DEC)
    assert (day / "pruned" / "D.ARW").read_bytes() == b"someone else's"
    assert (day / "D.ARW").exists() and not (day / pc.LOG).exists() and not (day / "gem").exists()


def test_load_refuses_missing_unknown_or_unexplained(tmp_path):
    day = _day(tmp_path)
    p = tmp_path / "decisions.json"
    p.write_text(json.dumps({"A": {"tier": "best", "why": "x"}, "B": {"tier": "cut"}, "Z": {"tier": "cut", "why": "x"}}))
    with pytest.raises(ValueError) as e:
        pc.load(day, p)
    for part in ("C: no decision", "Z: no photo", "A: tier", "B: say why"):
        assert part in str(e.value)


# ---- grouping

def _scene(seed):
    r, im = np.random.default_rng(seed), np.full((800, 1200, 3), 40, np.uint8)
    for _ in range(260):
        x, y = int(r.integers(0, 1150)), int(r.integers(0, 760))
        cv2.rectangle(im, (x, y), (x + int(r.integers(8, 60)), y + int(r.integers(8, 50))), r.integers(60, 255, 3).tolist(), -1)
    return im


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    d, a = tmp_path_factory.mktemp("shots"), _scene(1)
    b = a.copy()
    b[200:500, 400:800] = (0, 90, 255)  # the billboard shows another ad
    out = {}
    for n, im in {"a": a, "b": b, "tight": cv2.resize(a[200:600, 300:900], (1200, 800)), "other": _scene(2)}.items():
        out[n] = d / f"{n}.png"
        cv2.imwrite(str(out[n]), im)
    return out


def test_group_ignores_a_changed_screen_but_splits_other_crops_and_places(shots):
    assert pc.group(shots) == [["a", "b"], ["other"], ["tight"]]


def test_a_tight_crop_is_another_set_of_the_same_scene_and_groups_never_change_between_runs(shots):
    info = {n: {"time": t, "device": "cam"} for t, n in enumerate(["a", "b", "tight", "other"], 1000)}
    runs = [pc.arrange(info, pc.matches(shots)) for _ in range(2)]
    assert runs[0] == runs[1]
    assert [[s["frames"] for s in sc["sets"]] for sc in runs[0]] == [[["a", "b"], ["tight"]], [["other"]]]
    st = runs[0][0]["sets"][0]
    other = next(x for x in st["frames"] if x != st["ref"])
    assert np.allclose(st["move"][other], [1, 0, 0, 0], atol=0.01)   # the page can lay one over the other


def test_a_match_that_collapses_a_photo_into_a_dot_is_not_the_same_place():
    r = np.random.default_rng(0)
    d = r.integers(0, 255, (200, 128)).astype(np.uint8)
    pts = np.float32(r.uniform(0, 1000, (200, 2)))

    def frame(p):
        return {"full": (np.float32(p), d[:len(p)], (800, 1200))}
    assert pc.match(frame(pts), frame(pts))["overlap"] > 0.99
    assert pc.match(frame(pts), frame(pts * 0.1)) is None
    assert pc.match(frame(pts[:10]), frame(pts)) is None


def test_inverse_move_undoes_the_move():
    a, th = 1.7, 0.2
    mv = [a * np.cos(th), a * np.sin(th), 0.3, -0.12]
    c, s, tx, ty = pc._inverse(mv, {}, {})
    x, y = 0.41, 0.77
    u, v = mv[0] * x - mv[1] * y + mv[2], mv[1] * x + mv[0] * y + mv[3]
    assert np.allclose([c * u - s * v + tx, s * u + c * v + ty], [x, y], atol=1e-4)


def test_clock_offset_comes_from_shots_of_the_same_place_and_ignores_strays():
    info = {f"c{i}": {"time": 100 * i, "device": "cam"} for i in range(5)}
    info |= {f"p{i}": {"time": 100 * i + 4200, "device": "phone"} for i in range(4)}
    found = {(f"c{i}", f"p{i}"): {} for i in range(4)} | {("c4", "p0"): {}}
    assert pc.clock_offsets(info, found) == {"cam": 0.0, "phone": -4200}
    assert pc.clock_offsets(info, {("c0", "p0"): {}}) == {"cam": 0.0, "phone": 0.0}   # one pair proves nothing
    assert pc.clock_offsets({"x": {"time": None, "device": None}}, {}) == {}


# ---- measurements

def test_sharpness_drops_with_blur_and_is_none_without_edges():
    g = cv2.cvtColor(_scene(3), cv2.COLOR_BGR2GRAY)
    assert pc.sharpness(cv2.GaussianBlur(g, (0, 0), 4)) < pc.sharpness(g)
    assert pc.sharpness(np.full((800, 1200), 90, np.uint8)) is None


def test_preview_shows_the_whole_raw_when_the_jpg_is_a_crop(tmp_path, monkeypatch):
    full = _scene(4)   # 3:2
    monkeypatch.setattr(pc, "_raw_shape", lambda raw: full.shape[:2])
    monkeypatch.setattr(pc, "_develop", lambda raw, half: full // 2)   # a flat, dark raw
    raw, jpg, out = tmp_path / "x.ARW", tmp_path / "x.JPG", tmp_path / "out.jpg"
    raw.write_bytes(b"")
    cv2.imwrite(str(jpg), full[62:737])   # 16:9
    got = pc.preview([raw, jpg], out, side=600)
    im = cv2.imread(str(out))
    assert got["jpg_is_crop"] and (got["width"], got["height"]) == (1200, 800) and im.shape[:2] == (400, 600)
    assert abs(im.mean() - full.mean()) < 12   # with the camera's brightness, not the flat raw's
    cv2.imwrite(str(jpg), full)
    assert not pc.preview([raw, jpg], out, side=600)["jpg_is_crop"]


@pytest.mark.parametrize("ext, shown", [(".ARW", "raw"), (".arw", "raw"), (".dng", "jpg")])
def test_a_camera_raw_is_reviewed_even_when_its_jpg_has_the_same_shape(tmp_path, monkeypatch, ext, shown):
    full = _scene(4)
    marked = full.copy()
    marked[300:500, 400:800] = marked[300:500, 400:800, ::-1] // 3   # only the raw has this patch
    monkeypatch.setattr(pc, "_raw_shape", lambda raw: full.shape[:2])
    monkeypatch.setattr(pc, "_develop", lambda raw, half: marked)
    raw, jpg, out = tmp_path / f"x{ext}", tmp_path / "x.JPG", tmp_path / "out.jpg"
    raw.write_bytes(b"")
    cv2.imwrite(str(jpg), full)
    got = pc.preview([jpg, raw], out, side=1200)
    im = cv2.imread(str(out)).astype(int)
    near = {k: abs(im[300:500, 400:800] - v[300:500, 400:800].astype(int)).mean() for k, v in (("raw", marked), ("jpg", full))}
    assert min(near, key=near.get) == shown and got["raw"] and not got["jpg_is_crop"]
    assert list(pc.files_of(tmp_path)) == ["out", "x"]   # the pair is one photo


def test_a_jpeg_under_a_raw_name_is_used_as_a_photo_but_not_called_a_raw(tmp_path):
    pytest.importorskip("rawpy")
    dng, jpg = tmp_path / "x.dng", tmp_path / "x.jpg"
    cv2.imwrite(str(jpg), _scene(5))
    dng.write_bytes(jpg.read_bytes())
    for files in ([dng, jpg], [dng]):
        got = pc.preview(files, tmp_path / "out.jpg", side=600)
        assert not got["raw"] and got["fake_raw"] and (got["width"], got["height"]) == (1200, 800)


def test_preview_refuses_a_broken_photo(tmp_path):
    (tmp_path / "x.JPG").write_bytes(b"not a photo")
    with pytest.raises(ValueError, match="unreadable"):
        pc.preview([tmp_path / "x.JPG"], tmp_path / "out.jpg")


def test_a_raw_whose_pixels_cannot_be_decoded_shows_the_jpeg_inside_it_upright(tmp_path, monkeypatch):
    rawpy = pytest.importorskip("rawpy")
    side = _scene(6)   # stored on its side, 1200 wide

    class Raw:
        sizes = SimpleNamespace(width=1200, height=800, flip=6)
        thumb = cv2.imencode(".jpg", side)[1].tobytes()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def postprocess(self, **kw):
            raise rawpy.LibRawFileUnsupportedError(b"no")

        def extract_thumb(self):
            return SimpleNamespace(data=self.thumb)
    monkeypatch.setattr(rawpy, "imread", lambda p: Raw())
    got = pc.preview([tmp_path / "x.dng"], tmp_path / "out.jpg", side=600)
    im = cv2.imread(str(tmp_path / "out.jpg"))
    assert got["raw"] and (got["width"], got["height"]) == (800, 1200) and im.shape[:2] == (600, 400)
    want = cv2.resize(cv2.rotate(side, cv2.ROTATE_90_CLOCKWISE), (400, 600), interpolation=cv2.INTER_AREA)
    assert np.abs(im.astype(int) - want).mean() < 12
    Raw.thumb = b"junk"
    with pytest.raises(ValueError, match="unreadable"):
        pc.preview([tmp_path / "x.dng"], tmp_path / "out.jpg")


def test_one_broken_photo_does_not_stop_the_day(tmp_path, capsys):
    day = tmp_path / "day"
    day.mkdir()
    cv2.imwrite(str(day / "good.jpg"), _scene(1))
    (day / "bad.jpg").write_bytes(b"not a photo")
    pc.main(["prep", str(day), str(tmp_path / "work")])
    g = json.loads((tmp_path / "work" / "groups.json").read_text())
    assert list(g["frames"]) == ["good"] and "left out bad" in capsys.readouterr().out


def test_prep_carries_on_where_it_stopped(tmp_path, monkeypatch):
    day, work = tmp_path / "day", tmp_path / "work"
    day.mkdir()
    for n in range(4):
        cv2.imwrite(str(day / f"p{n}.jpg"), _scene(n))
    real, calls = pc.preview, []

    def broken(files, dest, side=1600):
        calls.append(files[0].stem)
        if files[0].stem == "p3" and calls.count("p3") == 1:
            raise OSError("drive went away")
        return real(files, dest, side)
    monkeypatch.setattr(pc, "preview", broken)
    with pytest.raises(OSError):
        pc.prep(day, work)
    pc.prep(day, work)
    assert sorted(calls) == ["p0", "p1", "p2", "p3", "p3"]   # the first three were not done again
    assert sorted(json.loads((work / "groups.json").read_text())["frames"]) == ["p0", "p1", "p2", "p3"]


# ---- vision model answers

def test_a_flag_needs_two_models_that_agree():
    votes = {"claude": {"a": "junk", "b": "junk", "c": "ok", "d": "one_person"}, "codex": {"a": "junk", "b": "ok", "c": "ok"}}
    assert {s: v["flag"] for s, v in pc.agree(votes, list("abcd")).items()} == {"a": "junk", "b": "look", "d": "look"}


def test_parse_flags_takes_the_last_block_and_refuses_gaps():
    assert pc.parse_flags('thinking {"1":"junk"}\n```{"1":"ok","2":"junk"}```', 2) == {"1": "ok", "2": "junk"}
    for bad in ("", "sorry", '{"1":"ok"}', '{"1":"ok","2":"ugly"}'):
        with pytest.raises(ValueError):
            pc.parse_flags(bad, 2)


def _groups():
    fr = {s: {"file": f"{s}.ARW", "width": 6, "height": 4, "sharp": 1.0, "raw": True, "device": "cam"} for s in "ABCD"}
    return {"day": "d <1>", "frames": fr, "scenes": [
        {"id": "s01", "time": 1, "sets": [{"id": "s01-1", "frames": ["C", "D", "A"], "ref": "A", "move": {}}]},
        {"id": "s02", "time": 2, "sets": [{"id": "s02-1", "frames": ["B"], "ref": "B", "move": {}}]}]}


def test_screen_retries_once_and_survives_a_model_that_never_answers(tmp_path):
    (tmp_path / "groups.json").write_text(json.dumps(_groups()))
    for s in "ABCD":
        cv2.imwrite(str(tmp_path / f"{s}.jpg"), _scene(1))
    tries = []

    def ask(tool, sheet, n, model):
        tries.append((tool, model))
        if tool == "down" or tries.count((tool, model)) == 1:
            raise ValueError("no answer")
        return {str(i + 1): "junk" if i == 0 else "ok" for i in range(n)}
    out = pc.screen(tmp_path, ["one:small", "two", "down"], ask=ask)
    assert {s: v["flag"] for s, v in out.items()} == {"A": "junk"}
    assert tries.count(("one", "small")) == 2 and tries.count(("down", None)) == 2


# ---- the owner's page and picks

def test_page_puts_winners_first_and_lone_photos_together_and_escapes(tmp_path):
    (tmp_path / "groups.json").write_text(json.dumps(_groups()))
    for s in "ABCD":
        (tmp_path / f"{s}.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="no proposal"):
        pc.page(tmp_path, {"A": DEC["A"]})
    dec = {**DEC, "B": {"tier": "gem", "why": "</script><b>"}}
    html = pc.page(tmp_path, dec).read_text(encoding="utf-8")
    assert "<title>d &lt;1></title>" in html and "</script><b>" not in html and "__DATA__" not in html
    data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert data["scenes"][0]["sets"][0]["frames"] == ["A", "C", "D"]
    assert data["scenes"][1]["single"] and data["scenes"][1]["sets"][0]["frames"] == ["B"]
    assert sorted(p.name for p in (tmp_path / "page" / "img").iterdir()) == ["A.jpg", "B.jpg", "C.jpg", "D.jpg"]


def test_merge_lets_the_owner_win_and_logs_each_pick_once(tmp_path):
    day = _day(tmp_path)
    picks = {"D": {"tier": "gem", "note": " like\nthe car ", "at": "t1"}, "A": {"tier": "top", "note": "", "at": "t1"}}
    out = pc.merge(day, DEC, picks, _groups())
    pc.merge(day, DEC, picks, _groups())
    assert out["D"] == {"tier": "gem", "why": "like the car", "by": "owner", "proposed": "cut"}
    assert out["A"]["why"] == "x" and "by" not in out["B"]
    rows = [json.loads(x) for x in (day / pc.LABELS).read_text(encoding="utf-8").splitlines()]
    assert [(r["photo"], r["proposed"], r["tier"], r["against"]) for r in rows] == [
        ("A", "top", "top", ["C", "D"]), ("D", "cut", "gem", ["C", "A"])]
    for bad in ({"Z": {"tier": "gem"}}, {"A": {"tier": "best"}}):
        with pytest.raises(ValueError):
            pc.merge(day, DEC, bad)


def test_a_confirmed_group_counts_as_picks_and_a_later_change_wins():
    export = {"picks": {"A": {"tier": "gem", "note": "n", "at": "2"}, "B": {"tier": "cut", "note": "", "at": "9"}},
              "checked": {"s01": {"at": "5", "tiers": {"A": "gem", "B": "keep", "C": "cut"}}}}
    got = pc.answers(export)
    assert {s: p["tier"] for s, p in got.items()} == {"A": "gem", "B": "cut", "C": "cut"} and got["A"]["note"] == "n"
    assert pc.answers({"A": {"tier": "gem"}}) == {"A": {"tier": "gem"}}


def test_labels_say_who_decided():
    dec = {**DEC, "D": {"tier": "gem", "why": "car", "by": "owner", "proposed": "cut"}}
    rows = {r["path"]: r for r in pc.labels("d", _groups(), dec)}
    assert len(rows) == 4
    assert rows["d/D.ARW"] == {"path": "d/D.ARW", "group": "s01-1", "scene": "s01", "outcome": "edit candidate", "tier": "gem",
                               "reason": "car", "by": "owner", "proposed": "cut"}
    assert (rows["d/C.ARW"]["outcome"], rows["d/C.ARW"]["by"]) == ("documentary", "model")


def test_command_line_prints_a_plan_and_moves_nothing_without_go(tmp_path, capsys):
    day, p = _day(tmp_path), tmp_path / "decisions.json"
    p.write_text(json.dumps(DEC))
    pc.main(["apply", str(day), str(p)])
    assert "would do" in capsys.readouterr().out and not (day / "gem").exists()
    pc.main(["apply", str(day), str(p), "--go"])
    pc.main(["undo", str(day), "--go"])
    assert len(_names(day)) == 8
    with pytest.raises(SystemExit):
        pc.main(["merge", str(day)])
