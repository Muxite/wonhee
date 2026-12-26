import json

import cv2
import numpy as np
import pytest

from wonhee import photo_cull as pc


def _day(tmp_path, stems="ABCD"):
    for s in stems:
        (tmp_path / f"{s}.ARW").write_bytes(b"raw" + s.encode())
        (tmp_path / f"{s}.JPG").write_bytes(b"jpg" + s.encode())
    return tmp_path


DEC = {"A": {"tier": "top", "why": "x"}, "B": {"tier": "gem", "why": "x"}, "C": {"tier": "keep", "why": "x"},
       "D": {"tier": "cut", "why": "x"}}


def _names(p):
    return sorted(f.name for f in p.iterdir() if f.is_file())


def test_apply_files_every_top_in_gem_and_undo_restores(tmp_path):
    day = _day(tmp_path)
    before = {n: (day / n).read_bytes() for n in _names(day)}
    pc.apply(day, DEC)
    assert _names(day / "top") == ["A.ARW", "A.JPG"]
    assert _names(day / "gem") == ["A.ARW", "A.JPG", "B.ARW", "B.JPG"]
    assert _names(day / "pruned") == ["D.ARW", "D.JPG"]
    assert _names(day) == ["A.ARW", "A.JPG", "B.ARW", "B.JPG", "C.ARW", "C.JPG", pc.LOG]
    with pytest.raises(FileExistsError):
        pc.apply(day, DEC)
    pc.undo(day)
    assert {n: (day / n).read_bytes() for n in _names(day)} == before


def test_undo_keeps_an_edited_gem_copy(tmp_path):
    day = _day(tmp_path)
    pc.apply(day, DEC)
    (day / "gem" / "B.JPG").write_bytes(b"edited")
    pc.undo(day)
    assert (day / "gem" / "B.JPG").read_bytes() == b"edited"


def test_load_refuses_missing_unknown_or_unexplained(tmp_path):
    day = _day(tmp_path)
    p = tmp_path / "decisions.json"
    p.write_text(json.dumps({"A": {"tier": "best", "why": "x"}, "B": {"tier": "cut"}, "Z": {"tier": "cut", "why": "x"}}))
    with pytest.raises(ValueError) as e:
        pc.load(day, p)
    for part in ("C: no decision", "Z: no raw", "A: tier", "B: say why"):
        assert part in str(e.value)


def _scene(seed):
    r, im = np.random.default_rng(seed), np.full((800, 1200, 3), 40, np.uint8)
    for _ in range(260):
        x, y = int(r.integers(0, 1150)), int(r.integers(0, 760))
        cv2.rectangle(im, (x, y), (x + int(r.integers(8, 60)), y + int(r.integers(8, 50))), r.integers(60, 255, 3).tolist(), -1)
    return im


def test_group_ignores_a_changed_screen_but_splits_other_crops_and_places(tmp_path):
    a = _scene(1)
    b = a.copy()
    b[200:500, 400:800] = (0, 90, 255)  # the billboard shows another ad
    tight = cv2.resize(a[200:600, 300:900], (1200, 800))
    out = {}
    for n, im in {"a": a, "b": b, "tight": tight, "other": _scene(2)}.items():
        out[n] = tmp_path / f"{n}.png"
        cv2.imwrite(str(out[n]), im)
    assert pc.group(out) == [["a", "b"], ["other"], ["tight"]]


def test_sharpness_drops_with_blur_and_is_none_without_edges():
    g = cv2.cvtColor(_scene(3), cv2.COLOR_BGR2GRAY)
    assert pc.sharpness(cv2.GaussianBlur(g, (0, 0), 4)) < pc.sharpness(g)
    assert pc.sharpness(np.full((800, 1200), 90, np.uint8)) is None
