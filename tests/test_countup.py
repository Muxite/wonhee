import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from wonhee.edit import countup as cu


def test_fmt_decimals_thousands_prefix_suffix():
    row = {"decimals": 2, "thousands": ",", "prefix": "$", "suffix": ""}
    assert cu.fmt(Decimal("12345.5"), row) == "$12,345.50"
    row2 = {"decimals": 1, "suffix": "%"}
    assert cu.fmt(Decimal("87.5"), row2) == "87.5%"
    row3 = {"decimals": 0}
    assert cu.fmt(Decimal("4821"), row3) == "4821"


def test_fmt_rounds_half_even():
    row = {"decimals": 0}
    assert cu.fmt(Decimal("2.5"), row) == "2"
    assert cu.fmt(Decimal("3.5"), row) == "4"


def test_value_at_never_outside_range_and_monotone_counting_down():
    row = {"from": 9000, "to": 120, "dur": 2.0}
    vals = [cu.value_at(row, t, 0.0) for t in [i / 20 for i in range(41)]]
    for a, b in zip(vals, vals[1:]):
        assert b <= a  # counting down never goes back up
    assert vals[0] == Decimal("9000")
    assert vals[-1] == Decimal("120")


def test_value_at_clamps_before_start_and_after_end():
    row = {"from": 0, "to": 10, "dur": 2.0}
    assert cu.value_at(row, -5.0, 1.0) == Decimal("0")
    assert cu.value_at(row, 100.0, 1.0) == Decimal("10")


def test_rows_of_rejects_value_finer_than_decimals():
    with pytest.raises(cu.CountError):
        cu.rows_of({"counter": {"from": 0, "to": 12.345, "decimals": 2, "dur": 1}})


def test_rows_of_second_row_inherits_base_timing():
    spec = {"counter": {"from": 40, "to": 40, "dur": 2.0, "second": {"from": 0, "to": 310}}}
    rows = cu.rows_of(spec)
    assert len(rows) == 2
    assert rows[1]["dur"] == 2.0
    assert rows[1]["from"] == 0 and rows[1]["to"] == 310


def test_start_at_word_picks_the_right_occurrence(tmp_path):
    words = [{"text": "go", "start_ms": 100}, {"text": "go", "start_ms": 900}]
    wp = tmp_path / "words.json"
    wp.write_text(json.dumps(words))
    spec = {"counter": {"from": 0, "to": 1, "dur": 1, "at_word": {"words": "words.json", "word": "go", "occurrence": 2}}}
    t0 = cu._start(spec, tmp_path)
    assert t0 == pytest.approx(0.9)


def test_start_at_word_missing_occurrence_raises(tmp_path):
    words = [{"text": "go", "start_ms": 100}]
    (tmp_path / "words.json").write_text(json.dumps(words))
    spec = {"counter": {"at_word": {"words": "words.json", "word": "go", "occurrence": 2}}}
    with pytest.raises(cu.CountError):
        cu._start(spec, tmp_path)


def test_start_at_beat(tmp_path):
    grid = {"grid": {"t0": 0.1, "period": 0.5}}
    (tmp_path / "grid.json").write_text(json.dumps(grid))
    spec = {"counter": {"at_beat": {"grid": "grid.json", "n": 3}}}
    assert cu._start(spec, tmp_path) == pytest.approx(0.1 + 3 * 0.5)


@pytest.fixture
def tiny_spec(tmp_path):
    # half of the 1080x1920 production canvas: big enough that the label and the value stay OCR-separable,
    # small enough to render fast in a test
    spec = {"size": [540, 960], "fps": 10, "bg": "dark",
            "counter": {"at": 0.3, "from": 0, "to": 42, "dur": 0.6, "label": "example: widgets"}}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    return p, tmp_path


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_lands_exactly_on_b_and_passes_verify(tiny_spec):
    spec_path, root = tiny_spec
    out = root / "outputs" / "count.mp4"
    r = cu.render(spec_path, out, root)
    assert r["out"].exists()
    v = cu.verify(r["log"])
    assert v["ok"], v
    by_name = {c["name"]: c for c in v["checks"]}
    assert by_name["row1 final text"]["measured"] == "42"
    assert by_name["row1 backwards steps"]["measured"] == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_never_shows_value_outside_range_in_the_log(tiny_spec):
    spec_path, root = tiny_spec
    out = root / "outputs" / "count.mp4"
    r = cu.render(spec_path, out, root)
    m = json.loads(Path(r["log"]).read_text())
    vals = [Decimal(f["rows"][0]["value"]) for f in m["log"]]
    assert all(Decimal("0") <= v <= Decimal("42") for v in vals)
    assert vals == sorted(vals)  # counting up: never backwards


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_centre_does_not_drift(tiny_spec):
    spec_path, root = tiny_spec
    out = root / "outputs" / "count.mp4"
    r = cu.render(spec_path, out, root)
    v = cu.verify(r["log"])
    drift = next(c for c in v["checks"] if c["name"] == "row1 centre moves px")
    assert drift["measured"] <= 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_duration_too_short_for_hold_raises(tmp_path):
    spec = {"size": [320, 480], "fps": 10, "bg": "dark", "duration": 0.5,
            "counter": {"at": 0.3, "from": 0, "to": 42, "dur": 0.6}}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    with pytest.raises(cu.CountError):
        cu.render(p, tmp_path / "outputs" / "count.mp4", tmp_path)
