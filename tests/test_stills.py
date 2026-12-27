"""Movie stills (AUT-614): canvas/frame/text/look controls combine independently, and the measured check catches
every fault it promises to (docs/DESIGN.md row, docs/specs brief)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wonhee import service
from wonhee.edit import stills as S


@pytest.fixture
def big_jpg(tmp_path_factory) -> Path:
    """Big enough that a 1080-wide canvas never trips the upscale check, unlike the shared 160x200 tiny_jpg. Dark,
    so white text passes the contrast check without needing a shadow or outline."""
    out = tmp_path_factory.mktemp("bigimg") / "big.jpg"
    Image.new("RGB", (1600, 1200), (20, 24, 34)).save(out, quality=90)
    return out


def _spec(photo: Path, **kw) -> dict:
    base = {
        "canvas": "4:5",
        "frame": {"kind": "bars", "colour": "#000000"},
        "text": {"role": "subtitle_narrow", "colour": "#ffffff", "size_px": 46, "position": "over_photo"},
        "looks": [],
        "slides": [{"photos": [{"src": str(photo), "shape": "16:9"}],
                    "lines": [{"kind": "narration", "text": "a quiet street"}],
                    "facts": {"true": True, "source": "test"}}],
    }
    base.update(kw)
    return base


def test_canvas_sizes_resolve():
    assert S._size("4:5") == (1080, 1350)
    assert S._size("1080x1920") == (1080, 1920)
    with pytest.raises(ValueError):
        S._size("bogus")


def test_shape_aspects_resolve():
    assert S._aspect("16:9", 1.0) == pytest.approx(16 / 9)
    assert S._aspect("full", 0.8) is None
    assert S._aspect("1.5", 1.0) == pytest.approx(1.5)
    assert S._aspect("4x3", 1.0) == pytest.approx(4 / 3)


def test_minimum_renders_clean(big_jpg, tmp_path):
    """The minimum that wins: canvas, bars, dialogue, premise, one look."""
    spec = S.StillsSpec(**{
        "canvas": "4:5",
        "frame": {"kind": "bars", "colour": "#000000"},
        "text": {"role": "subtitle_narrow", "colour": "#ffffff", "size_px": 46, "position": "over_photo"},
        "looks": [{"name": "cinestill-800t", "strength": 0.5}],
        "slides": [
            {"photos": [{"src": str(big_jpg), "shape": "16:9"}],
             "frame": {"kind": "none"},
             "lines": [{"kind": "premise", "text": "a short premise line", "variant": "tight_centered",
                        "style": {"role": "subtitle_narrow", "size_px": 60, "position": "over_photo",
                                  "at": [0.5, 0.5], "align": "center"}}],
             "facts": {"true": True, "source": "test"}},
            {"photos": [{"src": str(big_jpg), "shape": "16:9"}],
             "lines": [{"kind": "dialogue", "turns": [["a", "you coming?"], ["b", "already there"]]}],
             "facts": {"true": True, "source": "test"}},
        ],
    })
    report = S.render_set(spec, tmp_path)
    assert report["fails"] == 0, report["slides"]
    im = Image.open(report["slides"][0]["png"])
    assert im.size == (1080, 1350)
    assert np.asarray(im).std() > 5
    assert Path(report["sheet"]).exists()
    assert (tmp_path / "check.json").exists()


@pytest.mark.parametrize("name", S.presets("look")["look"])
def test_every_look_preset_applies(tiny_jpg, tmp_path, name):
    patch = S.load_preset("look", name)
    spec = S.StillsSpec(**_spec(tiny_jpg, looks=[patch]))
    report = S.render_set(spec, tmp_path / name)
    assert Path(report["slides"][0]["png"]).exists()


@pytest.mark.parametrize("name", S.presets("frame")["frame"])
def test_every_frame_preset_applies(tiny_jpg, tmp_path, name):
    patch = S.load_preset("frame", name)
    spec = S.StillsSpec(**_spec(tiny_jpg, frame=patch))
    report = S.render_set(spec, tmp_path / name)
    assert report["fails"] == 0 or all(i[1] != "text_outside_canvas" for i in report["slides"][0]["issues"])


@pytest.mark.parametrize("name", S.presets("text")["text"])
def test_every_text_preset_applies(tiny_jpg, tmp_path, name):
    patch = S.load_preset("text", name)
    spec = S.StillsSpec(**_spec(tiny_jpg, text=patch))
    report = S.render_set(spec, tmp_path / name)
    assert Path(report["slides"][0]["png"]).exists()


def test_apply_preset_args_merges_in_order():
    out = S.apply_preset_args({}, ["frame/white", "look/vhs-tape"])
    assert out["frame"]["kind"] == "border"
    assert out["looks"][0]["name"] == "vhs"


def test_two_lines_sharing_a_position_stack_without_overlap(tiny_jpg, tmp_path):
    spec = S.StillsSpec(**_spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg), "shape": "16:9"}],
        "lines": [{"kind": "sfx", "text": "tram bell"}, {"kind": "narration", "text": "the city at midnight"}],
        "facts": {"true": True, "source": "test"},
    }]))
    img, report = S.render_slide(spec, spec.slides[0], 1)
    ys = sorted(p.centre[1] for p in report.placed_text)
    assert len(ys) == 2
    assert ys[1] - ys[0] > 20  # the two blocks do not sit on top of each other


def test_check_flags_over_twelve_words(tiny_jpg, tmp_path):
    spec = S.StillsSpec(**_spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg)}],
        "lines": [{"kind": "narration", "text": "one two three four five six seven eight nine ten eleven twelve thirteen"}],
        "facts": {"true": True, "source": "test"},
    }]))
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "over_twelve_words" in codes


def test_check_flags_missing_facts(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg)
    del raw["slides"][0]["facts"]
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "no_facts" in codes
    assert report["fails"] >= 1


def test_check_flags_person_recognizable(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg)
    raw["slides"][0]["facts"]["person"] = "recognizable"
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "person_recognizable" in codes


def test_check_flags_missing_glyphs(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg)}],
        "lines": [{"kind": "narration", "text": "你好"}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "missing_glyphs" in codes


def test_check_flags_upscale_over_1_5x(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, canvas="1920x1080", slides=[{
        "photos": [{"src": str(tiny_jpg), "shape": "full", "crop": {"zoom": 6}}],
        "frame": {"kind": "none"},
        "lines": [],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "upscaled" in codes


def test_check_flags_low_contrast(tmp_path):
    from PIL import Image as PILImage
    grey = tmp_path / "grey.jpg"
    PILImage.new("RGB", (1600, 1200), (128, 128, 128)).save(grey)
    raw = _spec(grey, text={"role": "subtitle_narrow", "colour": "#666666", "size_px": 46, "position": "over_photo",
                            "shadow": False, "outline_px": 0})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "low_contrast" in codes


def test_date_stamp_refused_without_exif_or_override(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, overlay={"date_stamp": True})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    assert any(i[1] == "overlay_refused" for i in report["slides"][0]["issues"])


def test_date_stamp_with_override_does_not_refuse(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, overlay={"date_stamp": True, "date_stamp_text": "12.26.2026"})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    assert not any(i[1] == "overlay_refused" for i in report["slides"][0]["issues"])


def test_two_photos_one_canvas(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg), "shape": "16:9"}, {"src": str(tiny_jpg), "shape": "16:9"}],
        "lines": [{"kind": "narration", "text": "two frames, one night"}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    assert Path(report["slides"][0]["png"]).exists()


@pytest.mark.parametrize("variant", ["justified", "tight_centered", "typed_cursor"])
def test_premise_variants_render(tiny_jpg, tmp_path, variant):
    raw = _spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg)}],
        "lines": [{"kind": "premise", "text": "a short premise", "variant": variant}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path / variant)
    assert Path(report["slides"][0]["png"]).exists()


def test_left_aligned_text_with_explicit_at_stays_on_canvas(big_jpg):
    """Regression: `at` names the alignment edge itself; it must not be treated as a wrap column's centre (that
    pushed a left-aligned line half its wrap width further left, off the left edge of the canvas)."""
    raw = _spec(big_jpg, canvas="16:9", slides=[{
        "photos": [{"src": str(big_jpg), "shape": "full"}],
        "lines": [{"kind": "narration", "text": "the last tram of the night",
                   "style": {"role": "subtitle_narrow", "colour": "#ffd94a", "size_px": 34,
                             "position": "over_photo", "at": [0.18, 0.85], "align": "left"}}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    p = report.placed_text[0]
    W = img.size[0]
    assert p.centre[0] == pytest.approx(0.18 * W)
    assert p.centre[0] >= 0
    assert p.centre[0] + p.width_px <= W


def test_second_lang_stacks_under_primary(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, slides=[{
        "photos": [{"src": str(tiny_jpg)}],
        "lines": [{"kind": "second_lang", "primary": "it is late", "secondary": "il est tard"}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    assert len(report.placed_text) == 2
    assert report.placed_text[1].centre[1] > report.placed_text[0].centre[1]


def test_service_stills_example_and_render(tiny_jpg, tmp_path, settings):
    ok, text = service.stills(settings, "example")
    assert ok and json.loads(text)["canvas"]
    ok, text = service.stills(settings, "example", preset=["list"])
    assert ok and "look" in json.loads(text)

    spec_dir = tmp_path / "set"
    spec_dir.mkdir()
    (spec_dir / "photo1.jpg").write_bytes(tiny_jpg.read_bytes())
    (spec_dir / "photo2.jpg").write_bytes(tiny_jpg.read_bytes())
    raw = json.loads((Path(S.__file__).with_name("stills_examples") / "starter.json").read_text())
    (spec_dir / "set.json").write_text(json.dumps(raw))
    ok, text = service.stills(settings, "render", str(spec_dir / "set.json"), out=str(spec_dir / "out"))
    assert "slide_01.png" in text
    ok2, text2 = service.stills(settings, "check", str(spec_dir / "out"))
    assert ok == ok2


def test_bad_spec_reports_cleanly(tmp_path, settings):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"canvas": "4:5", "slides": [], "bogus_field": 1}))
    ok, text = service.stills(settings, "render", str(bad))
    assert not ok and "bad spec" in text


def test_unknown_preset_raises():
    with pytest.raises(ValueError):
        S.load_preset("look", "no-such-look")
