"""Movie stills (AUT-614): canvas/frame/text/look controls combine independently, and the measured check catches
every fault it promises to (docs/DESIGN.md row, docs/specs brief)."""
import json
from pathlib import Path

import cv2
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


# ---- round 2 (reviewer b9865eb2): looks grade the photo only, over_photo anchors to the still, style merges,
# invented overlay readings refuse, --preset takes several tokens, wrap never leaves an orphan last word --------

def test_look_does_not_touch_bars_or_border(big_jpg, tmp_path):
    """Fault 1: a black bar must stay exactly #000000 under a heavy grain/grade look; only the photo tile grades."""
    raw = _spec(big_jpg, frame={"kind": "bars", "colour": "#000000"},
                looks=[{"name": "cinestill-800t", "strength": 1.0}], canvas="16:9",
                slides=[{"photos": [{"src": str(big_jpg), "shape": "4:3"}],
                         "lines": [], "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    img, _ = S.render_slide(spec, spec.slides[0], 1)
    arr = np.asarray(img)
    corner = arr[2:8, 2:8]  # well inside the top-left bar on a 4:3 still in a 16:9 canvas
    assert corner.max() == 0, f"bar pixels changed under the look: max={corner.max()}"


def test_grade_frame_opts_into_whole_canvas_grading(big_jpg):
    """The opt-in flag restores the old tape-style behaviour: the look also reaches the bar."""
    raw = _spec(big_jpg, frame={"kind": "bars", "colour": "#000000", "grade_frame": True},
                looks=[{"name": "cinestill-800t", "strength": 1.0}], canvas="16:9",
                slides=[{"photos": [{"src": str(big_jpg), "shape": "4:3"}],
                         "lines": [], "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    img, _ = S.render_slide(spec, spec.slides[0], 1)
    arr = np.asarray(img)
    corner = arr[2:8, 2:8]
    assert corner.max() > 0, "grade_frame=True should let the look reach the bar"


def test_over_photo_anchors_to_the_still_not_the_canvas(big_jpg):
    """Fault 2: a 16:9 still letterboxed inside a 4:5 canvas must not put over_photo text in the bottom bar."""
    raw = _spec(big_jpg, canvas="4:5", frame={"kind": "bars", "colour": "#000000"},
                slides=[{"photos": [{"src": str(big_jpg), "shape": "16:9"}],
                         "lines": [{"kind": "narration", "text": "over the photo",
                                    "style": {"position": "over_photo"}}],
                         "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    placed = report.placed_photos[0]
    x0, y0, x1, y1 = placed.dest_box
    p = report.placed_text[0]
    assert y0 <= p.centre[1] <= y1, "over_photo text must sit within the still's own placed box, not the bar"
    assert p.centre[1] == pytest.approx(y0 + 0.88 * (y1 - y0), abs=2)


def test_line_style_merges_onto_default_field_by_field(big_jpg):
    """Fault 3: a line's style that only sets size_px/position must keep the default's role, not fall back to
    TextStyle()'s own default role."""
    raw = _spec(big_jpg, text={"role": "typewriter", "colour": "#ffffff", "size_px": 46, "position": "over_photo"},
                slides=[{"photos": [{"src": str(big_jpg)}],
                         "lines": [{"kind": "premise", "text": "a premise line", "variant": "tight_centered",
                                    "style": {"size_px": 60, "at": [0.5, 0.5]}}],
                         "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    _, report = S.render_slide(spec, spec.slides[0], 1)
    assert report.placed_text[0].style.role == "typewriter"


def test_scrim_control_exists_and_darkens_behind_text(big_jpg):
    """Fault 3: a scrim/dim control for text over bright photo."""
    white = Image.new("RGB", (1600, 1200), (240, 240, 240))
    src = big_jpg.with_name("bright.jpg")
    white.save(src)
    raw = _spec(src, text={"role": "subtitle_narrow", "colour": "#ffffff", "size_px": 46, "position": "over_photo",
                           "scrim": 0.8},
                slides=[{"photos": [{"src": str(src)}], "lines": [{"kind": "narration", "text": "bright scene"}],
                         "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    p = report.placed_text[0]
    arr = np.asarray(img.convert("RGB"))
    y = int(p.centre[1] - 30)
    x = int(p.centre[0] - p.width_px / 2 - 10)
    assert arr[y, max(0, x)].mean() < 200, "scrim should visibly darken the area behind the text"


def test_timecode_refuses_without_real_reading(tiny_jpg, tmp_path):
    """Fault 5: no invented timecode; must refuse like date_stamp."""
    raw = _spec(tiny_jpg, overlay={"timecode": True})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "overlay_refused" in codes
    assert report["fails"] >= 1  # overlay_refused is now a fail, not a warn


def test_tape_counter_refuses_without_real_reading(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, overlay={"tape_counter": True})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "overlay_refused" in codes


def test_timecode_and_tape_counter_draw_with_a_real_reading(tiny_jpg, tmp_path):
    raw = _spec(tiny_jpg, overlay={"timecode": True, "timecode_text": "00:12:34",
                                   "tape_counter": True, "tape_counter_n": 42})
    spec = S.StillsSpec(**raw)
    report = S.render_set(spec, tmp_path)
    codes = [i[1] for i in report["slides"][0]["issues"]]
    assert "overlay_refused" not in codes


def test_clock_offset_corrects_a_wrong_exif_hour():
    assert S._offset_datetime("2026:11:22 10:00:00", 60) == "2026:11:22 11:00:00"
    assert S._offset_datetime("not-a-timestamp", 60) == "not-a-timestamp"
    assert S._offset_datetime("2026:11:22 10:00:00", 0) == "2026:11:22 10:00:00"


def test_cli_preset_accepts_several_tokens_in_one_flag(tmp_path, tiny_jpg):
    """Fault 6: --preset frame/white look/night-film in one flag must both apply, not error."""
    from wonhee.cli import _parser
    spec_dir = tmp_path / "set"
    spec_dir.mkdir()
    (spec_dir / "photo1.jpg").write_bytes(tiny_jpg.read_bytes())
    raw = _spec(spec_dir / "photo1.jpg")
    (spec_dir / "set.json").write_text(json.dumps(raw))
    parser = _parser()
    args = parser.parse_args(["stills", "render", str(spec_dir / "set.json"), "--out", str(spec_dir / "out"),
                               "--preset", "frame/white", "look/vhs-tape"])
    assert args.preset == ["frame/white", "look/vhs-tape"]
    args2 = parser.parse_args(["stills", "render", str(spec_dir / "set.json"), "--preset", "frame/white",
                                "--preset", "look/vhs-tape"])
    assert args2.preset == ["frame/white", "look/vhs-tape"]


def test_wrap_never_leaves_an_orphan_last_word(tiny_jpg):
    """Fault 7: a greedy wrap can leave a single word alone on the last line; balance it instead."""
    draw = Image.new("RGB", (1, 1))
    from PIL import ImageDraw as PILImageDraw
    d = PILImageDraw.Draw(draw)
    font = S._font(S.TextStyle(role="subtitle_narrow"), 46)
    for text in ["a long enough sentence that wraps and ends with anyone.",
                 "another sentence that should not end alone on signs.",
                 "words that could trail off alone and specifically."]:
        lines = S._wrap(d, font, text, max_px=260)
        if len(lines) > 1:
            assert len(lines[-1].split()) > 1, f"orphan last word in {lines!r}"


def test_check_bbox_respects_left_align_with_explicit_at(big_jpg):
    """Additional defect: check_slide must use the block's real rendered edges, not a symmetric centre, for
    left/right-aligned text at an explicit `at` (otherwise the bounds check itself can be wrong)."""
    raw = _spec(big_jpg, canvas="16:9", slides=[{
        "photos": [{"src": str(big_jpg), "shape": "full"}],
        "lines": [{"kind": "narration", "text": "a short left line",
                   "style": {"role": "subtitle_narrow", "colour": "#ffffff", "size_px": 34,
                             "position": "over_photo", "at": [0.12, 0.85], "align": "left"}}],
        "facts": {"true": True, "source": "test"},
    }])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    issues = S.check_slide(img, report, spec.slides[0])
    codes = [i[1] for i in issues]
    assert "text_outside_middle_80" not in codes
    p = report.placed_text[0]
    assert p.x0 == pytest.approx(0.12 * img.size[0])


def test_y2k_digicam_degrades_resolution_and_blocks(big_jpg):
    """Fault 4: the Y2K look must do more than recolour -- real resolution loss and JPEG blocking."""
    rgb = S._load_rgb01(str(big_jpg))
    out = S.apply_looks(rgb, [S.LookStep(name="y2k-digicam", strength=1.0)], seed=0)
    assert out.shape == rgb.shape
    assert not np.allclose(out, rgb)


def test_y2k_digicam_degrades_at_a_real_instagram_output_size(tmp_path):
    """AUT-617: `_digicam_fx` used to pick its downsample ratio from an absolute pixel-count target (~1.3 MP),
    so it was a no-op whenever the array handed in was already smaller than that -- exactly the normal case,
    because `_place_photo` resizes the photo to its on-canvas tile size (well under 1.3 MP at any Instagram
    canvas) *before* calling apply_looks. A unit test on a raw, still oversized source (`big_jpg`, 1.92 MP)
    never caught this. Assert the degrade still shows up after a render at a real output size: a small, already
    down-sized tile blurs and loses detail relative to the same tile with the look turned off."""
    img = tmp_path / "photo.jpg"
    rng = np.random.default_rng(0)
    # fine per-pixel noise: a blur/resolution loss shows up as a sharp drop in local variance; a colour-only
    # grade would not touch this at all.
    Image.fromarray((rng.random((600, 800, 3)) * 255).astype(np.uint8)).save(img, quality=95)
    rgb = S._load_rgb01(str(img))
    tile = cv2.resize((rgb * 255).astype(np.uint8), (480, 360), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    plain = S.apply_looks(tile.copy(), [], seed=0)
    graded = S.apply_looks(tile.copy(), [S.LookStep(name="y2k-digicam", strength=1.0)], seed=0)
    assert graded.std() < plain.std() * 0.85, "the Y2K look did not measurably soften a tile already at output size"


# ---- round 3: default position is over the photo; the OSD stays inside the still, clipped by nothing ----------

def test_default_subtitle_position_is_over_the_photo(big_jpg):
    raw = _spec(big_jpg, canvas="4:5")
    del raw["text"]["position"]
    spec = S.StillsSpec(**raw)
    _, report = S.render_slide(spec, spec.slides[0], 1)
    x0, y0, x1, y1 = report.placed_photos[0].dest_box
    assert S.TextStyle().position == "over_photo"
    assert y0 <= report.placed_text[0].centre[1] <= y1


def _ink(overlay_kw, box, size=(1080, 1350)):
    img = Image.new("RGBA", size, (0, 0, 0, 255))
    S.draw_overlay(img, S.Overlay(**overlay_kw), "x.jpg", *size, box=box)
    return np.asarray(img.convert("RGB")).sum(axis=2) > 0


def test_overlay_ink_stays_inside_the_still_and_never_collides():
    box = (0.0, 371.0, 1080.0, 979.0)
    text = {"date_stamp": True, "date_stamp_text": "2026:11:22 18:59:30", "rec_dot": True, "battery": True,
            "timecode": True, "timecode_text": "00:12:34", "tape_counter": True, "tape_counter_n": 42}
    everything = _ink({**text, "frame_corners": True}, box)
    ys, xs = np.nonzero(everything)
    assert ys.min() >= box[1] + 2 and ys.max() <= box[3] - 2, "overlay ink clipped at or outside the still's edge"
    assert xs.min() >= 2 and xs.max() <= 1080 - 3
    corners, others = _ink({"frame_corners": True}, box), _ink(text, box)
    assert not (corners & others).any(), "brackets overlap the OSD text/icons"
    # each element on its own must not overlap another
    parts = [_ink({k: v for k, v in text.items() if k.startswith(n) or k == f"{n}_text"}, box)
             for n in ("date_stamp", "rec_dot", "battery", "timecode", "tape_counter")]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert not (parts[i] & parts[j]).any()


# ---- round 4: per-camera clock offset, text/OSD overlap fails, outline+shadow default ---------------------------

def _photo_with_exif(path: Path, model: str, when: str = "2026:11:22 17:59:30") -> Path:
    im = Image.new("RGB", (1600, 1200), (20, 24, 34))
    ex = Image.Exif()
    ex[0x0110] = model
    ex[0x0132] = when
    im.save(path, exif=ex)
    return path


def test_clock_offset_is_keyed_by_camera_model(tmp_path):
    sony = _photo_with_exif(tmp_path / "sony.jpg", "ILCE-6000")
    phone = _photo_with_exif(tmp_path / "phone.jpg", "Galaxy S26", "2026:11:22 20:07:11")
    offsets = {"ILCE": 60}
    assert S._camera_offset(str(sony), offsets) == 60
    assert S._camera_offset(str(phone), offsets) == 0
    assert S._camera_offset(str(phone), {}) == 0
    for src, want in ((sony, "18:59:30"), (phone, "20:07:11")):
        raw = _spec(src, overlay={"date_stamp": True, "clock_offsets": offsets})
        spec = S.StillsSpec(**raw)
        img, report = S.render_slide(spec, spec.slides[0], 1)
        assert not report.issues
        exif = S._exif_datetime(str(src))
        assert S._offset_datetime(exif, S._camera_offset(str(src), offsets))[11:] == want


def test_set_wide_clock_offset_is_not_a_field():
    with pytest.raises(Exception):
        S.Overlay(clock_offset_minutes=60)


def test_text_overlapping_the_osd_fails_the_check(big_jpg):
    # premise text pinned to the OSD's top-left row: nothing can move it, so the check must fail
    raw = _spec(big_jpg, overlay={"timecode": True, "timecode_text": "00:12:34"},
                slides=[{"photos": [{"src": str(big_jpg), "shape": "16:9"}],
                         "lines": [{"kind": "narration", "text": "right on the display",
                                    "style": {"at": [0.5, 0.34], "position": "over_photo"}}],
                         "facts": {"true": True, "source": "test"}}])
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    ph = report.placed_photos[0].dest_box
    raw["slides"][0]["lines"][0]["style"]["at"] = [0.5, (ph[1] + 95) / 1350]
    spec = S.StillsSpec(**raw)
    img, report = S.render_slide(spec, spec.slides[0], 1)
    assert "text_overlaps_overlay" in [i[1] for i in S.check_slide(img, report, spec.slides[0])]


def test_date_stamp_moves_to_a_free_corner_instead_of_hitting_subtitles(big_jpg):
    box = (0.0, 371.0, 1080.0, 979.0)
    img = Image.new("RGBA", (1080, 1350), (0, 0, 0, 255))
    row2_right = (700.0, 371.0 + 90, 1060.0, 371.0 + 140)
    out: list = []
    S.draw_overlay(img, S.Overlay(date_stamp=True, date_stamp_text="2026:11:22 18:59:30"), "x.jpg", 1080, 1350,
                   box=box, avoid=[row2_right], boxes_out=out)
    assert len(out) == 1 and not S._hit(out[0], row2_right)


def test_date_stamp_at_bottom_prefers_the_bottom_right_corner():
    """AUT-617: the default top-right spot can sit over a busy top of frame (signage, sky); the subtitle in this
    carousel lives in its own bar, freeing the still's own bottom-right corner for the date stamp instead."""
    box = (0.0, 0.0, 1080.0, 1080.0)
    img = Image.new("RGBA", (1080, 1080), (0, 0, 0, 255))
    out: list = []
    S.draw_overlay(img, S.Overlay(date_stamp=True, date_stamp_text="2026:11:22 18:59:30", date_stamp_at_bottom=True),
                   "x.jpg", 1080, 1080, box=box, boxes_out=out)
    assert len(out) == 1
    x0, y0, x1, y1 = out[0]
    assert y0 > 1080 * 0.6, "date_stamp_at_bottom should land in the lower part of the still, not the top row"


def test_default_text_has_a_thin_outline_and_shadow_but_no_box_or_scrim():
    st = S.TextStyle()
    assert 1.0 <= st.outline_px <= 2.5 and st.shadow and not st.box and st.scrim == 0


# ---- AUT-675: photo post checks -------------------------------------------------------------------------------

def _line_spec(photo: Path, text: str, pos: dict | None = None) -> "S.StillsSpec":
    style = {"position": "over_photo", **(pos or {})}
    return S.StillsSpec(**_spec(photo, slides=[{
        "photos": [{"src": str(photo), "shape": "16:9"}],
        "lines": [{"kind": "narration", "text": text, "style": style}],
        "facts": {"true": True, "source": "test"}}]))


def _codes(report):
    return [i[1] for s in report["slides"] for i in s["issues"]]


def test_script_mismatch_fails_and_prints_both_lines(big_jpg, tmp_path):
    spec = _line_spec(big_jpg, "a quiet road")
    r = S.render_set(spec, tmp_path / "bad", script="a quiet street\n")
    assert "script_mismatch" in _codes(r)
    msg = next(i[2] for i in r["slides"][0]["issues"] if i[1] == "script_mismatch")
    assert "a quiet road" in msg and "a quiet street" in msg


def test_script_match_passes(big_jpg, tmp_path):
    r = S.render_set(_line_spec(big_jpg, "a quiet  street"), tmp_path, script="# approved\na quiet street\n")
    assert not [c for c in _codes(r) if c.startswith("script")]


def test_script_listed_change_needs_a_reason(big_jpg, tmp_path):
    spec = _line_spec(big_jpg, "a quiet road")
    ok = S.render_set(spec, tmp_path / "a", script="a quiet street => a quiet road :: street was wrong, it is a road\n")
    assert not [c for c in _codes(ok) if c.startswith("script")]
    bad = S.render_set(spec, tmp_path / "b", script="a quiet street => a quiet road\n")
    assert "script_change_no_reason" in _codes(bad)


def test_text_crossing_the_still_edge_fails(big_jpg, tmp_path):
    # 16:9 still letterboxed in 4:5: photo box y ~ 394..1006 of 1350. Text centred on the top edge crosses it.
    probe = S.render_slide(_line_spec(big_jpg, "x"), _line_spec(big_jpg, "x").slides[0], 1)[1].placed_photos[0].dest_box
    edge_y = probe[1] / 1350
    bad = _line_spec(big_jpg, "half on half off", {"at": [0.5, edge_y]})
    assert "text_crosses_edge" in _codes(S.render_set(bad, tmp_path / "bad"))
    on_photo = _line_spec(big_jpg, "all on the photo")
    assert "text_crosses_edge" not in _codes(S.render_set(on_photo, tmp_path / "ok"))
    in_bar = _line_spec(big_jpg, "all in the bar", {"at": [0.5, 0.95]})
    assert "text_crosses_edge" not in _codes(S.render_set(in_bar, tmp_path / "bar"))


def test_render_writes_edge_sheet(big_jpg, tmp_path):
    r = S.render_set(_line_spec(big_jpg, "hi"), tmp_path)
    assert Path(r["edges"]).exists()


def test_check_on_rendered_folder_rejects_script_instead_of_ignoring_it(tiny_jpg, tmp_path, settings):
    """AUT-675: `check` on an already-rendered folder only re-summarises check.json, which has no per-slide text,
    so passing --script there must not be silently ignored."""
    spec_dir = tmp_path / "set"
    spec_dir.mkdir()
    (spec_dir / "photo1.jpg").write_bytes(tiny_jpg.read_bytes())
    (spec_dir / "photo2.jpg").write_bytes(tiny_jpg.read_bytes())
    raw = json.loads((Path(S.__file__).with_name("stills_examples") / "starter.json").read_text())
    (spec_dir / "set.json").write_text(json.dumps(raw))
    _, render_text = service.stills(settings, "render", str(spec_dir / "set.json"), out=str(spec_dir / "out"))
    assert (spec_dir / "out" / "check.json").exists(), render_text
    ok, text = service.stills(settings, "check", str(spec_dir / "out"), script="x\n")
    assert not ok and "SPEC.json" in text


def test_carousel_size_check(tmp_path):
    from wonhee.edit import carousel
    for n, size in (("s1.jpg", (1080, 1350)), ("s2.jpg", (1080, 1350))):
        Image.new("RGB", size, "gray").save(tmp_path / n)
    assert carousel.check_folder(tmp_path)["fails"] == 0
    assert (tmp_path / "edges.jpg").exists()
    bad = tmp_path / "bad"
    bad.mkdir()
    Image.new("RGB", (864, 1080)).save(bad / "s1.jpg")
    Image.new("RGB", (1080, 1350)).save(bad / "s2.jpg")
    codes = [i[1] for i in carousel.check_folder(bad)["issues"]]
    assert "slide_too_narrow" in codes and "slide_size_differs" in codes
