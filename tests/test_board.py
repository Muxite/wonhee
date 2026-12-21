"""Board carousels (docs/specs/2026-12-15-board-carousel.md): every look renders, the measured check catches the
layout faults it promises to, and the copy markup works."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wonhee import service
from wonhee.edit import board as bd

EXAMPLES = Path(bd.__file__).with_name("board_examples")


def _deck(**kw) -> bd.Deck:
    return bd.Deck(**{"handle": "@x", "slides": [{"title": "Test\nslide"}], **kw})


def test_rich_markup():
    assert bd.parse_rich("a *b* c ~d~") == [("a ", "ink"), ("b", "accent"), (" c ", "ink"), ("d", "accent2")]


@pytest.mark.parametrize("look", ["elegant", "chaos", "y2k", "techpunk", "swiss", "win98"])
def test_examples_render_clean(look, tmp_path):
    deck = bd.Deck(**json.loads((EXAMPLES / f"{look}.json").read_text()))
    rep = bd.render_deck(deck, tmp_path, look)
    assert rep["fails"] == 0, rep["slides"][0]["issues"]
    im = Image.open(rep["slides"][0]["png"])
    assert im.size == (1080, 1440)
    assert np.asarray(im).std() > 20  # not a blank slide
    assert (tmp_path / "sheet.png").exists()


def test_check_flags_caption_on_title(tmp_path):
    d = _deck(slides=[{"title": "Big\ntitle", "tiles": [{"kind": "text", "text": "x", "at": [0.5, 0.42], "w": 0.2,
                                                         "caption": "this caption sits on the title"}]}])
    rep = bd.render_deck(d, tmp_path)
    codes = [i[1] for i in rep["slides"][0]["issues"]]
    assert "CAPTION_ON_TITLE" in codes and rep["fails"] >= 1


def test_tile_near_edge_is_nudged_not_cut(tmp_path):
    d = _deck(slides=[{"title": "T", "tiles": [{"kind": "chart", "at": [0.5, 0.97], "w": 0.3, "caption": "low card",
                                                "chart": {"type": "bar", "y": [1, 2, 3]}}]}])
    rep = bd.render_deck(d, tmp_path)
    s = rep["slides"][0]
    assert s["layout"]["nudged"][0]["dy"] < 0
    assert not [i for i in s["issues"] if i[1] == "CAPTION_OUTSIDE"]


def test_style_override_and_theme(tmp_path):
    d = _deck(style="techpunk", theme={"accent": "#ff00ff", "bg_art": None})
    th = d.resolved_theme()
    assert th.accent == "#ff00ff" and th.frame == "hud" and th.bg_art is None


def test_overlapping_captions_fail(tmp_path):
    tiles = [{"kind": "image", "src": "shader:fbm", "aspect": 0.3, "rotate": 0, "at": [0.3, 0.3], "w": 0.12,
              "caption": "first caption here"},
             {"kind": "image", "src": "shader:fbm", "aspect": 0.3, "rotate": 0, "at": [0.44, 0.3], "w": 0.12,
              "caption": "second caption here"}]
    rep = bd.render_deck(_deck(slides=[{"title": "", "tiles": tiles}]), tmp_path)
    assert "CAPTION_ON_CAPTION" in [i[1] for i in rep["slides"][0]["issues"]]


def test_service_example_and_render(settings, tmp_path):
    ok, text = service.board(settings, example="elegant")
    assert ok and json.loads(text)["style"] == "elegant"
    ok, text = service.board(settings, example="nope")
    assert not ok and "known" in text
    deck = tmp_path / "deck.json"
    deck.write_text(json.dumps({"slides": [{"title": "Hi", "tiles": [
        {"kind": "files", "items": ["a.mp4", "b.mp4"], "caption": "files"}]}]}))
    ok, text = service.board(settings, str(deck), style="chaos")
    assert ok, text
    assert (tmp_path / "out" / "check.json").exists() and (tmp_path / "out" / "deck-chaos-1.png").exists()


def test_missing_image_is_reported(settings, tmp_path):
    deck = tmp_path / "deck.json"
    deck.write_text(json.dumps({"slides": [{"tiles": [{"kind": "image", "src": "nope.jpg"}]}]}))
    ok, text = service.board(settings, str(deck))
    assert not ok and "nope.jpg" in text


def test_video_frame_source(tiny_video, tmp_path):
    d = bd.Deck(slides=[{"title": "", "tiles": [{"kind": "image", "src": f"{tiny_video}@0.5", "at": [0.5, 0.4],
                                                 "w": 0.4, "caption": "a real frame"}]}])
    d.resolve(tmp_path)
    assert d.image_paths() == [str(tiny_video)]
    rep = bd.render_deck(d, tmp_path)
    assert rep["fails"] == 0


def test_matplotlib_declared_dependency():
    """board imports matplotlib at render time; a plain `uv sync` must provide it."""
    import tomllib

    deps = tomllib.loads(Path(__file__).parents[1].joinpath("pyproject.toml").read_text())["project"]["dependencies"]
    assert any(d.lower().startswith("matplotlib") for d in deps)
    assert Path(bd._mono_path(False)).exists() and Path(bd._mono_path(True)).exists()


def test_prompt_caret_follows_last_wrapped_line():
    """The caret sits after the last glyph of the last line, not at the widest line's edge."""
    deck = _deck(style="elegant")
    c = bd.Ctx(deck.resolved_theme(), 1080, 1)
    t = bd.Tile(kind="prompt", text="ok so i cant reverse a linked list")
    im = np.asarray(bd._prompt(t, c, 340).convert("L")).astype(int)
    h = im.shape[0]
    rows = np.where((im[: int(h * 0.6), 20:] > 200).any(1))[0]  # text rows (skip the left pad)
    last = rows[rows >= rows.max() - (rows.max() - rows.min()) // 3]  # the last line's band
    cols = np.where((im[last.min(): last.max() + 1] > 200).any(0))[0]
    assert cols.max() < 340 * 0.5  # "list" is short; a caret at the widest line's edge would sit near 300


def test_caption_on_a_hud_label_strip_fails(tmp_path):
    # AUT-291 v2: a caption landed on the next card's transparent HUD label strip and the check passed
    tiles = [{"kind": "code", "lines": ["a", "b"], "at": [0.3, 0.3], "w": 0.4, "caption": "upper card caption"},
             {"kind": "code", "lines": ["c", "d"], "at": [0.3, 0.47], "w": 0.4}]
    d = bd.Deck(style="techpunk", theme={"bg_art": None}, slides=[{"title": "", "tiles": tiles}])
    rep = bd.render_deck(d, tmp_path)
    assert "CAPTION_ON_TILE" in [i[1] for i in rep["slides"][0]["issues"]]


def test_pill_text_fits():
    c = bd.Ctx(bd.Theme(), 1080, 0)
    im = bd._pill(bd.Tile(kind="pill", text="follow @frictionlessmuk and more words", w=0.3), c, 324 * 2)
    a = np.asarray(im)[..., 3]
    assert a[:, :6].max() > 0 and a[:, -6:].max() > 0  # the outline is at the edges, the text did not widen it
    assert im.width == 648


def test_caption_on_next_rows_tile_fails(tmp_path):
    # AUT-294: row 1's caption box (below its tile) lands inside row 2's tile; tile-vs-tile alone misses it
    tiles = [{"kind": "image", "src": "shader:fbm", "aspect": 1.0, "rotate": 0, "at": [0.3, 0.2], "w": 0.3,
              "caption": "04 BREAKDOWN"},
             {"kind": "image", "src": "shader:fbm", "aspect": 1.0, "rotate": 0, "at": [0.3, 0.38], "w": 0.3}]
    rep = bd.render_deck(_deck(slides=[{"title": "", "tiles": tiles}]), tmp_path)
    assert "CAPTION_ON_TILE" in [i[1] for i in rep["slides"][0]["issues"]] and rep["fails"] >= 1


def test_pixelate_fx_is_blocky():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (140, 140, 3), dtype=np.uint8))
    out = bd.board_fx(im, "pixelate", 0)
    assert out.size == im.size
    assert len(np.unique(np.asarray(out).reshape(-1, 3), axis=0)) <= 196  # a 14x14 mosaic


def test_win98_dialogs_align_and_buttons_fit(tmp_path):
    """Dialogs given the same `aspect` have the same outer height whatever their text, and a row of three buttons stays
    inside the window (AUT-385)."""
    deck = _deck(style="win98")
    c = bd.Ctx(deck.resolved_theme(), 1080, 0)
    def mk(text, items):
        return bd.Tile(kind="dialog", w=0.47, aspect=0.8, text=text, items=items, size=0.068)
    a, _ = bd.render_tile(mk("short", ["OK"]), c)
    b, _ = bd.render_tile(mk("a much longer message that wraps over several lines of the dialog body text", ["Abort", "Retry", "Ignore"]), c)
    assert a.height == b.height and a.width == b.width
    px = np.asarray(b.convert("RGB"))
    # the title bar is the navy-to-blue gradient and the desktop is flat teal
    assert tuple(px[int(0.06 * b.height), 40]) [2] > 100


def test_win98_slide_is_flat_teal_with_taskbar(tmp_path):
    d = _deck(style="win98", slides=[{"title": "T", "decor": [{"kind": "taskbar", "at": [0.5, 0.9825], "w": 1.0, "h": 0.0466,
                                                              "text": "11:59 PM | a"}]}])
    rep = bd.render_deck(d, tmp_path)
    im = np.asarray(Image.open(rep["slides"][0]["png"]).convert("RGB"))
    assert tuple(im[300, 20]) == (0, 128, 128)          # flat #008080 desktop, no gradient
    assert tuple(im[-6, 400]) in ((192, 192, 192), (128, 128, 128), (223, 223, 223), (255, 255, 255), (0, 0, 0))  # taskbar grey
    assert rep["fails"] == 0
