"""Wrapped-style story cards: layout engine, gradient loop, spec validation, service. Spec:
docs/specs/2026-12-02-wrapped-cards.md."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from wonhee import service
from wonhee.edit import wrapped as wr


def _meme(path):
    Image.new("RGB", (400, 300), (250, 200, 0)).save(path)
    return str(path)


def test_render_is_story_sized_and_deterministic(tmp_path):
    c = wr.Card(template="profile", image=_meme(tmp_path / "m.png"), seed=2)
    a, b = wr.render(c), wr.render(c)
    assert a.size == (1080, 1920) and a.mode == "RGB"
    assert a.tobytes() == b.tobytes()


def test_picture_fills_its_slot(tmp_path):
    im = wr.render(wr.Card(template="stats", image=_meme(tmp_path / "m.png")))
    x0, y0, s = wr.SQUARE
    assert np.asarray(im)[y0 + s // 2, x0 + s // 2].tolist() == [250, 200, 0]
    im = wr.render(wr.Card(template="profile", image=_meme(tmp_path / "m.png")))
    cx, cy, _ = wr.CIRCLE
    assert np.asarray(im)[cy, cx].tolist() == [250, 200, 0]


def test_gradient_loop_closes():
    for kind in ("blob", "holo"):
        a, b = wr.gradient(kind, 1, 0.0), wr.gradient(kind, 1, 1.0)
        assert np.abs(a - b).max() < 1.0
        assert np.abs(a - wr.gradient(kind, 1, 0.5)).mean() > 2.0  # and it actually moves


def test_wrap_and_ellipsize():
    f = wr.sans("ExtraBold", 68)
    assert wr.wrap("Open Relationship", f, 440, wr.TRACK_VALUE) == ["Open", "Relationship"]
    s = wr.ellipsize("A Song With A Very Long Title Indeed", f, 300)
    assert s.endswith("...") and wr.text_width(s, f) <= 300


def test_card_rejects_bad_input():
    with pytest.raises(ValidationError):
        wr.Card(template="profile", accent="mauve")
    with pytest.raises(ValidationError):
        wr.Card(template="profile", colour="green")
    assert wr.Card(template="stats", accent="#112233").rgb() == (0x11, 0x22, 0x33)
    with pytest.raises(ValueError):
        wr.render(wr.Card(template="stats", fields={"left_list": ["Top", list("abcdef")]}))


def test_caption_sits_under_picture_and_wraps_lines():
    im, (x, y) = wr.caption_layer(wr.Caption(text="one\nlonger line"), default_y=868)
    assert y == 868 and im.size[1] > 2 * 62
    assert abs(x + im.size[0] / 2 - 540) <= 1


def test_service_example_and_render(settings, tmp_path):
    ok, text = service.wrapped(settings, example="profile")
    spec = json.loads(text)
    assert ok and spec["template"] == "profile"
    _meme(tmp_path / "meme.jpg")  # the example's relative image, next to the spec
    (tmp_path / "card.json").write_text(json.dumps([spec, service.WRAPPED_EXAMPLES["stats"]]))
    ok, text = service.wrapped(settings, str(tmp_path / "card.json"), out=str(tmp_path / "o"))
    assert ok, text
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["card-1.png", "card-2.png"]


def test_service_reports_missing_image(settings, tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"template": "stats", "image": "nope.png"}))
    ok, text = service.wrapped(settings, str(tmp_path / "c.json"), out=str(tmp_path))
    assert not ok and "nope.png" in text


def test_video_is_written(tmp_path):
    out = tmp_path / "c.mp4"
    info = wr.render_video(wr.Card(template="stats"), out, seconds=0.2, fps=10)
    assert info["frames"] == 2 and out.stat().st_size > 0
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            str(out)], capture_output=True, text=True).stdout.strip()
    assert probe == "1080,1920"


def test_songs_rows_shrink_and_use_their_own_pictures(tmp_path):
    rows = [[f"song {i}", f"artist {i}", _meme(tmp_path / f"{i}.png")] for i in range(5)]
    im = np.asarray(wr.render(wr.Card(template="songs", fields={"items": rows})))
    top, side, shrink, gap = wr.SONG_ROWS
    for i in range(5):
        sd = side - i * shrink
        assert im[top + sd // 2, 140 + sd // 2].tolist() == [250, 200, 0]
        top += sd + gap
    with pytest.raises(ValueError):
        wr.render(wr.Card(template="songs", fields={"items": rows + rows[:1]}))


def test_artist_card_is_tilted_and_holds_the_picture(tmp_path):
    im = np.asarray(wr.render(wr.Card(template="artist", image=_meme(tmp_path / "m.png"), fields={"name": ["K8S"]})))
    cx, cy, _ = wr.ART["circle"]
    assert np.abs(im[cy, cx].astype(int) - [250, 200, 0]).max() < 12  # the tilt resamples the centre slightly
    with pytest.raises(ValueError):
        wr.render(wr.Card(template="artist", fields={"stats": [["a", "1"], ["b", "2"], ["c", "3"]]}))


def test_service_resolves_row_pictures_next_to_the_spec(settings, tmp_path):
    _meme(tmp_path / "cover1.jpg")
    (tmp_path / "s.json").write_text(json.dumps(service.WRAPPED_EXAMPLES["songs"]))
    ok, text = service.wrapped(settings, str(tmp_path / "s.json"), out=str(tmp_path / "o"))
    assert ok, text
    (tmp_path / "bad.json").write_text(json.dumps({"template": "songs", "fields": {"items": [["a", "b", "x.png"]]}}))
    ok, text = service.wrapped(settings, str(tmp_path / "bad.json"), out=str(tmp_path / "o"))
    assert not ok and "x.png" in text


def test_post_is_four_by_five_and_keeps_the_whole_card():
    story = wr.render(wr.Card(template="stats"))
    post = wr.to_post(story)
    assert post.size == (1080, 1350)
    # the card's centre column lands in the middle of the post, unrotated and uncropped
    assert np.abs(np.asarray(post)[675, 540].astype(int) - np.asarray(story)[960, 540]).max() < 30


def test_brick_fills_the_area_and_refuses_too_much_text():
    im = wr.render(wr.Card(template="brick", fields={"lines": ["I love docker."] * 20}))
    a = np.asarray(im)
    side, top, bottom = wr.BRICK
    dark = (a[top:bottom, side:W - side].sum(2) < 30).mean()  # black label boxes cover much of the area
    assert dark > 0.2
    with pytest.raises(ValueError):
        wr.render(wr.Card(template="brick", fields={"lines": ["I love docker."] * 2000}))


W = wr.W
