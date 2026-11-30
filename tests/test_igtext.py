"""Instagram-style caption previews and slot planning (reel engine redesign › 3.4)."""
import numpy as np
import pytest

from wonhee.edit import igtext


def _alpha(text, style="classic", mode="label_white"):
    return np.asarray(igtext.render(text, style, mode).image)[..., 3]


def test_label_is_one_merged_shape():
    import cv2
    a = _alpha("a short line\nand a much much longer second line\nthird")
    n, _ = cv2.connectedComponents((a > 128).astype(np.uint8))
    assert n == 2  # background + one label


def test_concave_fillet_at_a_width_step():
    # Line 1 narrow, line 2 wide: just outside line 1's box, at the join, the closing fills a rounded inner corner.
    blk = igtext.render("ab\nabcdefghijklmnop", "classic", "label_white")
    a = np.asarray(blk.image)[..., 3]
    st = igtext.STYLES["classic"]
    f = igtext._font("classic")
    w1 = f.getlength("ab")
    x_edge = int((blk.image.width - w1) / 2 - st.pad_x)  # left edge of line 1's box
    rows = np.where(a[:, x_edge - 3] > 128)[0]  # a column just left of line 1's box
    full = np.where(a[:, 5] > 128)[0]  # a column inside line 2's box only
    assert rows.min() < full.min()  # the fillet reaches above where line 2's own box starts


def test_wrap_respects_width_and_breaks():
    lines = igtext.wrap("word " * 40, "classic")
    f = igtext._font("classic")
    assert len(lines) > 3 and all(f.getlength(ln) <= 0.80 * 1080 + 1 for ln in lines)
    assert igtext.wrap("one\ntwo", "modern") == ["one", "two"]


@pytest.mark.parametrize("mode", igtext.MODES)
def test_every_mode_renders(mode):
    assert _alpha("hello there", "modern", mode).max() == 255


def test_choose_mode():
    flat_bright = np.full((100, 400, 3), 220, np.uint8)
    flat_dark = np.full((100, 400, 3), 30, np.uint8)
    busy = (np.indices((100, 400)).sum(0) % 6 < 3).astype(np.uint8)[..., None].repeat(3, 2) * 200
    assert igtext.choose_mode(flat_bright)[0] == "plain_black"
    assert igtext.choose_mode(flat_dark)[0] == "plain_white"
    assert igtext.choose_mode(busy)[0].startswith("label")


def test_choose_style():
    assert igtext.choose_style("it's going well") == "classic"
    assert igtext.choose_style("x " * 50) == "modern"


def test_plan_slot_avoids_subject_and_busy_areas():
    h, w = 1920, 1080
    calm = np.full((h, w, 3), 120, np.uint8)
    subject = np.zeros((h, w), np.float32)
    subject[int(0.12 * h):int(0.36 * h)] = 1.0  # a person where "top" would go
    slot = igtext.plan_slot([calm, calm], "hello world", subject=[subject, subject])
    assert slot.why.startswith("middle") or slot.why.startswith("upper") or slot.why.startswith("lower")
    assert slot.box[3] <= 0.76 * h
    assert "WARNING" not in slot.why


def test_plan_slot_warns_when_subject_fills_frame():
    h, w = 1920, 1080
    calm = np.full((h, w, 3), 120, np.uint8)
    full = np.ones((h, w), np.float32)
    assert "WARNING" in igtext.plan_slot([calm], "hello", subject=[full]).why


def test_caption_service_on_video(tiny_video, tmp_path):
    from wonhee import service
    text = service.caption(tiny_video, "it's going well", out_dir=tmp_path, preview=True)
    assert "paste this text" in text
    stem = tiny_video.stem
    assert (tmp_path / f"{stem}.slot.json").exists() and (tmp_path / f"{stem}.slot.png").exists()
    assert (tmp_path / f"{stem}.preview.mp4").stat().st_size > 1000


def test_plan_slot_centres_on_an_empty_band():
    """A stacked layout (busy screen, black band, busy face) gets its caption centred in the band."""
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(3):
        f = rng.integers(0, 255, (1920, 1080, 3), dtype=np.uint8)
        f[860:1150] = 0
        frames.append(f)
    assert igtext.find_band(frames) == (860, 1150)
    slot = igtext.plan_slot(frames, "POV: designing\ndatabase for app\nwith 2 users", style="classic")
    y0, y1 = slot.box[1], slot.box[3]
    assert "band" in slot.why.split(":")[0] and abs((y0 + y1) / 2 - 1005) <= 2
    assert slot.mode == "plain_white"


def test_plan_slot_pinches_text_to_fit_a_thin_band():
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(3):
        f = rng.integers(0, 255, (1920, 1080, 3), dtype=np.uint8)
        f[1000:1176] = 0
        frames.append(f)
    slot = igtext.plan_slot(frames, "POV: designing database for app with 2 users", style="classic")
    assert slot.why.startswith("band") and 0.6 <= slot.scale < 1 and "pinch" in slot.why
    assert slot.box[1] >= 1000 and slot.box[3] <= 1176 and len(slot.lines) == 2


def test_plan_slot_avoids_a_face_that_passes_through_once():
    """Stills are calm everywhere; a face crosses the top slot for one sample. Top must lose."""
    h, w = 1920, 1080
    calm = np.full((h, w, 3), 120, np.uint8)
    slot = igtext.plan_slot([calm, calm], "hello world", faces=[(400, 250, 700, 520)])
    assert not slot.why.startswith("top") and slot.background.get("face", 0) == 0
