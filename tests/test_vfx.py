"""Shot effects (wonhee/edit/vfx.py; DESIGN.md › Shot effects). No models: subject masks come from a fake."""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from wonhee.edit import cut, vfx


def busy(h=320, w=180, seed=0):
    """A detailed frame (noise + edges) so blur and fringing are measurable."""
    rng = np.random.default_rng(seed)
    im = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    cv2.rectangle(im, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (40, 200, 240), 3)
    return im


def sharpness(x):
    return float(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def fake_subject(im, models_dir, kind="person"):
    """A box in the middle of the frame is the subject."""
    h, w = im.shape[:2]
    m = np.zeros((h, w), np.float32)
    m[h // 4:3 * h // 4, w // 4:3 * w // 4] = 1
    return m


def x01(im):
    return im.astype(np.float32) / 255


def ctx_with(mask_fn=None):
    return {"mask": mask_fn or (lambda kind: None), "i": 0, "seed": 0}


def test_zoom_blur_keeps_the_centre_sharp_and_blurs_the_edge():
    im = busy()
    out = (vfx.zoom_blur(x01(im), ctx_with(), amount=0.8, keep=0.25) * 255).astype(np.uint8)
    h, w = im.shape[:2]
    c, e = (slice(h // 2 - 20, h // 2 + 20), slice(w // 2 - 20, w // 2 + 20)), (slice(0, 40), slice(0, 40))
    assert np.abs(out[c].astype(int) - im[c]).mean() < 2  # the middle is untouched
    assert sharpness(out[e]) < 0.5 * sharpness(im[e])  # the corner is smeared


def test_prism_splits_channels_at_the_edge_not_the_centre():
    im = np.full((320, 180, 3), 128, np.uint8)
    cv2.line(im, (0, 20), (179, 20), (255, 255, 255), 2)  # a white line near the top edge
    cv2.line(im, (60, 160), (120, 160), (255, 255, 255), 2)  # and one in the middle
    out = (vfx.prism(x01(im), ctx_with(), amount=1.0) * 255).astype(np.int16)
    spread = np.abs(out[..., 2] - out[..., 0])  # red vs blue disagree where fringing happened
    assert spread[5:35].max() > 40
    assert spread[150:170, 60:120].max() < 10


def test_soft_light_diffuses_without_moving_the_mean_much():
    im = busy()
    out = (vfx.soft_light(x01(im), ctx_with(), amount=0.6) * 255).astype(np.uint8)
    assert sharpness(out) < sharpness(im)
    assert abs(out.mean() - im.mean()) < 25


def test_separate_darkens_only_the_background():
    im = np.full((200, 200, 3), 160, np.uint8)
    m = fake_subject(im, None)
    out = (vfx.separate(x01(im), ctx_with(lambda k: m), dim=0.6, blur=0.5, desat=0.5) * 255).astype(np.uint8)
    assert abs(int(out[100, 100, 1]) - 160) <= 1  # subject untouched
    assert out[10, 10, 1] < 80  # background pushed down


def test_flash_lifts_the_subject_against_the_room():
    im = np.full((200, 200, 3), 50, np.uint8)
    m = fake_subject(im, None)
    out = vfx.flash(x01(im), ctx_with(lambda k: m), amount=0.8)
    subject, room = out[90:110, 90:110].mean(), out[:15, :15].mean()
    assert subject > 50 / 255 * 1.4 and room < 50 / 255
    assert subject / room > 3


def test_relight_brightens_the_side_facing_the_light():
    im = np.full((200, 200, 3), 120, np.uint8)
    m = np.zeros((200, 200), np.float32)
    cv2.circle(m, (100, 100), 60, 1, -1)
    lit_left = vfx.relight(x01(im), ctx_with(lambda k: m), amount=0.8, angle=180)  # light from the left
    assert lit_left[100, 60].mean() > lit_left[100, 140].mean() + 0.05
    assert abs(lit_left[5, 5].mean() - 120 / 255) < 0.01  # outside the subject: nothing


def test_check_refuses_unknown_steps_parameters_and_knobs():
    with pytest.raises(vfx.VfxError, match="unknown vfx step"):
        vfx.check([{"fx": "sparkle"}])
    with pytest.raises(vfx.VfxError, match="unknown parameter"):
        vfx.check([{"fx": "zoom_blur", "radius": 3}])
    with pytest.raises(Exception):
        vfx.check([{"fx": "filter", "knobs": {"glitter": 1}}])
    with pytest.raises(vfx.VfxError, match="kind"):
        vfx.check([{"fx": "flash", "kind": "dog"}])
    for name, stack in vfx.PRESETS.items():
        assert vfx.check(stack), name


def test_masks_interpolate_between_keyframes():
    frames = [np.zeros((64, 36, 3), np.uint8) for _ in range(13)]
    calls = []

    def subject(im, models_dir, kind):
        calls.append(kind)
        return np.full(im.shape[:2], 0.0 if len(calls) == 1 else 1.0, np.float32)

    ms = vfx.Masks(frames, models_dir=None, every=6, subject=subject)
    with pytest.raises(vfx.VfxError):
        ms.at("person", 0, x01(frames[0]))  # a model mask needs the models folder
    ms = vfx.Masks(frames, models_dir=__import__("pathlib").Path("."), every=6, subject=subject)
    calls.clear()
    mid = ms.at("person", 3, x01(frames[3]))  # halfway from key 0 (all 0) to key 6 (all 1)
    assert 0.35 < float(mid.mean()) < 0.65
    ms.at("person", 12, x01(frames[12]))
    assert len(calls) == 3  # keys 0, 6, 12 only
    assert ms.at("center", 0, x01(frames[0]))[32, 18] > 0.9  # the model-free ellipse needs no model


def test_choose_fits_the_measurements():
    night_person = {"luma": 20, "hot": 0.02, "chroma": 8, "warm": 0.02, "faces": 1, "object": 0.3}
    names = [n for n, _ in vfx.choose(night_person)]
    assert names[0] == "flash" and "zoom_punch" not in names and "dreamy" not in names  # never bend a face
    food = {"luma": 55, "hot": 0.0, "chroma": 12, "warm": 0.3, "faces": 0, "object": 0.2}
    names = [n for n, _ in vfx.choose(food)]
    assert names[:2] == ["dreamy", "zoom_punch"] and "spotlight" in names
    wide = {"luma": 55, "hot": 0.0, "chroma": 12, "warm": 0.0, "faces": 0, "object": 0.9}
    assert "spotlight" not in [n for n, _ in vfx.choose(wide)]  # nothing to isolate in a wide room
    assert len(vfx.choose(food)) == 4


@pytest.fixture()
def clip(tmp_path):
    out = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=2",
                    "-f", "lavfi", "-i", "sine=f=440:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(out)], check=True)
    return out


def test_apply_clip_keeps_frames_and_audio(clip, tmp_path):
    r = vfx.apply_clip(clip, tmp_path / "o.mp4", vfx.PRESETS["dreamy"], t_in=0.5, dur=1.0)
    assert r["frames"] == 30 and r["mask_keys"] == 0  # no masked step: no model runs
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                            str(tmp_path / "o.mp4")], capture_output=True, text=True).stdout.split()
    assert probe == ["video", "audio"]


def test_propose_renders_original_plus_looks_side_by_side(clip, tmp_path):
    r = vfx.propose(clip, tmp_path / "looks.mp4", 0.0, 1.0, models_dir=None, names=["dreamy", "vintage"])
    w = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width",
                            "-of", "csv=p=0", str(tmp_path / "looks.mp4")], capture_output=True, text=True).stdout)
    assert w == 3 * 180 and r["frames"] == 30
    with pytest.raises(vfx.VfxError, match="masks"):
        vfx.propose(clip, tmp_path / "x.mp4", 0.0, 0.5, models_dir=None, names=["flash"])


def test_render_applies_a_shot_vfx_stack_once(tmp_path, clip):
    (tmp_path / "broll").mkdir()
    (tmp_path / "work").mkdir()
    shutil.copy(clip, tmp_path / "broll" / "a.mp4")
    from tests.test_cut import edit_of
    shot = {"src": "a.mp4", "in": 0.2, "out": 1.8, "vfx": [{"fx": "zoom_blur", "amount": 0.6},
                                                           {"fx": "separate", "dim": 0.5, "kind": "center"}]}
    e = edit_of([{"n": 1, "time": "8pm", "caption": "dessert", "shots": [shot]}])
    paths = cut.Paths(footage=tmp_path / "broll", work=tmp_path / "work", out=tmp_path / "out")
    f = cut.render(json.loads(json.dumps(e)), paths, progress=lambda m: None)
    assert f.is_file()
    made = list((tmp_path / "work" / "vfx").glob("a_*.mp4"))
    assert len(made) == 1
    stamp = made[0].stat().st_mtime_ns
    cut.render(json.loads(json.dumps(e)), paths, progress=lambda m: None)
    assert made[0].stat().st_mtime_ns == stamp  # cached: same source, span and stack
    bad = json.loads(json.dumps(e))
    bad["segments"][0]["shots"][0]["vfx"] = [{"fx": "sparkle"}]
    with pytest.raises(cut.CutError, match="unknown vfx step"):
        cut.render(bad, paths, progress=lambda m: None)


def test_subject_mask_is_person_and_what_they_hold_with_a_choked_edge():
    frame = np.full((128, 72, 3), 200, np.uint8)

    def subject(im, models_dir, kind):
        h, w = im.shape[:2]
        m = np.zeros((h, w), np.float32)
        if kind == "person":
            m[:, : w // 2] = 1  # the person on the left
        else:
            m[h // 2:, w // 2:] = 1  # the object (the food in hand) bottom right
        return m

    ms = vfx.Masks([frame], models_dir=__import__("pathlib").Path("."), every=1, subject=subject)
    m = ms.at("subject", 0, x01(frame))
    assert m[64, 10] > 0.9 and m[110, 60] > 0.9 and m[20, 60] < 0.1
    assert m[64, 35] < m[64, 20]  # the edge is pulled in, so a darkened room meets the hair, not a bright rim
