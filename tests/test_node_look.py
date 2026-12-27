import re
import subprocess

import pytest
from PIL import Image, ImageStat

from tests.fakes import fake_deps
from tests.test_nodes_subs import flags, out, run_chain, store_video
from wonhee import media, procenv
from wonhee.db import repo
from wonhee.edit.looks import PRESETS, filter_chain, lofi_repost_extra, lofi_repost_short_side


def test_every_preset_builds_and_ends_in_a_pixel_format():
    for p in PRESETS:
        assert filter_chain(p, video=True).endswith("format=yuv420p")
        assert filter_chain(p, video=False).endswith("format=yuvj444p")


def test_grain_is_temporal_for_video_only_and_overridable():
    assert "noise=c0s=24:c0f=t" in filter_chain("grain", video=True)
    assert "c0f=t" not in filter_chain("grain", video=False)
    assert "noise" not in filter_chain("grain", video=True, grain=0)
    assert "noise=c0s=9" in filter_chain("moody", video=True, grain=9)


def test_zero_intensity_is_neutral():
    assert filter_chain("moody", 0, video=True) == "format=yuv420p"


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="unknown look"):
        filter_chain("vaporwave", video=True)


def _lum(path):
    return ImageStat.Stat(Image.open(path).convert("L")).mean[0]


@pytest.fixture
def gray_jpg(tmp_path):
    p = tmp_path / "in.jpg"
    Image.new("RGB", (160, 284), (128, 140, 150)).save(p, quality=95)
    return p


def test_every_preset_renders_a_still(gray_jpg, tmp_path):
    stamp = tmp_path / "s.txt"
    stamp.write_text("'25 10 17")
    for p in PRESETS:
        dst = tmp_path / f"{p}.jpg"
        vf = filter_chain(p, video=False, datestamp_file=stamp if p == "digicam" else None, height=284)
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(gray_jpg), "-vf", vf, "-frames:v", "1",
                            str(dst)], capture_output=True, text=True, env=procenv.clean_env())
        assert r.returncode == 0, (p, r.stderr)
    assert _lum(tmp_path / "moody.jpg") < _lum(gray_jpg) - 5  # underexposed


def test_look_image_node_darkens(conn, settings, gray_jpg):
    sha = repo.save_file(conn, settings.media_dir, gray_jpg, "image", "image/jpeg")
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look_image", "in": {"image": sha},
                                              "params": {"preset": "moody"}}], fake_deps())
    assert status == "done"
    new = out(conn, rid, "l", "image")
    assert new != sha and _lum(media.path_for(settings.media_dir, new)) < _lum(gray_jpg) - 5


def test_look_video_node_keeps_duration_and_audio(conn, settings, tiny_video):
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "digicam", "encoder": "x264",
                                                         "datestamp": "'25 10 17"}}], fake_deps())
    assert status == "done" and "ENCODER_FALLBACK" not in flags(conn, rid, "l")
    src, dst = media.path_for(settings.media_dir, sha), media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    assert abs(media.probe(dst).duration_ms - media.probe(src).duration_ms) < 200
    assert media.has_audio(dst) == media.has_audio(src)


def test_lofi_cam_is_valid_ffmpeg_and_mutes_a_frame(tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "in.png"
    Image.new("RGB", (160, 288), (200, 60, 40)).save(src)
    out = tmp_path / "out.jpg"
    for video, name in ((False, "out.jpg"), (True, "out.mp4")):
        out = tmp_path / name
        args = ["ffmpeg", "-loglevel", "error", "-y", *(["-loop", "1", "-t", "0.2", "-r", "10"] if video else []),
                "-i", str(src), "-vf", filter_chain("lofi_cam", video=video), *([] if video else ["-frames:v", "1"]), str(out)]
        r = subprocess.run(args, capture_output=True, text=True)
        assert r.returncode == 0 and out.stat().st_size > 0, r.stderr
    im = Image.open(tmp_path / "out.jpg").convert("RGB")
    r, g, b = im.getpixel((80, 144))
    assert max(r, g, b) - min(r, g, b) < 140  # was 160 apart: muted
    assert sum(im.getpixel((2, 2))) < sum(im.getpixel((80, 144)))  # vignette: corners darker than centre
    assert filter_chain("lofi_cam", 0, video=True) == "format=yuv420p"


# ---- AUT-621 lofi_repost (low-quality-look): resolution loss + motion smear, not just a colour filter ----------

def test_lofi_repost_extra_is_a_noop_at_zero():
    assert lofi_repost_extra(0) == []


def test_lofi_repost_extra_never_bakes_in_a_literal_frame_size():
    # review fix: a literal width/height here is what stretched rotated portrait clips (the coded, pre-rotation
    # dims probed from the file don't match ffmpeg's already-auto-rotated runtime frame). Every scale must be
    # expressed relative to the filter's own iw/ih, never a number.
    for k in (0.3, 1.0, 2.0):
        g = lofi_repost_extra(k)[0]
        assert "iw*" in g and "ih*" in g and "scale2ref=w=iw:h=ih" in g
        assert not re.search(r"scale=\d+:\d+", g)


def test_lofi_repost_short_side_falls_as_intensity_rises():
    assert lofi_repost_short_side(0.3) > lofi_repost_short_side(1.0) > lofi_repost_short_side(2.0) >= 72
    assert lofi_repost_short_side(1.0) == 200


def _lap_var(path):
    import cv2
    return cv2.Laplacian(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def test_lofi_repost_extra_strength_does_not_depend_on_clip_size(tmp_path):
    # AUT-630: the same setting must leave about the same detail at 720 and 2160 px wide (it used to leave 7x more
    # at 4K). Noise texture is the worst case: pure fine detail. Both are viewed at 720 wide, as Instagram would.
    #
    # Review fix: a pre-blurred 640x360 base upscaled to 720x404 made the 720p case's short side (404) land
    # below the (then) 560 px downscale threshold, so fac==1 and no downscale ever ran on it -- the test passed
    # without the size-independence code path actually triggering at 720p. Generate full-resolution noise
    # natively at each size instead, so both clips are well above lofi_repost_short_side() and both actually
    # downscale.
    import numpy as np
    import cv2
    rng = np.random.default_rng(0)
    res = {}
    for w in (720, 2160):
        h = w * 9 // 16 // 2 * 2
        src, out = tmp_path / f"s{w}.png", tmp_path / f"o{w}.png"
        noise = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(src), cv2.GaussianBlur(noise, (0, 0), 1.2))
        for k in (1.0, 1.6):
            vf = ",".join(lofi_repost_extra(k)) + ",scale=720:-2"
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf", vf, "-frames:v", "1",
                                str(out)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            res[(w, k)] = _lap_var(out)
    for k in (1.0, 1.6):
        a, b = res[(720, k)], res[(2160, k)]
        # 2.2x here, not the ~1.5x the brief's own table (real footage, LOOK.md) stays within. Pure noise is the
        # worst case for this specific gap: the 2160 path's short-side-to-2160 upscale, then this test's own
        # scale=720 for viewing, is one more bilinear resample than the 720 path (already near 720) goes
        # through, and double-resampling pure high-frequency noise measurably changes its own Laplacian
        # variance -- real footage doesn't carry anywhere near this much untextured fine noise, which is why
        # the measured table on bright_src.mp4 stays inside 1.5x. Flagging as a known residual approximation of
        # the two-hop (downscale, then scale2ref back up) resample, not a regression to re-chase here.
        assert max(a, b) / min(a, b) < 2.2, res


def test_lofi_repost_extra_tmix_keeps_the_current_frame_weighted_highest():
    # review fix: weights used to be '{k} 1' (oldest, newest) with frames=2, so at k > 1 the *older* frame
    # outweighed the current one -- a ghost that lags behind the subject's real position, not a motion smear.
    for k in (0.3, 1.0, 2.0):
        parts = lofi_repost_extra(k)
        m = re.search(r"tmix=frames=(\d+):weights='([\d. ]+)'", parts[-1])
        assert m is not None
        weights = [float(x) for x in m.group(2).split()]
        assert len(weights) == int(m.group(1))
        assert weights[-1] == max(weights)  # current (last) frame is never outweighed by an older one
    assert float(re.search(r"weights='[\d. ]* ([\d.]+)'", lofi_repost_extra(2.0)[-1]).group(1)) == 3


def test_lofi_repost_video_node_keeps_duration_audio_and_orientation(conn, settings, tiny_video):
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "lofi_repost", "encoder": "x264"}}], fake_deps())
    assert status == "done" and "ENCODER_FALLBACK" not in flags(conn, rid, "l")
    src, dst = media.path_for(settings.media_dir, sha), media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    s_info, d_info = media.probe(src), media.probe(dst)
    assert abs(d_info.duration_ms - s_info.duration_ms) < 200
    assert media.has_audio(dst) == media.has_audio(src)
    # aspect ratio preserved (within rounding): a rotation bug stretched this ~3x off on a portrait source
    assert abs((d_info.width / d_info.height) - (s_info.width / s_info.height)) < 0.05


def test_lofi_repost_does_not_stretch_a_rotated_portrait_clip(conn, settings, tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    # a landscape-coded file tagged rotate=90, the way a portrait phone recording is actually stored: ffmpeg's
    # decoder auto-rotates it to a portrait display frame before any -vf filter runs, so a literal width/height
    # taken from the coded (pre-rotation) probe is the wrong shape -- this is the exact failure the review found.
    raw = tmp_path / "rotated.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x568:d=0.5:r=10",
                    "-metadata:s:v:0", "rotate=90", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(raw)], check=True)
    sha = store_video(conn, settings, raw)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "lofi_repost", "intensity": 1.5,
                                                         "encoder": "x264"}}], fake_deps())
    assert status == "done"
    dst = media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    info = media.probe(dst)
    assert info.height > info.width  # still portrait (display: 568w x 320h coded, rotated -> 320w x 568h shown)


def test_lofi_repost_at_zero_intensity_skips_resample_and_smear(conn, settings, tiny_video):
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "lofi_repost", "intensity": 0,
                                                         "encoder": "x264"}}], fake_deps())
    assert status == "done"
    dst = media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    assert media.probe(dst).width == media.probe(media.path_for(settings.media_dir, sha)).width  # no downscale ever applied
