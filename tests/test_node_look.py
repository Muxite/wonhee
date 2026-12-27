import subprocess

import pytest
from PIL import Image, ImageStat

from tests.fakes import fake_deps
from tests.test_nodes_subs import flags, out, run_chain, store_video
from wonhee import media, procenv
from wonhee.db import repo
from wonhee.edit.looks import PRESETS, filter_chain, lofi_repost_extra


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
    assert lofi_repost_extra(1080, 1920, 0) == []


def test_lofi_repost_extra_downscales_more_and_smears_more_as_intensity_rises():
    e_lo = lofi_repost_extra(1000, 1000, 0.3)
    e_mid = lofi_repost_extra(1000, 1000, 1.0)
    e_hi = lofi_repost_extra(1000, 1000, 2.0)

    def down_w(parts):
        return int(parts[0].split("=")[1].split(":")[0])
    assert down_w(e_lo) > down_w(e_mid) > down_w(e_hi)  # more intensity -> smaller intermediate -> more mush
    for parts in (e_lo, e_mid, e_hi):
        assert parts[1] == "scale=1000:1000:flags=bilinear"  # always restored to the original frame size
        assert parts[-1].startswith("tmix=frames=2:weights=")
    assert "tmix=frames=2:weights='0.3 1'" == e_lo[-1]
    assert "tmix=frames=2:weights='1 1'" == e_mid[-1]
    assert "tmix=frames=2:weights='2 1'" == e_hi[-1]


def test_lofi_repost_extra_never_shrinks_the_intermediate_below_16px():
    parts = lofi_repost_extra(20, 20, 2.0)
    dw, dh = (int(x) for x in parts[0].split("=")[1].split(":")[:2])
    assert dw >= 16 and dh >= 16


def test_lofi_repost_video_node_keeps_duration_and_audio(conn, settings, tiny_video):
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "lofi_repost", "encoder": "x264"}}], fake_deps())
    assert status == "done" and "ENCODER_FALLBACK" not in flags(conn, rid, "l")
    src, dst = media.path_for(settings.media_dir, sha), media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    assert abs(media.probe(dst).duration_ms - media.probe(src).duration_ms) < 200
    assert media.has_audio(dst) == media.has_audio(src)


def test_lofi_repost_at_zero_intensity_skips_resample_and_smear(conn, settings, tiny_video):
    sha = store_video(conn, settings, tiny_video)
    rid, status = run_chain(conn, settings, [{"id": "l", "node": "look", "in": {"video": sha},
                                              "params": {"preset": "lofi_repost", "intensity": 0,
                                                         "encoder": "x264"}}], fake_deps())
    assert status == "done"
    dst = media.path_for(settings.media_dir, out(conn, rid, "l", "video"))
    assert media.probe(dst).width == media.probe(media.path_for(settings.media_dir, sha)).width  # no downscale ever applied
