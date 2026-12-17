"""Realistic photobash (edit/composite/): each stage on synthetic pictures with a known answer. CPU only, no models
(the subject mask is monkeypatched), no network."""
import json

import cv2
import numpy as np
import pytest

from tests.fakes import fake_deps
from tests.test_nodes_subs import out, run_chain
from wonhee import cli, service
from wonhee.edit import mask as mk
from wonhee.edit.composite import (bench as B, check as K, color as C, ground as G, harmonize as Hm, matte as Mt,
                                   place as P, scene as S)


def _disc_alpha(h=120, w=90, soft=2.0):
    a = np.zeros((h, w), np.float32)
    cv2.ellipse(a, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(a, (0, 0), soft)


def _textured(h, w, seed=0, base=(0.5, 0.5, 0.5)):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    t = (t - t.min()) / (t.max() - t.min())
    return np.clip(np.asarray(base, np.float32)[None, None] * (0.6 + 0.8 * t[..., None]), 0, 1)


# ---------------------------------------------------------------- matte

def test_foreground_removes_the_old_backdrop_from_the_fringe():
    a = _disc_alpha(soft=3.0)
    F = np.zeros((*a.shape, 3), np.float32)
    F[...] = (0.1, 0.2, 0.8)          # red-ish subject (BGR)
    Bg = np.ones_like(F)               # white backdrop
    I = (F * a[..., None] + Bg * (1 - a[..., None]))
    est = Mt.foreground(C.to_u8(I), a)
    band = (a > 0.1) & (a < 0.6)
    err_raw = np.abs(I[band] - F[band]).mean()
    err_est = np.abs(est[band] - F[band]).mean()
    assert err_est < 0.35 * err_raw   # most of the white halo is gone


def test_refine_snaps_confident_pixels_and_keeps_shape():
    a = _disc_alpha()
    noisy = np.clip(a + np.random.default_rng(0).normal(0, 0.01, a.shape).astype(np.float32), 0, 1)
    im = C.to_u8(np.dstack([a, a, a]))
    r = Mt.refine(noisy, im)
    assert r[a < 0.001].max() == 0 and r[a > 0.999].min() == 1
    assert abs(float(r.sum()) - float(a.sum())) / a.sum() < 0.05


def test_matte_report_counts_holes_and_stray_pieces():
    a = np.zeros((100, 100), np.float32)
    a[20:80, 20:80] = 1
    a[45:55, 45:55] = 0          # an enclosed hole
    a[2:5, 2:5] = 1              # a stray speck
    r = Mt.report(a)
    assert r["holes"] == 1 and r["hole_frac"] > 0 and r["stray_frac"] > 0 and r["pieces"] == 1
    assert r["touches"] == []


def test_cutout_caches_the_model_mask(tmp_path, monkeypatch):
    calls = []

    def fake(im, d, kind, feather=0):
        calls.append(kind)
        return _disc_alpha(*im.shape[:2])
    monkeypatch.setattr(mk, "subject", fake)
    im = C.to_u8(_textured(120, 90))
    a = Mt.cutout(im, tmp_path, cache_dir=tmp_path / "c")
    b = Mt.cutout(im, tmp_path, cache_dir=tmp_path / "c")
    assert calls == ["birefnet-lite"] and np.allclose(a.alpha, b.alpha, atol=1e-4)
    with pytest.raises(ValueError):
        Mt.raw_alpha(im, tmp_path, "nope")


def test_mask_specs_cover_the_birefnet_models():
    assert mk.MODELS["birefnet-lite"].sigmoid and mk.MODELS["birefnet"].size == 1024
    assert not mk.MODELS["object"].sigmoid


# ---------------------------------------------------------------- estimators

def test_noise_estimate_tracks_known_sigma():
    rng = np.random.default_rng(1)
    for s in (2.0, 6.0):
        g = 0.5 + rng.normal(0, s / 255, (200, 200)).astype(np.float32)
        est = C.noise_sigma(g, np.ones_like(g))
        assert est == pytest.approx(s, rel=0.2)


def test_blur_estimate_tracks_known_sigma():
    g = np.zeros((200, 200), np.float32)
    for x in range(10, 200, 30):
        g[:, x:x + 15] = 1.0
    for s in (1.0, 2.5):
        est = C.blur_sigma(cv2.GaussianBlur(g, (0, 0), s), np.ones_like(g))
        assert est == pytest.approx(s, abs=0.5)


def test_grey_edge_ignores_a_flat_blue_sky():
    im = _textured(200, 200, base=(0.5, 0.5, 0.5))
    im[:100] = (0.9, 0.6, 0.4)  # flat blue sky (BGR), no edges
    w = np.ones(im.shape[:2], np.float32)
    edge, grey = C.illuminant_edge(im, w), C.illuminant(im, w)
    assert abs(edge[0] - edge[2]) < abs(grey[0] - grey[2])


# ---------------------------------------------------------------- placement

def test_ground_plane_rule_sets_height_from_horizon():
    a = _disc_alpha(100, 50)
    fg = np.ones((*a.shape, 3), np.float32)
    p = P.Placement(at=(0.5, 0.9), horizon=0.5, real_height_m=1.6, camera_height_m=1.6)
    pl = P.place(fg, a, p, (400, 300))
    assert pl.height_px == pytest.approx(0.4 * 400)
    ys = np.nonzero(pl.alpha > 0.5)[0]
    assert abs(ys.max() - 0.9 * 400) < 0.08 * 400 and pl.overflow < 0.01


def test_quad_placement_and_overflow():
    a = np.ones((40, 40), np.float32)
    fg = np.ones((40, 40, 3), np.float32)
    pl = P.place(fg, a, P.Placement(quad=[(0.1, 0.1), (0.5, 0.15), (0.5, 0.6), (0.1, 0.5)]), (200, 200))
    assert pl.alpha[60, 50] > 0.9 and pl.alpha[150, 150] == 0
    off = P.place(fg, a, P.Placement(at=(0.98, 0.5), height=0.3), (200, 200))
    assert 0.3 < off.overflow < 0.7
    with pytest.raises(ValueError):
        P.Placement(real_height_m=1.7)


def test_occlusion_puts_nearer_plate_pixels_in_front():
    H, W = 100, 100
    a = np.zeros((H, W), np.float32)
    a[20:80, 30:70] = 1
    pl = P.Placed(np.ones((H, W, 3), np.float32), a, (50.0, 80.0), 60, (30, 20, 70, 80), 0.0, 1.0)
    d = np.full((H, W), 0.3, np.float32)
    d[30:50, :] = 0.9   # a railing in front, above the feet
    alpha, rep = P.occlusion(np.full((H, W, 3), 0.5, np.float32), pl, lambda im: d)
    assert alpha[40, 50] < 0.2 and alpha[70, 50] > 0.9 and rep["occluded"] > 0.1


# ---------------------------------------------------------------- harmonize + ground

def test_harmonize_removes_a_colour_cast():
    plate = _textured(160, 160, seed=2)
    a = np.zeros((160, 160), np.float32)
    a[40:120, 50:110] = 1
    elem = _textured(160, 160, seed=3) * np.array([1.4, 1.0, 0.7], np.float32)  # blue cast (BGR)
    h = Hm.Harmony(grain=0, blur=0, wb=1.0)
    f, _, c = Hm.harmonize(np.clip(elem, 0, 1), a, plate, h)
    cast = lambda x: float(x[a > 0.5][:, 0].mean() - x[a > 0.5][:, 2].mean())
    assert abs(cast(f)) < 0.5 * abs(cast(np.clip(elem, 0, 1)))
    assert c.gain[0] < 1 < c.gain[2]


def test_harmonize_adds_grain_to_a_clean_element_in_a_noisy_plate():
    rng = np.random.default_rng(0)
    plate = np.clip(0.5 + rng.normal(0, 8 / 255, (160, 160, 3)), 0, 1).astype(np.float32)
    a = np.zeros((160, 160), np.float32)
    a[40:120, 40:120] = 1
    elem = np.full((160, 160, 3), 0.5, np.float32)
    f, _, c = Hm.harmonize(elem, a, plate, Hm.Harmony())
    assert c.grain > 4
    assert C.noise_sigma(C.luma(f), (a > 0.5).astype(np.float32)) > 4


def test_shadows_darken_below_the_feet_not_above_the_head():
    H, W = 200, 200
    a = np.zeros((H, W), np.float32)
    a[60:150, 90:110] = 1
    plate = np.full((H, W, 3), 0.7, np.float32)
    out, rep = G.apply_shadows(plate, a, (100.0, 150.0), 90, G.Shadow(azimuth=0, length=0.8, tint="none"))
    assert out[152, 100].mean() < 0.6           # contact shadow at the feet
    assert out[148, 135].mean() < 0.68          # cast shadow to the right (and slightly up: away)
    assert out[20, 100].mean() == pytest.approx(0.7, abs=1e-3)
    assert rep["shadow_px"] > 0


def test_halo_metric_scores_a_backdrop_fringe_higher():
    H, W = 160, 160
    a = _disc_alpha(H, W, soft=2.5)
    plate = np.zeros((H, W, 3), np.float32) + (0.15, 0.25, 0.15)
    F = np.zeros_like(plate) + (0.2, 0.3, 0.7)
    a3 = a[..., None]
    clean = F * a3 + plate * (1 - a3)
    haloed = (F * a3 + 1.0 * (1 - a3)) * a3 + plate * (1 - a3)  # the old white backdrop baked into the edge
    assert K.halo(haloed, plate, a) > 3 * K.halo(clean, plate, a)


# ---------------------------------------------------------------- scene, check, service, node

@pytest.fixture
def scene_files(tmp_path, monkeypatch):
    monkeypatch.setattr(mk, "subject", lambda im, d, kind, feather=0: _disc_alpha(*im.shape[:2], soft=1.5))
    rng = np.random.default_rng(5)
    plate = C.to_u8(np.clip(_textured(240, 320, seed=7, base=(0.35, 0.5, 0.6)) +
                            rng.normal(0, 5 / 255, (240, 320, 3)), 0, 1))
    elem = C.to_u8(_textured(160, 120, seed=8, base=(0.8, 0.5, 0.3)))
    elem[:, :8] = 255  # the old white backdrop
    cv2.imwrite(str(tmp_path / "plate.jpg"), plate)
    cv2.imwrite(str(tmp_path / "elem.png"), elem)
    spec = {"plate": "plate.jpg", "layers": [{"image": "elem.png", "place": {"at": [0.5, 0.9], "height": 0.5},
                                              "shadow": {"azimuth": -20}}]}
    (tmp_path / "s.json").write_text(json.dumps(spec))
    return tmp_path


def test_scene_full_beats_naive_on_the_checks(scene_files, settings):
    sc, base = S.load(scene_files / "s.json")
    env = S.Env(settings.home / "models")
    full, naive = S.render(sc, base, env), S.render(S.naive(sc), base, env)
    fm, nm = full.layers[0]["check"]["metrics"], naive.layers[0]["check"]["metrics"]
    assert full.image.shape == (240, 320, 3) and set(full.timings) >= {"matte_ms", "total_ms"}
    assert abs(fm["dab"]) < abs(nm["dab"])
    assert fm["grain"] is not None and abs(fm["grain"]) < abs(nm["grain"])
    assert full.layers[0]["harmony"]["gain"] and naive.layers[0].get("harmony") is None


def test_scene_toml_and_image_indexes(tmp_path, scene_files, settings):
    (scene_files / "s.toml").write_text('plate = 0\n[[layers]]\nimage = 1\nplace = { height = 0.4 }\n')
    sc, base = S.load(scene_files / "s.toml")
    r = S.render(sc, base, S.Env(settings.home / "models"), images=[scene_files / "plate.jpg",
                                                                    scene_files / "elem.png"])
    assert r.image.shape == (240, 320, 3)
    with pytest.raises(ValueError):
        S.render(sc, base, S.Env(settings.home / "models"), images=[scene_files / "plate.jpg"])


def test_clip_plate_renders_a_clip(tmp_path, scene_files, settings, tiny_video):
    spec = {"plate": str(tiny_video), "seconds": 0.3, "layers": [{"image": "elem.png", "place": {"height": 0.4}}]}
    (scene_files / "c.json").write_text(json.dumps(spec))
    sc, base = S.load(scene_files / "c.json")
    rep = S.render_clip(sc, base, S.Env(settings.home / "models", workers=2), tmp_path / "o.mp4")
    assert rep["frames"] >= 8 and (tmp_path / "o.mp4").stat().st_size > 1000


def test_service_example_scene_and_check(scene_files, settings):
    ok, text = service.photobash_scene(settings, "example", out=str(scene_files / "ex.toml"))
    assert ok and S.Scene.model_validate(__import__("tomllib").loads((scene_files / "ex.toml").read_text()))
    ok, text = service.photobash_scene(settings, "scene", str(scene_files / "s.json"), str(scene_files / "o.jpg"))
    assert ok and (scene_files / "o.jpg").is_file() and "layer 0" in text
    assert json.loads((scene_files / "o.jpg.json").read_text())["layers"][0]["check"]
    ok, text = service.photobash_scene(settings, "check", str(scene_files / "s.json"), str(scene_files / "c.jpg"))
    assert (scene_files / "c.jpg").is_file() and "naive paste" in text
    ok, text = service.photobash_scene(settings, "cutout", str(scene_files / "elem.png"), str(scene_files / "x.png"))
    assert ok and cv2.imread(str(scene_files / "x.png"), cv2.IMREAD_UNCHANGED).shape[2] == 4
    assert not service.photobash_scene(settings, "zzz")[0]


def test_cli_routes_actions_and_keeps_the_collage(scene_files, settings, capsys):
    assert cli.main(["photobash", "scene", str(scene_files / "s.json"), "--out", str(scene_files / "k.jpg")]) == 0
    assert (scene_files / "k.jpg").is_file()
    assert cli.main(["photobash", str(scene_files / "plate.jpg")]) == 2   # collage still needs --out


def test_photobash_scene_node(conn, settings, scene_files):
    from wonhee.db import repo as dbrepo
    from wonhee.nodes.images import Images, Slide, save_images
    shas = [dbrepo.save_file(conn, settings.media_dir, scene_files / n, "image", "image/png")
            for n in ("plate.jpg", "elem.png")]
    ref = save_images(conn, settings.media_dir, Images(items=[Slide(sha=s) for s in shas]))
    scene = {"plate": 0, "layers": [{"image": 1, "place": {"height": 0.5}}]}
    rid, status = run_chain(conn, settings, [{"id": "p", "node": "photobash_scene", "in": {"images": ref},
                                              "params": {"scene": scene}}], fake_deps())
    assert status == "done"
    assert out(conn, rid, "p", "image") and out(conn, rid, "p", "report")


def test_perturb_and_errors_are_exact():
    im = _textured(80, 80, seed=4)
    a = np.zeros((80, 80), np.float32)
    a[20:60, 20:60] = 1
    comp, draw = B.perturb(im, a, 3)
    assert np.allclose(comp[a == 0], im[a == 0]) and set(draw) == {"ev", "temp", "tint", "sat", "gamma"}
    assert B.errors(im, im, a) == {"fmse": 0.0, "de": 0.0} and B.errors(comp, im, a)["fmse"] > 0


def test_harmonize_smooths_a_noisy_element_in_a_clean_plate():
    rng = np.random.default_rng(2)
    plate = np.full((160, 160, 3), 0.5, np.float32)
    a = np.zeros((160, 160), np.float32)
    a[40:120, 40:120] = 1
    elem = np.clip(0.5 + rng.normal(0, 10 / 255, (160, 160, 3)), 0, 1).astype(np.float32)
    f, _, c = Hm.harmonize(elem, a, plate, Hm.Harmony())
    w = (a > 0.5).astype(np.float32)
    assert c.denoise > 5 and c.grain == 0
    assert C.noise_sigma(C.luma(f), w) < 0.6 * C.noise_sigma(C.luma(elem), w)


def test_tone_modes_set_an_exposure_gain():
    plate = _textured(160, 160, seed=2)
    a = np.zeros((160, 160), np.float32)
    a[40:120, 50:110] = 1
    elem = _textured(160, 160, seed=3) * 0.4   # shot a stop and a bit darker
    for mode in ("high", "edge"):
        c = Hm.fit(elem, a, plate, Hm.Harmony(tone=1.0, tone_mode=mode, grain=0, blur=0))
        assert c.measured["exposure"] > 1.5
    assert Hm.fit(elem, a, plate, Hm.Harmony()).measured["exposure"] == 1.0
