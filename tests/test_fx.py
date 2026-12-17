"""design: DESIGN.md "Techniques, primitives, methods" (wonhee/fx). Synthetic clips and fake matte methods: no model,
no network, no GPU."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from wonhee.edit.text import TextSpec, render_layer
from wonhee.fx import bundle as bd
from wonhee.fx import catalog as cat
from wonhee.fx import ease, ops, techniques as tq, track2d

W, H, N, FPS = 240, 426, 16, 15
RED = (30, 30, 220)      # BGR: the "person"
GREEN = (40, 200, 40)    # the "hand"


def _frame(i, x_of=lambda i: 70 + 4 * i, hand=False):
    im = np.full((H, W, 3), 90, np.uint8)
    # texture so trackers have corners to hold on to
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 60, (H, W), np.uint8)
    im = cv2.add(im, cv2.merge([noise, noise, noise]))
    x = x_of(i)
    im[120:330, x:x + 70] = RED
    if hand:
        im[200:240, 100:140] = GREEN
    return im


def _write(path, frames, fps=FPS, audio=True):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames) / fps:.3f}", "-shortest", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


def _read(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def _dur(path, stream="v"):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"{stream}:0", "-show_entries",
                        "stream=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def _colour_matte(bgr):
    def fn(src, dst, **_):
        wr = bd.GreyWriter(dst, bd.probe(src)[:2], bd.probe(src)[2])
        n = 0
        for f in bd.frames(src):
            d = np.abs(f.astype(int) - np.array(bgr)).sum(axis=2)
            wr.write((d < 90).astype(np.float32))
            n += 1
        wr.close()
        return {"frames": n}
    return fn


@pytest.fixture
def fake_methods(monkeypatch):
    calls = {"n": 0}
    red = _colour_matte(RED)

    def counted(src, dst, prompt, **kw):
        calls["n"] += 1
        return (_colour_matte(GREEN) if prompt == "hand" else red)(src, dst)
    monkeypatch.setitem(bd.METHODS["matte"], "fake", bd.Method(counted, 1))
    monkeypatch.setitem(bd.METHODS["matte"], "fake2", bd.Method(counted, 1))

    def faces(src, dst, **_):
        w, h, fps, n = bd.probe(src)
        dst.write_text(json.dumps({"size": [w, h], "fps": 5.0, "faces": [
            {"t": i / 5, "box": [80, 130, 140, 200]} for i in range(int(n / fps * 5) + 1)]}))
        return {}

    def words(src, dst, **_):
        dst.write_text(json.dumps({"language": "en", "words": [
            {"start": 0.1, "end": 0.3, "text": "so"}, {"start": 0.4, "end": 0.6, "text": "HUGE!"}]}))
        return {}
    monkeypatch.setitem(bd.METHODS["face"], "fakeface", bd.Method(faces, 1))
    monkeypatch.setitem(bd.METHODS["words"], "fakewords", bd.Method(words, 1))
    return calls


@pytest.fixture
def clip(tmp_path):
    return _write(tmp_path / "in.mp4", [_frame(i) for i in range(N)])


@pytest.fixture
def hand_clip(tmp_path):
    return _write(tmp_path / "hand.mp4", [_frame(i, x_of=lambda i: 60, hand=True) for i in range(N)])


def _bundle(src, tmp_path, need=("matte",), prompts=("person",)):
    return bd.build(src, tmp_path / "cache", list(need), prompts=list(prompts),
                    methods={"matte": "fake", "face": "fakeface", "words": "fakewords"})


# ---------------------------------------------------------------------------------------------- catalog

def test_catalog_is_consistent_and_every_engine_imports():
    c = cat.load()
    assert cat.problems(c, imports=True) == []
    assert len(c.techniques) >= 60 and len(c.primitives) >= 20


def test_catalog_marks_editorial_and_parks_polish():
    c = cat.load()
    for tid in ("match_cut", "j_cut", "l_cut", "cutaway", "cold_open", "callback"):
        assert c.techniques[tid].kind == "editorial"
    for tid in ("velocity_edit", "extruded_3d_title", "generative_restyle", "morph_cut"):
        t = c.techniques[tid]
        assert t.parked and t.purpose == ("polish",)


def test_non_commercial_methods_never_default():
    c = cat.load()
    nc = [m for m in c.methods.values() if not m.commercial]
    assert nc and not any(m.default for m in nc)


def test_upgrades_count_users_of_the_primitive():
    c = cat.load()
    ups = {m.id: n for m, n, _ in cat.upgrades(c)}
    matte_users = [t for t in c.users("alpha_matte") if not t.parked]
    assert ups["sam3"] == len(matte_users) >= 5
    assert "sam2-track" not in ups   # the default is not an upgrade


def test_why_and_search():
    c = cat.load()
    txt = cat.why_text(c, "text_behind_subject")
    assert "alpha_matte" in txt and "sam2-track" in txt and "alt sam3" in txt
    assert cat.search(c, "text behind me")[0].id == "text_behind_subject"
    assert "screen_insert" in cat.why_text(c, "app demo on phone")
    m = cat.map_text(c)
    assert "METHOD UPGRADES" in m and "BUILT" in m


def test_problems_catches_lies():
    raw = {"purposes": ["hook", "polish"], "sections": ["s"], "primitive": [{"id": "p", "name": "P", "what": "w"}],
           "method": [{"id": "m", "primitive": "p", "name": "M", "source": "", "licence": "NC", "commercial": False,
                       "vram_mb": 0, "status": "built", "module": "x", "reuse": "", "default": True}],
           "technique": [{"id": "t", "name": "T", "section": "s", "kind": "effect", "chain": ["p", "q"],
                          "status": "built", "purpose": ["hook"], "priority": 1, "parked": True}]}
    probs = cat.problems(cat.parse(raw))
    assert any("unknown primitive 'q'" in p for p in probs)
    assert any("no engine" in p for p in probs)
    assert any("parked but not polish" in p for p in probs)
    assert any("non-commercial" in p for p in probs)


# ---------------------------------------------------------------------------------------------- ops

def test_choke_spread_feather_harden():
    a = np.zeros((100, 100), np.float32)
    a[30:70, 30:70] = 1
    assert ops.choke(a, 0.05).sum() < a.sum() < ops.spread(a, 0.05).sum()
    f = ops.feather(a, 0.03)
    assert 0 < f[30, 50] < 1 and f[50, 50] > 0.99
    h = ops.harden(np.float32([0.1, 0.5, 0.9]))
    assert h[0] == 0 and h[2] == 1 and abs(h[1] - 0.5) < 1e-6


def test_holdout_union_track_matte_invert():
    a = np.ones((4, 4), np.float32)
    o = np.zeros((4, 4), np.float32)
    o[0] = 1
    assert ops.holdout(a, o)[0].sum() == 0 and ops.holdout(a, o)[1:].min() == 1
    assert ops.union(o, ops.invert(o)).min() == 1
    lum = np.zeros((4, 4, 3), np.float32)
    lum[:, :2] = 1
    assert ops.track_matte(a, lum, luma=True)[:, 2:].sum() == 0
    assert ops.track_matte(a, lum, luma=True, inverted=True)[:, :2].sum() == 0


def test_premultiply_round_trip_and_over_stack():
    rgb = np.random.default_rng(1).random((5, 5, 3)).astype(np.float32)
    a = np.full((5, 5), 0.5, np.float32)
    assert np.allclose(ops.unpremultiply(ops.premultiply(rgb, a), a), rgb, atol=1e-5)
    bg = np.zeros((5, 5, 3), np.float32)
    top = np.ones((5, 5, 3), np.float32)
    out = ops.stack(bg, [(top, a), (bg, np.zeros((5, 5), np.float32))])
    assert np.allclose(out, 0.5)


def test_outline_sits_outside_the_matte():
    a = np.zeros((200, 200), np.float32)
    a[60:140, 60:140] = 1
    ring = ops.outline(a, 0.03)
    assert ring.sum() > 0
    assert (ring * (a > 0.5)).sum() / ring.sum() < 0.05


def test_ema_dechatters_but_follows_real_motion():
    flicker = [np.full((4, 4), v, np.float32) for v in (0.6, 0.8, 0.6, 0.8)]
    sm = ops.dechatter(flicker, "ema", keep=0.5, snap=0.35)
    assert np.ptp([f.mean() for f in sm[1:]]) < np.ptp([f.mean() for f in flicker[1:]])
    jump = ops.ema(np.zeros((2, 2), np.float32), np.ones((2, 2), np.float32), keep=0.9, snap=0.35)
    assert jump.min() == 1   # a real move is not smeared
    med = ops.dechatter([np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2))], "median", window=3)
    assert med[1].max() == 0


def test_corner_pin_lands_inside_the_quad():
    lay = np.full((50, 80, 3), 255, np.uint8)
    quad = [(20, 30), (120, 40), (110, 100), (25, 90)]
    rgb, a = ops.corner_pin(lay, np.float32(quad), (160, 140))
    assert a[60, 70] > 0.99 and a[5, 5] == 0 and a[130, 150] == 0
    assert rgb[60, 70].min() > 0.99   # premultiplied warp: no black dragged into the middle


def test_light_wrap_brightens_only_the_edge():
    comp = np.zeros((100, 100, 3), np.float32)
    plate = np.ones((100, 100, 3), np.float32)
    a = np.zeros((100, 100), np.float32)
    a[30:70, 30:70] = 1
    out = ops.light_wrap(comp, plate, a, 0.8)
    assert out[50, 50].max() < 0.05 and out[31, 50].max() > out[50, 50].max()


# ---------------------------------------------------------------------------------------------- ease

def test_ease_curves_and_keyframes():
    for name in ease.CURVES:
        assert abs(ease.ease(0, name)) < 1e-6 and abs(ease.ease(1, name) - 1) < 1e-6
    assert ease.ease(0.5, "out_back") > 0.5
    assert max(ease.ease(t / 20, "out_back") for t in range(21)) > 1.0   # overshoots
    keys = [(0, 0.0), (1, 10.0), (2, 10.0)]
    assert ease.keyframes(keys, -1) == 0 and ease.keyframes(keys, 5) == 10 and 0 < ease.keyframes(keys, 0.5) < 10
    assert ease.smooth_path([None, 1.0, None, 3.0], 0) == [1.0, 1.0, 1.0, 3.0]


# ---------------------------------------------------------------------------------------------- tracking

def test_track_points_follows_a_moving_block(clip):
    fr = list(bd.frames(clip))
    tr = track2d.track_box(fr, (70, 120, 140, 330), start=0)
    dx = tr[-1][0] - tr[0][0]
    assert abs(dx - 4 * (N - 1)) < 6


def test_track_plane_holds_a_static_quad(tmp_path):
    rng = np.random.default_rng(3)
    base = (rng.random((H, W)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    fr = [cv2.merge([np.roll(base, i, axis=1)] * 3) for i in range(8)]
    q = [(60, 100), (180, 100), (180, 300), (60, 300)]
    out = track2d.track_plane(fr, q)
    assert all(o is not None for o in out)
    assert abs(out[-1][0][0] - (60 + 7)) < 3


# ---------------------------------------------------------------------------------------------- bundle

def test_bundle_caches_by_content_and_method(clip, tmp_path, fake_methods):
    b = _bundle(clip, tmp_path)
    assert fake_methods["n"] == 1
    m = b.matte("person")
    assert len(m) == N and 0.05 < m[0].mean() < 0.3
    _bundle(clip, tmp_path)
    assert fake_methods["n"] == 1                     # cached
    b2 = bd.build(clip, tmp_path / "cache", ["matte"], methods={"matte": "fake2"})
    assert fake_methods["n"] == 2                     # a new method re-makes only the matte
    e = b2.entry("matte", "person")
    assert e["method"] == "fake2" and not (b2.dir / "matte-fake-person.mp4").exists()
    assert "matte:person" in bd.summary(b2)


def test_bundle_keeps_one_matte_per_prompt_and_other_primitives(hand_clip, tmp_path, fake_methods):
    b = _bundle(hand_clip, tmp_path, need=("matte", "face", "words"), prompts=("person", "hand"))
    assert b.entry("matte", "hand") and b.entry("matte", "person") and b.entry("face") and b.entry("words")
    assert b.matte("hand")[0][210, 120] > 0.9 and b.matte("person")[0][210, 120] < 0.1
    again = bd.open_bundle(hand_clip, tmp_path / "cache")
    assert again.json("words")["words"][1]["text"] == "HUGE!"


def test_bundle_refuses_non_commercial_without_opt_in(clip, tmp_path, monkeypatch):
    monkeypatch.setitem(bd.METHODS["matte"], "nc", bd.Method(lambda *a, **k: {}, 1, commercial=False))
    monkeypatch.delenv("WONHEE_FX_ALLOW_NC", raising=False)
    with pytest.raises(bd.BundleError, match="non-commercial"):
        bd.build(clip, tmp_path / "c", ["matte"], methods={"matte": "nc"})


def test_sam3_stub_says_how_to_install(clip, tmp_path):
    with pytest.raises(bd.BundleError, match="sam3"):
        bd.build(clip, tmp_path / "c", ["matte"], methods={"matte": "sam3"})


# ---------------------------------------------------------------------------------------------- techniques

SPEC = TextSpec(content="HI", position="center", size_frac=0.22, colours=("#ffffff", "#ffffff"))


def test_text_behind_hides_title_only_under_the_subject(clip, tmp_path, fake_methods):
    b = _bundle(clip, tmp_path)
    rep = tq.text_behind(clip, tmp_path / "o.mp4", SPEC, b)
    assert rep["flags"] == [] and all(c["result"] == "pass" for c in rep["checks"]), rep
    out = _read(tmp_path / "o.mp4")
    a = np.asarray(render_layer(SPEC, (W, H)), np.float32)[..., 3] / 255
    f = out[N // 2]
    person = (np.abs(f.astype(int) - np.array(RED)).sum(axis=2) < 90)
    letters = (a > 0.9) & ~person
    assert letters.any() and f[letters].mean() > 200            # title visible off the person
    assert f[(a > 0.9) & person].mean(axis=0)[2] > 150          # still red where they overlap


def test_text_behind_holdout_keeps_the_hand_above_and_reveals(hand_clip, tmp_path, fake_methods):
    b = _bundle(hand_clip, tmp_path, prompts=("person", "hand"))
    spec = TextSpec(content="WOW", position="center", size_frac=0.2, at=(0.5, 0.52), colours=("#ffffff", "#ffffff"))
    rep = tq.text_behind(hand_clip, tmp_path / "o.mp4", spec, b, occluders=("hand",), front_until=0.4)
    assert rep["front_frames"] == 6 and rep["behind_frames"] == N - 6
    out = _read(tmp_path / "o.mp4")
    a = np.asarray(render_layer(spec, (W, H)), np.float32)[..., 3] / 255
    hand = np.zeros((H, W), bool)
    hand[204:236, 104:136] = True
    over_hand = hand & (a > 0.9)
    assert over_hand.any()
    assert out[-1][over_hand].mean(axis=0)[1] > 150          # green hand shows through, not white letters
    assert all(c["result"] == "pass" for c in rep["checks"]), rep


def test_freeze_cutout_holds_outlines_and_keeps_audio_in_sync(clip, tmp_path, fake_methods):
    b = _bundle(clip, tmp_path)
    rep = tq.freeze_cutout(clip, tmp_path / "f.mp4", b, at=0.4, hold=1.0, label="MAX\nage 9")
    assert rep["frames"] == N + 15 and all(c["result"] != "fail" for c in rep["checks"]), rep
    out = _read(tmp_path / "f.mp4")
    assert len(out) == N + 15
    held = out[6 + 8]
    assert held[30, 20].mean() < 70                                  # background dimmed
    assert abs(_dur(tmp_path / "f.mp4", "a") - _dur(tmp_path / "f.mp4")) < 0.12


def test_spotlight_leaves_subject_and_darkens_rest(clip, tmp_path, fake_methods):
    b = _bundle(clip, tmp_path)
    rep = tq.spotlight(clip, tmp_path / "s.mp4", b, dim=0.7, desat=1.0, ramp=0.05)
    assert all(c["result"] == "pass" for c in rep["checks"]), rep


def test_loupe_and_callout_stay_in_frame(clip, tmp_path, fake_methods):
    rep = tq.loupe(clip, tmp_path / "l.mp4", box=(70, 120, 140, 330), zoom=2, radius=0.2)
    assert all(c["result"] == "pass" for c in rep["checks"]), rep
    rep = tq.callout(clip, tmp_path / "c.mp4", label="the box", box=(70, 120, 140, 330))
    assert all(c["result"] == "pass" for c in rep["checks"]), rep
    b = _bundle(clip, tmp_path, need=("face",))
    rep = tq.callout(clip, tmp_path / "c2.mp4", label="him", b=b)
    assert rep["checks"][0]["result"] == "pass", rep


def test_punch_plan_never_crops_the_face():
    n, fps = 30, 30.0
    face = (10, 50, 110, 150)        # near the left edge, big
    plan = tq.punch_plan(n, fps, (240, 426), hits=[(0.3, 0.6)], faces=[face] * n, zoom=1.6)
    for s, cx, cy in plan:
        cw, ch = 240 / s, 426 / s
        assert cx - cw / 2 <= face[0] + 1e-6 and cx + cw / 2 >= face[2] - 1e-6
        assert cy - ch / 2 <= face[1] + 1e-6 and cy + ch / 2 >= face[3] - 1e-6
        assert 0 <= cx - cw / 2 and cx + cw / 2 <= 240 + 1e-6
    assert max(p[0] for p in plan) > 1.1 and plan[0][0] == 1.0
    cut = tq.punch_plan(10, 10.0, (240, 426), cuts=[0.5], zoom=1.2)
    assert cut[4][0] == 1.0 and cut[5][0] == 1.2      # hard alternate across the jump cut


def test_punch_in_on_emphasis_words(clip, tmp_path, fake_methods):
    b = _bundle(clip, tmp_path, need=("face", "words"))
    rep = tq.punch_in(clip, tmp_path / "p.mp4", b, emphasis=["huge"], zoom=1.2)
    assert rep["hits"] and rep["hits"][0][0] == 0.4
    assert all(c["result"] == "pass" for c in rep["checks"]), rep


def test_screen_insert_keeps_fingers_on_top(hand_clip, tmp_path, fake_methods):
    b = _bundle(hand_clip, tmp_path, prompts=("hand",))
    ins = tmp_path / "app.png"
    cv2.imwrite(str(ins), np.full((200, 120, 3), (255, 120, 0), np.uint8))
    quad = [(90, 160), (170, 160), (170, 300), (90, 300)]
    rep = tq.screen_insert(hand_clip, tmp_path / "s.mp4", ins, quad, b=b, track=False)
    assert rep["hand_matte"] and all(c["result"] == "pass" for c in rep["checks"]), rep
    f = _read(tmp_path / "s.mp4")[5]
    assert f[220, 120][1] > 150 and f[220, 120][0] < 150       # the hand (green), not the blue insert
    assert f[280, 150][0] > 200                                 # the insert elsewhere on the screen
