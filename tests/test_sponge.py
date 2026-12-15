"""Sponge, collect and illustrate: offline (fake HTTP, no model, no GPU)."""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import httpx
import pytest
from PIL import Image

from wonhee import illustrate_plan as ip
from wonhee import sponge as sp
from wonhee.edit import illustrate as il
from wonhee.sources import collect as co


def _card_json() -> dict:
    return {"title": "T", "kind": "reel",
            "idea": {"one_line": "a picture for every noun", "why_it_works": ["fast"], "hook_first_2s": "card"},
            "aesthetic": {"palette": ["#000"], "type": "serif", "grade": "flat", "texture": "clean",
                          "framing": "selfie"},
            "edit": {"format": "talking-head", "pacing": "1 s", "devices": ["word_captions", "proof_insert"],
                     "audio": "voice"},
            "remake": {"inputs": ["talk"], "steps": ["illustrate run"], "wonhee_now": ["illustrate"],
                       "gaps": ["Beat-synced cuts"], "effort_minutes": 30, "transform": "own subject"},
            "audience": {"who": "18-24 devs", "mechanism": "curiosity-gap", "mechanism_why": "list", "humor": "none",
                         "humor_freshness": "none", "signal": "saves", "fear": "none"},
            "capabilities": ["text_overlay"], "worth": 3, "confidence": "high"}


def _png(color, size=(600, 400)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


# ---- sponge --------------------------------------------------------------------------------------------------------

def test_add_walks_folders_and_skips_notes(tmp_path):
    inspo = tmp_path / "inspo"
    inspo.mkdir()
    Image.new("RGB", (64, 64), "red").save(inspo / "a.jpg")
    (inspo / "INDEX.md").write_text("a.jpg | red square | high")
    (inspo / "raw.dng").write_bytes(b"x")
    got = sp.add(tmp_path / "home", [str(inspo), "https://www.instagram.com/reel/AbCdEf123/?x=1"], tag="t")
    kinds = sorted(it["kind"] for it in got)
    assert kinds == ["image", "url"]
    url = next(it for it in got if it["kind"] == "url")
    assert url["id"] == "AbCdEf123" and url["source"].endswith("AbCdEf123/")
    again = sp.add(tmp_path / "home", [str(inspo)], deep=True)
    assert again[0]["deep"] and again[0]["tag"] == "t"     # existing item keeps its tag, gains deep


def test_sheets_one_per_second(tiny_video, tmp_path):
    paths = sp.sheets(tiny_video, tmp_path, fps=1.0, cols=2, rows=1)
    assert len(paths) == 2                                    # 3 s at 1 fps = 3 tiles, 2 per sheet
    assert Image.open(paths[0]).size[0] == 2 * 192


def test_distill_flash_and_rollup(tmp_path, monkeypatch):
    home = tmp_path / "home"
    img = tmp_path / "a.jpg"
    Image.new("RGB", (64, 64), "red").save(img)
    it = sp.add(home, [str(img)])[0]
    it = sp.sample(home, it)
    sent = {}

    def handler(req: httpx.Request):
        sent["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(_card_json())}}],
                                         "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.004}})
    monkeypatch.setattr(sp, "_gateway", lambda: ("https://gw", "k"))
    card, usage = sp.distill(home, it, engine="flash", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert card.worth == 3 and usage["usd"] == 0.004
    assert sent["body"]["model"] == "study"
    assert sent["body"]["messages"][1]["content"][0]["type"] == "image_url"
    md = (sp.root(home) / "items" / it["id"] / "CARD.md").read_text()
    assert "Make it ours" in md and "18-24 devs" in md
    r = sp.rollup(home)
    assert r["cards"] == 1
    backlog = Path(r["backlog"]).read_text()
    assert "beat-synced cuts" in backlog and "proof_insert" in backlog
    assert "a picture for every noun" in Path(r["brief"]).read_text()


def test_auto_engine_uses_free_intern_when_notes_exist(tmp_path, monkeypatch):
    home = tmp_path / "home"
    notes = tmp_path / "notes"
    notes.mkdir()
    img = notes / "pic.jpg"
    Image.new("RGB", (64, 64), "blue").save(img)
    (notes / "INDEX.md").write_text("| 1 | pic.jpg | blue square | high |\nTreatment: pic.jpg is a flat blue field\n")
    it = sp.sample(home, sp.add(home, [str(img)])[0])
    calls = []

    def handler(req):
        calls.append(str(req.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>x</think>"
                                                                 + json.dumps(_card_json())}}], "usage": {}})
    card, usage = sp.distill(home, it, notes_dirs=[notes], client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert usage["model"] == "intern" and usage["usd"] == 0
    assert calls[0].startswith(sp.INTERN_URL)


def test_run_stops_before_the_cap(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for c in ("red", "blue", "green"):
        Image.new("RGB", (32, 32), c).save(tmp_path / f"{c}.jpg")
    sp.add(home, [str(tmp_path)])

    def fake(home_, it, **kw):
        return sp.Card(**_card_json()), {"usd": 0.04}
    monkeypatch.setattr(sp, "distill", fake)
    rec = sp.run(home, max_usd=0.1, item_usd=0.05, log=lambda s: None)
    assert rec["carded"] == 2 and rec["usd"] == pytest.approx(0.08)


def test_transform_check(tiny_video, tmp_path):
    same = sp.transform_check(tiny_video, tiny_video)
    assert not same["transformed"] and same["visual_reuse"] == 1.0
    other = tmp_path / "other.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x568:d=3:r=30", "-pix_fmt",
                    "yuv420p", str(other)], check=True)
    assert sp.transform_check(tiny_video, other)["transformed"]
    t = sp.transform_check(tiny_video, other, source_words="a b c d e f g".split(),
                           our_words="a b c d e f g".split())
    assert t["text_reuse"] == 1.0 and not t["transformed"]


# ---- collect --------------------------------------------------------------------------------------------------------

def test_collect_search_fetch_dedupes_and_drops_small(tmp_path, monkeypatch):
    res = {"results": [
        {"img_src": "https://a/1.png", "url": "https://a", "engine": "bing images", "resolution": "600x400"},
        {"img_src": "https://a/1.png?dup", "url": "https://a", "engine": "bing images"},       # same url
        {"img_src": "https://a/2.png", "url": "https://a", "engine": "wikicommons.images"},     # same picture
        {"img_src": "https://a/small.png", "url": "https://a", "engine": "bing images"},
        {"img_src": "https://a/x.svg", "url": "https://a", "engine": "devicons"},
        {"img_src": "https://a/3.png", "url": "https://a", "engine": "flickr"}]}
    pics = {"/1.png": _png("red"), "/2.png": _png("red"), "/small.png": _png("red", (100, 80)),
            "/3.png": _png((0, 0, 255), (800, 600))}

    def handler(req: httpx.Request):
        if req.url.path == "/search":
            return httpx.Response(200, json=res)
        body = pics.get(req.url.path)
        return httpx.Response(200, content=body) if body else httpx.Response(404)
    # the blue picture differs only in colour from the red one, so make it different in structure for the hash
    b = io.BytesIO()
    im = Image.new("RGB", (800, 600), "white")
    im.paste((0, 0, 0), (0, 0, 400, 600))
    im.save(b, "PNG")
    pics["/3.png"] = b.getvalue()
    c = httpx.Client(transport=httpx.MockTransport(handler))
    cands = co.search("thing", client=c)
    assert [x.url for x in cands][0] == "https://a/2.png"          # wikimedia trusted first
    assert all(not x.url.endswith(".svg") for x in cands) and len(cands) == 4
    got = co.fetch(cands, tmp_path / "out", keep=4, client=c)
    assert len(got) == 2                                           # dup picture and small one dropped
    assert all(Path(x.path).exists() for x in got)


# ---- illustrate -----------------------------------------------------------------------------------------------------

WORDS = [{"s": 0, "e": 300, "w": "this"}, {"s": 300, "e": 700, "w": "project"}, {"s": 3200, "e": 3500, "w": "the"},
         {"s": 3500, "e": 3900, "w": "Apple"}, {"s": 4000, "e": 4400, "w": "Lisa,"}, {"s": 4500, "e": 5000,
                                                                                         "w": "BlackBerry"}]


def test_windows_start_on_the_word_and_end_at_the_next_cue():
    plan = il.Plan(video="x.mp4", cues=[il.Cue(word="lisa"), il.Cue(word="Apple"), il.Cue(word="nope")])
    wins, missing = il.windows(plan, WORDS, 300)
    assert missing == ["nope#1"]
    assert [(a, b) for a, b, _ in wins] == [(105, 119), (120, 120 + round(2.6 * 30))]


def test_captions_hook_chunks_then_single_words():
    ev = il.caption_track(WORDS, il.Captions(hook_s=3.0), 30, 300)
    assert ev[0][2] == "this project" and ev[0][3]
    assert [e[2] for e in ev[1:]] == ["the Apple", "Lisa,", "BlackBerry"]
    assert all(not e[3] for e in ev[1:])


def test_vary_never_three_in_a_row_and_hook_is_a_card():
    cues = il.vary([il.Cue(word=str(i), layout="full" if i == 0 else "band") for i in range(6)])
    lays = [c.layout for c in cues]
    assert lays[0] == "card"
    assert all(not (lays[i] == lays[i - 1] == lays[i - 2]) for i in range(2, len(lays)))


def test_render_every_layout(tiny_video, tmp_path):
    pic = tmp_path / "p.png"
    Image.new("RGB", (640, 480), "yellow").save(pic)
    words = [{"s": i * 400, "e": i * 400 + 300, "w": f"w{i}"} for i in range(7)]
    cues = [il.Cue(word=f"w{i}", layout=lay, image=str(pic), label="this guy" if lay == "credit" else None,
                   flash=i == 2) for i, lay in enumerate(il.LAYOUTS)]
    plan = il.Plan(video=str(tiny_video), size=(320, 568), cues=cues, end=il.End(handle="@x", seconds=0.5),
                   captions=il.Captions(hook_s=0.5, size=40))
    rep = il.render(plan, tmp_path / "o.mp4", words=words)
    assert rep["cues"] == 7 and not rep["missing"] and not rep["no_image"]
    assert set(rep["layouts"]) == set(il.LAYOUTS)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                          str(tmp_path / "o.mp4")], capture_output=True, text=True).stdout.split()
    assert out == ["video", "audio"]


def test_draft_places_picks_and_applies_variety(tmp_path):
    picks = ip._Picks(cues=[ip._Pick(word="Apple", query="Apple logo", kind="logo", layout="full"),
                            ip._Pick(word="Lisa", query="Apple Lisa", layout="full"),
                            ip._Pick(word="BlackBerry", query="BlackBerry phone", layout="full"),
                            ip._Pick(word="missing", query="x")])
    words = [{"s": i * 1000, "e": i * 1000 + 400, "w": w} for i, w in enumerate(["the", "Apple", "Lisa", "BlackBerry"])]
    plan = ip.draft(Path("v.mp4"), words, picker=lambda prompt: picks, handle="@m")
    assert [c.word for c in plan.cues] == ["Apple", "Lisa", "BlackBerry"]
    assert plan.cues[0].layout == "card" and plan.end.handle == "@m"
