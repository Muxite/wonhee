"""The viewer: a cheap model watches a draft; no network in tests."""
import json

from wonhee.review import viewer


def test_parse_json_takes_the_object_out_of_fences():
    assert viewer.parse_json('```json\n{"joke": "x", "n": 2}\n```') == {"joke": "x", "n": 2}
    assert viewer.parse_json("no json here") == {"raw": "no json here"}


def test_ask_sends_video_and_reveals_the_intent_last(tiny_video, monkeypatch):
    sent = {}

    class Resp:
        def __init__(self, body): self.body = body
        def read(self): return self.body
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=0):
        sent.update(json.loads(req.data))
        return Resp(json.dumps({"choices": [{"message": {"content": '{"joke": "overkill"}'}}],
                                "usage": {"cost": 0.001}}).encode())

    monkeypatch.setattr(viewer.urllib.request, "urlopen", fake_open)
    r = viewer.ask(tiny_video, viewer.COLD, intended="a big schema for 2 users", api_key="k")
    assert r["answers"] == {"joke": "overkill"} and r["usage"]["cost"] == 0.001
    parts = sent["messages"][0]["content"]
    assert parts[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
    prompt = parts[0]["text"]
    assert prompt.index("joke:") < prompt.index("matches_intent:")   # it answers what it got before it is told


def test_watch_service_writes_json(tiny_video, tmp_path, monkeypatch):
    from wonhee import service
    monkeypatch.setattr(viewer, "ask", lambda *a, **k: {"answers": {"joke": "x"}, "usage": {"cost": 0.002},
                                                         "model": "m"})
    msg = service.watch(tiny_video, out_dir=tmp_path)
    assert "joke: x" in msg and "$0.0020" in msg
    assert json.loads((tmp_path / f"{tiny_video.stem}.watch.json").read_text())["answers"] == {"joke": "x"}
