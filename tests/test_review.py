"""The viewer: a cheap model watches a draft; no network in tests."""
import json
import re
from pathlib import Path

import pytest

from wonhee.review import viewer


def test_parse_json_takes_the_object_out_of_fences():
    assert viewer.parse_json('```json\n{"joke": "x", "n": 2}\n```') == {"joke": "x", "n": 2}
    assert viewer.parse_json("no json here") == {"raw": "no json here"}


def test_ask_sends_video_and_reveals_the_intent_last(tiny_video, monkeypatch):
    sent = {}

    class Resp:
        headers = {"x-litellm-response-cost": "0.002"}
        def __init__(self, body): self.body = body
        def read(self): return self.body
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=0):
        sent.update(json.loads(req.data), url=req.full_url, auth=req.get_header("Authorization"))
        return Resp(json.dumps({"choices": [{"message": {"content": '{"joke": "overkill"}'}}],
                                "usage": {"cost": 0.001}}).encode())

    monkeypatch.setattr(viewer.urllib.request, "urlopen", fake_open)
    monkeypatch.setenv("WONHEE_LLM_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("OPENROUTER_API_KEY", "direct")
    r = viewer.ask(tiny_video, viewer.COLD, intended="a big schema for 2 users", api_key="k")
    assert r["answers"] == {"joke": "overkill"} and r["usage"]["cost"] == 0.002       # the gateway's own figure wins
    assert (sent["url"], sent["auth"]) == ("https://gateway.example/v1/chat/completions", "Bearer k")
    assert sent["model"] == "openrouter/" + viewer.MODEL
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


def test_the_viewer_needs_the_gateways_key_when_there_is_a_gateway(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "direct")
    monkeypatch.delenv("WONHEE_LLM_KEY", raising=False)
    monkeypatch.setenv("WONHEE_LLM_BASE_URL", "https://gateway.example/v1/")
    with pytest.raises(RuntimeError, match="WONHEE_LLM_KEY"):
        viewer.route(viewer.MODEL)
    monkeypatch.setenv("WONHEE_LLM_KEY", "gw")
    assert viewer.route("study") == ("https://gateway.example/v1/chat/completions", "gw", "study")
    monkeypatch.delenv("WONHEE_LLM_KEY")
    monkeypatch.delenv("WONHEE_LLM_BASE_URL")                      # a standalone install still works
    assert viewer.route("openrouter/" + viewer.MODEL) == (
        "https://openrouter.ai/api/v1/chat/completions", "direct", viewer.MODEL)


def test_no_code_calls_openrouter_past_the_shared_settings():
    """One place knows OpenRouter's address and its key: wonhee/config.py. Anything else would skip the caps and the log."""
    root = Path(__file__).resolve().parents[1]
    hint = "WONHEE_LLM_BASE_URL=https://openrouter.ai/api/v1"       # the setup hint inside error messages
    read_key = re.compile(r"""(environ|getenv|secret)\W*(get\W*)?["']OPENROUTER_API_KEY""")
    bad = []
    for f in [*(root / "wonhee").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        if f == root / "wonhee/config.py":
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").replace(hint, "").splitlines(), 1):
            if re.search(r"https?://(\w+\.)?openrouter\.ai", line) or read_key.search(line):
                bad.append(f"{f.relative_to(root)}:{n}")
    assert not bad, f"use wonhee.config.llm_api_key and settings.llm_base_url instead: {bad}"
