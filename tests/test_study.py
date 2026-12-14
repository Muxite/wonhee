"""wonhee study: the full-frame ledger (pass 2), the frame strip (pass 1 input) and the reconcile step.
No network: the model pass is faked."""
from __future__ import annotations

import shutil
import subprocess

import pytest

from wonhee.analyze import ledger as L
from wonhee.analyze import study as S
from wonhee.analyze import watch as W

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _clip(tmp, name, src, frames, size="90x160"):
    out = tmp / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}=s={size}:r=30", "-frames:v",
                    str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "4", str(out)], check=True)
    return out


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """testsrc2 (moving), a white dip 5/3/5, testsrc2 again from its start (reused footage), a hard cut to mandelbrot."""
    from wonhee.edit.montage.dipchain import Seg, render
    from wonhee.edit.montage.transitions import Dip
    tmp = tmp_path_factory.mktemp("chain")
    a = _clip(tmp, "a", "testsrc2", 40)
    m = _clip(tmp, "m", "mandelbrot", 30)
    first = tmp / "first.mp4"
    render([Seg(str(a)), Seg(str(a))], [Dip("white", 5, 3, 5)], first, size=(90, 160), fps=30)
    out = tmp / "chain.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(first), "-i", str(m), "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-crf", "4", "-pix_fmt",
                    "yuv420p", str(out)], check=True)
    return out


def test_ledger_counts_every_frame_and_measures_the_dip(chain):
    led = L.build(chain)
    assert led.frames == 40 + 3 + 40 + 30 == len(led.rows)
    dips = [t for t in led.transitions if t.kind == "dip_white"]
    assert len(dips) == 1
    d = dips[0]
    assert (d.up, d.hold, d.down) == (5, 3, 5)
    assert d.start == 35 and d.peak_start == 40


def test_ledger_finds_the_hard_cut_and_the_reused_footage(chain):
    led = L.build(chain)
    assert 83 in [e["frame"] for e in led.events if e["kind"] == "cut"]
    assert not [e for e in led.events if e["kind"] == "cut" and 35 <= e["frame"] <= 48]   # the dip is not a cut
    assert any(r.kind == "reused_clip" and abs(r.offset - 43) <= 1 for r in led.reuse)


def test_ledger_write_package(chain, tmp_path):
    root = L.write(L.build(chain), tmp_path / "led")
    for f in ("frames.csv", "events.csv", "shots.csv", "transitions.csv", "reuse.csv", "LEDGER.md", "summary.json"):
        assert (root / f).is_file()
    assert "dip_white" in (root / "LEDGER.md").read_text()


def test_strip_keeps_every_kth_frame_one_second_each(chain, tmp_path):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    assert p.k == 3 and p.kept == len(range(0, 113, 3))
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                          "stream=nb_read_frames,r_frame_rate", "-of", "csv=p=0", str(p.strip)],
                         capture_output=True, text=True, check=True).stdout.strip()
    rate, count = out.split(",")
    assert rate == "1/1" and int(count) == p.kept


def test_step_never_samples_below_the_target():
    assert W.step_for(30, 10) == 3
    assert W.step_for(60, 10) == 6
    assert W.step_for(29.97, 10) == 2          # 15 fps, not 9.99
    assert W.step_for(24, 30) == 1


def test_estimate_and_cap(chain, tmp_path, monkeypatch):
    p = W.prepare(chain, tmp_path / "w2", target_fps=30)
    est = W.estimate(p)
    assert est["tokens_in"] > p.kept * W.TOK_FRAME
    monkeypatch.setattr(W, "send", lambda *a, **k: pytest.fail("must not call the model over the cap"))
    with pytest.raises(W.WatchError, match="over the cap"):
        W.watch(chain, tmp_path / "w3", target_fps=30, max_usd=0.0001)


def test_study_refuses_over_5_without_ok(chain, tmp_path):
    with pytest.raises(S.StudyError, match="Muk"):
        S.run(str(chain), tmp_path, max_usd=6.0)


def _fake_watch(*_a, **_k):
    w = W.Watch(summary="s", hook="h", structure=["a"], sound="none", clips=[], captions=[], techniques=[],
                events=[W.Event(frame=41, kind="dip", description="white flash"),
                        W.Event(frame=84, kind="cut", description="cut to fractal"),
                        W.Event(frame=100, kind="flash", description="a flash the ledger does not have")])
    return w, {"model": "fake", "tokens_in": 1, "tokens_out": 1, "usd": 0.01, "k": 3, "kept": 38, "fps_eff": 10.0}


def test_study_reconciles_both_passes(chain, tmp_path, monkeypatch):
    monkeypatch.setattr(W, "watch", _fake_watch)
    rec = S.run(str(chain), tmp_path, log=tmp_path / "log.jsonl")
    by = {(r["kind"], r["source"]): r for r in rec["events"]}
    assert by[("dip", "both")]["frame"] == 35 and by[("dip", "both")]["model_frame"] == 41
    assert by[("cut", "both")]["frame"] == 83
    assert ("flash", "model") in by
    assert rec["cost_usd"] == 0.01
    root = tmp_path / "chain"
    assert (root / "STUDY.md").is_file() and (root / "study.json").is_file()
    assert list((root / "close").glob("f*.jpg"))
    assert "fake" in (tmp_path / "log.jsonl").read_text()


class _Reply:
    def __init__(self, text, finish, usd):
        self.status_code, self.text, self.headers = 200, text, {"x-litellm-response-cost": str(usd)}
        self._j = {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    def json(self):
        return self._j


def test_cut_off_reply_retries_with_a_bigger_budget_and_counts_both_calls(chain, tmp_path, monkeypatch):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    good = _fake_watch()[0].model_dump_json()
    sent = []

    def post(url, json, headers, timeout):
        sent.append({"max_tokens": json["max_tokens"], "messages": len(json["messages"])})
        return _Reply(good[:40], "length", 0.2) if len(sent) == 1 else _Reply(good, "stop", 0.3)

    monkeypatch.setattr(W, "_gateway", lambda: ("http://gw", "k"))
    monkeypatch.setattr(W.httpx, "post", post)
    w, usage = W.send(p, model="fake", max_tokens=1000)
    assert w.summary == "s"
    assert sent == [{"max_tokens": 1000, "messages": 2}, {"max_tokens": 2000, "messages": 2}]  # fresh, not re-fed
    assert usage["calls"] == 2 and abs(usage["usd"] - 0.5) < 1e-9


def test_a_failed_watch_still_reports_what_it_spent(chain, tmp_path, monkeypatch):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    monkeypatch.setattr(W, "_gateway", lambda: ("http://gw", "k"))
    monkeypatch.setattr(W.httpx, "post", lambda *a, **k: _Reply("{not json", "stop", 0.25))
    with pytest.raises(W.WatchError) as e:
        W.send(p, model="fake")
    assert e.value.usage["calls"] == 2 and abs(e.value.usage["usd"] - 0.5) < 1e-9


def test_the_cap_holds_across_the_retry(chain, tmp_path, monkeypatch):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    calls = []

    def post(url, json, headers, timeout):
        calls.append(json["max_tokens"])
        r = _Reply('{"summary": "cut', "length", 0.6)
        r._j["usage"]["prompt_tokens"] = 100_000   # US$0.40 of input at US$4/M: a retry with 2000 out is ~0.44
        return r

    monkeypatch.setattr(W, "_gateway", lambda: ("http://gw", "k"))
    monkeypatch.setattr(W.httpx, "post", post)
    with pytest.raises(W.WatchError, match="not retrying") as e:
        W.send(p, model="openrouter/google/gemini-4-carbon", max_tokens=1000, max_usd=1.0)
    assert calls == [1000] and abs(e.value.usage["usd"] - 0.6) < 1e-9


def test_estimate_prices_the_reply_budget_send_uses(chain, tmp_path):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    assert W.estimate(p)["tokens_out_max"] == W.OUT_TOKENS


def test_every_call_is_logged_with_its_gateway_id_even_a_timeout(chain, tmp_path, monkeypatch):
    p = W.prepare(chain, tmp_path / "w", target_fps=10)
    good = _fake_watch()[0].model_dump_json()
    replies = iter([_Reply(good[:40], "length", 0.2), _Reply(good, "stop", 0.3)])

    def post(url, json, headers, timeout):
        r = next(replies)
        r.headers["x-litellm-call-id"] = f"call-{r._j['choices'][0]['finish_reason']}"
        return r

    monkeypatch.setattr(W, "_gateway", lambda: ("http://gw", "k"))
    monkeypatch.setattr(W.httpx, "post", post)
    _, usage = W.send(p, model="fake", max_tokens=1000)
    assert usage["call_ids"] == ["call-length", "call-stop"] and usage["calls"] == 2 and usage["unpriced"] == 0

    def timeout(*_a, **_k):
        raise W.httpx.ReadTimeout("slow")

    monkeypatch.setattr(W.httpx, "post", timeout)
    with pytest.raises(W.WatchError) as e:
        W.send(p, model="fake")
    assert e.value.usage["calls"] == 1 and e.value.usage["unpriced"] == 1
