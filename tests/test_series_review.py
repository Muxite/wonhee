"""Series review: receipts and leak are strict, craft checks list fixes, the pack only follows a strict pass."""
import json
import shutil
import subprocess

import pytest
from PIL import ImageDraw

from wonhee.edit import rig
from wonhee.edit import series_review as sr

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("tesseract")), reason="ffmpeg+tesseract")

T0 = 1797750000.0
SB = {"v": 1, "t": T0 + 1, "type": "scoreboard", "set": "SimpleQA-50", "metric": "s per correct answer", "value": 38.8,
      "pct": 90, "agent_hours": 3.2, "mode": "static", "row": 33}
GAINS = """# ledger

| date | area | change | metric | before → after | factor | n / basis | verdict | cause / note | trial | revealed |
|---|---|---|---|---|---|---|---|---|---|---|
| 12-19 | model | swap model | tasks/h | 568 → 1,487 | 2.62x | gate | keep | MoE | 19ca73e191 | banked |
| 12-20 | harness | miroflow | useful/h | 4.3 → 22.5 | 5.2x | 35 tasks | keep | 78 s per task | 2aac20188c | banked |
| 12-20 | baseline | Claude on simpleqa-50-v1 | s per correct answer | — → 36.5 | baseline | 50 x 3 seeds | reference | cloud | | no |
| 12-20 | runtime | spec decode | tok/s | 165.6 → 268.1 | 1.62x | L1 | keep | | e18f | day 0 |
"""


def make(tmp_path, beats, leak_text="", verdict="clean", cmds=(), caption_y=None):
    """A day folder with a cut drawn by rig.chrome, its plan, telemetry, redaction.json and series.json."""
    d = tmp_path / "day-00"
    d.mkdir(parents=True)
    (tmp_path / "GAINS.md").write_text(GAINS)
    (tmp_path / "series.json").write_text(json.dumps({"ledger": str(tmp_path / "GAINS.md"), "facts": {"19": "age"},
                                                      "target_s": [2, 10], "slug": "fastest-agent",
                                                      "ready_root": str(tmp_path / "ready")}))
    tel = [SB] + [{"v": 1, "t": T0 + 2 + i, "type": "cmd", "cmd": c} for i, c in enumerate(cmds)]
    (d / "telemetry.jsonl").write_text("".join(json.dumps(e) + "\n" for e in tel))
    (d / "redaction.json").write_text(json.dumps({"verdict": verdict, "canaries_caught": []}))
    plan = {"session": "day-00", "day": 0, "fps": 10, "casts": {"term1.cast": "ok"}, "beats": []}
    t = 0.0
    frames = []
    for name, dur, cap in beats:
        plan["beats"].append({"beat": name, "start": t, "end": t + dur, "caption": cap, "lane": "board", "at": T0,
                              "chip": [rig.chip_view(SB)]})
        for _ in range(int(dur * 10)):
            im = rig.Image.new("RGB", (rig.W, rig.H), rig.BG)
            if leak_text:
                ImageDraw.Draw(im).text((80, 700), leak_text, fill=(255, 255, 255), font=rig._font(44))
            im = rig.chrome(im, 0, SB, "" if caption_y else cap)
            if caption_y:
                ImageDraw.Draw(im).text((100, caption_y), cap, fill=(255, 255, 255), font=rig._font(40, True))
            frames.append(im)
        t += dur
    cut = d / "dayx_rig_preview_v1.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{rig.W}x{rig.H}",
                          "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(cut)],
                         stdin=subprocess.PIPE)
    for im in frames:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    plan["render"] = {"file": cut.name, "sha256": sr.sha256(cut)}
    (d / "dayx_rig_plan_v1.json").write_text(json.dumps(plan))
    return cut


def check(r, name):
    return next(c for c in r["checks"] if c["name"] == name)


def test_numbers_and_receipt_rules(tmp_path):
    assert sr.numbers_in("1,487 tasks, 38.80s, 90% and 2.6x") == ["1487", "38.8", "90", "2.6"]
    (tmp_path / "GAINS.md").write_text(GAINS)
    ok = sr.allowed_numbers(0, {"ledger": str(tmp_path / "GAINS.md"), "facts": {"19": "age"}}, [SB], 0)
    assert "268.1" in ok and "36.5" in ok and "38.8" in ok and "90" in ok and "19" in ok
    assert "78" not in ok and "1487" not in ok                    # banked rows stay hidden until revealed
    old = {"v": 1, "t": T0, "type": "scoreboard", "s_per_answer": 78, "grounded_pct": 49}   # names no set
    assert "49" not in sr.allowed_numbers(0, {}, [old], 0)
    good, bad = sr.receipts_for_text("tonight: bench 50 questions", {}, ["bench 50 questions"])
    assert not bad and good
    assert sr.receipts_for_text("bench 51 questions", {}, ["bench 50 questions"])[1] == ["51"]
    # a piece of a logged row is not a quote of it
    assert sr.receipts_for_text("999 tasks", {}, ["do not claim 999 tasks: fabricated"])[1] == ["999"]
    assert sr.numbers_in(".5s p99 1e9 1,487.5s -38.8s SimpleQA-50 Qwen3") == ["0.5", "99", "1e9", "1487.5", "-38.8",
                                                                             "50", "3"]
    neg = tmp_path / "neg.md"
    neg.write_text(GAINS.replace("| 12-20 | runtime | spec decode | tok/s | 165.6 → 268.1 | 1.62x | L1 | keep | | e18f | day 0 |",
                                 "| 12-20 | runtime | spec | tok/s | 999 | 2x | L1 | not a baseline | | e18f | day 99 |"))
    assert "999" not in sr.allowed_numbers(0, {"ledger": str(neg)}, [], 0)


def test_plan_must_name_the_cut_and_episode(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "DAY 0 OF ONE GPU"), ("intro", 1.5, "SPEC DECODE 268.1 TOK/S")])
    with pytest.raises(sr.ReviewError, match="disagrees"):
        sr.review(cut, ep=99)
    with pytest.raises(sr.ReviewError, match="fps"):
        sr.review(cut, fps=1)
    plan = cut.with_name("dayx_rig_plan_v1.json")
    p = json.loads(plan.read_text())
    p["render"]["sha256"] = "0" * 64
    plan.write_text(json.dumps(p))
    r = sr.review(cut)
    assert "receipts" in r["strict_fail"] and any("does not name this cut" in x for x in check(r, "receipts")["items"])


def test_unplanned_lone_digit_on_screen_fails(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "DAY 0 OF ONE GPU"), ("intro", 1.5, "WATCH THE AGENTS")])
    # same frames, but the plan said a different caption: the OCR'd "9 AGENTS" has no receipt
    plan = cut.with_name("dayx_rig_plan_v1.json")
    cut2 = make(tmp_path / "b", [("hook", 1.5, "DAY 0 OF ONE GPU"), ("intro", 1.5, "WATCH 9 AGENTS")])
    p = json.loads(cut2.with_name("dayx_rig_plan_v1.json").read_text())
    p["beats"][1]["caption"] = "WATCH THE AGENTS"
    cut2.with_name("dayx_rig_plan_v1.json").write_text(json.dumps(p))
    r = sr.review(cut2)
    assert "receipts" in r["strict_fail"] and any("on screen 9" in x for x in check(r, "receipts")["items"])
    del plan


def test_split_secret_is_found():
    assert sr.secret_scan("export X=1\nsk- abcdefghijklmnopqrstu")
    assert sr.secret_scan("note CANARY-3-0a1b2c")
    assert sr.secret_scan("sk-abcdefghij\nklmnopqrstu") and sr.secret_scan("CANARY-\nabcdef")
    assert sr.numbers_in("38.8,999") == ["38.8", "999"]
    assert sr.numbers_in("latency...999 ms") and sr.secret_scan("using sk- abcdefghijklmnopqrstu")


def test_receipted_cut_passes_strict_checks(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "MY AGENT DECODES 268.1 TOK/S"), ("intro", 2.5, "I'M 19 AND THIS IS DAY 0")])
    r = sr.review(cut)
    assert not r["strict_fail"], r["checks"]
    assert check(r, "hook")["ok"] and check(r, "length")["ok"] and check(r, "captions")["ok"], r["checks"]
    assert check(r, "banner+chip")["ok"], check(r, "banner+chip")
    md, js = sr.write_review(r)
    assert md.name == "dayx_rig_preview_v1.review.md" and "Verdict: PASS" in md.read_text()
    assert sr.write_review(r)[0].name == "dayx_rig_preview_v1.review-2.md"        # never overwrites
    out = sr.pack(js, tmp_path / "ready", hook_fn=lambda *a: ["WE HIT 999 TOK/S", "ONE GPU, 36.5 S BASELINE",
                                                                  "sk-abcdefghijklmnopqrstu"])
    assert out.name == "fastest-agent-day-00-v1"
    hooks = (out / "hooks.md").read_text()
    assert "HELD (no receipt for 999)" in hooks and "ok: ONE GPU, 36.5 S BASELINE" in hooks
    assert "sk-abc" not in hooks + (out / "caption.txt").read_text()
    assert (out / "fastest-agent-day-00.mp4").exists() and "268.1" in (out / "caption.txt").read_text()
    assert sr.pack(js, tmp_path / "ready").name == "fastest-agent-day-00-v2"
    with open(cut, "ab") as f:                   # the cut changes after its review: no pack
        f.write(b"\0")
    with pytest.raises(sr.ReviewError, match="changed"):
        sr.pack(js, tmp_path / "ready")


def test_banked_number_fails_receipts_until_revealed(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "MY AGENT DID 78 TASKS"), ("intro", 2.5, "DAY 0")])
    r = sr.review(cut)
    assert r["verdict"] == "FAIL" and r["strict_fail"] == ["receipts"]
    assert any("78" in x for x in check(r, "receipts")["items"])
    md, js = sr.write_review(r)
    with pytest.raises(sr.ReviewError, match="strict"):
        sr.pack(js, tmp_path / "ready")
    g = tmp_path / "GAINS.md"
    g.write_text(g.read_text().replace("| 2aac20188c | banked |", "| 2aac20188c | day 0 |"))
    assert not sr.review(cut)["strict_fail"]


def test_leak_is_strict(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "DAY 0 OF ONE GPU"), ("intro", 1.5, "SPEC DECODE 268.1 TOK/S")],
               leak_text="export TOKEN=sk-abcdefghijklmnopqrstu12345")
    r = sr.review(cut)
    assert "leak" in r["strict_fail"] and check(r, "leak")["items"]


def test_studio_gate_verdict_is_required(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "DAY 0 OF ONE GPU"), ("intro", 1.5, "HELLO THERE")], verdict="LEAK")
    assert "leak" in sr.review(cut)["strict_fail"]


def test_caption_outside_safe_area_is_a_fix(tmp_path):
    cut = make(tmp_path, [("hook", 1.5, "WATCH THIS AGENT"), ("intro", 1.5, "NOTHING HIDDEN HERE")], caption_y=1700)
    r = sr.review(cut)
    assert not check(r, "captions")["ok"] and r["verdict"] == "FIX" and not r["strict_fail"]


def test_service_exit_status(tmp_path, settings):
    from wonhee import service
    cut = make(tmp_path, [("hook", 1.5, "MY AGENT ANSWERS IN 78 SECONDS"), ("intro", 2.5, "DAY 0")])
    ok, text = service.series(settings, "review", str(cut), no_llm=True)
    assert not ok and text.startswith("FAIL")
    ok, text = service.series(settings, "pack", str(cut), no_llm=True)
    assert not ok and "strict" in text


def test_dayx_ingest_skips_the_rig_board(tmp_path):
    from wonhee.analyze import session
    for n in ("board.mp4", "face-01.mp4", "voice-01.wav", "dayx_rig_preview_v1.mp4"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in session.media_files(tmp_path)] == ["face-01.mp4", "voice-01.wav"]


def test_speed_claims_and_series_speeds(tmp_path):
    assert sr.speed_claims("78 SECONDS ON ONE GPU, 38.8s/answer, 3.1 min, 9 hours, 50 sets") == ["78", "38.8", "3.1"]
    (tmp_path / "GAINS.md").write_text(GAINS)
    cfg = {"ledger": str(tmp_path / "GAINS.md")}
    pair = sr.series_metric(cfg, [SB])
    assert pair == ("SimpleQA-50", "s per correct answer")
    sp = sr.series_speeds(pair, cfg, [SB, {"type": "scoreboard_live", "set": "boss-12", "value": 157.7,
                                           "metric": "s per grounded answer"}])
    assert "38.8" in sp and "36.5" in sp and "157.7" not in sp and "78" not in sp
    assert sr.series_metric({"metric": {"set": "X-9", "unit": "s per task"}}, [SB]) == ("X-9", "s per task")


def test_two_speed_metrics_fail_unless_old_set_labelled(tmp_path):
    cut = make(tmp_path / "a", [("hook", 1.5, "AN ANSWER IN 78 SECONDS"), ("intro", 1.5, "DAY 0 OF ONE GPU")])
    r = sr.review(cut)
    assert "one metric" in r["strict_fail"]
    assert any("78" in x and "old set" in x for x in check(r, "one metric")["items"])
    cut = make(tmp_path / "b", [("hook", 1.5, "38.8 SECONDS PER CORRECT ANSWER"),
                                ("intro", 1.5, "OLD SET: 78 SECONDS PER TASK")])
    r = sr.review(cut)
    assert check(r, "one metric")["ok"], check(r, "one metric")


def test_ocr_lines_glue_rules():
    def w(t, x0, x1):
        return {"text": t, "conf": 90, "line": (1,), "box": (x0, 0, x1, 30)}
    assert sr.ocr_lines([w("38", 0, 40), w(".8s", 42, 80)])[0][0] == "38.8s"
    assert sr.numbers_in(sr.ocr_lines([w("19.", 0, 40), w("38.8", 44, 100)])[0][0]) == ["19", "38.8"]
    assert sr.ocr_lines([w("38", 0, 40), w(".", 52, 56), w("8s", 68, 90)])[0][0] == "38.8s"


def test_codex_round4_bypasses(tmp_path):
    assert sr.secret_scan("using sk - abcdefghijklmnopqrstu")
    assert "999" in sr.numbers_in("MODEL Qwen3.0.999 READY")
    (tmp_path / "GAINS.md").write_text(GAINS)
    cfg = {"ledger": str(tmp_path / "GAINS.md")}
    pair = ("SimpleQA-50", "s per correct answer")
    other = {"type": "scoreboard", "set": "SimpleQA-500", "metric": "s per correct answer", "value": 78}
    sp = sr.series_speeds(pair, cfg, [SB, other])
    assert "78" not in sp
    for bad in ("38.8 s per task", "38.8 minutes per correct answer", "78 ms per task", "78 s per correct answer",
                "AN ANSWER IN 2 HOURS PER TASK", "38.8 s per 90 tasks", "38.8 s per correct answer pair",
                "38.8 s per correct answer on 38.8 ms per task"):
        assert sr.off_metric(bad, pair, sp), bad
    for good in ("I'M 19. 38.8 SECONDS PER CORRECT ANSWER ON ONE GAMING GPU.", "38.8s 90% correct",
                 "tonight: 9 hours of runs", "36.5 s per correct answer"):
        assert not sr.off_metric(good, pair, sp), good
    assert sr.same_set("simpleqa-50-v1", "SimpleQA-50") and not sr.same_set("SimpleQA-500", "SimpleQA-50")
