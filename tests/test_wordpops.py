"""Keyword-timed photo pops (insta gap 5): plan frames from word times, snapping onto cuts, and a render the
full-frame ledger sees on exactly the planned frames."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from wonhee.edit import wordpops as WP

W = WP.SpokenWord
FPS = 30
# "is it just me or ... young founders. [pause] waking up at 5am [pause] riding around"
WORDS = [W(0, 200, "is"), W(200, 400, "it"), W(400, 700, "young"), W(700, 1100, "founders."),
         W(1500, 1800, "waking"), W(1800, 1950, "up"), W(1950, 2100, "at"), W(2100, 2600, "5am"),
         W(3100, 3500, "riding"), W(3500, 3900, "around")]


def test_plan_lands_lead_frames_early_staggers_and_clears_at_the_clause_end():
    p = WP.plan(WORDS, [WP.Cue("Waking", [0, 1, 2])], FPS, 150)
    word_f = round(1.5 * FPS)                       # f45
    assert [x.frame_in for x in p.pops] == [word_f - 2, word_f + 2, word_f + 6]
    assert [x.slot for x in p.pops] == [-1, 0, 1]
    clear = round(2.6 * FPS)                        # "5am" ends, then a 500 ms pause
    assert {x.frame_out for x in p.pops} == {clear - 1}
    assert p.missing == [] and p.snapped == []


def test_plan_snaps_onto_jump_cuts_and_reports_it():
    p = WP.plan(WORDS, [WP.Cue("waking", [0, 1, 2], order="lrc")], FPS, 150, cuts=[42, 81])
    assert p.pops[0].frame_in == 42                 # the pop hides the jump cut at f42
    assert {x.frame_out for x in p.pops} == {80}    # cleared on the cut at f81, not at f78
    assert [x.slot for x in p.pops] == [-1, 1, 0]
    assert len(p.snapped) == 2


def test_plan_finds_the_nth_occurrence_and_flags_a_missing_word():
    words = WORDS + [W(4000, 4300, "waking"), W(4300, 4600, "again")]
    p = WP.plan(words, [WP.Cue("waking", [3], occurrence=2), WP.Cue("unicorn", [0])], FPS, 200)
    assert len(p.pops) == 1 and p.pops[0].frame_in == round(4.0 * FPS) - 2 and p.pops[0].slot == 0
    assert p.missing == ["'unicorn' (occurrence 1)"]


def test_plan_rejects_bad_cues():
    with pytest.raises(ValueError, match="1-3 images"):
        WP.plan(WORDS, [WP.Cue("waking", [0, 1, 2, 3])], FPS, 150)
    with pytest.raises(ValueError, match="order"):
        WP.plan(WORDS, [WP.Cue("waking", [0, 1], order="xyz")], FPS, 150)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_pops_on_the_planned_frames_as_the_ledger_measures_them(tmp_path):
    from wonhee.analyze import ledger as L
    bg = tmp_path / "talk.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x404040:s=270x480:r=30:d=4",
                    "-f", "lavfi", "-i", "sine=f=220:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(bg)], check=True)
    imgs = []
    for k, c in enumerate([(230, 60, 60), (60, 200, 90), (70, 90, 230)]):
        im = Image.fromarray(np.full((90, 120, 3), c, np.uint8))
        imgs.append(tmp_path / f"p{k}.png")
        im.save(imgs[-1])
    plan = WP.plan(WORDS, [WP.Cue("waking", [0, 1, 2])], FPS, 120)
    out = WP.render(bg, imgs, plan, tmp_path / "pops.mp4", fps=FPS, size=(270, 480), click=True)
    led = L.build(out)
    assert led.frames == 120
    # the ledger's per-frame change (every frame decoded, count checked against ffprobe): the picture changes on
    # exactly the planned frames and nowhere else
    changed = [r["frame"] for r in led.rows if r["chg_area"] > 0.002]
    want = sorted({p.frame_in for p in plan.pops} | {plan.pops[0].frame_out + 1})
    assert changed == want, (changed, want)
    a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    assert a == "aac"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_word_pops_node_runs_in_a_chain_and_flags_a_missing_word(conn, settings, tmp_path):
    import wonhee.nodes.compose  # noqa: F401  registers word_pops
    from tests.fakes import fake_deps
    from tests.test_nodes_subs import flags, out, run_chain, store_video
    from wonhee.db import repo
    from wonhee.nodes.images import Images, Slide, save_images
    from wonhee.nodes.subtitles import Line, Subtitles, Word, save_subs
    bg = tmp_path / "talk.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x404040:s=270x480:r=30:d=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg)], check=True)
    words = [Word(start_ms=w.start_ms, end_ms=w.end_ms, text=w.text) for w in WORDS[:8]]
    subs = save_subs(conn, settings.media_dir, Subtitles(lines=[Line(id=1, start_ms=0, end_ms=2600, source="speech",
                                                                     text=" ".join(w.text for w in words),
                                                                     words=words)]))
    items = []
    for k in range(3):
        p = tmp_path / f"i{k}.png"
        Image.new("RGB", (120, 90), (60 + 60 * k, 120, 200 - 50 * k)).save(p)
        items.append(Slide(sha=repo.save_file(conn, settings.media_dir, p, "image", "image/png")))
    imgs = save_images(conn, settings.media_dir, Images(items=items))
    rid, status = run_chain(conn, settings, [{"id": "p", "node": "word_pops",
                                              "in": {"video": store_video(conn, settings, bg), "subtitles": subs,
                                                     "images": imgs},
                                              "params": {"cues": [{"word": "waking", "images": [0, 1, 2]},
                                                                  {"word": "unicorn", "images": [0]}],
                                                         "click": False}}], fake_deps())
    assert status == "done"
    assert out(conn, rid, "p", "video")
    assert "POP_WORD_MISSING" in flags(conn, rid, "p")
