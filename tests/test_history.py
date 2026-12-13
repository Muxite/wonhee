"""Collecting Muk's turns from transcripts: harness noise dropped, wake-wrapped words unwrapped, agent runs skipped,
and the miner's chunking and dry run (no model call)."""
import json

from wonhee import history as h


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _u(text, uid, ts="2026-11-30T00:00:00Z"):
    return {"type": "user", "uuid": uid, "timestamp": ts, "message": {"content": text}}


def _a(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def test_transcript_turns(tmp_path):
    d = tmp_path / "-home-muk-projects-wonhee"; d.mkdir()
    _write(d / "s1.jsonl", [
        _u("make ER diagram reel", "1"), _a("here is v1 with the caption at the top"),
        _u("put the caption in the middle", "2"),
        _u("<local-command-caveat>x</local-command-caveat>", "3"),
        _u("This session is being continued from a previous conversation", "4"),
        _u('<wake><message trigger="true" from="human" id="c">make it a bit slower</message></wake>', "5"),
        _u([{"type": "text", "text": "[Image: original 10x10]\nthis is the one I want to mimic"}], "6"),
    ])
    _write(d / "s2.jsonl", [_u("Agent instructions for this run were loaded from x", "9"), _u("ignored", "10")])
    turns = h.collect([d], paperclip=False)
    texts = [t.text for t in turns]
    assert texts == ["make ER diagram reel", "put the caption in the middle", "make it a bit slower",
                     "this is the one I want to mimic"]
    assert "caption at the top" in turns[1].context


def test_mine_dry_run_counts_without_calling(tmp_path, settings):
    turns = [h.Turn(id=str(i), source="claude:x", ts=f"2026-11-30T00:00:{i:02d}", context="c" * 500,
                    text="t" * 5000) for i in range(20)]
    assert len(h._chunks(turns)) >= 2
    out = h.mine(None, settings, turns, dry_run=True)
    assert "20 new" in out and "est $" in out


def test_stand_in_comments_keep_only_muks_quoted_words():
    from wonhee.history import muk_words
    plain = "make it slower"
    assert muk_words(plain) == plain
    proxy = ("Muk, verbatim:\n\n> the idea is a trndsttr edit\n>\n> dish after dish\n\nGo ahead.\n\n"
             "_(steering note written by Claude for Muk; not Muk's own words)_")
    assert muk_words(proxy) == "the idea is a trndsttr edit\ndish after dish"
    assert muk_words("[for Muk] use the desk clip") == ""
