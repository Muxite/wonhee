"""Idea matrix: generate, rank in a second call, voice rules applied by code, best first; pick one into a card."""
import json

from wonhee import service


def _idea(caption, kind="absurd"):
    return {"premise": "p", "kind": kind, "expectation": "e", "subversion": "s", "lands_at": "drop",
            "format": "timeline", "footage": "one take", "caption": caption, "sound": "trend sound"}


def test_matrix_ranks_and_marks_down_voice_breaks(conn, settings, fake_llm, tmp_path):
    fake_llm.queue(IdeaList=[{"ideas": [_idea("when bro calls me twin but as a normal person i use sqlite"),
                                        _idea("when bro calls me twin but my db is a reel", "trend")]}],
                   IdeaRanking=[{"scores": [{"i": 0, "score": 9, "why": "funny"}, {"i": 1, "score": 7, "why": "ok"}]}])
    msg = service.ideas(conn, settings, "twin + databases", n=2, top=2, out_dir=tmp_path / "ix",
                        results=tmp_path / "none.md")
    data = json.loads((tmp_path / "ix" / "ideas.json").read_text())
    assert data["ideas"][0]["caption"].endswith("my db is a reel")          # 7 beats 9 - 3 for the voice break
    assert any("no-filler-qualifier" in v for v in data["ideas"][1]["voice"])
    assert "no results registry" in msg and (tmp_path / "ix" / "ideas.md").exists()
    calls = fake_llm.calls()
    assert [c["response_format"]["json_schema"]["name"] for c in calls] == ["IdeaList", "IdeaRanking"]
    assert "Voice page" in calls[1]["prompt"] and "Topic" not in calls[1]["prompt"]   # the ranker sees only cards

    out = service.joke("new", tmp_path / "post", {"idea": f"{tmp_path / 'ix' / 'ideas.json'}:0"})
    assert "my db is a reel" in out and json.loads((tmp_path / "post" / "joke.json").read_text())["kind"] == "trend"


def test_card_problems_rank_lower(conn, settings, fake_llm, tmp_path):
    bad = {**_idea("my db is a reel"), "lands_at": "7 seconds"}
    fake_llm.queue(IdeaList=[{"ideas": [bad, _idea("my db is a gif")]}],
                   IdeaRanking=[{"scores": [{"i": 0, "score": 7, "why": "a"}, {"i": 1, "score": 7, "why": "b"}]}])
    service.ideas(conn, settings, "t", n=2, out_dir=tmp_path / "o", results=tmp_path / "none.md")
    d = json.loads((tmp_path / "o" / "ideas.json").read_text())["ideas"]
    assert d[0]["caption"] == "my db is a gif" and any("card:lands_at" in v for v in d[1]["voice"])
