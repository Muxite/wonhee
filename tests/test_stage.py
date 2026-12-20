import json
from datetime import datetime

import pytest

from wonhee import stage as st


def test_new_writes_brief_notes_review_and_refuses_overwrite(tmp_path):
    root = tmp_path / "content" / "stage"
    d = st.new(root, "counter-01", "counter", card="2026-12-19-1", today="2026-12-19")
    text = (d / "brief.md").read_text()
    fm = st.front_matter(text)
    assert fm["core"] == "counter" and fm["state"] == "brief" and fm["card"] == "2026-12-19-1"
    for field in ("## Hook variants", "## Receipts", "## Image plan", "## Voice", "## Keyword + payload",
                  "## Prediction", "keyword: HOURS", "every second your laptop isn't on is costing you"):
        assert field in text
    assert (d / "notes.md").is_file() and (d / "review.md").is_file()
    with pytest.raises(FileExistsError):
        st.new(root, "counter-01", "counter")


@pytest.mark.parametrize("slug,core", [("Bad Slug", "counter"), ("ok", "nope")])
def test_new_rejects_bad_slug_or_core(tmp_path, slug, core):
    with pytest.raises(ValueError):
        st.new(tmp_path, slug, core)


def test_state_moves_forward_on_evidence_only(tmp_path):
    root = tmp_path / "content" / "stage"
    d = st.new(root, "c", "consumer")
    assert st.state_of(st.front_matter((d / "brief.md").read_text()), d, None, {}) == "brief"
    (d / "pin").mkdir()
    (d / "pin" / "pin.json").write_text(json.dumps({"status": "pinned"}))
    fm = {"slug": "c", "state": "brief"}
    assert st.state_of(fm, d, None, {}) == "pinned"
    for v in ("v1", "v2"):
        (d / "outputs" / v).mkdir(parents=True)
    assert st.state_of(fm, d, None, {}) == "v2"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "reel.json").write_text(json.dumps({"versions": [{}, {}, {}]}))
    assert st.state_of(fm, d, proj, {}) == "v3-decide"
    assert st.state_of(fm, d, proj, {"c": "ready"}) == "ready"
    assert st.state_of(fm, d, proj, {"c": "posted"}) == "posted"
    assert st.state_of({**fm, "state": "ready"}, d, None, {}) == "ready"   # brief's state is the floor
    assert st.state_of({**fm, "state": "killed"}, d, proj, {"c": "posted"}) == "killed"


def test_receipts_counts_found_missing_needed(tmp_path):
    content = tmp_path / "content"
    (content / "stage" / "r").mkdir(parents=True)
    (content / "stage" / "r" / "q.sql").write_text("select 1")
    text = ("## Receipts (paths)\n- `content/stage/r/q.sql` the query\n- `content/nope.png` gone\n"
            "- receipt needed: the bill\n## Voice\n- `content/stage/r/q.sql`\n")
    assert st.receipts(text, content) == (1, 1, 1)


def test_board_rows_in_rank_order_killed_last_and_ready_catalog(tmp_path):
    root = tmp_path / "content" / "stage"
    st.new(root, "ladder-01", "ladder")
    st.new(root, "counter-01", "counter")
    k = st.new(root, "consumer-01", "consumer")
    (k / "brief.md").write_text((k / "brief.md").read_text().replace("state: brief", "state: killed"))
    (root / "_vision").mkdir()
    cat = tmp_path / "cat.json"
    cat.write_text(json.dumps({"items": [{"id": "x", "drive": "stage/ladder-01", "status": "ready"}]}))
    md = st.board(root, catalog=cat, now=datetime(2026, 12, 19, 7, 30))
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and not ln.startswith("| reel")]
    assert [r.split(" | ")[0][2:] for r in rows] == ["counter-01", "ladder-01", "consumer-01"]
    assert "| ladder-01 | ladder | ready |" in md and "| consumer-01 | consumer | killed |" in md
    assert "STAGING ONLY" in md and "2026-12-19 07:30" in md
    assert st.write_board(root).name == "BOARD.md"


def test_idea_state_sits_before_brief_and_evidence_still_moves_it(tmp_path):
    root = tmp_path / "content" / "stage"
    d = st.new(root, "stats-trap-01", "consumer", state="idea")
    fm = st.front_matter((d / "brief.md").read_text())
    assert fm["state"] == "idea" and st.state_of(fm, d, None, {}) == "idea"
    (d / "outputs" / "v1").mkdir(parents=True)
    assert st.state_of(fm, d, None, {}) == "v1"
    with pytest.raises(ValueError):
        st.new(root, "x", "consumer", state="ready")


def test_board_lists_series_episodes_and_trials_first(tmp_path):
    root = tmp_path / "content" / "stage"
    st.new(root, "counter-01", "counter", today="2026-12-19")
    series = root / "fastest-agent"
    series.mkdir()
    (series / "SERIES.md").write_text("# series\n")
    for sub in ("ep-00", "ep-01", "trials/t01"):
        (series / sub).mkdir(parents=True)
        (series / sub / "brief.md").write_text(
            f"---\nslug: fastest-agent/{sub}\ncore: series\nstate: brief\nowner: wonhee-lead\nnext: review\n---\n")
    (root / "loose" / "deep").mkdir(parents=True)          # no SERIES.md: nested briefs are not rows
    (root / "loose" / "deep" / "brief.md").write_text("---\ncore: counter\n---\n")
    text = st.board(root, now=datetime(2026, 12, 20, 8, 0))
    rows = [l.split("|")[1].strip() for l in text.splitlines() if l.startswith("| ") and "reel" not in l]
    assert rows == ["fastest-agent/ep-00", "fastest-agent/ep-01", "fastest-agent/trials/t01", "counter-01"]
