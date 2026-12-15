"""The audience-block contract (docs/audience/README.md § 7): schema, hard gates, ledger."""
import copy
import json
from pathlib import Path

from wonhee import audience_card as ac

EX = Path(__file__).resolve().parents[1] / "docs" / "audience" / "examples"


def _serial() -> dict:
    return json.loads((EX / "serial-ep1.json").read_text())


def _pc() -> dict:
    return json.loads((EX / "pressure-cure-001.json").read_text())


def test_committed_schema_matches_models():
    assert json.loads(ac.SCHEMA_PATH.read_text()) == ac.json_schema()
    assert ac.json_schema()["$schema"].endswith("2020-12/schema")


def test_serial_example_passes():
    assert ac.gates(_serial()) == []


def test_worked_example_fails_gate_3_until_checked_and_signed():
    why = ac.gates(_pc())
    assert why and all(w.startswith("3:") for w in why)
    c = _pc()
    c["credibility"].update(claims_checked=True, human_signoff=True)
    assert ac.gates(c) == []
    assert any("3.4" in n for n in ac.notes(ac.ContentCard.model_validate(c)))


def test_no_audience_block_or_two_fears():
    c = _serial(); del c["audience_block"]
    assert ac.gates(c) == ["1: no audience block"]
    c = _serial(); c["audience_block"]["fear"] = "falling behind on AI and no internship"
    assert any(w.startswith("1:") for w in ac.gates(c))


def test_pressure_cure_needs_a_real_cure():
    for cure in ("", "TBD", "none", "n/a"):
        c = _pc(); c["credibility"].update(claims_checked=True, human_signoff=True)
        c["audience_block"]["cure"] = cure
        assert any(w.startswith("2:") for w in ac.gates(c)), cure


def test_numeric_claims_need_sources():
    c = _serial(); c["credibility"].update(claims=["cut latency 40%"], numeric_claims_have_sources=False)
    assert any("numeric" in w for w in ac.gates(c))


def test_originality_all_ours():
    c = _serial(); c["originality"]["own_pixels"] = False
    assert any(w.startswith("4:") for w in ac.gates(c))


def test_move_graded_on_its_own_signal():
    c = _serial()
    c["audience_block"]["target_signal"] = "sends_per_reach"
    c["audience_block"]["predicted_outcome"]["metric"] = "sends_per_reach"
    assert any(w.startswith("grading:") for w in ac.gates(c))


def test_prediction_must_be_on_the_target_signal():
    c = _serial(); c["audience_block"]["predicted_outcome"]["metric"] = "saves"
    assert any(w.startswith("schema:") for w in ac.gates(c))


def test_serial_block_required_and_continuous():
    c = _serial(); del c["serial"]
    assert any(w.startswith("8:") for w in ac.gates(c))
    one = ac.ContentCard.model_validate(_serial())
    three = ac.ContentCard.model_validate(_serial()); three.serial.episode_number = 3
    assert any("gaps" in w for w in ac.series_gates([one, three]))


def test_pressure_cure_ratio_hold():
    pc = _pc(); pc["credibility"].update(claims_checked=True, human_signoff=True); pc["status"] = "posted"
    cards = [ac.ContentCard.model_validate(pc), ac.ContentCard.model_validate(_serial())]
    assert any(w.startswith("6:") for w in ac.series_gates(cards))


def test_persona_panel_is_optional():
    c = _serial(); c.pop("persona_panel", None)
    assert ac.gates(c) == []


def test_ledger_row_scores_target_only_and_keeps_unknowns_none(tmp_path):
    card = ac.ContentCard.model_validate(_serial())
    pred = ac.ledger_row(card)
    assert pred["actual_target_value"] is None and pred["prediction_error"] is None
    row = ac.ledger_row(card, "2026-12-20", reach=5800, follows=20, profile_visits=334)
    assert row["actual_target_value"] == round(20 / 5800 * 1000, 4)
    assert row["prediction_error"] == round(row["actual_target_value"] - 3.0, 4)
    assert row["sends"] is None and row["episode_number"] == 1
    ledger = tmp_path / "ledger.csv"
    ac.append_ledger(ledger, pred); ac.append_ledger(ledger, row)
    lines = ledger.read_text().splitlines()
    assert lines[0].split(",") == ac.LEDGER_COLUMNS and len(lines) == 3


def test_captured_by_insult_stop_signal():
    rows = [{"keyword_comments": c, "follows": 5, "reach": 10000} for c in (10, 12, 40, 60)]
    assert ac.captured_by_insult(rows)
    rows = [{"keyword_comments": 10, "follows": f, "reach": 10000} for f in (5, 6, 30, 35)]
    assert not ac.captured_by_insult(rows)


def test_check_report_exit(tmp_path):
    text, ok = ac.check([str(EX / "serial-ep1.json")])
    assert ok and "pass" in text and "needs Muk" in text
    text, ok = ac.check([str(EX / "pressure-cure-001.json")])
    assert not ok and "REJECT" in text
