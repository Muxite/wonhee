"""wonhee.trials: one best-effort row into the automax trial ledger per loop result (design: Trial ledger hooks)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from wonhee import trials


def test_log_passes_every_field_and_skips_unknowns(trial_log):
    assert trials.log("wonhee-golden", "v2 vs golden", "keep", metric="checks_passed", value=7, baseline=None, n=9,
                      evidence=Path("/x/v2.vs-golden.md"), wall_s=1.5)
    [row] = trial_log()
    assert row["loop"] == "wonhee-golden" and row["change"] == "v2 vs golden" and row["decision"] == "keep"
    assert row["value"] == "7" and row["n"] == "9" and row["evidence"] == "/x/v2.vs-golden.md" and row["wall-s"] == "1.5"
    assert "baseline" not in row                       # unknowns are left out, never sent as 0 or "None"
    assert row["ref"] == trials.ref()                  # the wonhee commit the row was made with


def test_ref_is_the_checkout_head(monkeypatch):
    r = trials.ref()
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=trials.REPO, capture_output=True, text=True).stdout.strip()
    assert r is not None and r.split("-dirty")[0] == head


def test_older_env_name_still_works(trial_log, monkeypatch):
    fake = os.environ.pop("AUTOMAX_TRIAL")
    monkeypatch.delenv("AUTOMAX_TRIAL", raising=False)
    monkeypatch.setenv("WONHEE_TRIAL_BIN", fake)
    assert trials.log("wonhee-golden", "x", "keep") and len(trial_log()) == 1


def test_missing_logger_warns_on_stderr_only(trial_log, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AUTOMAX_TRIAL", str(tmp_path / "missing"))
    assert trials.log("wonhee-golden", "x", "keep") is False
    out, err = capsys.readouterr()
    assert out == "" and "trial not logged" in err and "missing" in err


def test_failing_or_hanging_logger_warns_and_never_raises(trial_log, monkeypatch, tmp_path, capsys):
    bad = tmp_path / "bad"
    bad.write_text("#!/bin/sh\necho 'unknown loop' >&2\nexit 1\n")
    bad.chmod(0o755)
    monkeypatch.setenv("AUTOMAX_TRIAL", str(bad))
    assert trials.log("wonhee-golden", "x", "keep") is False
    assert "unknown loop" in capsys.readouterr().err

    def hang(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 20)
    monkeypatch.setattr(trials.subprocess, "run", hang)
    assert trials.log("wonhee-golden", "x", "keep") is False
    assert "timed out" in capsys.readouterr().err


def test_off_means_nothing_written_anywhere(trial_log, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("WONHEE_TRIALS", "0")
    assert trials.log("wonhee-golden", "x", "keep") is False
    trials.remember("wonhee-golden", "k", 3, "abc", "v1")
    assert trial_log() == [] and not Path(os.environ["WONHEE_TRIALS_STATE"]).exists()
    assert capsys.readouterr().err == ""


def test_remember_and_last(trial_log):
    assert trials.last("gauge-predictor", "backtest") is None
    trials.remember("gauge-predictor", "backtest", 20.0, "aaa", "aaa")
    trials.remember("gauge-predictor", "backtest", 18.0, "bbb", "bbb")
    assert trials.last("gauge-predictor", "backtest")["value"] == 18.0
    assert trials.last("gauge-predictor", "backtest", not_ref="bbb")["value"] == 20.0   # the parent, not itself
    assert trials.last("gauge-predictor", "other") is None


# ---------------------------------------------------------------- gauge backtest (loop gauge-predictor)

CELLS = [{"workload": "w", "target": "wall_s", "predictor": "p", "n": 4, "censored": 0, "no_actual": 0,
          "coverage": 1.0, "mape": 0.10, "median_ratio": 1.0, "scored": 4},
         {"workload": "w", "target": "vram", "predictor": "p", "n": 2, "censored": 1, "no_actual": 0,
          "coverage": None, "mape": 0.40, "median_ratio": 1.0, "scored": 1},
         {"workload": "w", "target": "x", "predictor": "p", "n": 1, "censored": 1, "no_actual": 0,
          "coverage": None, "mape": None, "median_ratio": None, "scored": 0}]


def test_backtest_pooled_error_pct():
    from gauge.backtest import overall
    value, n = overall(CELLS)
    assert n == 5 and value == pytest.approx(100 * (0.10 * 4 + 0.40 * 1) / 5)
    assert overall([]) == (None, 0)


def _backtest(monkeypatch, cells, ref, *argv):
    import gauge.backtest
    from gauge import cli
    monkeypatch.setattr(gauge.backtest, "backtest", lambda conn: cells)
    monkeypatch.setattr(trials, "ref", lambda: ref)
    monkeypatch.setattr(cli.store, "connect", lambda db: None)
    return cli.main(["backtest", *argv])


def test_backtest_trial_is_opt_in_and_judged_against_the_parent_ref(trial_log, monkeypatch, capsys):
    assert _backtest(monkeypatch, CELLS, "aaa") == 0               # a plain backtest: remembered, not logged
    assert trial_log() == []
    worse = [dict(c, mape=c["mape"] and c["mape"] * 2) for c in CELLS]
    better = [dict(c, mape=c["mape"] and c["mape"] / 2) for c in CELLS]
    assert _backtest(monkeypatch, better, "bbb", "--trial", "median of last 3 runs") == 0
    assert _backtest(monkeypatch, worse, "ccc", "--trial", "drop warmup") == 0
    a, b = trial_log()
    assert a["loop"] == "gauge-predictor" and a["decision"] == "keep" and a["parent"] == "aaa" and a["ref"] == "bbb"
    assert float(a["value"]) == pytest.approx(8.0) and float(a["baseline"]) == pytest.approx(16.0) and a["n"] == "5"
    assert a["change"] == "median of last 3 runs" and a["metric"] == "abs_error_pct" and a["evidence"]
    assert b["decision"] == "discard" and b["parent"] == "bbb"
    assert "trial" in capsys.readouterr().out


def test_backtest_trial_without_a_baseline_holds(trial_log, monkeypatch):
    assert _backtest(monkeypatch, CELLS, "aaa", "--trial", "first") == 0
    [row] = trial_log()
    assert row["decision"] == "hold" and "baseline" not in row and "parent" not in row


# ---------------------------------------------------------------- the real automax CLI, against a temp ledger

AUTOMAX = Path(os.environ.get("AUTOMAX_HOME", Path.home() / "projects/automax"))


@pytest.mark.skipif(not (AUTOMAX / "scripts/trial").is_file(), reason="no automax checkout")
def test_rows_fit_the_automax_contract(trial_log, monkeypatch, tmp_path):
    """Against the real `scripts/trial` with TRIALS_HOME in a temp dir: never the shared ledger."""
    monkeypatch.setenv("AUTOMAX_TRIAL", str(AUTOMAX / "scripts/trial"))
    monkeypatch.setenv("TRIALS_HOME", str(tmp_path / "ledger"))
    assert trials.log("wonhee-golden", "v3 vs golden g.mp4", "keep", value=9, baseline=7, n=9, parent="v2.mp4",
                      evidence=tmp_path / "v3.vs-golden.md", wall_s=2.0)
    [row] = [json.loads(x) for x in (tmp_path / "ledger/trials.jsonl").read_text().splitlines()]
    assert row["loop"] == "wonhee-golden" and row["delta"] == 2 and row["n"] == 9 and row["ref"] == trials.ref()
    assert row["metric"] == "checks_passed" and row["parent"] == "v2.mp4" and row["wall_s"] == 2.0


def test_ref_unknown_outside_a_checkout(trial_log, monkeypatch):
    monkeypatch.setattr(trials, "ref", lambda: None)
    assert trials.log("wonhee-golden", "x", "keep")
    assert trial_log()[0]["ref"] == "unknown"      # never left for automax to fill from the caller's cwd


def test_corrupt_state_is_ignored(trial_log):
    p = Path(os.environ["WONHEE_TRIALS_STATE"])
    for junk in ("[1, 2]", "{not json", '{"gauge-predictor:backtest": [{"ref": "a"}, 3]}'):
        p.write_text(junk)
        assert trials.last("gauge-predictor", "backtest") is None
        trials.remember("gauge-predictor", "backtest", 5.0, "b", "b")
        assert trials.last("gauge-predictor", "backtest")["value"] == 5.0


def test_hook_turns_errors_into_one_warning(capsys):
    def boom():
        raise KeyError("value")
    assert trials.hook(boom)() is None
    out, err = capsys.readouterr()
    assert out == "" and "trial not logged" in err and "boom" in err


def test_backtest_over_a_different_run_set_holds(trial_log, monkeypatch):
    assert _backtest(monkeypatch, CELLS, "aaa") == 0
    more = CELLS + [dict(CELLS[0], target="cpu", scored=3, mape=0.01)]
    assert _backtest(monkeypatch, more, "bbb", "--trial", "x") == 0
    [row] = trial_log()
    assert row["decision"] == "hold" and row["parent"] == "aaa"     # better number, but not the same runs


def test_backtest_nothing_scored_says_so(trial_log, monkeypatch, capsys):
    assert _backtest(monkeypatch, [], "aaa", "--trial", "x") == 0
    assert trial_log() == [] and "nothing scored" in capsys.readouterr().err
