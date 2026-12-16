"""wonhee.trials: one best-effort line into the automax trial ledger."""
import importlib


def test_log_calls_the_logger_and_never_raises(tmp_path, monkeypatch):
    out = tmp_path / "args"
    fake = tmp_path / "trial"
    fake.write_text(f'#!/bin/sh\necho "$@" > {out}\n')
    fake.chmod(0o755)
    monkeypatch.setenv("WONHEE_TRIAL_BIN", str(fake))
    monkeypatch.setenv("WONHEE_TRIALS", "1")
    from wonhee import trials
    importlib.reload(trials)
    assert trials.log("wonhee-golden", "v2 vs golden", "keep", metric="checks_passed", value=7, baseline=None)
    a = out.read_text()
    assert "--loop wonhee-golden" in a and "--value 7" in a and "baseline" not in a
    monkeypatch.setenv("WONHEE_TRIAL_BIN", str(tmp_path / "missing"))
    importlib.reload(trials)
    assert trials.log("wonhee-golden", "x", "keep") is False
    monkeypatch.setenv("WONHEE_TRIALS", "0")
    importlib.reload(trials)
