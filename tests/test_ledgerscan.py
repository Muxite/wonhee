"""ledgerscan: flags and runs on a small ledger, and the CLI exit code."""
import subprocess
import sys

from wonhee.analyze import ledgerscan as L

CSV = "frame,slip_px,obj_method\n0,,ref\n1,0.5,sift\n2,6.0,sift\n3,7.0,hold\n4,0.4,sift\n"


def test_flag_runs_report(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(CSV)
    rows = L.load(p)
    assert L.flag(rows, "slip_px", above=4) == [2, 3]
    assert L.runs([2, 3, 9]) == [(2, 3), (9, 9)]
    md = L.report(rows, [{"name": "slip_px", "above": 4}, {"name": "obj_method", "equals": "hold"}])
    assert "- frames 2-3 (count 2)" in md and "- frame 3" in md


def test_cli_exit_code(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(CSV)
    mod = L.__file__
    assert subprocess.run([sys.executable, mod, str(p), "--rule", "slip_px:above:100"]).returncode == 0
    assert subprocess.run([sys.executable, mod, str(p), "--rule", "slip_px:above:4"],
                          capture_output=True).returncode == 1
