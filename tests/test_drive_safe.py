"""drive_safe path guard: paths are rooted at Muk's content folder, so they must not start with content/."""
import importlib.util
import pathlib

import pytest

_spec = importlib.util.spec_from_file_location(
    "drive_safe", pathlib.Path(__file__).resolve().parent.parent / "scripts" / "drive_safe.py")
drive_safe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drive_safe)


def test_leading_content_prefix_refused():
    # 12-07: a push to content/codesweat/... landed in content/content/codesweat/... and Muk never saw it.
    with pytest.raises(drive_safe.Refused):
        drive_safe.clean("content/codesweat/osi-layer/outputs/v10b")


def test_plain_relative_path_kept():
    assert drive_safe.clean("codesweat/osi-layer/outputs/v10b/") == "codesweat/osi-layer/outputs/v10b"


def test_pull_all_follows_nested_folders_and_skips_outputs(tmp_path, monkeypatch):
    seen = []

    class R:
        returncode, stderr = 0, ""

    monkeypatch.setattr(drive_safe, "rclone", lambda verb, *a, **k: seen.append((verb, a)) or R())
    monkeypatch.setattr(drive_safe, "log", lambda e: None)
    drive_safe.pull("dayinlife", str(tmp_path), None)
    drive_safe.pull("dayinlife", str(tmp_path))
    deep, shallow = seen[0][1], seen[1][1]
    assert "--max-depth" not in deep and "**/outputs/**" in deep and "outputs/**" in deep
    assert shallow[shallow.index("--max-depth") + 1] == "1"
