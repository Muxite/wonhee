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


def _fake(monkeypatch, exists: bool):
    calls = []

    class R:
        stdout, stderr = "", ""

    def rc(verb, *a, **k):
        calls.append((verb, a))
        r = R()
        r.returncode = 0 if (verb != "lsf" or exists) else 3
        return r
    monkeypatch.setattr(drive_safe, "rclone", rc)
    monkeypatch.setattr(drive_safe, "log", lambda e: None)
    return calls


def test_new_project_push_creates_a_fresh_folder_with_inputs(tmp_path, monkeypatch):
    # Muk 12-13: inputs and outputs live together in a new project folder, no outputs/ subfolder needed.
    (tmp_path / "clip.mp4").write_bytes(b"x")
    calls = _fake(monkeypatch, exists=False)
    drive_safe.push(str(tmp_path), "ref/insta-2026-12-13", new_project=True)
    assert any(v == "copy" and "--immutable" in a and "--dry-run" not in a for v, a in calls)


def test_new_project_push_refuses_an_existing_folder(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    _fake(monkeypatch, exists=True)
    with pytest.raises(drive_safe.Refused):
        drive_safe.push(str(tmp_path), "dayinlife", new_project=True)


def test_new_project_needs_a_topic_folder(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("x")
    _fake(monkeypatch, exists=False)
    with pytest.raises(drive_safe.Refused):
        drive_safe.push(str(tmp_path), "brandnew", new_project=True)


def test_plain_push_outside_outputs_still_refused(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(drive_safe.Refused):
        drive_safe.push(str(tmp_path), "dayinlife/raw")


def test_day_push_adds_dayx_outputs_into_the_day_folder(tmp_path, monkeypatch):
    # dayx 12-13: outputs sit beside Muk's recordings in making-<y>/day-<NN>; only new dayx_* names.
    (tmp_path / "dayx_v1_day03.mp4").write_bytes(b"x")
    calls = _fake(monkeypatch, exists=True)
    drive_safe.push(str(tmp_path), "making-a-synth/day-03", day=True)
    assert any(v == "copy" and "--immutable" in a and "--dry-run" not in a for v, a in calls)


@pytest.mark.parametrize("name,path", [("face.mp4", "making-a-synth/day-03"), ("dayx_a.mp4", "making-a-synth"),
                                       ("dayx_a.mp4", "dayinlife/day-03"), ("dayx_a.mp4", "making-x/day-03/sub")])
def test_day_push_refuses_other_files_and_folders(tmp_path, monkeypatch, name, path):
    (tmp_path / name).write_bytes(b"x")
    _fake(monkeypatch, exists=True)
    with pytest.raises(drive_safe.Refused):
        drive_safe.push(str(tmp_path), path, day=True)
