"""RAM caps and VRAM guards (wonhee/resources.py)."""
import subprocess
import sys

import pytest

from wonhee import resources as rs


def test_cap_auto_is_40_percent_with_a_floor(monkeypatch):
    monkeypatch.setenv("WONHEE_MEM_CAP", "auto")
    monkeypatch.setattr(rs, "mem_total_bytes", lambda: 46 * 2**30)
    assert rs.mem_cap() == "18G"
    monkeypatch.setattr(rs, "mem_total_bytes", lambda: 8 * 2**30)
    assert rs.mem_cap() == "6G"
    monkeypatch.setenv("WONHEE_MEM_CAP", "off")
    assert rs.mem_cap() is None
    monkeypatch.setenv("WONHEE_MEM_CAP", "9G")
    assert rs.mem_cap() == "9G"


def test_capped_wraps_heavy_tools_once(monkeypatch):
    monkeypatch.setenv("WONHEE_MEM_CAP", "4G")
    monkeypatch.delenv(rs.CAPPED_ENV, raising=False)
    monkeypatch.setattr(rs, "_user_systemd", lambda: True)
    argv = rs.capped(["ffmpeg", "-i", "x.mp4"])
    assert argv[0] == "systemd-run" and "MemoryMax=4G" in argv and "MemorySwapMax=0" in argv
    assert argv[-3:] == ["ffmpeg", "-i", "x.mp4"]
    assert rs.capped(["git", "status"]) == ["git", "status"]  # light tools are left alone
    monkeypatch.setenv(rs.CAPPED_ENV, "1")  # already inside a capped scope: children share it
    assert rs.capped(["ffmpeg"]) == ["ffmpeg"]


def test_no_cap_in_a_container(monkeypatch):
    monkeypatch.setenv("WONHEE_MEM_CAP", "4G")
    monkeypatch.delenv(rs.CAPPED_ENV, raising=False)
    monkeypatch.setenv("WONHEE_IN_CONTAINER", "1")
    assert rs.cap_prefix() == []


@pytest.mark.skipif(not rs._user_systemd(), reason="needs a user systemd")
def test_cap_kills_only_the_job(monkeypatch):
    """A job that grabs more than its cap dies with SIGKILL; the caller lives."""
    monkeypatch.setenv("WONHEE_MEM_CAP", "200M")
    monkeypatch.delenv(rs.CAPPED_ENV, raising=False)
    hog = [sys.executable, "-c", "b = bytearray(600 * 2**20); b[::4096] = b'x' * len(b[::4096])"]
    r = subprocess.run([*rs.cap_prefix(), *hog], capture_output=True)
    assert r.returncode in (137, -9)
    ok = subprocess.run([*rs.cap_prefix(), sys.executable, "-c", "b = bytearray(20 * 2**20)"])
    assert ok.returncode == 0


def test_cuda_fits_uses_free_vram_and_headroom(monkeypatch):
    monkeypatch.delenv("WONHEE_FORCE_CPU", raising=False)
    monkeypatch.setenv("WONHEE_GPU_HEADROOM_MB", "500")
    monkeypatch.setattr(rs, "vram_free_mb", lambda: 3000)
    assert rs.cuda_fits(2400)
    assert not rs.cuda_fits(2600)
    monkeypatch.setattr(rs, "vram_free_mb", lambda: None)  # no GPU
    assert not rs.cuda_fits(1)
    monkeypatch.setattr(rs, "vram_free_mb", lambda: 99999)
    monkeypatch.setenv("WONHEE_FORCE_CPU", "1")
    assert not rs.cuda_fits(1)


def test_is_cuda_oom():
    class OutOfMemoryError(RuntimeError):
        pass
    assert rs.is_cuda_oom(OutOfMemoryError("x"))
    assert rs.is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not rs.is_cuda_oom(ValueError("bad"))


def test_mask_falls_back_when_the_gpu_is_full(monkeypatch):
    pytest.importorskip("torch")
    from wonhee.edit import mask as mk
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mk, "_gpu_ready", False)
    monkeypatch.setattr(rs, "vram_free_mb", lambda: 300)
    assert mk.gpu_available() is False


def test_mask_oom_mid_call_returns_none_and_releases(monkeypatch):
    import numpy as np
    from wonhee.edit import mask as mk
    released = []
    def boom(im, prompt):
        raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
    monkeypatch.setattr(mk, "boxes_for", boom)
    monkeypatch.setattr(rs, "release_gpu", lambda: released.append(1))
    assert mk.subject_text(np.zeros((8, 8, 3), np.uint8), "person") is None
    assert released == [1]


def test_no_user_bus_means_no_cap(monkeypatch):
    """A stripped env (cron, clean_env()) can't reach the user manager: run uncapped instead of failing."""
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("WONHEE_IN_CONTAINER", raising=False)
    assert rs._user_systemd() is False
