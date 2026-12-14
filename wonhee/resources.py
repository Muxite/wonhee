"""RAM and VRAM guards: one heavy job can't take the box down, and a full GPU means a slower fallback, not a crash.

RAM. Every `wonhee` command runs inside its own memory-capped systemd scope (`run_capped_cli`), and every
ffmpeg that runs outside one (MCP server, creative worker, library calls) gets its own scope (`capped`). Over
the cap the kernel kills only that job: tmux panes, agents and other renders survive. The scope also gets no
swap, so a runaway job can't fill swap and slow everything else to a crawl. Inside a container (or without a
user systemd) the prefix is empty and the container's own memory limit does the same job.

VRAM. The GPU is shared with llama-servers and other sessions. Before a model loads, `cuda_fits(mb)` checks
real free VRAM through NVML; when it doesn't fit, callers take their CPU path. `release_gpu()` drops every
cached model so a long-lived process gives the memory back.

Knobs: WONHEE_MEM_CAP (e.g. 16G; "off" disables), WONHEE_GPU_HEADROOM_MB (default 512).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# Fragmentation is the usual cause of "CUDA out of memory" with free memory left; let the allocator grow segments.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

CAPPED_ENV = "WONHEE_CAPPED"  # set inside a scope, so nested calls don't wrap twice
HEAVY = {"ffmpeg", "ffprobe", "demucs", "yt-dlp"}


# ------------------------------------------------------------------ RAM

def mem_total_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def mem_cap() -> str | None:
    """The per-job RAM cap as a systemd size ("18G"), or None when capping is off.

    Default: 40% of RAM, at least 6G. On jifan (46 GiB) that's 18G: room for a 4K decode plus numpy, and the
    rest of the box (Postgres, Paperclip, agents, two more renders) keeps running."""
    v = os.environ.get("WONHEE_MEM_CAP", "auto").strip()
    if v.lower() in ("off", "0", "none", ""):
        return None
    if v.lower() != "auto":
        return v
    total = mem_total_bytes()
    if not total:
        return None
    return f"{max(6, int(total * 0.40 / 2**30))}G"


def in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() or os.environ.get("WONHEE_IN_CONTAINER") == "1"


def _user_systemd() -> bool:
    if not shutil.which("systemd-run") or in_container():
        return False
    # systemd-run --user finds the user manager through these; a stripped env (clean_env(), cron) has neither, and
    # then systemd-run fails with "Failed to connect to bus" after we'd already exec'd into it.
    if os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return True
    rt = os.environ.get("XDG_RUNTIME_DIR")
    return bool(rt) and (Path(rt, "systemd", "private").exists() or Path(rt, "bus").exists())


def cap_prefix() -> list[str]:
    """argv prefix that runs a command in its own RAM-capped, swapless, first-to-die scope; [] when not possible
    or when this process is already inside one (its children share that cap)."""
    cap = mem_cap()
    if not cap or os.environ.get(CAPPED_ENV) or not _user_systemd():
        return []
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={cap}",
            "-p", "MemorySwapMax=0", f"--setenv={CAPPED_ENV}=1",
            "sh", "-c", 'echo 500 > /proc/self/oom_score_adj 2>/dev/null; exec "$@"', "wonhee-capped"]


def capped(argv: list[str]) -> list[str]:
    """`argv` under a RAM cap when it is a heavy tool (ffmpeg & co.) and nothing above already caps it."""
    if not argv or Path(argv[0]).name not in HEAVY:
        return argv
    return [*cap_prefix(), *argv]


def run_capped_cli(argv: list[str]) -> None:
    """Re-exec the `wonhee` CLI inside a capped scope (no-op when already capped, in a container, or off).

    The python process and every ffmpeg it starts share one cap, so whichever eats the RAM, only this
    command dies."""
    pre = cap_prefix()
    if not pre:
        return
    os.environ[CAPPED_ENV] = "1"
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execvp(pre[0], [*pre, sys.executable, "-m", "wonhee.cli", *argv])
    except OSError:  # systemd-run vanished between the check and the exec: run uncapped rather than not at all
        os.environ.pop(CAPPED_ENV, None)


# ------------------------------------------------------------------ VRAM

def vram_free_mb() -> int | None:
    """Free VRAM on GPU 0 in MiB from NVML (what the driver sees, other processes included); None without a GPU."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("WONHEE_GPU_INDEX", "0")))
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).free // 2**20)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no driver, no NVML, no device: all mean "no usable GPU"
        return None


def cuda_fits(need_mb: int) -> bool:
    """True when torch sees CUDA and the GPU has `need_mb` (plus headroom) free right now."""
    if os.environ.get("WONHEE_FORCE_CPU") == "1":
        return False
    free = vram_free_mb()
    if free is None:
        return False
    return free >= need_mb + int(os.environ.get("WONHEE_GPU_HEADROOM_MB", "512"))


def is_cuda_oom(e: BaseException) -> bool:
    name = type(e).__name__
    return name in ("OutOfMemoryError", "CudaOOM") or "CUDA out of memory" in str(e) or "CUDA_ERROR_OUT_OF_MEMORY" in str(e)


def release_gpu() -> None:
    """Drop every cached GPU model in this process and hand the memory back to the driver."""
    for mod, attr in (("wonhee.edit.mask", "_release"), ("wonhee.analyze.embed", "_release"),
                      ("wonhee.edit.separate", "_release"), ("wonhee.analyze.depth", "_release")):
        m = sys.modules.get(mod)
        if m is not None and hasattr(m, attr):
            getattr(m, attr)()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best effort
            pass
