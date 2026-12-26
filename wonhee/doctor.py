"""Environment checks. Details never contain '=' so a secret value can never be echoed by accident."""
from __future__ import annotations

import shutil
from dataclasses import dataclass

from wonhee.config import KEY_NAMES, OPTIONAL_KEY_NAMES, PUBLISH_KEY_NAMES, Settings, secret, uses_gateway

KEYS = KEY_NAMES


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    severity: str = "required"  # "required" | "warning" | "info"
    hint: str = ""  # hard-coded literal advice, never scrubbed (may contain "=")

    def __post_init__(self):
        self.detail = self.detail.replace("=", ":")


def _moeka_check() -> Check:
    try:
        import moeka  # noqa: F401
    except Exception as e:  # noqa: BLE001 - any import failure is a failed check
        return Check("moeka import", False, f"import moeka failed: {type(e).__name__}; run uv sync --all-extras")
    return Check("moeka import", True, "moeka imports (pinned pip dependency)")


def _key_check(name: str, level: str | None = None) -> Check:
    from wonhee import envfile
    extra = (level,) if level else ()
    if not secret(name):
        return Check(f"key {name}", False, "not set; put it in .env (cp .env.example .env) or export it", *extra)
    src = envfile.LOADED.get(name)
    return Check(f"key {name}", True, f".env ({src})" if src else "shell env", *extra)


def _cuda_check(settings: Settings) -> Check:
    if settings.whisper_device != "cuda":
        return Check("cuda", True, f"whisper device is {settings.whisper_device}; CUDA not needed")
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
    except Exception as e:  # noqa: BLE001 - any import/driver failure is a failed check
        return Check("cuda", False, f"ctranslate2 could not query CUDA: {e}; "
                     "set WONHEE_WHISPER_DEVICE to cpu and WONHEE_WHISPER_COMPUTE_TYPE to int8 to use the CPU")
    if n <= 0:
        return Check("cuda", False, "no CUDA device visible to ctranslate2; set WONHEE_WHISPER_DEVICE to cpu "
                     "and WONHEE_WHISPER_COMPUTE_TYPE to int8 to use the CPU")
    try:
        from wonhee.analyze import speech
        speech._preload_cuda_libs()
    except RuntimeError as e:
        return Check("cuda", False, str(e))
    return Check("cuda", True, f"{n} CUDA device(s); cuBLAS and cuDNN load")


def _fonts_missing(missing: list[str]) -> str:
    if "bundled fonts" in missing:
        return "bundled font files are missing from the package (wonhee/assets/fonts)" + (
            f"; also missing: {', '.join(m for m in missing if m != 'bundled fonts')}" if len(missing) > 1 else "")
    return f"missing: {', '.join(missing)} (emoji and CJK fall back to the base font)"


def _fonts_fix(missing: list[str]) -> str:
    fix = "reinstall wonhee or restore wonhee/assets/fonts from the checkout" if "bundled fonts" in missing else ""
    if set(missing) - {"bundled fonts"}:
        fix = (fix + "; " if fix else "") + "apt install fonts-noto-color-emoji fonts-noto-cjk"
    return fix


def _stale_runs_check(settings: Settings) -> Check:
    """Chain runs stuck in 'running' whose last step started over 30 minutes ago (their process likely died)."""
    from datetime import UTC, datetime, timedelta

    try:
        from wonhee.db.connect import open_db
        conn = open_db(settings)
        rows = conn.execute(
            """SELECT r.id, coalesce((SELECT max(s.started_at) FROM step s WHERE s.run_id = r.id), r.started_at) AS last
               FROM run r JOIN project p ON p.id = r.project_id
               WHERE p.kind = 'chain' AND r.status = 'running'""").fetchall()
        conn.close()
    except Exception as e:  # noqa: BLE001
        return Check("stale chain runs", True, f"not checked: {e}", "warning")
    cutoff = datetime.now(UTC) - timedelta(minutes=30)
    def _utc(ts: str):
        d = datetime.fromisoformat(ts)
        return d if d.tzinfo else d.replace(tzinfo=UTC)

    stale = [r["id"] for r in rows if _utc(r["last"]) < cutoff]
    if not stale:
        return Check("stale chain runs", True, "none", "warning")
    ids = ", ".join(str(i) for i in stale)
    return Check("stale chain runs", False,
                 f"run(s) {ids} still 'running' with no step started in 30 min; stale.", "warning",
                 hint="resume with: wonhee resume RUN --from STAGE --set force=true")


OPTIONAL_TOOLS = {  # tool: (what needs it, how to get it)
    "rclone": ("drive_safe.py (Drive pull/push)", "apt install rclone, or use the container"),
    "node": ("yt-dlp's YouTube JS challenges", "apt install nodejs, or use the container"),
    "docker": ("viz wavegen, gauge profiling, the container", "install Docker Engine + nvidia-container-toolkit"),
}


def _resource_checks() -> list[Check]:
    from wonhee import resources as rs
    cap = rs.mem_cap()
    pre = rs.cap_prefix() if cap else []
    if rs.in_container():
        ram = Check("ram cap", True, "inside a container: its memory limit caps every job", "info")
    elif pre:
        ram = Check("ram cap", True, f"each wonhee command runs in its own {cap} scope (only it dies when over)", "info")
    else:
        ram = Check("ram cap", False, "off: one runaway render can OOM-kill tmux, agents and databases", "warning",
                    "needs a user systemd (systemd-run --user); or set WONHEE_MEM_CAP, or run in the container")
    free = rs.vram_free_mb()
    if free is None:
        gpu = Check("gpu headroom", True, "no NVIDIA GPU visible: models run on the CPU", "info")
    else:
        gpu = Check("gpu headroom", free >= 3000, f"{free} MiB VRAM free now" + (
            "" if free >= 3000 else "; GPU models will fall back to the CPU (see nvidia-smi for who holds it)"),
            "warning")
    torch_ok = True
    try:
        import torch  # noqa: F401
    except ImportError:
        torch_ok = False
    grp = Check("gpu group", torch_ok, "torch installed: masks, tracking, depth, isolation, shot search" if torch_ok
                else "not installed: masks use ONNX on the CPU; no tracking/depth/isolation", "warning",
                "" if torch_ok else "uv sync --all-extras --group gpu")
    return [ram, gpu, grp]


def checks(settings: Settings) -> list[Check]:
    out: list[Check] = []
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        out.append(Check(tool, bool(path), path or f"{tool} not found on PATH; install ffmpeg"))
    for tool, (why, fix) in OPTIONAL_TOOLS.items():
        path = shutil.which(tool)
        out.append(Check(tool, bool(path), path or f"not found; needed for {why}", "warning", "" if path else fix))
    out += _resource_checks()
    out.append(_moeka_check())
    gateway = uses_gateway(settings.llm_base_url)
    for k in KEYS:
        if gateway and k == "OPENROUTER_API_KEY":  # through the gateway the model key is WONHEE_LLM_KEY
            out.append(_key_check("WONHEE_LLM_KEY"))
            continue
        out.append(_key_check(k))
    out += [_key_check(k, "warning") for k in PUBLISH_KEY_NAMES]  # only `wonhee publish` needs them
    for k in OPTIONAL_KEY_NAMES:  # info only: wonhee slop works anonymously, just with a lower GitHub rate limit
        if gateway and k == "WONHEE_LLM_KEY":
            continue
        c = _key_check(k)
        out.append(Check(c.name, True, c.detail if c.ok else "not set (optional)", "info"))
    out.append(_cuda_check(settings))
    try:
        from wonhee.db.connect import open_db
        conn = open_db(settings)
        n = conn.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        path = conn.execute("PRAGMA database_list").fetchone()["file"]  # a branch may be on a copy (db/guard.py)
        conn.close()
        out.append(Check("database", True, f"{path} migrated ({n} tables)"))
    except Exception as e:  # noqa: BLE001
        out.append(Check("database", False, f"{settings.db_path}: {e}"))
    out.append(_stale_runs_check(settings))
    has_creator = settings.creator_path.is_file()
    out.append(Check("creator.yaml", has_creator,
                     str(settings.creator_path) if has_creator else
                     f"missing at {settings.creator_path}; copy creator.example.yaml and edit it", "warning"))
    from wonhee.edit.text import available as fonts_available
    fonts = fonts_available()
    missing = [k for k, ok in fonts.items() if not ok]
    out.append(Check("text fonts", not missing, "bundled sans + script, Noto Color Emoji, Noto Sans CJK" if not missing
                     else _fonts_missing(missing), "warning",
                     "" if not missing else _fonts_fix(missing)))
    from wonhee.localllm import model_ready
    ok, detail = model_ready(settings)
    out.append(Check("local model", ok, detail, "warning",
                     "" if ok else "used for $0 translation; set WONHEE_LOCAL_LLM_URL / WONHEE_LOCAL_LLM_MODEL"))
    priced = settings.llm_price_in_per_mtok > 0 and settings.llm_price_out_per_mtok > 0
    out.append(Check("llm prices", priced,
                     "configured" if priced else "LLM prices are 0 so LLM spend counts as free; set "
                     "WONHEE_LLM_PRICE_IN_PER_MTOK and WONHEE_LLM_PRICE_OUT_PER_MTOK", "warning"))
    return out
