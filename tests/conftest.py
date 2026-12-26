import os
import sys

import pytest
from wonhee.config import Settings

# Tests inspect ffmpeg argv and never need a cgroup scope per call; test_resources turns the cap back on.
os.environ.setdefault("WONHEE_MEM_CAP", "off")
os.environ["WONHEE_TRIALS"] = "0"  # never write test runs into the automax ledger (the trial_log fixture opts in)


def pytest_configure(config):
    """Stop in seconds, not after a long run, when the environment lacks packages from uv.lock (all extras).

    Read-only: `uv sync --dry-run` installs nothing. `--inexact` ignores extra packages (the gpu group).
    The `wonhee` line is the project's own reinstall and does not count. WONHEE_SKIP_ENV_CHECK=1 skips it.
    """
    if os.environ.get("WONHEE_SKIP_ENV_CHECK") or hasattr(config, "workerinput"):
        return
    import shutil
    import subprocess
    if not shutil.which("uv"):
        return
    # Probe the environment pytest runs in (sys.prefix), not uv's default .venv: `uv run --active` uses another.
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix}
    env.pop("VIRTUAL_ENV", None)
    r = subprocess.run(["uv", "sync", "--all-extras", "--inexact", "--dry-run"], capture_output=True, text=True,
                       cwd=str(config.rootpath), timeout=60, env=env)
    if r.returncode != 0:
        pytest.exit("environment check failed (uv exit %d); set WONHEE_SKIP_ENV_CHECK=1 to skip:\n%s"
                    % (r.returncode, (r.stderr or r.stdout).strip()), returncode=3)
    missing = [ln.split()[1] for ln in (r.stdout + r.stderr).splitlines()
               if ln.startswith(" + ") and not ln.split()[1].startswith("wonhee")]
    if missing:
        default = os.path.realpath(os.path.join(str(config.rootpath), ".venv"))
        fix = "uv sync --all-extras --inexact"
        if os.path.realpath(sys.prefix) != default or os.environ.get("UV_PROJECT_ENVIRONMENT"):
            # name the checked venv: a plain sync would repair .venv, or the env var's venv, not this one
            import shlex
            fix = "env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=%s uv sync --all-extras --inexact" % shlex.quote(sys.prefix)
        pytest.exit("environment is missing " + ", ".join(missing) + "; run: " + fix, returncode=3)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("WONHEE_ENV_FILE", str(tmp_path / "no.env"))
    monkeypatch.setenv("WONHEE_CREATOR_PATH", str(tmp_path / "creator.yaml"))
    monkeypatch.setenv("WONHEE_LLM_PRICE_IN_PER_MTOK", "0")  # tests assert exact costs
    monkeypatch.setenv("WONHEE_LLM_PRICE_OUT_PER_MTOK", "0")
    return Settings()


from wonhee.db.connect import open_db


@pytest.fixture
def conn(settings):
    c = open_db(settings)
    yield c
    c.close()


import shutil, subprocess


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("vid") / "tiny.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=320x568:d=1:r=30",
        "-f", "lavfi", "-i", "color=c=blue:s=320x568:d=1:r=30",
        "-f", "lavfi", "-i", "color=c=green:s=320x568:d=1:r=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-map", "3", "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
    ], check=True)
    return out


import json


class FakeLLM:
    def __init__(self, replies_path, calls_path):
        self.replies_path, self.calls_path = replies_path, calls_path

    def queue(self, **by_schema):
        """fake_llm.queue(ScoutExtract=[{...}, {...}]) — replies are consumed in order per schema."""
        current = json.loads(self.replies_path.read_text()) if self.replies_path.exists() else {}
        for k, v in by_schema.items():
            current.setdefault(k, []).extend(v)
        self.replies_path.write_text(json.dumps(current))

    def calls(self):
        if not self.calls_path.exists():
            return []
        return [json.loads(l) for l in self.calls_path.read_text().splitlines()]


@pytest.fixture
def fake_llm(tmp_path, monkeypatch):
    """Replaces wonhee.llm._backend with a queue keyed by the request's schema name."""
    from wonhee import llm
    f = FakeLLM(tmp_path / "replies.json", tmp_path / "calls.jsonl")
    f.replies_path.write_text("{}")

    def backend(settings, req):
        name = req["response_format"]["json_schema"]["name"]
        replies = json.loads(f.replies_path.read_text())
        queue = replies.get(name) or []
        if not queue:
            raise llm.LLMError(f"fake llm: no reply queued for {name}")
        reply = queue.pop(0)
        f.replies_path.write_text(json.dumps(replies))
        with open(f.calls_path, "a") as fh:
            fh.write(json.dumps(req) + "\n")
        text = reply if isinstance(reply, str) else json.dumps(reply)
        if text.startswith("Error:"):
            raise llm.LLMError(text[:500])
        return {"text": text, "usage": {"prompt_tokens": 100, "completion_tokens": 20, "model": "fake"}}

    monkeypatch.setattr(llm, "_backend", backend)
    return f


@pytest.fixture
def toy_registry():
    """Register toy nodes in the node registry; removed again afterwards."""
    from wonhee.nodes import registry

    added: list[str] = []

    def add(node):
        registry.register(node)
        added.append(node.name)
        return node

    yield add
    for name in added:
        registry.unregister(name)


@pytest.fixture(scope="session")
def tiny_jpg(tmp_path_factory):
    from PIL import Image
    out = tmp_path_factory.mktemp("img") / "tiny.jpg"
    Image.new("RGB", (160, 200), (120, 140, 160)).save(out, quality=90)
    return out


@pytest.fixture
def trial_log(tmp_path, monkeypatch):
    """Turns the automax trial hook on against a fake `trial` CLI (design: Trial ledger hooks). Returns a function
    that reads back every call as {flag: value}; the remembered baselines go to a temp file."""
    import json
    import sys
    out = tmp_path / "trial-calls.jsonl"
    fake = tmp_path / "trial"
    fake.write_text(f"#!{sys.executable}\nimport json, sys\n"
                    f"open({str(out)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n")
    fake.chmod(0o755)
    monkeypatch.setenv("WONHEE_TRIALS", "1")
    monkeypatch.setenv("AUTOMAX_TRIAL", str(fake))
    monkeypatch.delenv("WONHEE_TRIAL_BIN", raising=False)
    monkeypatch.setenv("WONHEE_TRIALS_STATE", str(tmp_path / "trial-state.json"))

    def calls() -> list[dict]:
        rows = []
        for line in out.read_text().splitlines() if out.exists() else []:
            a = json.loads(line)
            assert a[0] == "log"
            rows.append({a[i].lstrip("-"): a[i + 1] for i in range(1, len(a), 2)})
        return rows
    return calls


PERF_MAX_LOAD = 4.0


def pytest_runtest_setup(item):
    """Timing budgets are only meaningful on an idle box: skip `perf` tests under load (AUT-299)."""
    if item.get_closest_marker("perf") and os.getloadavg()[0] > PERF_MAX_LOAD:
        pytest.skip(f"load {os.getloadavg()[0]:.1f} > {PERF_MAX_LOAD}: timing budget not meaningful")
