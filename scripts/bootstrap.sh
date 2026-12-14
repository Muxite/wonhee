#!/usr/bin/env bash
# One command from a fresh clone to a working wonhee on a Linux host (Ubuntu/Debian). Idempotent: run it again
# after a pull. It installs what it can without asking, prints the one sudo line for system packages it can't,
# and finishes with `wonhee doctor`. No GPU? It skips the torch group and wonhee runs on the CPU paths.
#   scripts/bootstrap.sh            # host install
#   scripts/bootstrap.sh --container  # build the Docker image instead (deploy/container/compose.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--container" ]]; then
  docker compose -f deploy/container/compose.yaml build wonhee
  exec docker compose -f deploy/container/compose.yaml run --rm wonhee doctor
fi

missing=()
for pkg in ffmpeg:ffmpeg rclone:rclone node:nodejs fc-list:fontconfig; do
  command -v "${pkg%%:*}" >/dev/null || missing+=("${pkg##*:}")
done
fc-list 2>/dev/null | grep -qi "Noto Color Emoji" || missing+=(fonts-noto-color-emoji)
fc-list 2>/dev/null | grep -qi "Noto Sans CJK" || missing+=(fonts-noto-cjk)
if ((${#missing[@]})); then
  if sudo -n true 2>/dev/null; then
    sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends "${missing[@]}"
  else
    echo ">> system packages missing; run once:  sudo apt-get install -y ${missing[*]}" >&2
  fi
fi

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

groups=()
command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && groups=(--group gpu)
UV_PYTHON=3.13 NANOBOT_SKIP_WEBUI_BUILD=1 uv sync --all-extras "${groups[@]}"
uv run playwright install chromium >/dev/null

[[ -f .env ]] || { cp .env.example .env; echo ">> created .env: fill in the keys (wonhee doctor says which)"; }
[[ -f creator.yaml ]] || cp creator.example.yaml creator.yaml
uv run wonhee doctor || true
