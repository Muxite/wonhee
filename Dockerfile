# wonhee in one image: every system tool it shells out to, the Python env (uv.lock), fonts and Chromium.
#   docker compose -f deploy/container/compose.yaml build            # GPU image (torch, SAM, demucs, SigLIP)
#   docker compose -f deploy/container/compose.yaml run --rm wonhee doctor
# Build arg GPU=0 gives a CPU-only image (no torch; masks use ONNX, whisper runs int8 on the CPU).
FROM ubuntu:24.04

ARG GPU=1
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 \
    UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON=3.13 VIRTUAL_ENV=/opt/venv UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH \
    WONHEE_IN_CONTAINER=1 WONHEE_HOME=/data HF_HOME=/models/hf \
    PLAYWRIGHT_BROWSERS_PATH=/opt/pw NANOBOT_SKIP_WEBUI_BUILD=1

# System tools wonhee calls: ffmpeg/ffprobe (every edit), rclone (drive_safe), git (moeka is a git dep),
# node (yt-dlp's JS challenges), fonts for captions (emoji + CJK), curl for model downloads.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg rclone git ca-certificates curl nodejs \
      fonts-noto-color-emoji fonts-noto-cjk fontconfig tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app
# Dependencies first (cached layer): only the lock and the project metadata.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "1" ]; then G="--group gpu"; else G=""; fi; \
    uv sync --frozen --no-install-project --all-extras $G

# Chromium for viz exports (playwright), with its system libraries.
RUN playwright install --with-deps chromium && rm -rf /var/lib/apt/lists/*

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "1" ]; then G="--group gpu"; else G=""; fi; \
    uv sync --frozen --all-extras $G \
    && [ -f creator.yaml ] || cp creator.example.yaml creator.yaml

# Any host uid can run it (compose passes yours): writable data, model cache and HOME.
RUN mkdir -p /data /models /home/wonhee && chmod 1777 /data /models /home/wonhee
ENV HOME=/home/wonhee
VOLUME ["/data", "/models"]
ENTRYPOINT ["tini", "--", "wonhee"]
CMD ["doctor"]
