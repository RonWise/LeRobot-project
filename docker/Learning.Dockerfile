# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/lerobot-v044
ENV PATH="/opt/lerobot-v044/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY docker/learning-lock.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
RUN --mount=type=cache,target=/root/.cache/pip grep -vE '^(-e |torch==|torchvision==)' /tmp/requirements.txt > /tmp/extra.txt && python -m pip install --no-deps -r /tmp/extra.txt
COPY docker/wheels/lerobot-*.whl /tmp/
RUN python -m pip install --no-deps /tmp/lerobot-*.whl
