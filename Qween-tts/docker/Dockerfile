FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

SHELL ["/bin/bash", "-lc"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      ffmpeg \
      sox \
      libsox-fmt-all \
      build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/app
COPY docker/requirements.txt /opt/app/requirements.txt
RUN pip install -U pip && pip install -r /opt/app/requirements.txt

# Optional: keep a copy of the upstream finetuning scripts for reference/debug.
ARG QWEN3_TTS_REF=main
RUN git clone --depth 1 --branch "${QWEN3_TTS_REF}" https://github.com/QwenLM/Qwen3-TTS.git /opt/Qwen3-TTS

WORKDIR /workspace

