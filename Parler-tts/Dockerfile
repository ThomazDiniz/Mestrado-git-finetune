FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Pin Parler-TTS training code to a known commit if desired.
ARG PARLER_TTS_REF=main
RUN git clone https://github.com/huggingface/parler-tts.git /opt/parler-tts \
    && cd /opt/parler-tts \
    && git checkout ${PARLER_TTS_REF}

# Vendored training/data.py: metadata_dataset_names None-safe + correct convert_dataset_str_to_list args.
COPY docker/parler_training_data.py /opt/parler-tts/training/data.py
# Vendored run script: logs before/after accelerator.save_state (checkpoint can look like a hang).
COPY docker/run_parler_tts_training.py /opt/parler-tts/training/run_parler_tts_training.py

WORKDIR /opt/parler-tts

# Keep torch/torchaudio pinned and compatible (avoid pip upgrading to newer ABI).
RUN pip install -U pip \
    && pip install --index-url https://download.pytorch.org/whl/cu121 \
      "torch==2.3.1+cu121" "torchaudio==2.3.1+cu121" \
    && pip install -e . --no-deps \
    && pip install \
      "transformers==4.46.1" \
      "sentencepiece>=0.2.0" \
      "descript-audio-codec==1.0.0" \
      "descript-audiotools @ git+https://github.com/descriptinc/audiotools@348ebf2034ce24e2a91a553e3171cb00c0c71678" \
      "datasets[audio]==2.19.0" \
      "accelerate==0.30.1" \
      "jiwer==4.0.0" \
      "wandb==0.26.1" \
      "evaluate==0.4.6"

# Workspace mount point
WORKDIR /workspace

# The finetune wrapper lives in the mounted workspace.
ENV PYTHONPATH=/workspace/src

ENTRYPOINT ["python", "-m", "parler_finetune.cli"]

