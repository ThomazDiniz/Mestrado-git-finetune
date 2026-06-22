# Fish Speech v1.5.0 fine-tuning (alinhado ao repositório oficial e ao modelo fish-speech-1.5)
# https://github.com/fishaudio/fish-speech  tag v1.5.0
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FISH_SPEECH_REF=v1.5.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    git \
    ffmpeg \
    libsndfile1 \
    build-essential \
    portaudio19-dev \
    pkg-config \
    jq \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${FISH_SPEECH_REF}" https://github.com/fishaudio/fish-speech.git /opt/fish-speech

WORKDIR /opt/fish-speech

RUN python -m pip install --no-cache-dir -U pip setuptools wheel \
    && python -m pip install --no-cache-dir -e ".[stable]" \
    && python -m pip install --no-cache-dir --force-reinstall \
        "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu124 \
    && python -m pip install --no-cache-dir matplotlib

# Fish Speech fixa persistent_workers=True; com volume montado (ex.: projeto no Windows) isso costuma
# travar depois de "Read total N groups" e antes do 1º batch. Só faz sentido com num_workers>0.
RUN python3 <<'PY'
from pathlib import Path
p = Path("/opt/fish-speech/fish_speech/datasets/semantic.py")
text = p.read_text(encoding="utf-8")
old, new = "persistent_workers=True,", "persistent_workers=(self.num_workers > 0),"
if text.count(old) != 2:
    raise SystemExit(f"patch semantic.py: esperava 2x {old!r}, tem {text.count(old)}")
p.write_text(text.replace(old, new), encoding="utf-8")
PY

WORKDIR /workspace
