"""
Utilidades Orpheus TTS + SNAC (24 kHz), alinhadas ao notebook Unsloth / inferencia local.

A stack SNAC devolve 3 codebooks por frame temporal; o LM Orpheus usa blocos de 7 IDs
com offsets +128266 (e multiplicadores 4096 por posicao no bloco), como em
`simple_inference_unsloth._decode_tokens_to_audio`.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import soundfile as sf
import torch
from snac import SNAC

# Marcadores (mesmos IDs usados em simple_inference_unsloth / notebook)
TOKEN_SOT_SPEECH = 128259
TOKEN_EOT_TEXT = 128009
TOKEN_EOH = 128260
TOKEN_SOA = 128257
TOKEN_EOS_AUDIO = 128258
TOKEN_PAD_INFER = 128263

LLM_AUDIO_OFFSET = 128266
CODEBOOK_STRIDE = 4096


def load_wav_mono_float(path: Path, expected_sr: int = 24000) -> torch.Tensor:
    """Carrega WAV mono; requer taxa esperada (ex.: 24 kHz pos-prepare)."""
    info = sf.info(str(path))
    if int(info.samplerate) != int(expected_sr):
        raise ValueError(
            f"SR inesperado {info.samplerate} (esperado {expected_sr}): {path}"
        )
    if int(info.channels) != 1:
        raise ValueError(f"Apenas mono suportado: {path}")
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if int(sr) != int(expected_sr):
        raise ValueError(f"SR pos-leitura != {expected_sr}: {path}")
    return torch.from_numpy(data).float().unsqueeze(0).unsqueeze(0)


def wav_path_to_audio_llm_token_ids(
    audio_wav_path: Path,
    snac_model: SNAC,
    device_snac: torch.device,
    expected_sr: int = 24000,
) -> torch.Tensor:
    """
    Encoda um WAV 24 kHz mono em IDs de audio do vocab Orpheus (pos-SNAC).
    Usado em pre-processamento para cachear SNAC e acelerar treinos futuros.
    """
    wave = load_wav_mono_float(audio_wav_path, expected_sr=expected_sr).to(device_snac)
    with torch.inference_mode():
        codes = snac_model.encode(wave)
    return snac_codes_to_llm_audio_token_tensor(codes)


def snac_codes_to_llm_audio_token_tensor(codes: List[torch.Tensor]) -> torch.Tensor:
    """
    Converte saida de SNAC.encode (3 tensores [1,N], [1,2N], [1,4N]) em IDs do vocab Orpheus.
    """
    if len(codes) != 3:
        raise ValueError("SNAC.encode deve devolver 3 codebooks.")
    c0, c1, c2 = codes
    n = int(c0.shape[1])
    if int(c1.shape[1]) != 2 * n or int(c2.shape[1]) != 4 * n:
        raise ValueError(
            f"Formato codebooks inesperado: "
            f"{c0.shape=}, {c1.shape=}, {c2.shape=}"
        )
    off = LLM_AUDIO_OFFSET
    out: list[int] = []
    for j in range(n):
        l1 = int(c0[0, j].item())
        l2a = int(c1[0, 2 * j].item())
        l2b = int(c1[0, 2 * j + 1].item())
        l3a = int(c2[0, 4 * j].item())
        l3b = int(c2[0, 4 * j + 1].item())
        l3c = int(c2[0, 4 * j + 2].item())
        l3d = int(c2[0, 4 * j + 3].item())
        out.extend(
            [
                l1 + off,
                l2a + CODEBOOK_STRIDE + off,
                l3a + 2 * CODEBOOK_STRIDE + off,
                l3b + 3 * CODEBOOK_STRIDE + off,
                l2b + 4 * CODEBOOK_STRIDE + off,
                l3c + 5 * CODEBOOK_STRIDE + off,
                l3d + 6 * CODEBOOK_STRIDE + off,
            ]
        )
    return torch.tensor(out, dtype=torch.long)


def _assemble_orpheus_sequence(
    text_ids: torch.Tensor,
    audio_llm_ids: torch.Tensor,
    max_seq_length: int,
    mask_text_tokens_in_labels: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Monta [SOT] + texto + marcadores + tokens de audio Orpheus + [EOS_audio].
    audio_llm_ids: tensor 1D int64 (saida de snac_codes_to_llm_audio_token_tensor ou cache).
    """
    if int(text_ids.shape[0]) == 0:
        return None
    if int(audio_llm_ids.shape[0]) == 0:
        return None

    prefix = torch.tensor([TOKEN_SOT_SPEECH], dtype=torch.long)
    mid = torch.tensor([TOKEN_EOT_TEXT, TOKEN_EOH, TOKEN_SOA], dtype=torch.long)
    suffix = torch.tensor([TOKEN_EOS_AUDIO], dtype=torch.long)

    input_ids = torch.cat([prefix, text_ids, mid, audio_llm_ids, suffix], dim=0)

    if int(input_ids.shape[0]) > max_seq_length:
        keep_audio = max_seq_length - (len(prefix) + len(text_ids) + len(mid) + len(suffix))
        if keep_audio < 7:
            return None
        keep_audio = (keep_audio // 7) * 7
        input_ids = torch.cat(
            [prefix, text_ids, mid, audio_llm_ids[:keep_audio], suffix],
            dim=0,
        )

    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    labels = input_ids.clone()
    if mask_text_tokens_in_labels:
        n_text_prefix = int(prefix.shape[0] + text_ids.shape[0] + mid.shape[0])
        labels[:n_text_prefix] = -100

    return input_ids, attention_mask, labels


def tokenize_orpheus_text_prefix(
    tokenizer,
    text: str,
    speaker: str,
    max_seq_length: int,
) -> torch.Tensor | None:
    """Apenas tokeniza o prefixo textual (speaker:text) com truncagem compativel com o treino."""
    text = (text or "").strip()
    if not text:
        return None
    full_prompt = f"{speaker}: {text}" if speaker else text
    enc = tokenizer(
        full_prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max(8, max_seq_length - 32),
        return_tensors="pt",
    )
    text_ids = enc["input_ids"].squeeze(0)
    if int(text_ids.shape[0]) == 0:
        return None
    return text_ids


def build_orpheus_training_sequence_from_audio_llm_ids(
    tokenizer,
    text: str,
    speaker: str,
    audio_llm_ids: torch.Tensor,
    max_seq_length: int,
    mask_text_tokens_in_labels: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Monta a sequencia de treino usando tokens de audio Orpheus ja precomputados (cache SNAC).
    O tokenizer do modelo base ainda e aplicado ao texto — assim o mesmo cache serve para
    diferentes adapters/LMs Orpheus-compatíveis com o mesmo codec SNAC.
    """
    text_ids = tokenize_orpheus_text_prefix(tokenizer, text, speaker, max_seq_length)
    if text_ids is None:
        return None
    if audio_llm_ids.dtype != torch.long:
        audio_llm_ids = audio_llm_ids.long()
    return _assemble_orpheus_sequence(
        text_ids=text_ids,
        audio_llm_ids=audio_llm_ids,
        max_seq_length=max_seq_length,
        mask_text_tokens_in_labels=mask_text_tokens_in_labels,
    )


def build_orpheus_training_sequence(
    tokenizer,
    text: str,
    speaker: str,
    audio_wav_path: Path,
    snac_model: SNAC,
    device_snac: torch.device,
    max_seq_length: int,
    mask_text_tokens_in_labels: bool,
    expected_sr: int = 24000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Constroi input_ids, attention_mask, labels (com -100 nas posicoes ignoradas para perda).

    Sequencia: [SOT_speech] + tokenized(speaker:text) + [EOT_text, EOH] + [SOA] + audio_tokens + [EOS_audio]
    """
    text = (text or "").strip()
    if not text:
        return None
    if not audio_wav_path.is_file():
        return None

    text_ids = tokenize_orpheus_text_prefix(tokenizer, text, speaker, max_seq_length)
    if text_ids is None:
        return None

    audio_ids = wav_path_to_audio_llm_token_ids(
        audio_wav_path, snac_model, device_snac, expected_sr=expected_sr
    )
    return _assemble_orpheus_sequence(
        text_ids=text_ids,
        audio_llm_ids=audio_ids,
        max_seq_length=max_seq_length,
        mask_text_tokens_in_labels=mask_text_tokens_in_labels,
    )


def load_snac(repo_id: str = "hubertsiuzdak/snac_24khz", device: str | None = None) -> SNAC:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = SNAC.from_pretrained(repo_id)
    m.eval()
    m.to(dev)
    return m
