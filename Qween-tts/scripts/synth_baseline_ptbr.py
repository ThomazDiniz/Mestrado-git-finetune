"""
Sintetiza as 5 frases de avaliação com Qwen3-TTS **Base** (multilíngue, PT = português),
usando **voice clone** com o mesmo tipo de referência do finetune (áudio + transcrição).

Gera arquivos em `output/` para comparação **antes** do finetune vs checkpoints depois.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

PROMPTS = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]


def _dtype(s: str):
    s = (s or "bf16").lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def read_ref_text_from_metadata(metadata_csv: str, segment_id: str) -> str:
    prefix = segment_id + "|"
    # utf-8-sig strips BOM (some metadata.csv files start with \ufeff)
    with open(metadata_csv, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.startswith(prefix):
                return line.split("|", 1)[1].strip()
    raise FileNotFoundError(f"No line for {segment_id!r} in {metadata_csv}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--language", default="portuguese", help="Lowercase; see model.get_supported_languages()")
    ap.add_argument(
        "--out_dir",
        default="output",
        help="Pasta de saída (ex.: output/ na raiz do repo)",
    )
    ap.add_argument(
        "--ref_wav",
        default="/workspace/filtered_char/wavs/segment_0.wav",
        help="Áudio de referência (alinhado ao finetune: mesmo speaker)",
    )
    ap.add_argument(
        "--metadata_csv",
        default="/workspace/filtered_char/metadata.csv",
        help="Para obter ref_text do segmento de referência",
    )
    ap.add_argument("--ref_segment_id", default="segment_0")
    ap.add_argument(
        "--x_vector_only",
        action="store_true",
        help="Só embedding de falante (sem ICL por texto de ref); às vezes mais estável",
    )
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ref_wav = args.ref_wav
    if not os.path.isfile(ref_wav):
        raise FileNotFoundError(f"ref_wav not found: {ref_wav}")

    ref_text = read_ref_text_from_metadata(args.metadata_csv, args.ref_segment_id)

    print(f"Model: {args.model}")
    print(f"Language: {args.language}")
    print(f"Ref wav: {ref_wav}")
    print(f"Ref text ({args.ref_segment_id}): {ref_text[:80]}{'…' if len(ref_text) > 80 else ''}")
    print(f"Out dir: {out.resolve()}")

    tts = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=args.device,
        dtype=_dtype(args.dtype),
        attn_implementation=args.attn_implementation,
    )

    tag = "pre_finetune_baseline"
    for i, text in enumerate(PROMPTS, start=1):
        wavs, sr = tts.generate_voice_clone(
            text=text,
            language=args.language,
            ref_audio=ref_wav,
            ref_text=ref_text,
            x_vector_only_mode=args.x_vector_only,
            non_streaming_mode=True,
        )
        path = out / f"{tag}_case_{i:02d}.wav"
        sf.write(str(path), wavs[0], sr)
        print(f"Wrote {path}")

    prompts_path = out / "prompts.txt"
    meta_path = out / "README.txt"
    with open(prompts_path, "w", encoding="utf-8") as f:
        for p in PROMPTS:
            f.write(p + "\n")

    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(
            "Baseline (antes do finetune) — Qwen3-TTS Base + voice clone\n"
            f"Model: {args.model}\n"
            f"language: {args.language}\n"
            f"ref_wav: {ref_wav}\n"
            f"ref_segment: {args.ref_segment_id}\n"
            f"x_vector_only_mode: {args.x_vector_only}\n\n"
            "Compare com experiments/<RUN>/inference/ após o finetune (CustomVoice + speaker treinado).\n"
        )

    print(f"Wrote {prompts_path}")
    print(f"Wrote {meta_path}")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("synth_baseline_ptbr")
    raise SystemExit(main_guard(main, "synth_baseline_ptbr"))
