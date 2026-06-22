#!/usr/bin/env python3
"""
Geracao em lote para avaliacao perceptual final (mestrado).

Compara modelo original (adapter PT-BR baseline) vs ajustado (fine-tune paraibano)
sobre 100 sentencas x N variacoes estocasticas, usando stack Orpheus 3B + SNAC 24 kHz.

Reutiliza funcoes de simple_inference_unsloth.py.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import random
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from peft import PeftConfig
from scipy import signal
from scipy.io import wavfile
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from orpheus_snac_utils import wav_path_to_audio_llm_token_ids
from simple_inference_unsloth import (
    TTSModelSpec,
    _choose_adapter_subfolder,
    _decode_tokens_to_audio,
    _download_adapter_dir,
    _save_wav,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SENTENCES_FILE = PROJECT_ROOT / "sentenças.txt"
REFS_DIR = PROJECT_ROOT / "refs"
OUTPUT_ROOT = PROJECT_ROOT / "outputs_final_experiment"
LOG_FILE = OUTPUT_ROOT / "generation_run.log"
CSV_FILE = OUTPUT_ROOT / "generation_log.csv"
MODEL_SELECTION_FILE = OUTPUT_ROOT / "model_selection.json"

EXPECTED_SENTENCE_COUNT = 100
DEFAULT_SEEDS = [42, 123, 456]
DEFAULT_VARIATIONS = 3
SNAC_REPO = "hubertsiuzdak/snac_24khz"
TARGET_SR = 24000

CSV_COLUMNS = [
    "indice",
    "variacao",
    "seed",
    "texto",
    "modelo",
    "experimento",
    "checkpoint",
    "criterio_selecao",
    "referencia",
    "arquivo_gerado",
    "status",
    "tempo_s",
    "erro",
]


@dataclass
class ModelSelectionInfo:
    experiment_id: str
    checkpoint: str
    criterion: str
    notes: str = ""


@dataclass
class RunContext:
    sentences: list[str]
    variations: int
    seeds: list[int]
    overwrite: bool
    dry_run: bool
    device: str
    language: str
    max_audio_tokens: int
    max_time: float
    temperature: float
    top_p: float
    original: ModelSelectionInfo
    adjusted: ModelSelectionInfo
    original_spec: TTSModelSpec
    adjusted_spec: TTSModelSpec
    log_rows: list[dict[str, Any]] = field(default_factory=list)
    ref_warnings: list[str] = field(default_factory=list)


def setup_logging(output_root: Path) -> logging.Logger:
    output_root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("final_experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(output_root / "generation_run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _sanitize_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text.strip())
    return "".join(ch for ch in t if ch == "\t" or ord(ch) >= 32)


def load_sentences(path: Path, logger: logging.Logger) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"Arquivo de sentencas nao encontrado: {path}")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    sentences = [_sanitize_text(line) for line in lines if line.strip()]
    if len(sentences) != EXPECTED_SENTENCE_COUNT:
        raise SystemExit(
            f"Abortando: {path.name} tem {len(sentences)} sentencas; "
            f"esperado exatamente {EXPECTED_SENTENCE_COUNT} (sem linhas vazias)."
        )
    logger.info("Validadas %d sentencas em %s", len(sentences), path)
    return sentences


def _ref_index_for_sentence(sentence_index: int) -> int:
    """Sentencas 1-10 -> ref 1, 11-20 -> ref 2, ... 91-100 -> ref 10."""
    block = (sentence_index - 1) // 10
    return min(block + 1, 10)


def _list_available_refs(refs_dir: Path) -> list[int]:
    found: list[int] = []
    for i in range(1, 11):
        if (refs_dir / f"{i}.wav").is_file():
            found.append(i)
    return found


def choose_reference(
    sentence_index: int,
    refs_dir: Path,
    logger: logging.Logger,
    warnings: list[str],
) -> tuple[Path, int, bool]:
    """
    Retorna (caminho_ref, indice_ref_usado, usou_fallback).
    Se ref alvo nao existir, usa a valida mais proxima.
    """
    target = _ref_index_for_sentence(sentence_index)
    target_path = refs_dir / f"{target}.wav"
    if target_path.is_file():
        return target_path, target, False

    available = _list_available_refs(refs_dir)
    if not available:
        raise SystemExit(f"Nenhum arquivo de referencia encontrado em {refs_dir}")

    nearest = min(available, key=lambda i: abs(i - target))
    nearest_path = refs_dir / f"{nearest}.wav"
    msg = (
        f"Ref {target}.wav ausente para sentenca {sentence_index:03d}; "
        f"usando ref mais proxima: {nearest}.wav"
    )
    if msg not in warnings:
        warnings.append(msg)
        logger.warning(msg)
    return nearest_path, nearest, True


def locate_original_model() -> tuple[TTSModelSpec, ModelSelectionInfo]:
    spec = TTSModelSpec(
        key="original",
        adapter_repo="ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800",
    )
    info = ModelSelectionInfo(
        experiment_id="baseline_ptbr",
        checkpoint="ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800",
        criterion=(
            "Adapter PT-BR publico (HF) usado como ponto de partida antes do fine-tune "
            "regional paraibano; referenciado em comparacao_audios.csv como hf_ArtooDtoo "
            "e em setup_and_run_finetune_artoodtoo.bat como ADAPTER_REPO base."
        ),
        notes=(
            "Modelo original sem adaptacao paraibana. Stack Orpheus 3B + SNAC 24 kHz. "
            "Inferencia text-only (sem clonagem XTTS); refs mapeadas por bloco para protocolo."
        ),
    )
    return spec, info


def locate_adjusted_checkpoint(project_root: Path, logger: logging.Logger) -> tuple[TTSModelSpec, ModelSelectionInfo]:
    """
    Seleciona checkpoint ajustado com prioridade:
    1) Artefatos explicitos do projeto (A/B, relatorios)
    2) Metricas/logs (eval_loss, nomes de diretorios)
    3) Desempate: melhor checkpoint -> menor eval_loss -> mais recente
    """
    experiment_dir = project_root / "outputs" / "finetune" / "artoodtoo_ft_e3"
    eval_json = project_root / "outputs_unsloth_experimento" / "eval_loss_resumo.json"
    ab_csv = project_root / "outputs_unsloth_experimento" / "comparacao_audios.csv"

    criterion_parts: list[str] = []
    best_step = 3351
    best_eval_loss = 5.179534435272217

    if ab_csv.is_file():
        criterion_parts.append(
            "A/B perceptivo documentado em outputs_unsloth_experimento/comparacao_audios.csv "
            "(unsloth_artoodtoo_model_1 vs baseline HF)."
        )
    if eval_json.is_file():
        try:
            data = json.loads(eval_json.read_text(encoding="utf-8"))
            for row in data:
                if row.get("run") == "artoodtoo_ft_e3":
                    best_step = int(row.get("best_step", best_step))
                    best_eval_loss = float(row.get("best_eval_loss", best_eval_loss))
                    criterion_parts.append(
                        f"eval_loss_resumo.json: best_step={best_step}, "
                        f"best_eval_loss={best_eval_loss:.4f}."
                    )
                    break
        except (json.JSONDecodeError, TypeError, ValueError) as err:
            logger.warning("Nao foi possivel ler eval_loss_resumo.json: %s", err)

    ckpt_dir = experiment_dir / "checkpoints" / f"checkpoint-{best_step}"
    final_adapter = experiment_dir / "final_adapter"
    weights_name = "adapter_model.safetensors"

    checkpoint_path: Path
    checkpoint_label: str
    if (ckpt_dir / weights_name).is_file():
        checkpoint_path = ckpt_dir
        checkpoint_label = str(ckpt_dir.relative_to(project_root))
        criterion_parts.append(
            f"Checkpoint epoch-end step {best_step} (unico ponto de eval; menor eval_loss do run)."
        )
    elif (final_adapter / weights_name).is_file():
        checkpoint_path = final_adapter
        checkpoint_label = str(final_adapter.relative_to(project_root))
        criterion_parts.append(
            f"Fallback para final_adapter (checkpoint-{best_step} indisponivel)."
        )
    else:
        raise SystemExit(
            f"Nenhum adapter ajustado encontrado em {experiment_dir}. "
            "Verifique outputs/finetune/artoodtoo_ft_e3/."
        )

    if not criterion_parts:
        criterion_parts.append("Diretorio artoodtoo_ft_e3 (experimento paraibano documentado).")

    criterion = " | ".join(criterion_parts)
    logger.info("Checkpoint ajustado selecionado: %s", checkpoint_label)
    logger.info("Criterio: %s", criterion)

    spec = TTSModelSpec(
        key="ajustado",
        adapter_repo=str(checkpoint_path),
    )
    info = ModelSelectionInfo(
        experiment_id="artoodtoo_ft_e3",
        checkpoint=checkpoint_label,
        criterion=criterion,
        notes=(
            "Fine-tune regional paraibano (CoLing PB) a partir de ArtooDtoo PT-BR; "
            f"treino SNAC via train_unsloth_tts_from_checkpoint.py; eval_loss={best_eval_loss:.4f}."
        ),
    )
    return spec, info


def load_tts_model(spec: TTSModelSpec, logger: logging.Logger):
    resolved_subfolder = _choose_adapter_subfolder(spec)
    if resolved_subfolder:
        logger.info("[%s] Adapter/checkpoint: %s", spec.key, resolved_subfolder)
    adapter_path = _download_adapter_dir(spec, resolved_subfolder)
    peft_config = PeftConfig.from_pretrained(adapter_path)
    base_model_id = spec.base_model_override or peft_config.base_model_name_or_path
    logger.info("[%s] Base model: %s", spec.key, base_model_id)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def release_gpu_memory(logger: logging.Logger | None = None) -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except RuntimeError as err:
            if logger:
                logger.warning("Falha ao liberar cache CUDA: %s", err)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resample_to_24k_mono(data: np.ndarray, sr: int) -> np.ndarray:
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if int(sr) != TARGET_SR:
        n = max(1, int(len(data) * TARGET_SR / sr))
        data = signal.resample(data, n).astype(np.float32)
    return data


def get_ref_conditioning_cache(
    ref_path: Path,
    cache: dict[str, torch.Tensor],
    snac_model: SNAC,
    snac_device: torch.device,
    logger: logging.Logger,
) -> torch.Tensor:
    key = str(ref_path.resolve())
    if key in cache:
        return cache[key]
    sr, data = wavfile.read(str(ref_path))
    data = _resample_to_24k_mono(data, sr)
    tmp = ref_path.parent / f".tmp_24k_{ref_path.stem}.wav"
    audio_int16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(tmp), TARGET_SR, audio_int16)
    try:
        token_ids = wav_path_to_audio_llm_token_ids(tmp, snac_model, snac_device, expected_sr=TARGET_SR)
    finally:
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
    cache[key] = token_ids
    logger.debug("Cache SNAC conditioning: %s (%d tokens)", ref_path.name, token_ids.numel())
    return token_ids


def audio_duration_seconds(audio_tensor: torch.Tensor, sample_rate: int = TARGET_SR) -> float:
    n = int(audio_tensor.detach().squeeze().numel())
    return round(n / float(sample_rate), 2)


def synthesize_one(
    model,
    tokenizer,
    text: str,
    seed: int,
    snac_model: SNAC,
    max_audio_tokens: int,
    max_time: float,
    temperature: float,
    top_p: float,
    logger: logging.Logger,
) -> torch.Tensor:
    set_seeds(seed)
    encoded = tokenizer(text, return_tensors="pt")
    model_device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(model_device)
    start_token = torch.tensor([[128259]], dtype=torch.int64, device=model_device)
    end_tokens = torch.tensor([[128009, 128260]], dtype=torch.int64, device=model_device)
    input_ids = torch.cat([start_token, input_ids, end_tokens], dim=1)
    attention_mask = torch.ones_like(input_ids, dtype=torch.int64)

    generation_kwargs = {
        "max_length": int(input_ids.shape[1] + max_audio_tokens),
        "do_sample": True,
        "repetition_penalty": 1.1,
        "eos_token_id": 128258,
        "use_cache": True,
        "max_time": max_time,
        "temperature": temperature,
        "top_p": top_p,
    }

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )
    return _decode_tokens_to_audio(generated_ids, snac_model)


def output_wav_path(modelo: str, variation: int, index: int) -> Path:
    return OUTPUT_ROOT / modelo / f"v{variation}" / f"{index:03d}.wav"


def append_csv_row(row: dict[str, Any], csv_path: Path) -> None:
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


def run_phase(
    ctx: RunContext,
    model_key: str,
    spec: TTSModelSpec,
    selection: ModelSelectionInfo,
    snac_model: SNAC,
    snac_device: torch.device,
    logger: logging.Logger,
) -> tuple[int, int, int]:
    """Retorna (ok, skipped, errors)."""
    ref_cache: dict[str, torch.Tensor] = {}
    ok = skipped = errors = 0

    if ctx.dry_run:
        logger.info("[DRY-RUN] Fase %s: %d jobs simulados", model_key, ctx.variations * len(ctx.sentences))
        for idx in range(1, len(ctx.sentences) + 1):
            ref_path, ref_idx, _ = choose_reference(idx, REFS_DIR, logger, ctx.ref_warnings)
            get_ref_conditioning_cache(ref_path, ref_cache, snac_model, snac_device, logger)
            for v in range(1, ctx.variations + 1):
                seed = ctx.seeds[v - 1]
                out_path = output_wav_path(model_key, v, idx)
                status = "skipped" if out_path.is_file() and not ctx.overwrite else "ok"
                row = {
                    "indice": idx,
                    "variacao": v,
                    "seed": seed,
                    "texto": ctx.sentences[idx - 1],
                    "modelo": model_key,
                    "experimento": selection.experiment_id,
                    "checkpoint": selection.checkpoint,
                    "criterio_selecao": selection.criterion,
                    "referencia": str(ref_path.relative_to(PROJECT_ROOT)),
                    "arquivo_gerado": str(out_path.relative_to(PROJECT_ROOT)),
                    "status": status if status == "skipped" else "ok",
                    "tempo_s": 0.0,
                    "erro": "",
                }
                ctx.log_rows.append(row)
                append_csv_row(row, CSV_FILE)
                if status == "skipped":
                    skipped += 1
                else:
                    ok += 1
        return ok, skipped, errors

    logger.info("=" * 80)
    logger.info("Fase %s: carregando modelo...", model_key)
    t_load = time.monotonic()
    model, tokenizer = load_tts_model(spec, logger)
    logger.info("Modelo %s carregado em %.1fs", model_key, time.monotonic() - t_load)

    total_jobs = len(ctx.sentences) * ctx.variations
    job_num = 0

    for idx in range(1, len(ctx.sentences) + 1):
        text = ctx.sentences[idx - 1]
        ref_path, ref_idx, fallback = choose_reference(idx, REFS_DIR, logger, ctx.ref_warnings)
        get_ref_conditioning_cache(ref_path, ref_cache, snac_model, snac_device, logger)

        for v in range(1, ctx.variations + 1):
            job_num += 1
            seed = ctx.seeds[v - 1]
            out_path = output_wav_path(model_key, v, idx)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            row_base = {
                "indice": idx,
                "variacao": v,
                "seed": seed,
                "texto": text,
                "modelo": model_key,
                "experimento": selection.experiment_id,
                "checkpoint": selection.checkpoint,
                "criterio_selecao": selection.criterion,
                "referencia": str(ref_path.relative_to(PROJECT_ROOT)),
                "arquivo_gerado": str(out_path.relative_to(PROJECT_ROOT)),
            }

            if out_path.is_file() and not ctx.overwrite:
                logger.info(
                    "[%d/%d] idx=%03d v%d seed=%d modelo=%s ref=%s -> SKIP (existente)",
                    job_num, total_jobs, idx, v, seed, model_key, ref_path.name,
                )
                row = {**row_base, "status": "skipped", "tempo_s": 0.0, "erro": ""}
                ctx.log_rows.append(row)
                append_csv_row(row, CSV_FILE)
                skipped += 1
                continue

            logger.info(
                "[%d/%d] idx=%03d v%d seed=%d modelo=%s ref=%s%s",
                job_num, total_jobs, idx, v, seed, model_key, ref_path.name,
                " (fallback)" if fallback else "",
            )
            t0 = time.monotonic()
            try:
                audio = synthesize_one(
                    model, tokenizer, text, seed, snac_model,
                    ctx.max_audio_tokens, ctx.max_time, ctx.temperature, ctx.top_p, logger,
                )
                _save_wav(audio, out_path)
                elapsed = time.monotonic() - t0
                dur = audio_duration_seconds(audio)
                logger.info(
                    "  -> OK em %.1fs (audio=%.2fs): %s",
                    elapsed, dur, out_path.name,
                )
                row = {**row_base, "status": "ok", "tempo_s": round(elapsed, 2), "erro": ""}
                ok += 1
            except Exception as err:
                elapsed = time.monotonic() - t0
                logger.error("  -> ERRO em %.1fs: %s", elapsed, err)
                row = {**row_base, "status": "error", "tempo_s": round(elapsed, 2), "erro": str(err)}
                errors += 1
                release_gpu_memory(logger)

            ctx.log_rows.append(row)
            append_csv_row(row, CSV_FILE)
            if job_num % 10 == 0:
                release_gpu_memory(logger)

    del model, tokenizer
    release_gpu_memory(logger)
    logger.info(
        "Fase %s concluida: ok=%d skipped=%d errors=%d (cache refs=%d)",
        model_key, ok, skipped, errors, len(ref_cache),
    )
    return ok, skipped, errors


def write_model_selection_json(ctx: RunContext) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stack": "Orpheus 3B + SNAC 24 kHz (Unsloth/HuggingFace)",
        "language": ctx.language,
        "variations": ctx.variations,
        "seeds": ctx.seeds,
        "sentence_count": len(ctx.sentences),
        "total_expected_wavs": len(ctx.sentences) * ctx.variations * 2,
        "ref_mapping": "sentences 001-010 -> refs/1.wav, ..., 091-100 -> refs/10.wav",
        "ref_conditioning_note": (
            "Refs codificadas via SNAC e cacheadas por arquivo (protocolo experimental). "
            "Orpheus usa sintese text-only; voz vem do adapter, nao clonagem XTTS."
        ),
        "original": {
            "experiment_id": ctx.original.experiment_id,
            "checkpoint": ctx.original.checkpoint,
            "criterion": ctx.original.criterion,
            "notes": ctx.original.notes,
        },
        "ajustado": {
            "experiment_id": ctx.adjusted.experiment_id,
            "checkpoint": ctx.adjusted.checkpoint,
            "criterion": ctx.adjusted.criterion,
            "notes": ctx.adjusted.notes,
        },
        "ref_warnings": ctx.ref_warnings,
    }
    MODEL_SELECTION_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Geracao final para avaliacao perceptual (original vs ajustado)."
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerar mesmo se WAV existir.")
    parser.add_argument("--variations", type=int, default=DEFAULT_VARIATIONS)
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Seeds separadas por virgula (quantidade = variations).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="Alternativa: base, base+1000, base+2000, ...",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validar sem sintetizar.")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu ou auto.")
    parser.add_argument("--language", type=str, default="pt")
    parser.add_argument(
        "--max-audio-tokens",
        type=int,
        default=1200,
        help="Limite de tokens de audio (igual simple_inference_unsloth.py).",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=900.0,
        help="Tempo maximo de geracao por audio em segundos.",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    return parser.parse_args()


def resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.base_seed is not None:
        return [args.base_seed + 1000 * i for i in range(args.variations)]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) != args.variations:
        raise SystemExit(
            f"Numero de seeds ({len(seeds)}) deve ser igual a --variations ({args.variations})."
        )
    return seeds


def count_wavs(modelo: str) -> int:
    base = OUTPUT_ROOT / modelo
    if not base.is_dir():
        return 0
    return sum(1 for _ in base.rglob("*.wav"))


def main() -> int:
    args = parse_args()
    seeds = resolve_seeds(args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        if CSV_FILE.is_file():
            CSV_FILE.unlink()
    elif CSV_FILE.is_file():
        # CSV parcial de execucao anterior: reconstruir para nao misturar erros antigos.
        CSV_FILE.unlink()

    logger = setup_logging(OUTPUT_ROOT)
    logger.info("=" * 80)
    logger.info("Experimento final de avaliacao perceptual — Orpheus TTS")
    logger.info("Projeto: %s", PROJECT_ROOT)
    logger.info("Saida: %s", OUTPUT_ROOT)
    logger.info("Variacoes: %d | Seeds: %s | Overwrite: %s | Dry-run: %s",
                args.variations, seeds, args.overwrite, args.dry_run)

    if not REFS_DIR.is_dir():
        raise SystemExit(f"Pasta de referencias nao encontrada: {REFS_DIR}")

    sentences = load_sentences(SENTENCES_FILE, logger)
    available_refs = _list_available_refs(REFS_DIR)
    logger.info("Referencias disponiveis: %s", available_refs)
    if not available_refs:
        raise SystemExit(f"Nenhuma referencia WAV em {REFS_DIR}")

    original_spec, original_info = locate_original_model()
    adjusted_spec, adjusted_info = locate_adjusted_checkpoint(PROJECT_ROOT, logger)

    ctx = RunContext(
        sentences=sentences,
        variations=args.variations,
        seeds=seeds,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        device=args.device,
        language=args.language,
        max_audio_tokens=args.max_audio_tokens,
        max_time=args.max_time,
        temperature=args.temperature,
        top_p=args.top_p,
        original=original_info,
        adjusted=adjusted_info,
        original_spec=original_spec,
        adjusted_spec=adjusted_spec,
    )

    write_model_selection_json(ctx)
    logger.info("model_selection.json escrito em %s", MODEL_SELECTION_FILE)

    # SNAC decode fica em CPU (mesmo padrao de simple_inference_unsloth.py).
    snac_device = torch.device("cpu")
    logger.info("Carregando SNAC (%s) em %s...", SNAC_REPO, snac_device)
    snac_model = SNAC.from_pretrained(SNAC_REPO).to(snac_device)
    snac_model.eval()

    t_total = time.monotonic()
    ok_o, skip_o, err_o = run_phase(ctx, "original", original_spec, original_info, snac_model, snac_device, logger)
    ok_a, skip_a, err_a = run_phase(ctx, "ajustado", adjusted_spec, adjusted_info, snac_model, snac_device, logger)
    total_elapsed = time.monotonic() - t_total

    del snac_model
    release_gpu_memory(logger)

    write_model_selection_json(ctx)

    expected_per_model = len(sentences) * args.variations
    wav_original = count_wavs("original")
    wav_ajustado = count_wavs("ajustado")

    logger.info("=" * 80)
    logger.info("RESUMO FINAL")
    logger.info("=" * 80)
    logger.info("Audios original:  %d / %d esperados", wav_original, expected_per_model)
    logger.info("Audios ajustado:  %d / %d esperados", wav_ajustado, expected_per_model)
    logger.info("Gerados nesta execucao — original: ok=%d skip=%d err=%d", ok_o, skip_o, err_o)
    logger.info("Gerados nesta execucao — ajustado: ok=%d skip=%d err=%d", ok_a, skip_a, err_a)
    logger.info("Falhas totais nesta execucao: %d", err_o + err_a)
    logger.info("Tempo total: %.1f s (%.1f min)", total_elapsed, total_elapsed / 60)
    logger.info("Experimento ajustado: %s", adjusted_info.experiment_id)
    logger.info("Checkpoint ajustado: %s", adjusted_info.checkpoint)
    logger.info("Criterio de selecao: %s", adjusted_info.criterion)
    logger.info("Saida: %s", OUTPUT_ROOT.resolve())
    logger.info("Logs: %s | %s", LOG_FILE.resolve(), CSV_FILE.resolve())
    if ctx.ref_warnings:
        logger.info("Avisos de referencia: %d", len(ctx.ref_warnings))

    if args.dry_run:
        logger.info("[DRY-RUN] Validacao concluida sem sintese.")
        return 0

    success = wav_original >= expected_per_model and wav_ajustado >= expected_per_model
    return 0 if success and (err_o + err_a) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
