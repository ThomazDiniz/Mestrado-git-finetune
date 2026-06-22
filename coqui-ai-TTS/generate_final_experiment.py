#!/usr/bin/env python3
"""Geração em massa para avaliação perceptual: XTTS original vs ajustado (sotaque paraibano).

Lê ``sentenças.txt`` (100 linhas), sintetiza pares numerados em
``outputs_final_experiment/original/vN/`` e ``outputs_final_experiment/ajustado/vN/``,
com N variações estocásticas por sentença (seeds distintas quando possível).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from TTS.tts.configs.xtts_config import XttsConfig  # noqa: E402
from TTS.tts.models.xtts import Xtts  # noqa: E402

SENTENCES_FILE = REPO_ROOT / "sentenças.txt"
OUTPUT_ROOT = REPO_ROOT / "outputs_final_experiment"
REFS_DIR = REPO_ROOT / "refs"
EXPERIMENTS_ROOT = REPO_ROOT / "data" / "xtts-experiments"
SELECTION_OVERRIDE = REPO_ROOT / "final_experiment_model_selection.json"
EYSHLA_CONFIG = EXPERIMENTS_ROOT / "eyshla_experiment" / "experiment_config.json"

CHECKPOINT_STEP_RE = re.compile(r"checkpoint_(\d+)\.pth$", re.IGNORECASE)
SAMPLE_RATE = 24000
DEFAULT_VARIATIONS = 3
DEFAULT_SEEDS = [42, 123, 456]


@dataclass
class ModelBundle:
    label: str
    experiment_id: str
    experiment_dir: Path
    run_dir: Path
    checkpoint_path: Path
    checkpoint_name: str
    config_path: Path
    vocab_path: Path
    selection_criterion: str
    selection_notes: list[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    index: int
    variation: int
    seed: int
    text: str
    model_label: str
    experiment_id: str
    checkpoint_name: str
    selection_criterion: str
    reference_path: str
    output_path: str
    status: str
    error_message: str
    elapsed_s: float


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_final_experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def load_sentences(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 100:
        raise ValueError(
            f"Esperadas exatamente 100 sentenças não vazias em {path}, encontradas: {len(lines)}"
        )
    return lines


def ensure_output_dirs(variations: int) -> tuple[Path, Path]:
    original_dir = OUTPUT_ROOT / "original"
    adjusted_dir = OUTPUT_ROOT / "ajustado"
    for root in (original_dir, adjusted_dir):
        root.mkdir(parents=True, exist_ok=True)
        for v in range(1, variations + 1):
            (root / f"v{v}").mkdir(parents=True, exist_ok=True)
    return original_dir, adjusted_dir


def parse_seeds(raw: str | None, variations: int, base_seed: int | None) -> list[int]:
    """Resolve lista de seeds (uma por variação)."""
    if raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        seeds = [int(p) for p in parts]
        if len(seeds) != variations:
            raise ValueError(
                f"--seeds deve ter exatamente {variations} valores (recebidos: {len(seeds)})"
            )
        return seeds
    if base_seed is not None:
        return [base_seed + (i * 1000) for i in range(variations)]
    if variations == len(DEFAULT_SEEDS):
        return list(DEFAULT_SEEDS)
    return [DEFAULT_SEEDS[0] + (i * 1000) for i in range(variations)]


def set_inference_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_training_run_dir(experiment_dir: Path) -> Path | None:
    training_root = experiment_dir / "xtts_work" / "run" / "training"
    if not training_root.is_dir():
        return None
    runs = sorted(
        [p for p in training_root.glob("GPT_XTTS_FT-*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return runs[0] if runs else None


def find_base_model_files(training_root: Path) -> tuple[Path, Path, Path]:
    base = training_root / "XTTS_v2.0_original_model_files"
    config_path = base / "config.json"
    vocab_path = base / "vocab.json"
    model_path = base / "model.pth"
    if not config_path.is_file() or not vocab_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"Modelo base incompleto em {base}")
    return config_path, vocab_path, model_path


def locate_original_model(logger: logging.Logger) -> ModelBundle:
    """Localiza XTTS v2 original (sem fine-tune) nos artefatos de treino existentes."""
    candidates: list[tuple[Path, Path]] = []
    if EXPERIMENTS_ROOT.is_dir():
        for exp_dir in sorted(EXPERIMENTS_ROOT.iterdir()):
            if not exp_dir.is_dir():
                continue
            run_dir = find_training_run_dir(exp_dir)
            if run_dir is None:
                continue
            training_root = run_dir.parent
            try:
                cfg, vocab, model = find_base_model_files(training_root)
            except FileNotFoundError:
                continue
            if model.is_file():
                candidates.append((exp_dir, run_dir))

    if not candidates:
        raise FileNotFoundError(
            "Não foi possível localizar XTTS_v2.0_original_model_files/model.pth em nenhum experimento."
        )

    # Preferir experimento filtered concluído (mesma árvore usada no fine-tune paraibano).
    preferred = EXPERIMENTS_ROOT / "ptbr-20260425-224952"
    exp_dir, run_dir = next(
        ((e, r) for e, r in candidates if e.resolve() == preferred.resolve()),
        candidates[0],
    )
    training_root = run_dir.parent
    config_path, vocab_path, model_path = find_base_model_files(training_root)

    bundle = ModelBundle(
        label="original",
        experiment_id="XTTS_v2_original",
        experiment_dir=exp_dir,
        run_dir=run_dir,
        checkpoint_path=model_path,
        checkpoint_name=model_path.name,
        config_path=config_path,
        vocab_path=vocab_path,
        selection_criterion="modelo_base_oficial",
        selection_notes=[
            f"Usando {model_path} (XTTS v2 multilingue, sem adaptação paraibano).",
            f"config/vocab resolvidos via experimento {exp_dir.name}.",
        ],
    )
    logger.info("Modelo ORIGINAL: %s", model_path)
    for note in bundle.selection_notes:
        logger.info("  - %s", note)
    return bundle


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _checkpoint_path_in_run(run_dir: Path, name: str) -> Path | None:
    p = run_dir / name
    return p if p.is_file() else None


def _list_adjusted_candidates() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not EXPERIMENTS_ROOT.is_dir():
        return out
    for exp_dir in sorted(EXPERIMENTS_ROOT.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name in {"logs", "eyshla_experiment"}:
            continue
        run_dir = find_training_run_dir(exp_dir)
        if run_dir is None:
            continue
        cfg = _read_json(exp_dir / "experiment_config.json") or {}
        stats = _read_json(exp_dir / "artifacts" / "training_statistics.json") or {}
        data_root = str(cfg.get("data_root", ""))
        is_filtered = "filtered" in data_root.replace("\\", "/").lower()
        checkpoints = sorted(run_dir.glob("checkpoint_*.pth"))
        best = run_dir / "best_model.pth"
        out.append(
            {
                "experiment_id": exp_dir.name,
                "experiment_dir": exp_dir,
                "run_dir": run_dir,
                "is_filtered": is_filtered,
                "data_root": data_root,
                "eval_loss_min": stats.get("eval_loss_min"),
                "checkpoints": checkpoints,
                "best_model": best if best.is_file() else None,
                "timings": cfg.get("timings_final") or {},
            }
        )
    return out


def locate_adjusted_model(logger: logging.Logger) -> ModelBundle:
    """Seleciona experimento/checkpoint ajustado com melhor evidência de sotaque paraibano."""
    notes: list[str] = []
    criterion = ""

    override = _read_json(SELECTION_OVERRIDE)
    if override:
        exp_id = override.get("experiment_id", "")
        ckpt_name = override.get("checkpoint", "")
        exp_dir = EXPERIMENTS_ROOT / exp_id
        run_dir = find_training_run_dir(exp_dir)
        if run_dir and ckpt_name:
            ckpt = _checkpoint_path_in_run(run_dir, ckpt_name)
            if ckpt:
                criterion = "override_final_experiment_model_selection.json"
                notes.append(f"Seleção explícita em {SELECTION_OVERRIDE.name}.")
                return _bundle_from_run(exp_dir, run_dir, ckpt, criterion, notes, logger)

    eyshla = _read_json(EYSHLA_CONFIG)
    if eyshla:
        exp_id = str(eyshla.get("checkpoint_source", ""))
        ckpt_name = str(eyshla.get("checkpoint", ""))
        exp_dir = EXPERIMENTS_ROOT / exp_id
        run_dir = find_training_run_dir(exp_dir)
        ckpt = _checkpoint_path_in_run(run_dir, ckpt_name) if run_dir and ckpt_name else None
        if ckpt:
            criterion = "avaliacao_perceptual_projeto_eyshla"
            notes.extend(
                [
                    f"experiment_config em {EYSHLA_CONFIG.relative_to(REPO_ROOT)}.",
                    f"Checkpoint {ckpt_name} escolhido após testes do projeto (preferido sobre best_model).",
                    "Experimento ptbr-20260425-224952: fine-tune com data/filtered (corpus paraibano filtrado).",
                    "Artefatos A/B em artifacts/outputs/xtts_outputs_map.csv incluem comparação entre checkpoints.",
                ]
            )
            return _bundle_from_run(exp_dir, run_dir, ckpt, criterion, notes, logger)

    candidates = _list_adjusted_candidates()
    filtered = [c for c in candidates if c["is_filtered"]]
    pool = filtered if filtered else candidates
    if not pool:
        raise FileNotFoundError("Nenhum experimento de fine-tune encontrado em data/xtts-experiments/.")

    pool.sort(
        key=lambda c: (
            0 if c["is_filtered"] else 1,
            c["eval_loss_min"] if c["eval_loss_min"] is not None else float("inf"),
        )
    )
    chosen = pool[0]
    run_dir = chosen["run_dir"]
    exp_dir = chosen["experiment_dir"]

    ckpt = chosen["best_model"]
    ckpt_note = "best_model.pth (menor eval_loss registrada pelo trainer)"
    criterion = "fallback_menor_eval_loss"

    if chosen["checkpoints"]:
        ckpt = chosen["checkpoints"][-1]
        ckpt_note = f"{ckpt.name} (checkpoint mais recente — desempate)"
        criterion = "fallback_checkpoint_mais_recente"

    notes.extend(
        [
            "Sem override/eyshla: desempate automático.",
            f"Experimento: {chosen['experiment_id']}, filtered={chosen['is_filtered']}.",
            ckpt_note,
        ]
    )
    return _bundle_from_run(exp_dir, run_dir, ckpt, criterion, notes, logger)


def _bundle_from_run(
    exp_dir: Path,
    run_dir: Path,
    checkpoint: Path,
    criterion: str,
    notes: list[str],
    logger: logging.Logger,
) -> ModelBundle:
    training_root = run_dir.parent
    config_path, vocab_path, _ = find_base_model_files(training_root)
    bundle = ModelBundle(
        label="ajustado",
        experiment_id=exp_dir.name,
        experiment_dir=exp_dir,
        run_dir=run_dir,
        checkpoint_path=checkpoint,
        checkpoint_name=checkpoint.name,
        config_path=config_path,
        vocab_path=vocab_path,
        selection_criterion=criterion,
        selection_notes=notes,
    )
    logger.info("Modelo AJUSTADO: experimento=%s checkpoint=%s", exp_dir.name, checkpoint.name)
    logger.info("Critério: %s", criterion)
    for note in notes:
        logger.info("  - %s", note)
    return bundle


def pick_reference(index: int, refs_dir: Path, logger: logging.Logger) -> Path:
    """Sentenças 1-10 -> refs/1.wav, 11-20 -> refs/2.wav, ... 91-100 -> refs/10.wav."""
    bucket = min(10, max(1, ((index - 1) // 10) + 1))
    primary = refs_dir / f"{bucket}.wav"
    if primary.is_file():
        return primary.resolve()

    logger.warning("Referência ausente: %s — procurando alternativa.", primary)
    for delta in range(1, 11):
        for candidate in (bucket - delta, bucket + delta):
            if 1 <= candidate <= 10:
                alt = refs_dir / f"{candidate}.wav"
                if alt.is_file():
                    logger.warning("Usando referência alternativa: %s", alt)
                    return alt.resolve()
    raise FileNotFoundError(f"Nenhuma referência válida em {refs_dir} (esperado 1.wav … 10.wav).")


def load_xtts(bundle: ModelBundle, device: str, logger: logging.Logger) -> tuple[Xtts, XttsConfig]:
    t0 = time.perf_counter()
    cfg = XttsConfig()
    cfg.load_json(str(bundle.config_path))
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(
        cfg,
        checkpoint_path=str(bundle.checkpoint_path),
        vocab_path=str(bundle.vocab_path),
        use_deepspeed=False,
    )
    if device == "cuda" and torch.cuda.is_available():
        model.cuda()
    else:
        model.cpu()
    model.eval()
    logger.info(
        "Modelo '%s' carregado em %.1fs (%s)",
        bundle.label,
        time.perf_counter() - t0,
        bundle.checkpoint_name,
    )
    return model, cfg


def get_conditioning(
    model: Xtts,
    cfg: XttsConfig,
    ref_wav: Path,
    cache: dict[str, tuple[Any, Any]],
) -> tuple[Any, Any]:
    key = str(ref_wav.resolve())
    if key not in cache:
        with torch.inference_mode():
            cache[key] = model.get_conditioning_latents(
                audio_path=key,
                gpt_cond_len=cfg.gpt_cond_len,
                max_ref_length=cfg.max_ref_len,
                sound_norm_refs=cfg.sound_norm_refs,
            )
    return cache[key]


def synthesize_one(
    model: Xtts,
    cfg: XttsConfig,
    text: str,
    language: str,
    gpt_cond_latent: Any,
    speaker_embedding: Any,
    out_wav: Path,
    seed: int,
    device: str,
) -> None:
    set_inference_seed(seed)
    with torch.inference_mode():
        out = model.inference(
            text=text,
            language=language,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=cfg.temperature,
            length_penalty=cfg.length_penalty,
            repetition_penalty=cfg.repetition_penalty,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
        )
    wav = torch.tensor(out["wav"]).unsqueeze(0).cpu()
    torchaudio.save(str(out_wav), wav, SAMPLE_RATE)


def run_model_batch(
    bundle: ModelBundle,
    sentences: list[str],
    out_dir: Path,
    device: str,
    language: str,
    overwrite: bool,
    variations: int,
    seeds: list[int],
    logger: logging.Logger,
) -> list[GenerationResult]:
    results: list[GenerationResult] = []
    model, cfg = load_xtts(bundle, device, logger)
    cond_cache: dict[str, tuple[Any, Any]] = {}

    try:
        for var_idx, seed in enumerate(seeds, start=1):
            var_dir = out_dir / f"v{var_idx}"
            var_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "[%s] variação v%d/%d (seed=%d)",
                bundle.label,
                var_idx,
                variations,
                seed,
            )

            for idx, text in enumerate(sentences, start=1):
                out_name = f"{idx:03d}.wav"
                out_path = var_dir / out_name
                ref = pick_reference(idx, REFS_DIR, logger)

                if out_path.is_file() and not overwrite:
                    logger.info(
                        "[%s] v%d %03d SKIP (já existe) ref=%s",
                        bundle.label,
                        var_idx,
                        idx,
                        ref.name,
                    )
                    results.append(
                        GenerationResult(
                            index=idx,
                            variation=var_idx,
                            seed=seed,
                            text=text,
                            model_label=bundle.label,
                            experiment_id=bundle.experiment_id,
                            checkpoint_name=bundle.checkpoint_name,
                            selection_criterion=bundle.selection_criterion,
                            reference_path=str(ref),
                            output_path=str(out_path),
                            status="skipped",
                            error_message="",
                            elapsed_s=0.0,
                        )
                    )
                    continue

                t0 = time.perf_counter()
                try:
                    logger.info(
                        "[%s] v%d %03d/100 seed=%d ref=%s texto=%.60s…",
                        bundle.label,
                        var_idx,
                        idx,
                        seed,
                        ref.name,
                        text[:60] + ("…" if len(text) > 60 else ""),
                    )
                    gpt_cond, spk_emb = get_conditioning(model, cfg, ref, cond_cache)
                    synthesize_one(
                        model, cfg, text, language, gpt_cond, spk_emb, out_path, seed, device
                    )
                    elapsed = time.perf_counter() - t0
                    logger.info(
                        "[%s] v%d %03d OK %.1fs -> v%d/%s",
                        bundle.label,
                        var_idx,
                        idx,
                        elapsed,
                        var_idx,
                        out_name,
                    )
                    results.append(
                        GenerationResult(
                            index=idx,
                            variation=var_idx,
                            seed=seed,
                            text=text,
                            model_label=bundle.label,
                            experiment_id=bundle.experiment_id,
                            checkpoint_name=bundle.checkpoint_name,
                            selection_criterion=bundle.selection_criterion,
                            reference_path=str(ref),
                            output_path=str(out_path),
                            status="ok",
                            error_message="",
                            elapsed_s=elapsed,
                        )
                    )
                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    msg = f"{type(e).__name__}: {e}"
                    logger.error("[%s] v%d %03d FAIL: %s", bundle.label, var_idx, idx, msg)
                    results.append(
                        GenerationResult(
                            index=idx,
                            variation=var_idx,
                            seed=seed,
                            text=text,
                            model_label=bundle.label,
                            experiment_id=bundle.experiment_id,
                            checkpoint_name=bundle.checkpoint_name,
                            selection_criterion=bundle.selection_criterion,
                            reference_path=str(ref),
                            output_path=str(out_path),
                            status="error",
                            error_message=msg,
                            elapsed_s=elapsed,
                        )
                    )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def write_generation_log(results: list[GenerationResult], log_csv: Path) -> None:
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    with log_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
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
        )
        for r in results:
            w.writerow(
                [
                    r.index,
                    r.variation,
                    r.seed,
                    r.text,
                    r.model_label,
                    r.experiment_id,
                    r.checkpoint_name,
                    r.selection_criterion,
                    r.reference_path,
                    r.output_path,
                    r.status,
                    f"{r.elapsed_s:.3f}",
                    r.error_message,
                ]
            )


def save_selection_manifest(
    original: ModelBundle,
    adjusted: ModelBundle,
    variations: int,
    seeds: list[int],
) -> None:
    manifest = {
        "variations": variations,
        "seeds": seeds,
        "original": {
            "experiment_id": original.experiment_id,
            "checkpoint": str(original.checkpoint_path),
            "criterion": original.selection_criterion,
            "notes": original.selection_notes,
        },
        "ajustado": {
            "experiment_id": adjusted.experiment_id,
            "checkpoint": str(adjusted.checkpoint_path),
            "criterion": adjusted.selection_criterion,
            "notes": adjusted.selection_notes,
        },
    }
    path = OUTPUT_ROOT / "model_selection.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_summary(
    results: list[GenerationResult],
    total_elapsed: float,
    adjusted: ModelBundle,
    variations: int,
    seeds: list[int],
    logger: logging.Logger,
) -> None:
    def count(label: str, status: str) -> int:
        return sum(1 for r in results if r.model_label == label and r.status == status)

    orig_ok = count("original", "ok")
    adj_ok = count("ajustado", "ok")
    orig_skip = count("original", "skipped")
    adj_skip = count("ajustado", "skipped")
    failures = sum(1 for r in results if r.status == "error")
    expected_per_model = 100 * variations

    logger.info("=" * 72)
    logger.info("RESUMO FINAL")
    logger.info("Variações por sentença: %d | seeds: %s", variations, seeds)
    logger.info(
        "Original  — gerados: %d | pulados: %d | esperado: %d",
        orig_ok,
        orig_skip,
        expected_per_model,
    )
    logger.info(
        "Ajustado  — gerados: %d | pulados: %d | esperado: %d",
        adj_ok,
        adj_skip,
        expected_per_model,
    )
    logger.info("Falhas: %d", failures)
    logger.info("Tempo total: %.1f s (%.1f min)", total_elapsed, total_elapsed / 60)
    logger.info("Experimento ajustado: %s", adjusted.experiment_id)
    logger.info("Checkpoint ajustado: %s", adjusted.checkpoint_name)
    logger.info("Critério: %s", adjusted.selection_criterion)
    logger.info("Saída: %s", OUTPUT_ROOT)
    logger.info("=" * 72)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Geração em massa — experimento perceptual XTTS.")
    ap.add_argument(
        "--variations",
        type=int,
        default=DEFAULT_VARIATIONS,
        help=f"Variações estocásticas por sentença (default: {DEFAULT_VARIATIONS}).",
    )
    ap.add_argument(
        "--seeds",
        default="",
        help="Seeds separadas por vírgula (ex.: 42,123,456). Deve coincidir com --variations.",
    )
    ap.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="Se --seeds omitido, usa base-seed + i*1000 para cada variação.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerar arquivos mesmo se já existirem.",
    )
    ap.add_argument("--language", default="pt", help="Código XTTS (default: pt).")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
        help="Dispositivo de inferência.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validar caminhos e seleção de modelos sem sintetizar áudio.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(OUTPUT_ROOT / "generation_run.log")

    t_global = time.perf_counter()
    logger.info("Início — experimento final de avaliação perceptual")
    logger.info("Repo: %s", REPO_ROOT)

    try:
        sentences = load_sentences(SENTENCES_FILE)
        logger.info("Sentenças validadas: %d", len(sentences))
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 2

    if args.variations < 1:
        logger.error("--variations deve ser >= 1")
        return 2

    try:
        seeds = parse_seeds(args.seeds or None, args.variations, args.base_seed)
    except ValueError as e:
        logger.error("%s", e)
        return 2

    original_dir, adjusted_dir = ensure_output_dirs(args.variations)
    logger.info("Saída original: %s (v1…v%d)", original_dir, args.variations)
    logger.info("Saída ajustado: %s (v1…v%d)", adjusted_dir, args.variations)
    logger.info("Seeds por variação: %s", seeds)

    try:
        original_bundle = locate_original_model(logger)
        adjusted_bundle = locate_adjusted_model(logger)
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 3

    save_selection_manifest(original_bundle, adjusted_bundle, args.variations, seeds)

    if args.dry_run:
        logger.info("Dry-run concluído — nenhum áudio gerado.")
        return 0

    all_results: list[GenerationResult] = []

    logger.info("--- Fase 1/2: modelo ORIGINAL ---")
    all_results.extend(
        run_model_batch(
            original_bundle,
            sentences,
            original_dir,
            args.device,
            args.language,
            args.overwrite,
            args.variations,
            seeds,
            logger,
        )
    )

    logger.info("--- Fase 2/2: modelo AJUSTADO (sotaque paraibano) ---")
    all_results.extend(
        run_model_batch(
            adjusted_bundle,
            sentences,
            adjusted_dir,
            args.device,
            args.language,
            args.overwrite,
            args.variations,
            seeds,
            logger,
        )
    )

    write_generation_log(all_results, OUTPUT_ROOT / "generation_log.csv")
    print_summary(
        all_results,
        time.perf_counter() - t_global,
        adjusted_bundle,
        args.variations,
        seeds,
        logger,
    )
    return 0 if sum(1 for r in all_results if r.status == "error") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
