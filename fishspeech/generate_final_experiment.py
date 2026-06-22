#!/usr/bin/env python3
"""
Experimento final de avaliação perceptual — Fish Speech 1.5 (base vs fine-tune Paraíba).

Gera 100 sentenças × 3 variações × 2 modelos = 600 WAVs em outputs_final_experiment/.
Compatível com execução no Docker (recomendado), local com FISH_ROOT ou Colab (ver README no rodapé).

Stack: Fish Speech v1.5 + VQGAN Firefly (não XTTS). Carrega LLaMA e VQGAN uma vez por fase.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore

# VQGAN compartilhado entre fases (original + ajustado)
_VQ_MODEL: Any = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent))
FISH_ROOT = Path(os.environ.get("FISH_ROOT", "/opt/fish-speech"))
HF_LOCAL = Path(
    os.environ.get(
        "HF_LOCAL_DIR",
        PROJECT_ROOT / ".cache" / "fish-models" / "fish-speech-1.5",
    )
)
VQ_CKPT = HF_LOCAL / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
VQ_CONFIG = "firefly_gan_vq"
SENTENCES_FILE = PROJECT_ROOT / "sentenças.txt"
REFS_DIR = PROJECT_ROOT / "refs"
OUTPUT_ROOT = PROJECT_ROOT / "outputs_final_experiment"
CACHE_DIR = OUTPUT_ROOT / "_cache"
METADATA_CSV = PROJECT_ROOT / "filtered_char" / "metadata.csv"
WAVS_DIR = PROJECT_ROOT / "filtered_char" / "wavs"

# Bootstrap: segmentos do corpus Paraíba para refs/1..10.wav
REF_SEGMENT_STEMS = [
    "segment_1",
    "segment_100",
    "segment_500",
    "segment_1000",
    "segment_2000",
    "segment_3000",
    "segment_4000",
    "segment_5000",
    "segment_6000",
    "segment_7000",
]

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

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("final_experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    label: str  # original | ajustado
    experiment_id: str
    checkpoint: str
    criterion: str
    notes: str
    llama_path: Path


def _read_eval_loss(exp_dir: Path) -> float | None:
    p = exp_dir / "artifacts" / "metrics" / "eval_loss_synthetic_epoch.csv"
    if not p.is_file():
        return None
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:
        return None
    try:
        return float(lines[1].split(",")[1])
    except (IndexError, ValueError):
        return None


def select_adjusted_model(logger: logging.Logger) -> ModelSpec:
    """Prioridade: artefatos do projeto → métricas → único checkpoint → merge final."""
    candidates: list[tuple[Path, float | None, str]] = []
    exp_root = PROJECT_ROOT / "experiments"
    if exp_root.is_dir():
        for exp_dir in sorted(exp_root.glob("paraiba_*")):
            ckpt_dir = exp_dir / "run" / "checkpoints"
            ckpts = sorted(ckpt_dir.glob("step_*.ckpt")) if ckpt_dir.is_dir() else []
            merged = exp_dir / "final_merged_llama" / "model.pth"
            eval_loss = _read_eval_loss(exp_dir)
            notes = []
            if (exp_dir / "artifacts" / "listening_comparison").is_dir():
                notes.append("listening_comparison presente")
            if (exp_dir / "inference_audio").is_dir():
                notes.append("inferência por checkpoint validada")
            if (exp_dir / "output_experiments" / "relatorio.md").is_file():
                notes.append("relatorio.md em output_experiments")
            if exp_dir.name == "paraiba_20260510_031412":
                notes.append("experimento principal com testes Eyshla e pós-treino completo")
            score = 0
            if merged.is_file():
                score += 100
            if notes:
                score += 50
            if eval_loss is not None:
                score += 10
            candidates.append((exp_dir, eval_loss, "; ".join(notes) or "sem notas"))

    if not candidates:
        raise FileNotFoundError("Nenhum experimento paraiba_* encontrado em experiments/")

    # Melhor incorporação sotaque: experimento com evidência perceptiva + merge
    candidates.sort(
        key=lambda x: (
            1 if "paraiba_20260510_031412" in x[0].name else 0,
            1 if (x[0] / "final_merged_llama" / "model.pth").is_file() else 0,
            -(x[1] or 999.0),  # menor eval_loss
            x[0].name,
        ),
        reverse=True,
    )
    exp_dir, eval_loss, extra_notes = candidates[0]
    ckpts = sorted((exp_dir / "run" / "checkpoints").glob("step_*.ckpt"))
    ckpt_name = ckpts[-1].name if ckpts else "desconhecido"
    merged_dir = exp_dir / "final_merged_llama"

    criterion_parts = [
        "1) Artefatos de validação perceptiva (listening_comparison, inference_audio, Eyshla)",
        f"2) Experimento selecionado: {exp_dir.name}",
        f"3) Checkpoint LoRA: {ckpt_name}",
    ]
    if eval_loss is not None:
        criterion_parts.append(f"4) eval_loss época sintética: {eval_loss:.4f}")
    criterion_parts.append("5) Pesos fundidos em final_merged_llama (merge_lora do último step_*.ckpt)")
    criterion = " | ".join(criterion_parts)

    if not (merged_dir / "model.pth").is_file():
        raise FileNotFoundError(f"model.pth ausente em {merged_dir}")

    logger.info("Modelo AJUSTADO: %s | ckpt=%s | eval_loss=%s", exp_dir.name, ckpt_name, eval_loss)
    return ModelSpec(
        label="ajustado",
        experiment_id=exp_dir.name,
        checkpoint=ckpt_name,
        criterion=criterion,
        notes=extra_notes,
        llama_path=merged_dir,
    )


def select_original_model() -> ModelSpec:
    if not (HF_LOCAL / "model.pth").is_file() and not (HF_LOCAL / "config.json").is_file():
        raise FileNotFoundError(f"Modelo base não encontrado em {HF_LOCAL}")
    return ModelSpec(
        label="original",
        experiment_id="fishaudio/fish-speech-1.5",
        checkpoint="model.pth (pré-treino Hub, sem LoRA)",
        criterion="Modelo base fish-speech-1.5 sem adaptação regional",
        notes="Sem fine-tune Paraíba; VQGAN compartilhado com o ajustado",
        llama_path=HF_LOCAL,
    )


# ---------------------------------------------------------------------------
# Sentences & references
# ---------------------------------------------------------------------------


def load_sentences(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 100:
        raise ValueError(
            f"sentenças.txt deve ter exatamente 100 linhas não vazias; encontrado: {len(lines)}"
        )
    return lines


def _metadata_transcript(stem: str) -> str | None:
    if not METADATA_CSV.is_file():
        return None
    prefix = f"{stem}|"
    for ln in METADATA_CSV.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(prefix):
            return ln.split("|", 1)[1].strip()
    return None


def bootstrap_refs(logger: logging.Logger) -> None:
    """Cria refs/1..10.wav a partir do corpus se ausentes."""
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    created = 0
    for i, stem in enumerate(REF_SEGMENT_STEMS, start=1):
        dst_wav = REFS_DIR / f"{i}.wav"
        dst_txt = REFS_DIR / f"{i}.txt"
        if dst_wav.is_file() and dst_wav.stat().st_size > 0:
            continue
        src = WAVS_DIR / f"{stem}.wav"
        if not src.is_file() or src.stat().st_size == 0:
            logger.warning("Bootstrap: %s indisponível para refs/%d.wav", src, i)
            continue
        import shutil

        shutil.copy2(src, dst_wav)
        txt = _metadata_transcript(stem) or ""
        dst_txt.write_text(txt + "\n", encoding="utf-8")
        created += 1
        logger.info("Bootstrap refs/%d.wav ← %s", i, stem)
    if created:
        logger.info("Bootstrap: %d referências criadas em refs/", created)


def list_valid_refs() -> dict[int, Path]:
    valid: dict[int, Path] = {}
    for i in range(1, 11):
        p = REFS_DIR / f"{i}.wav"
        if p.is_file() and p.stat().st_size > 0:
            valid[i] = p
    return valid


def nearest_ref_id(target: int, valid: dict[int, Path]) -> int:
    if target in valid:
        return target
    for d in range(1, 11):
        for cand in (target - d, target + d):
            if cand in valid:
                return cand
    return min(valid.keys())


def ref_for_sentence_index(idx: int, valid: dict[int, Path], logger: logging.Logger) -> tuple[int, Path]:
    """idx 1..100 → bucket refs/1..10."""
    bucket = min((idx - 1) // 10 + 1, 10)
    rid = nearest_ref_id(bucket, valid)
    if rid != bucket:
        logger.warning(
            "Ref refs/%d.wav ausente; usando refs/%d.wav (mais próxima) para sentença %03d",
            bucket,
            rid,
            idx,
        )
    return rid, valid[rid]


def ref_transcript(ref_id: int, ref_path: Path) -> str:
    txt_path = REFS_DIR / f"{ref_id}.txt"
    if txt_path.is_file():
        t = txt_path.read_text(encoding="utf-8").strip()
        if t:
            return t
    # fallback: stem do ficheiro copiado
    stem = REF_SEGMENT_STEMS[ref_id - 1] if ref_id <= len(REF_SEGMENT_STEMS) else None
    if stem:
        t = _metadata_transcript(stem)
        if t:
            return t
    raise ValueError(f"Transcrição ausente para referência {ref_path}")


# ---------------------------------------------------------------------------
# Inference (Fish Speech) — modelos em memória, sem subprocess por áudio
# ---------------------------------------------------------------------------


def _ensure_fish_imports() -> None:
    fish = str(FISH_ROOT.resolve())
    if fish not in sys.path:
        sys.path.insert(0, fish)
    os.chdir(fish)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def ensure_fish_tools(logger: logging.Logger) -> None:
    gen = FISH_ROOT / "tools" / "llama" / "generate.py"
    vq = FISH_ROOT / "tools" / "vqgan" / "inference.py"
    if not gen.is_file() or not vq.is_file():
        raise FileNotFoundError(
            f"Fish Speech não encontrado em {FISH_ROOT}. "
            "Execute via Docker: fishspeech-paraiba:1.5.0 ou defina FISH_ROOT."
        )
    if not VQ_CKPT.is_file():
        raise FileNotFoundError(f"VQGAN checkpoint ausente: {VQ_CKPT}")
    _ensure_fish_imports()


def get_vq_model(device: str, logger: logging.Logger) -> Any:
    """VQGAN carregado uma vez e reutilizado nas duas fases."""
    global _VQ_MODEL
    if _VQ_MODEL is not None:
        return _VQ_MODEL
    from tools.vqgan.inference import load_model as load_vq_model

    logger.info("Carregando VQGAN (uma vez para todo o experimento)…")
    t0 = time.perf_counter()
    _VQ_MODEL = load_vq_model(VQ_CONFIG, str(VQ_CKPT), device=device)
    logger.info("VQGAN pronto em %.1fs", time.perf_counter() - t0)
    return _VQ_MODEL


def unload_vq_model() -> None:
    global _VQ_MODEL
    _VQ_MODEL = None


class PhaseSession:
    """LLaMA carregado uma vez por fase (original ou ajustado); VQGAN compartilhado."""

    def __init__(self, llama_path: Path, device: str, vq_model: Any, logger: logging.Logger):
        if torch is None:
            raise RuntimeError("PyTorch não disponível")
        _ensure_fish_imports()
        import soundfile as sf  # noqa: F401
        import torchaudio  # noqa: F401
        from tools.llama.generate import generate_long, load_model

        self.device = device
        self.logger = logger
        self.vq_model = vq_model
        self.precision = torch.bfloat16
        self.llama_path = llama_path

        logger.info("Carregando LLaMA (uma vez por fase): %s", llama_path)
        t0 = time.perf_counter()
        self.model, self.decode_one_token = load_model(
            llama_path, device, self.precision, compile=False
        )
        with torch.device(device):
            self.model.setup_caches(
                max_batch_size=1,
                max_seq_len=self.model.config.max_seq_len,
                dtype=next(self.model.parameters()).dtype,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        logger.info("LLaMA pronto em %.1fs", time.perf_counter() - t0)
        self._generate_long = generate_long

    def encode_ref_wav(self, wav_path: Path) -> np.ndarray:
        import torchaudio

        audio, sr = torchaudio.load(str(wav_path))
        if audio.shape[0] > 1:
            audio = audio.mean(0, keepdim=True)
        audio = torchaudio.functional.resample(
            audio, sr, self.vq_model.spec_transform.sample_rate
        )
        audios = audio[None].to(self.device)
        audio_lengths = torch.tensor([audios.shape[2]], device=self.device, dtype=torch.long)
        indices = self.vq_model.encode(audios, audio_lengths)[0][0]
        return indices.cpu().numpy()

    def decode_codes_to_wav(self, codes: np.ndarray, out_wav: Path) -> None:
        import soundfile as sf

        indices = torch.from_numpy(codes).to(self.device).long()
        if indices.ndim == 2:
            pass
        else:
            raise ValueError(f"codes shape inválido: {indices.shape}")
        feature_lengths = torch.tensor([indices.shape[1]], device=self.device)
        fake_audios, _ = self.vq_model.decode(
            indices=indices[None], feature_lengths=feature_lengths
        )
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(out_wav),
            fake_audios[0, 0].float().cpu().numpy(),
            self.vq_model.spec_transform.sample_rate,
        )

    def synthesize(
        self,
        text: str,
        prompt_text: str,
        prompt_npy: Path,
        out_wav: Path,
        seed: int,
        max_new_tokens: int,
    ) -> None:
        set_global_seed(seed)
        prompt_tokens = [
            torch.from_numpy(np.load(prompt_npy)).to(self.device)
        ]
        generator = self._generate_long(
            model=self.model,
            device=self.device,
            decode_one_token=self.decode_one_token,
            text=text,
            num_samples=1,
            max_new_tokens=max_new_tokens,
            top_p=0.7,
            repetition_penalty=1.2,
            temperature=0.7,
            compile=False,
            iterative_prompt=True,
            chunk_length=100,
            prompt_text=[prompt_text],
            prompt_tokens=prompt_tokens,
        )
        codes: list[Any] = []
        saved = False
        with torch.no_grad():
            for response in generator:
                if response.action == "sample":
                    codes.append(response.codes)
                elif response.action == "next":
                    if codes:
                        merged = torch.cat(codes, dim=1).detach().cpu().numpy()
                        self.decode_codes_to_wav(merged, out_wav)
                        saved = True
                    codes = []
            if codes and not saved:
                merged = torch.cat(codes, dim=1).detach().cpu().numpy()
                self.decode_codes_to_wav(merged, out_wav)

    def close(self) -> None:
        del self.model
        del self.decode_one_token
        unload_gpu()


def ref_cache_key(ref_path: Path) -> str:
    h = hashlib.md5(str(ref_path.resolve()).encode()).hexdigest()[:12]
    return f"ref_{ref_path.stem}_{h}"


def get_or_encode_ref_tokens(
    ref_path: Path,
    session: PhaseSession | None,
    logger: logging.Logger,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = ref_cache_key(ref_path)
    npy = CACHE_DIR / f"{key}.npy"
    if npy.is_file() and npy.stat().st_size > 0:
        return npy
    if session is None:
        raise RuntimeError("encode de referência requer sessão ativa (não dry-run)")
    logger.info("VQGAN encode referência: %s", ref_path.name)
    tokens = session.encode_ref_wav(ref_path)
    np.save(npy, tokens)
    return npy


def unload_gpu() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CSV / JSON
# ---------------------------------------------------------------------------


def append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    write_header = not csv_path.is_file()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


def write_model_selection(
    path: Path,
    original: ModelSpec,
    adjusted: ModelSpec,
    variations: int,
    seeds: list[int],
) -> None:
    doc = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stack": "Fish Speech 1.5 + VQGAN Firefly",
        "variations": variations,
        "seeds": seeds,
        "original": {
            "experiment_id": original.experiment_id,
            "checkpoint": original.checkpoint,
            "criterion": original.criterion,
            "llama_path": str(original.llama_path),
            "notes": original.notes,
        },
        "ajustado": {
            "experiment_id": adjusted.experiment_id,
            "checkpoint": adjusted.checkpoint,
            "criterion": adjusted.criterion,
            "llama_path": str(adjusted.llama_path),
            "notes": adjusted.notes,
        },
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------


def estimate_max_new_tokens(text: str, cap: int = 1024) -> int:
    """Limite por frase para evitar geração quase ilimitada (max_new_tokens=0 no Fish Speech)."""
    chars = len(text.strip())
    # pt-BR curto/médio: ~4–8 tokens semânticos por caractere na prática; margem conservadora
    est = max(150, chars * 8)
    return min(cap, est)


def scan_existing_wavs() -> dict[str, set[str]]:
    """Lê do disco o que já foi sintetizado: {original|ajustado} -> {v1/001.wav, ...}."""
    found: dict[str, set[str]] = {"original": set(), "ajustado": set()}
    for phase in found:
        phase_dir = OUTPUT_ROOT / phase
        if not phase_dir.is_dir():
            continue
        for wav in phase_dir.rglob("*.wav"):
            found[phase].add(wav.relative_to(phase_dir).as_posix())
    return found


@dataclass
class RunStats:
    ok: int = 0
    skipped: int = 0
    skipped_resume: int = 0
    errors: int = 0
    by_model: dict[str, int] = field(default_factory=lambda: {"original": 0, "ajustado": 0})


def run_phase(
    phase_label: str,
    model_spec: ModelSpec,
    sentences: list[str],
    variations: int,
    seeds: list[int],
    valid_refs: dict[int, Path],
    ref_token_cache: dict[str, Path],
    ref_text_cache: dict[int, str],
    device: str,
    overwrite: bool,
    dry_run: bool,
    logger: logging.Logger,
    csv_path: Path,
    stats: RunStats,
    vq_model: Any = None,
    existing_on_disk: set[str] | None = None,
    max_new_tokens_cap: int = 1024,
) -> None:
    total = len(sentences) * variations
    done = 0
    session: PhaseSession | None = None

    if not dry_run:
        if vq_model is None:
            vq_model = get_vq_model(device, logger)
        session = PhaseSession(model_spec.llama_path, device, vq_model, logger)

    try:
        for idx, text in enumerate(sentences, start=1):
            ref_id, ref_path = ref_for_sentence_index(idx, valid_refs, logger)
            ref_key = str(ref_path.resolve())

            if ref_id not in ref_text_cache:
                ref_text_cache[ref_id] = ref_transcript(ref_id, ref_path)

            if ref_key not in ref_token_cache and not dry_run:
                ref_token_cache[ref_key] = get_or_encode_ref_tokens(ref_path, session, logger)

            for v in range(1, variations + 1):
                seed = seeds[v - 1]
                out_rel = f"{phase_label}/v{v}/{idx:03d}.wav"
                out_wav = OUTPUT_ROOT / phase_label / f"v{v}" / f"{idx:03d}.wav"
                done += 1

                base_row = {
                    "indice": idx,
                    "variacao": v,
                    "seed": seed,
                    "texto": text,
                    "modelo": phase_label,
                    "experimento": model_spec.experiment_id,
                    "checkpoint": model_spec.checkpoint,
                    "criterio_selecao": model_spec.criterion,
                    "referencia": f"refs/{ref_id}.wav",
                    "arquivo_gerado": out_rel,
                }

                rel_key = f"v{v}/{idx:03d}.wav"
                already_done = (
                    out_wav.is_file()
                    or (existing_on_disk is not None and rel_key in existing_on_disk)
                )
                if already_done and not overwrite:
                    logger.info(
                        "[%s] SKIP %03d v%d (já no disco) [%d/%d]",
                        phase_label,
                        idx,
                        v,
                        done,
                        total,
                    )
                    stats.skipped += 1
                    stats.skipped_resume += 1
                    continue

                if dry_run:
                    logger.info(
                        "[DRY-RUN] %s | %03d v%d seed=%d ref=refs/%d.wav",
                        phase_label,
                        idx,
                        v,
                        seed,
                        ref_id,
                    )
                    append_csv_row(
                        csv_path,
                        {**base_row, "status": "ok", "tempo_s": 0, "erro": "dry-run"},
                    )
                    stats.ok += 1
                    stats.by_model[phase_label] += 1
                    continue

                t0 = time.perf_counter()
                try:
                    logger.info(
                        "[%s] %03d v%d seed=%d ref=refs/%d.wav | %.60s…",
                        phase_label,
                        idx,
                        v,
                        seed,
                        ref_id,
                        text,
                    )
                    assert session is not None
                    ntok = estimate_max_new_tokens(text, cap=max_new_tokens_cap)
                    session.synthesize(
                        text=text,
                        prompt_text=ref_text_cache[ref_id],
                        prompt_npy=ref_token_cache[ref_key],
                        out_wav=out_wav,
                        seed=seed,
                        max_new_tokens=ntok,
                    )
                    elapsed = time.perf_counter() - t0
                    append_csv_row(
                        csv_path,
                        {**base_row, "status": "ok", "tempo_s": round(elapsed, 2), "erro": ""},
                    )
                    stats.ok += 1
                    stats.by_model[phase_label] += 1
                    logger.info(
                        "[%s] OK %03d v%d em %.1fs → %s",
                        phase_label,
                        idx,
                        v,
                        elapsed,
                        out_wav,
                    )
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    err = f"{type(exc).__name__}: {exc}"
                    logger.error("[%s] ERRO %03d v%d: %s", phase_label, idx, v, err)
                    append_csv_row(
                        csv_path,
                        {**base_row, "status": "error", "tempo_s": round(elapsed, 2), "erro": err},
                    )
                    stats.errors += 1
    finally:
        if session is not None:
            session.close()
            logger.info("[%s] LLaMA descarregado da GPU", phase_label)


DEFAULT_SEEDS = [42, 123, 456]


def parse_seeds(args: argparse.Namespace, variations: int) -> list[int]:
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if len(seeds) != variations:
            raise ValueError(f"--seeds deve ter {variations} valores; recebido {len(seeds)}")
        return seeds
    if args.seed_mode == "base":
        return [args.base_seed + 1000 * i for i in range(variations)]
    if variations <= len(DEFAULT_SEEDS):
        return DEFAULT_SEEDS[:variations]
    return [args.base_seed + 1000 * i for i in range(variations)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimento final perceptual Fish Speech")
    parser.add_argument("--overwrite", action="store_true", help="Regenerar mesmo se WAV existir")
    parser.add_argument("--variations", type=int, default=3)
    parser.add_argument("--seeds", type=str, default="", help="Ex.: 42,123,456")
    parser.add_argument("--base-seed", type=int, default=42, dest="base_seed")
    parser.add_argument(
        "--seed-mode",
        choices=("fixed", "base"),
        default="fixed",
        help="fixed=42,123,456 (default); base=base-seed+i*1000",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--language", type=str, default="pt")
    parser.add_argument(
        "--max-new-tokens-cap",
        type=int,
        default=1024,
        help="Teto de tokens por frase (evita travar em geração longa)",
    )
    args = parser.parse_args()

    if args.language != "pt":
        print("AVISO: Fish Speech usa pt-BR via referências e fine-tune; --language ignorado.", file=sys.stderr)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_ROOT / "generation_run.log"
    logger = setup_logging(log_path)
    csv_path = OUTPUT_ROOT / "generation_log.csv"
    selection_path = OUTPUT_ROOT / "model_selection.json"

    if args.overwrite and csv_path.is_file():
        csv_path.unlink()

    t_start = time.perf_counter()
    logger.info("=== Experimento final perceptual ===")
    logger.info("PROJECT_ROOT=%s", PROJECT_ROOT)
    logger.info("FISH_ROOT=%s", FISH_ROOT)

    try:
        sentences = load_sentences(SENTENCES_FILE)
        logger.info("sentenças.txt: %d linhas OK", len(sentences))
    except (FileNotFoundError, ValueError) as e:
        logger.error("ABORT: %s", e)
        return 1

    bootstrap_refs(logger)
    valid_refs = list_valid_refs()
    if not valid_refs:
        logger.error("ABORT: nenhuma referência válida em refs/ (1.wav … 10.wav)")
        return 1
    logger.info("Referências válidas: %s", sorted(valid_refs.keys()))

    try:
        original = select_original_model()
        adjusted = select_adjusted_model(logger)
    except FileNotFoundError as e:
        logger.error("ABORT seleção de modelo: %s", e)
        return 1

    variations = args.variations
    try:
        seeds = parse_seeds(args, variations)
    except ValueError as e:
        logger.error("ABORT: %s", e)
        return 1

    write_model_selection(selection_path, original, adjusted, variations, seeds)
    logger.info("model_selection.json gravado: %s", selection_path)
    logger.info("ORIGINAL: %s", original.llama_path)
    logger.info("AJUSTADO: %s | %s", adjusted.experiment_id, adjusted.checkpoint)
    logger.info("Critério ajustado: %s", adjusted.criterion)

    if args.dry_run:
        logger.info("=== DRY-RUN (sem síntese) ===")
    else:
        ensure_fish_tools(logger)
        # Limpa CSV de dry-run anterior se ainda não há WAVs reais
        wav_existing = list(OUTPUT_ROOT.glob("original/**/*.wav")) + list(
            OUTPUT_ROOT.glob("ajustado/**/*.wav")
        )
        if not wav_existing and csv_path.is_file():
            csv_path.unlink()
            logger.info("CSV anterior removido (início de geração real)")

    if args.device == "auto":
        device = "cuda" if torch and torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    logger.info("device=%s | variations=%d | seeds=%s", device, variations, seeds)

    if device == "cpu" and not args.dry_run:
        logger.warning("CUDA indisponível — inferência em CPU será muito lenta.")

    existing = scan_existing_wavs()
    total_on_disk = sum(len(s) for s in existing.values())
    if total_on_disk > 0:
        logger.info(
            "RETOMADA: %d WAVs no disco (original=%d, ajustado=%d) — pulando existentes",
            total_on_disk,
            len(existing["original"]),
            len(existing["ajustado"]),
        )

    stats = RunStats()
    ref_token_cache: dict[str, Path] = {}
    ref_text_cache: dict[int, str] = {}
    vq_model = None
    if not args.dry_run:
        vq_model = get_vq_model(device, logger)

    # Fase 1: original
    logger.info("========== FASE 1/2: ORIGINAL ==========")
    run_phase(
        "original",
        original,
        sentences,
        variations,
        seeds,
        valid_refs,
        ref_token_cache,
        ref_text_cache,
        device,
        args.overwrite,
        args.dry_run,
        logger,
        csv_path,
        stats,
        vq_model=vq_model,
        existing_on_disk=existing["original"],
        max_new_tokens_cap=args.max_new_tokens_cap,
    )
    unload_gpu()

    # Fase 2: ajustado
    logger.info("========== FASE 2/2: AJUSTADO ==========")
    run_phase(
        "ajustado",
        adjusted,
        sentences,
        variations,
        seeds,
        valid_refs,
        ref_token_cache,
        ref_text_cache,
        device,
        args.overwrite,
        args.dry_run,
        logger,
        csv_path,
        stats,
        vq_model=vq_model,
        existing_on_disk=existing["ajustado"],
        max_new_tokens_cap=args.max_new_tokens_cap,
    )
    unload_vq_model()
    unload_gpu()

    elapsed_total = time.perf_counter() - t_start
    expected_per_model = 100 * variations

    logger.info("")
    logger.info("========== RESUMO FINAL ==========")
    logger.info("Áudios OK original (meta %d): %d", expected_per_model, stats.by_model.get("original", 0))
    logger.info("Áudios OK ajustado (meta %d): %d", expected_per_model, stats.by_model.get("ajustado", 0))
    logger.info("Pulados (skipped, retomada): %d", stats.skipped)
    logger.info("Falhas (errors): %d", stats.errors)
    logger.info("Tempo total: %.1f s (%.1f min)", elapsed_total, elapsed_total / 60)
    logger.info("Experimento ajustado: %s", adjusted.experiment_id)
    logger.info("Checkpoint ajustado: %s", adjusted.checkpoint)
    logger.info("Critério: %s", adjusted.criterion)
    logger.info("Saída: %s", OUTPUT_ROOT.resolve())
    logger.info("CSV: %s", csv_path)
    logger.info("Log: %s", log_path)

    print("\n" + "=" * 60)
    print("RESUMO — Experimento final perceptual")
    print("=" * 60)
    print(f"  original OK:  {stats.by_model.get('original', 0)} / {expected_per_model}")
    print(f"  ajustado OK:  {stats.by_model.get('ajustado', 0)} / {expected_per_model}")
    print(f"  skipped:      {stats.skipped}")
    print(f"  errors:       {stats.errors}")
    print(f"  tempo total:  {elapsed_total/60:.1f} min")
    print(f"  ajustado:     {adjusted.experiment_id} / {adjusted.checkpoint}")
    print(f"  critério:     {adjusted.criterion[:120]}…")
    print(f"  pasta:        {OUTPUT_ROOT.resolve()}")
    print("=" * 60)

    return 0 if stats.errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
