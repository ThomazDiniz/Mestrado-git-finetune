"""
Continuacao de fine-tune LoRA (PEFT) a partir de checkpoints publicos, com loop manual
de treino (sem `transformers.Trainer` para evitar dependencia frágil a pyarrow no Windows).

IMPORTANTE: este script otimiza perda causal nos tokens de *texto* (com marcadores
estilo inferencia: 128259, 128009, 128260). O campo `audio` do JSONL nao e usado
no calculo de perda, logo nao aproxima ainda a parte de fala (tokens SNAC) como
o notebook oficial Orpheus TTS. Para qualidade TTS alinhada ao Unsloth, o passo
seguinte e incluir a sequencia de tokens de audio obtida do encoder SNAC, como
o guia e o notebook publicos descrevem.

Dataset: JSONL com `text`, `audio` (path) e, opcionalmente, `speaker_id` (multifalante).
"""
import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftConfig, PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from training_metrics import (
    build_training_stats,
    namespace_to_hyperparameters,
    plot_loss_by_epoch,
    plot_loss_by_step,
    write_training_stats,
    write_training_stats_human_readable,
)


def _log(message: str, log_file: Optional[Path] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {message}"
    print(line, flush=True)
    if log_file is not None:
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune manual a partir de adapter/checkpoint PT-BR."
    )
    parser.add_argument("--adapter-repo", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--valid-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/finetune"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--prompts-file", type=Path, default=None)
    parser.add_argument("--inference-max-prompts", type=int, default=3)
    parser.add_argument("--inference-max-audio-tokens", type=int, default=500)
    parser.add_argument("--inference-max-time", type=float, default=900.0)
    parser.add_argument(
        "--expected-audio-sample-rate",
        type=int,
        default=24000,
        help="Antes do treino, amostra WAVs do JSONL e exige esta taxa (Hz) e mono; 0 desativa.",
    )
    parser.add_argument(
        "--audio-format-check-samples",
        type=int,
        default=128,
        help="Numero maximo de paths audio unicos a inspecionar (aleatorio se houver mais).",
    )
    parser.add_argument(
        "--skip-jsonl-audio-format-check",
        action="store_true",
        help="Nao verificar ficheiros referenciados em 'audio' no JSONL.",
    )
    return parser.parse_args()


def _choose_adapter_subfolder(adapter_repo: str) -> Optional[str]:
    local_root = Path(adapter_repo)
    if local_root.exists():
        if (local_root / "adapter_model.safetensors").exists() or (local_root / "adapter_model.bin").exists():
            return None
        checkpoint_dirs = []
        for p in local_root.glob("checkpoint-*"):
            try:
                step = int(p.name.split("-")[-1])
            except ValueError:
                continue
            if (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists():
                checkpoint_dirs.append((step, p.name))
        if checkpoint_dirs:
            checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
            return checkpoint_dirs[0][1]
        return None

    api = HfApi()
    files = api.list_repo_files(repo_id=adapter_repo, repo_type="model")
    if "adapter_model.safetensors" in files or "adapter_model.bin" in files:
        return None
    checkpoint_files = []
    for rel_path in files:
        if rel_path.startswith("checkpoint-") and (
            rel_path.endswith("/adapter_model.safetensors") or rel_path.endswith("/adapter_model.bin")
        ):
            folder = rel_path.split("/")[0]
            try:
                step = int(folder.split("-")[-1])
            except ValueError:
                continue
            checkpoint_files.append((step, folder))
    if checkpoint_files:
        checkpoint_files.sort(key=lambda x: x[0], reverse=True)
        return checkpoint_files[0][1]
    return None


def _verify_jsonl_audio_wavs(
    train_jsonl: Path,
    valid_jsonl: Path,
    expected_sr: int,
    sample_limit: int,
    seed: int,
    log_file: Optional[Path],
) -> None:
    """Garante que os paths em `audio` existem e estao em mono @ expected_sr (amostragem)."""
    import soundfile as sf

    paths: list[str] = []
    for jp in (train_jsonl, valid_jsonl):
        for line in jp.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            ap = raw.get("audio")
            if isinstance(ap, str) and ap.strip():
                paths.append(ap.strip())

    uniq = list(dict.fromkeys(paths))
    if not uniq:
        raise SystemExit(
            "Nenhum campo 'audio' encontrado no JSONL. "
            "Corra prepare_unsloth_tts_dataset.py para gerar train/valid com paths de WAV."
        )

    rng = random.Random(seed)
    if len(uniq) > sample_limit:
        checked = rng.sample(uniq, sample_limit)
    else:
        checked = uniq

    bad: list[tuple[str, str]] = []
    for p in checked:
        pp = Path(p)
        if not pp.is_file():
            bad.append((p, "ficheiro inexistente"))
            continue
        try:
            info = sf.info(str(pp))
        except Exception as exc:
            bad.append((p, f"soundfile: {exc}"))
            continue
        issues: list[str] = []
        if int(info.samplerate) != int(expected_sr):
            issues.append(f"samplerate={info.samplerate} (esperado {expected_sr} Hz)")
        if int(info.channels) != 1:
            issues.append(f"channels={info.channels} (esperado mono)")
        if issues:
            bad.append((p, "; ".join(issues)))

    if bad:
        msg = "\n".join(f"  - {x[0]}: {x[1]}" for x in bad[:20])
        if len(bad) > 20:
            msg += f"\n  ... e mais {len(bad) - 20} problemas."
        raise SystemExit(
            f"JSONL: audio nao esta no formato esperado para Orpheus/SNAC "
            f"({expected_sr} Hz mono).\n"
            "Corra prepare_unsloth_tts_dataset.py sem --no-resample-audio (gera audio_24k/).\n"
            f"{msg}"
        )

    under_24k = sum(1 for p in checked if "audio_24k" in p.replace("\\", "/").lower())
    _log(
        f"[INFO] Verificacao JSONL audio: {len(checked)}/{len(uniq)} paths unicos amostrados; "
        f"todos {expected_sr} Hz mono. Destes, {under_24k} contem 'audio_24k' no path.",
        log_file,
    )


def _download_or_resolve_adapter_dir(adapter_repo: str, resolved_subfolder: Optional[str]) -> Path:
    local_root = Path(adapter_repo)
    if local_root.exists():
        return (local_root / resolved_subfolder) if resolved_subfolder else local_root

    allow_patterns = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ]
    if resolved_subfolder:
        allow_patterns = [f"{resolved_subfolder}/{p}" for p in allow_patterns]

    local_repo = snapshot_download(
        repo_id=adapter_repo,
        repo_type="model",
        allow_patterns=allow_patterns,
    )
    return Path(local_repo) / resolved_subfolder if resolved_subfolder else Path(local_repo)


class JsonlTextDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_seq_length: int, max_samples: int = 0):
        self.rows: list[dict[str, torch.Tensor]] = []
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        for line in lines:
            if not line.strip():
                continue
            raw = json.loads(line)
            text = str(raw.get("text", "")).strip()
            if not text:
                continue
            speaker = str(raw.get("speaker_id", "") or "").strip()
            full_text = f"{speaker}: {text}" if speaker else text
            encoded = tokenizer(
                full_text,
                truncation=True,
                max_length=max_seq_length - 3,
                return_tensors="pt",
            )
            ids = encoded["input_ids"].squeeze(0)
            start = torch.tensor([128259], dtype=torch.long)
            end = torch.tensor([128009, 128260], dtype=torch.long)
            input_ids = torch.cat([start, ids, end], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            labels = input_ids.clone()
            self.rows.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )
            if max_samples > 0 and len(self.rows) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.rows[idx]


class CausalCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]
        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                input_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                attention_masks,
                batch_first=True,
                padding_value=0,
            ),
            "labels": torch.nn.utils.rnn.pad_sequence(
                labels,
                batch_first=True,
                padding_value=-100,
            ),
        }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _prepare_prompts_subset(src_prompts: Path, dst_prompts: Path, max_lines: int) -> Path:
    lines = src_prompts.read_text(encoding="utf-8-sig").splitlines()
    lines = [line.strip() for line in lines if line.strip()]
    if not lines:
        raise SystemExit(f"Arquivo de prompts vazio: {src_prompts}")
    selected = lines[: max(1, max_lines)]
    dst_prompts.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return dst_prompts


def _run_epoch_inference(
    script_path: Path,
    adapter_dir: Path,
    run_name: str,
    epoch_label: str,
    prompts_file: Path,
    out_dir: Path,
    max_audio_tokens: int,
    max_time: float,
) -> int:
    cmd = [
        sys.executable,
        str(script_path),
        "--model",
        "custom",
        "--adapter-path",
        str(adapter_dir),
        "--adapter-name",
        f"{run_name}_{epoch_label}",
        "--prompts-file",
        str(prompts_file),
        "--output-dir",
        str(out_dir),
        "--max-audio-tokens",
        str(max_audio_tokens),
        "--max-time",
        str(max_time),
    ]
    return subprocess.run(cmd, check=False).returncode


def _evaluate(model, loader, device) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total_loss += float(out.loss.item())
            total_count += 1
    model.train()
    return total_loss / max(1, total_count)


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "train.log"
    if log_file.exists():
        log_file.unlink()

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    inference_dir = run_dir / "inference_samples"
    inference_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_jsonl_audio_format_check and args.expected_audio_sample_rate > 0:
        _log(
            f"[INFO] A verificar amostra de WAVs do JSONL ({args.expected_audio_sample_rate} Hz mono)...",
            log_file,
        )
        _verify_jsonl_audio_wavs(
            args.train_jsonl,
            args.valid_jsonl,
            args.expected_audio_sample_rate,
            max(1, args.audio_format_check_samples),
            args.seed,
            log_file,
        )
    else:
        _log("[INFO] Verificacao de formato de audio no JSONL desativada.", log_file)

    resolved_subfolder = _choose_adapter_subfolder(args.adapter_repo)
    adapter_path = _download_or_resolve_adapter_dir(args.adapter_repo, resolved_subfolder)
    peft_config = PeftConfig.from_pretrained(str(adapter_path))
    base_model_id = peft_config.base_model_name_or_path

    _log("=" * 80, log_file)
    _log(f"[INFO] run_name: {args.run_name}", log_file)
    _log(f"[INFO] adapter source: {args.adapter_repo}", log_file)
    _log(f"[INFO] adapter path: {adapter_path}", log_file)
    _log(f"[INFO] base model: {base_model_id}", log_file)
    _log(f"[INFO] output_dir: {run_dir.resolve()}", log_file)
    _log(
        "[INFO] hyperparams: "
        f"epochs={args.epochs}, lr={args.learning_rate}, batch={args.per_device_batch_size}, "
        f"grad_accum={args.gradient_accumulation_steps}, warmup_steps={args.warmup_steps}, "
        f"logging_steps={args.logging_steps}, max_seq_length={args.max_seq_length}",
        log_file,
    )
    _log("=" * 80, log_file)

    _log("[INFO] Carregando tokenizer/base model...", log_file)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    _log(f"[INFO] device={device} | dtype={dtype} | pad_token_id={tokenizer.pad_token_id}", log_file)

    _log("[INFO] Preparando datasets JSONL...", log_file)
    train_dataset = JsonlTextDataset(args.train_jsonl, tokenizer, args.max_seq_length, args.max_train_samples)
    valid_dataset = JsonlTextDataset(args.valid_jsonl, tokenizer, args.max_seq_length, args.max_valid_samples)
    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise SystemExit("Dataset vazio apos preprocessamento.")
    _log(
        f"[INFO] dataset pronto: train_samples={len(train_dataset)} valid_samples={len(valid_dataset)}",
        log_file,
    )
    _log(
        f"[INFO] primeiro exemplo: train_tokens={train_dataset[0]['input_ids'].shape[0]} "
        f"valid_tokens={valid_dataset[0]['input_ids'].shape[0]}",
        log_file,
    )

    collator = CausalCollator(tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.per_device_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps))
    epochs = max(1, int(round(args.epochs)))
    total_optim_steps = steps_per_epoch * epochs
    _log(
        f"[INFO] plano de treino: epochs={epochs}, steps_per_epoch={steps_per_epoch}, "
        f"total_optim_steps={total_optim_steps}",
        log_file,
    )

    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.Adam8bit(model.parameters(), lr=args.learning_rate)
        _log("[INFO] optimizer=Adam8bit (bitsandbytes)", log_file)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        _log("[INFO] optimizer=AdamW (fallback torch)", log_file)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_optim_steps,
    )

    loss_rows: list[dict] = []
    epoch_rows: list[dict] = []
    step_rows: list[dict] = []
    global_step = 0
    wall_start = time.perf_counter()
    script_path = Path(__file__).parent / "simple_inference_unsloth.py"
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        _log(f"[INFO] >>> Iniciando epoca {epoch}/{epochs}", log_file)
        epoch_start = time.perf_counter()
        running_loss = 0.0
        micro = 0

        for batch in train_loader:
            micro += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.gradient_accumulation_steps
            loss.backward()
            running_loss += float(loss.item()) * args.gradient_accumulation_steps

            if micro % args.gradient_accumulation_steps == 0:
                step_start = time.perf_counter()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_seconds = time.perf_counter() - step_start
                step_rows.append({"step": global_step, "epoch": epoch, "seconds": step_seconds})

                if global_step % max(1, args.logging_steps) == 0:
                    avg_loss = running_loss / max(1, args.logging_steps)
                    lr_now = scheduler.get_last_lr()[0]
                    loss_rows.append(
                        {
                            "step": global_step,
                            "epoch": epoch,
                            "loss": avg_loss,
                            "eval_loss": "",
                            "learning_rate": lr_now,
                        }
                    )
                    elapsed = time.perf_counter() - wall_start
                    done_ratio = global_step / max(1, total_optim_steps)
                    eta = (elapsed / max(1e-9, done_ratio) - elapsed) if done_ratio > 0 else 0.0
                    _log(
                        f"[TRAIN] epoch={epoch} step={global_step}/{total_optim_steps} "
                        f"loss={avg_loss:.6f} lr={lr_now:.6e} step_s={step_seconds:.3f} eta_s={eta:.1f}",
                        log_file,
                    )
                    running_loss = 0.0

        if micro % args.gradient_accumulation_steps != 0:
            # Flush gradient remainder so samples at epoch end are not ignored.
            step_start = time.perf_counter()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            step_seconds = time.perf_counter() - step_start
            step_rows.append({"step": global_step, "epoch": epoch, "seconds": step_seconds})
            _log(
                f"[WARN] grad remainder aplicado no fim da epoca {epoch}; "
                f"novo_step={global_step} step_s={step_seconds:.3f}",
                log_file,
            )

        _log(f"[INFO] Avaliando epoca {epoch}...", log_file)
        eval_loss = _evaluate(model, valid_loader, device)
        loss_rows.append(
            {
                "step": global_step,
                "epoch": epoch,
                "loss": "",
                "eval_loss": eval_loss,
                "learning_rate": scheduler.get_last_lr()[0],
            }
        )
        _log(f"[EVAL] epoch={epoch} step={global_step} eval_loss={eval_loss:.6f}", log_file)

        epoch_seconds = time.perf_counter() - epoch_start
        epoch_rows.append({"epoch": epoch, "seconds": epoch_seconds})
        _log(f"[INFO] Epoca {epoch} concluida em {epoch_seconds:.2f}s", log_file)

        ckpt_dir = checkpoints_dir / f"checkpoint-{global_step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        _log(f"[INFO] Checkpoint salvo: {ckpt_dir}", log_file)

        if args.prompts_file and args.prompts_file.exists():
            _log(f"[INFO] Rodando inferencia da epoca {epoch}...", log_file)
            prompts_subset = _prepare_prompts_subset(
                args.prompts_file,
                run_dir / "inference_prompts_subset.txt",
                args.inference_max_prompts,
            )
            epoch_out = inference_dir / f"epoch{epoch}"
            epoch_out.mkdir(parents=True, exist_ok=True)
            code = _run_epoch_inference(
                script_path=script_path,
                adapter_dir=ckpt_dir,
                run_name=args.run_name,
                epoch_label=f"epoch{epoch}",
                prompts_file=prompts_subset,
                out_dir=epoch_out,
                max_audio_tokens=args.inference_max_audio_tokens,
                max_time=args.inference_max_time,
            )
            _log(f"[INFO] Inference epoch{epoch} exit_code={code}", log_file)

    total_seconds = time.perf_counter() - wall_start
    final_adapter = run_dir / "final_adapter"
    final_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    _log(f"[INFO] Adapter final salvo: {final_adapter}", log_file)

    _write_csv(run_dir / "losses.csv", ["step", "epoch", "loss", "eval_loss", "learning_rate"], loss_rows)
    plot_loss_by_step(loss_rows, run_dir / "loss_curve_by_step.png")
    plot_loss_by_epoch(loss_rows, run_dir / "loss_curve_by_epoch.png")
    plot_loss_by_step(loss_rows, run_dir / "loss_curve.png")
    _write_csv(run_dir / "epoch_times.csv", ["epoch", "seconds"], epoch_rows)
    _write_csv(run_dir / "step_times.csv", ["step", "epoch", "seconds"], step_rows)
    _log("[INFO] Arquivos de metricas escritos (CSV + graficos).", log_file)

    truntime = float(total_seconds)
    stats = build_training_stats(
        namespace_to_hyperparameters(args),
        loss_rows=loss_rows,
        step_rows=step_rows,
        epoch_rows=epoch_rows,
        total_wall_time_seconds=total_seconds,
        global_steps=int(global_step),
        train_runtime_seconds=truntime if truntime > 0 else None,
        script_name="train_unsloth_tts_from_checkpoint_manual.py",
    )
    write_training_stats(run_dir / "training_stats.json", stats)
    write_training_stats_human_readable(run_dir / "training_stats.txt", stats)

    report = {
        "run_name": args.run_name,
        "adapter_repo": args.adapter_repo,
        "adapter_resolved_path": str(adapter_path),
        "base_model": base_model_id,
        "train_samples": len(train_dataset),
        "valid_samples": len(valid_dataset),
        "epochs_target": epochs,
        "global_steps": global_step,
        "total_wall_time_seconds": total_seconds,
        "avg_step_seconds_walltime": total_seconds / max(1, global_step),
        "epoch_times": epoch_rows,
        "training_stats_ref": "training_stats.json",
    }
    (run_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "training_report.txt").write_text(
        "\n".join(
            [
                f"run_name: {report['run_name']}",
                f"adapter_repo: {report['adapter_repo']}",
                f"base_model: {report['base_model']}",
                f"train_samples: {report['train_samples']}",
                f"valid_samples: {report['valid_samples']}",
                f"global_steps: {report['global_steps']}",
                f"total_wall_time_seconds: {report['total_wall_time_seconds']:.3f}",
                f"avg_step_seconds_walltime: {report['avg_step_seconds_walltime']:.3f}",
            ]
            + [f"epoch_{row['epoch']}_seconds: {row['seconds']:.3f}" for row in epoch_rows]
        )
        + "\n",
        encoding="utf-8",
    )

    _log("=" * 80, log_file)
    _log(f"[OK] Treino finalizado: {run_dir}", log_file)
    _log(
        "[OK] Arquivos: train.log, losses.csv, loss_curve.png, loss_curve_by_step.png, "
        "loss_curve_by_epoch.png, training_stats.json, training_stats.txt, "
        "training_report.txt/json, epoch_times.csv, step_times.csv",
        log_file,
    )
    _log("=" * 80, log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
