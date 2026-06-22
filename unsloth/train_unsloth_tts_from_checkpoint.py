"""
Treino TTS com foco em Unsloth (Orpheus), alinhado a:
- https://unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning
- https://github.com/unslothai/notebooks/blob/main/nb/Orpheus_(3B)-TTS.ipynb

Este script existe para fine-tune TTS (texto + audio), nao para treino textual puro.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from huggingface_hub import HfApi, snapshot_download
from peft import PeftConfig, PeftModel
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments

from orpheus_snac_utils import (
    build_orpheus_training_sequence,
    build_orpheus_training_sequence_from_audio_llm_ids,
    load_snac,
)
from training_metrics import (
    build_training_stats,
    namespace_to_hyperparameters,
    plot_loss_by_epoch,
    plot_loss_by_step,
    write_training_stats,
    write_training_stats_human_readable,
)


def _log_line(message: str, log_file: Path) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {message}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _log_kv(title: str, data: dict, log_file: Path) -> None:
    _log_line(f"[INFO] {title}", log_file)
    for k, v in data.items():
        _log_line(f"  - {k}: {v}", log_file)


class TrainerLogFileCallback(TrainerCallback):
    def __init__(self, log_file: Path):
        self.log_file = log_file

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        payload = json.dumps(logs, ensure_ascii=False)
        _log_line(f"[trainer] {payload}", self.log_file)


class TimingCallback(TrainerCallback):
    def __init__(self):
        self.train_start = 0.0
        self.train_end = 0.0
        self.epoch_start = 0.0
        self.step_start = 0.0
        self.epoch_rows: list[dict] = []
        self.step_rows: list[dict] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start = time.perf_counter()

    def on_train_end(self, args, state, control, **kwargs):
        self.train_end = time.perf_counter()

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_start = time.perf_counter()

    def on_epoch_end(self, args, state, control, **kwargs):
        duration = time.perf_counter() - self.epoch_start
        self.epoch_rows.append({"epoch": int(round(state.epoch or 0)), "seconds": duration})

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        duration = time.perf_counter() - self.step_start
        self.step_rows.append(
            {"step": int(state.global_step), "epoch": float(state.epoch or 0.0), "seconds": duration}
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune TTS com Unsloth (foco TTS).")
    p.add_argument("--adapter-repo", type=str, required=True, help="Adapter/checkpoint inicial (HF ou pasta).")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--valid-jsonl", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=Path("outputs/finetune"))
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="0 desativa, >0 sobrepoe epocas.")
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--save-total-limit", type=int, default=4)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-valid-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--audio-sampling-rate", type=int, default=24000)
    p.add_argument("--snac-repo", type=str, default="hubertsiuzdak/snac_24khz")
    p.add_argument("--snac-device", type=str, default=None, help="cuda/cpu; vazio=auto")
    p.add_argument(
        "--precomputed-snac-audio-only",
        action="store_true",
        help="JSONL deve conter precomputed_audio_token_ids por linha; nao carrega SNAC (treino mais rapido).",
    )
    p.add_argument("--no-mask-text-loss", action="store_true")
    p.add_argument("--dataloader-num-workers", type=int, default=0)
    p.add_argument("--prompts-file", type=Path, default=None)
    p.add_argument("--inference-max-prompts", type=int, default=3)
    p.add_argument("--inference-max-audio-tokens", type=int, default=500)
    p.add_argument("--inference-max-time", type=float, default=900.0)
    return p.parse_args()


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
    local_repo = snapshot_download(repo_id=adapter_repo, repo_type="model", allow_patterns=allow_patterns)
    return Path(local_repo) / resolved_subfolder if resolved_subfolder else Path(local_repo)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _collect_loss_rows(log_history: list[dict]) -> list[dict]:
    rows = []
    for item in log_history:
        if "step" not in item:
            continue
        rows.append(
            {
                "step": int(item.get("step", 0)),
                "epoch": item.get("epoch", ""),
                "loss": item.get("loss", ""),
                "eval_loss": item.get("eval_loss", ""),
                "learning_rate": item.get("learning_rate", ""),
            }
        )
    return rows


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


class JsonlOrpheusSnacDataset(Dataset):
    """Dataset TTS: texto + WAV (e/ou tokens SNAC precomputados), sequencia Orpheus."""

    PRECOMPUTED_KEY = "precomputed_audio_token_ids"

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer,
        snac_model,
        snac_device: Optional[torch.device],
        max_seq_length: int,
        max_samples: int = 0,
        mask_text_loss: bool = True,
        expected_sr: int = 24000,
        precomputed_snac_audio_only: bool = False,
    ):
        self.tokenizer = tokenizer
        self.snac_model = snac_model
        self.snac_device = snac_device or torch.device("cpu")
        self.max_seq_length = max_seq_length
        self.mask_text_loss = mask_text_loss
        self.expected_sr = expected_sr
        self.precomputed_snac_audio_only = precomputed_snac_audio_only
        self.records: list[dict] = []
        self.stats = {
            "lines_total": 0,
            "kept": 0,
            "drop_empty_line": 0,
            "drop_missing_text": 0,
            "drop_missing_audio_path": 0,
            "drop_audio_not_found": 0,
            "drop_missing_precomputed": 0,
            "with_precomputed_audio_tokens": 0,
            "with_wav_snac_path": 0,
        }

        for line in jsonl_path.read_text(encoding="utf-8-sig").splitlines():
            self.stats["lines_total"] += 1
            if not line.strip():
                self.stats["drop_empty_line"] += 1
                continue
            raw = json.loads(line)
            text = str(raw.get("text", "")).strip()
            if not text:
                self.stats["drop_missing_text"] += 1
                continue

            raw_pc = raw.get(self.PRECOMPUTED_KEY)
            precomputed: list[int] | None = None
            if raw_pc is not None:
                if isinstance(raw_pc, list) and len(raw_pc) > 0:
                    try:
                        precomputed = [int(x) for x in raw_pc]
                    except (TypeError, ValueError):
                        precomputed = None
                if precomputed_snac_audio_only and not precomputed:
                    self.stats["drop_missing_precomputed"] += 1
                    continue

            audio_path = str(raw.get("audio", "")).strip()
            wav: Optional[Path] = None
            if precomputed is None:
                if not audio_path:
                    self.stats["drop_missing_audio_path"] += 1
                    continue
                wav = Path(audio_path)
                if not wav.is_file():
                    self.stats["drop_audio_not_found"] += 1
                    continue
            else:
                if audio_path:
                    cand = Path(audio_path)
                    wav = cand if cand.is_file() else None

            speaker = str(raw.get("source", "") or raw.get("speaker_id", "") or "").strip()
            rec = {"text": text, "speaker": speaker, "audio": wav, "precomputed": precomputed}
            self.records.append(rec)
            if precomputed:
                self.stats["with_precomputed_audio_tokens"] += 1
            if wav is not None:
                self.stats["with_wav_snac_path"] += 1

            if max_samples > 0 and len(self.records) >= max_samples:
                break

        if not self.records:
            raise ValueError(f"Nenhuma amostra valida em {jsonl_path}.")

        needs_snac = any(r["precomputed"] is None for r in self.records)
        if needs_snac and snac_model is None:
            raise ValueError(
                f"SNAC necessario em {jsonl_path}: existem linhas sem '{self.PRECOMPUTED_KEY}'."
            )
        if precomputed_snac_audio_only:
            bad = [i for i, r in enumerate(self.records) if not r["precomputed"]]
            if bad:
                raise ValueError(
                    f"{jsonl_path}: --precomputed-snac-audio-only exige '{self.PRECOMPUTED_KEY}' "
                    f"em todas as linhas (ex.: idx {bad[:5]})."
                )

        self.stats["kept"] = len(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.records[idx]
        if r["precomputed"] is not None:
            audio_ids = torch.tensor(r["precomputed"], dtype=torch.long)
            out = build_orpheus_training_sequence_from_audio_llm_ids(
                tokenizer=self.tokenizer,
                text=r["text"],
                speaker=r["speaker"],
                audio_llm_ids=audio_ids,
                max_seq_length=self.max_seq_length,
                mask_text_tokens_in_labels=self.mask_text_loss,
            )
        else:
            assert r["audio"] is not None and self.snac_model is not None
            out = build_orpheus_training_sequence(
                tokenizer=self.tokenizer,
                text=r["text"],
                speaker=r["speaker"],
                audio_wav_path=r["audio"],
                snac_model=self.snac_model,
                device_snac=self.snac_device,
                max_seq_length=self.max_seq_length,
                mask_text_tokens_in_labels=self.mask_text_loss,
                expected_sr=self.expected_sr,
            )
        if out is None:
            aid = r["audio"] if r["audio"] else "precomputed"
            raise RuntimeError(f"Falha ao montar sequencia TTS para idx={idx}, audio={aid}")
        input_ids, attention_mask, labels = out
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class CausalCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]
        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(attention_masks, batch_first=True, padding_value=0),
            "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
        }


def main() -> int:
    args = parse_args()
    if not args.train_jsonl.exists() or not args.valid_jsonl.exists():
        raise SystemExit("train.jsonl/valid.jsonl nao encontrados.")

    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    inference_dir = run_dir / "inference_samples"
    inference_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "train.log"
    if log_file.exists():
        log_file.unlink()

    resolved_subfolder = _choose_adapter_subfolder(args.adapter_repo)
    adapter_path = _download_or_resolve_adapter_dir(args.adapter_repo, resolved_subfolder)
    peft_cfg = PeftConfig.from_pretrained(str(adapter_path))
    base_model_id = peft_cfg.base_model_name_or_path

    _log_line("=" * 80, log_file)
    _log_line(f"[INFO] run_name: {args.run_name}", log_file)
    _log_line(f"[INFO] adapter source: {args.adapter_repo}", log_file)
    _log_line(f"[INFO] adapter path: {adapter_path}", log_file)
    _log_line(f"[INFO] base model: {base_model_id}", log_file)
    _log_line("[INFO] modo: UNSLOTH TTS (text + audio)", log_file)
    _log_kv(
        "config de treino",
        {
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "per_device_batch_size": args.per_device_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_seq_length": args.max_seq_length,
            "audio_sampling_rate": args.audio_sampling_rate,
            "snac_repo": args.snac_repo,
            "mask_text_loss": not args.no_mask_text_loss,
            "precomputed_snac_audio_only": args.precomputed_snac_audio_only,
        },
        log_file,
    )
    _log_line("=" * 80, log_file)

    _log_line("[INFO] Carregando modelo com FastLanguageModel...", log_file)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_id,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=False,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    snac_dev = torch.device(args.snac_device) if args.snac_device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    snac_model = None
    if args.precomputed_snac_audio_only:
        _log_line("[INFO] SNAC omitido: treino com precomputed_audio_token_ids apenas.", log_file)
    else:
        _log_line(f"[INFO] Carregando codec SNAC em {snac_dev}...", log_file)
        snac_model = load_snac(args.snac_repo, device=str(snac_dev))

    _log_line("[INFO] Carregando datasets TTS (JSONL)...", log_file)
    train_dataset = JsonlOrpheusSnacDataset(
        jsonl_path=args.train_jsonl,
        tokenizer=tokenizer,
        snac_model=snac_model,
        snac_device=snac_dev,
        max_seq_length=args.max_seq_length,
        max_samples=args.max_train_samples,
        mask_text_loss=not args.no_mask_text_loss,
        expected_sr=args.audio_sampling_rate,
        precomputed_snac_audio_only=args.precomputed_snac_audio_only,
    )
    valid_dataset = JsonlOrpheusSnacDataset(
        jsonl_path=args.valid_jsonl,
        tokenizer=tokenizer,
        snac_model=snac_model,
        snac_device=snac_dev,
        max_seq_length=args.max_seq_length,
        max_samples=args.max_valid_samples,
        mask_text_loss=not args.no_mask_text_loss,
        expected_sr=args.audio_sampling_rate,
        precomputed_snac_audio_only=args.precomputed_snac_audio_only,
    )
    _log_line(f"[INFO] dataset pronto: train={len(train_dataset)} valid={len(valid_dataset)}", log_file)
    _log_kv("dataset stats train", train_dataset.stats, log_file)
    _log_kv("dataset stats valid", valid_dataset.stats, log_file)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=args.seed,
        report_to="none",
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=args.save_total_limit,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
    )

    timer = TimingCallback()
    log_cb = TrainerLogFileCallback(log_file)
    collator = CausalCollator(tokenizer)
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
        args=training_args,
        callbacks=[timer, log_cb],
    )

    _log_line("[INFO] Iniciando treino...", log_file)
    train_result = trainer.train()
    trainer.save_model(str(run_dir / "final_adapter"))
    tokenizer.save_pretrained(str(run_dir / "final_adapter"))

    loss_rows = _collect_loss_rows(trainer.state.log_history)
    _write_csv(run_dir / "losses.csv", ["step", "epoch", "loss", "eval_loss", "learning_rate"], loss_rows)
    plot_loss_by_step(loss_rows, run_dir / "loss_curve_by_step.png")
    plot_loss_by_epoch(loss_rows, run_dir / "loss_curve_by_epoch.png")
    plot_loss_by_step(loss_rows, run_dir / "loss_curve.png")
    _write_csv(run_dir / "epoch_times.csv", ["epoch", "seconds"], timer.epoch_rows)
    _write_csv(run_dir / "step_times.csv", ["step", "epoch", "seconds"], timer.step_rows)

    total_seconds = max(0.0, timer.train_end - timer.train_start)
    truntime = float(train_result.metrics.get("train_runtime", 0.0))
    stats = build_training_stats(
        namespace_to_hyperparameters(args),
        loss_rows=loss_rows,
        step_rows=timer.step_rows,
        epoch_rows=timer.epoch_rows,
        total_wall_time_seconds=total_seconds,
        global_steps=int(trainer.state.global_step),
        train_runtime_seconds=truntime if truntime > 0 else None,
        script_name="train_unsloth_tts_from_checkpoint.py",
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
        "epochs_target": args.epochs,
        "max_steps": args.max_steps,
        "global_steps": int(trainer.state.global_step),
        "train_runtime_seconds": truntime,
        "total_wall_time_seconds": total_seconds,
        "avg_step_seconds_walltime": total_seconds / max(1, int(trainer.state.global_step)),
        "epoch_times": timer.epoch_rows,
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
                f"train_runtime_seconds: {report['train_runtime_seconds']:.3f}",
                f"total_wall_time_seconds: {report['total_wall_time_seconds']:.3f}",
                f"avg_step_seconds_walltime: {report['avg_step_seconds_walltime']:.3f}",
            ]
            + [f"epoch_{row['epoch']}_seconds: {row['seconds']:.3f}" for row in timer.epoch_rows]
        )
        + "\n",
        encoding="utf-8",
    )

    if args.prompts_file is not None and args.prompts_file.exists():
        prompts_subset = _prepare_prompts_subset(
            args.prompts_file, run_dir / "inference_prompts_subset.txt", args.inference_max_prompts
        )
        inference_script = Path(__file__).parent / "simple_inference_unsloth.py"
        checkpoint_root = run_dir / "checkpoints"
        checkpoints = sorted(
            [p for p in checkpoint_root.glob("checkpoint-*") if p.is_dir()],
            key=lambda x: int(x.name.split("-")[-1]),
        )
        for idx, ckpt_dir in enumerate(checkpoints, start=1):
            epoch_label = f"epoch{idx}"
            epoch_out_dir = inference_dir / epoch_label
            epoch_out_dir.mkdir(parents=True, exist_ok=True)
            code = _run_epoch_inference(
                script_path=inference_script,
                adapter_dir=ckpt_dir,
                run_name=args.run_name,
                epoch_label=epoch_label,
                prompts_file=prompts_subset,
                out_dir=epoch_out_dir,
                max_audio_tokens=args.inference_max_audio_tokens,
                max_time=args.inference_max_time,
            )
            _log_line(f"[INFO] Inference {epoch_label} exit_code={code}", log_file)

    _log_line("=" * 80, log_file)
    _log_line(f"[OK] Treino TTS finalizado: {run_dir}", log_file)
    expected_artifacts = {
        "final_adapter_dir": (run_dir / "final_adapter").exists(),
        "training_stats.json": (run_dir / "training_stats.json").exists(),
        "training_stats.txt": (run_dir / "training_stats.txt").exists(),
        "loss_curve_by_step.png": (run_dir / "loss_curve_by_step.png").exists(),
        "loss_curve_by_epoch.png": (run_dir / "loss_curve_by_epoch.png").exists(),
        "epoch_times.csv": (run_dir / "epoch_times.csv").exists(),
        "step_times.csv": (run_dir / "step_times.csv").exists(),
        "inference_samples_dir": (run_dir / "inference_samples").exists(),
    }
    _log_kv("checklist artefatos esperados", expected_artifacts, log_file)
    _log_line(
        "[OK] Arquivos: train.log, losses.csv, loss_curve.png, loss_curve_by_step.png, "
        "loss_curve_by_epoch.png, training_stats.json, training_stats.txt, "
        "training_report.txt/json, epoch_times.csv, step_times.csv",
        log_file,
    )
    _log_line("=" * 80, log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
