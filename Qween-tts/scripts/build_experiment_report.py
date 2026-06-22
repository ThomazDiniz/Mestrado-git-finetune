#!/usr/bin/env python3
"""Build REPORT.md + report.json for experiment folder (hyperparams, timing, checkpoints)."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

from logutil import log, phase

TS = re.compile(r"^\[([\d]{4}-[\d]{2}-[\d]{2}T[\d:.]+Z)\]\s+")
HPARAMS = re.compile(
    r"TRAIN: hparams epochs=(\d+) batch=(\d+) grad_accum=(\d+) lr=([\de.\-]+) "
    r"log_every=(\d+) precision=(\S+) attn=(\S+) workers=(\d+) "
    r"save_top_k=(\d+)(?: save_every_steps=(\d+))? speaker=(\S+)"
)
TRAIN_START = re.compile(
    r"TRAIN: start \| jsonl=(\S+) samples=(\d+) init=(\S+)(?: init_local=(\S+))? out=(\S+)"
)
TRAIN_LOSS = re.compile(
    r"TRAIN: epoch (\d+) step (\d+)/(\d+) global_step≈(\d+) loss=([0-9.]+|nan)"
)
CHECKPOINT = re.compile(
    r"CHECKPOINT: wrote (\S+)/checkpoint-step-(\d+) \(model\.safetensors, speaker=(\S+)\)"
)
def _parse_ts(line: str) -> datetime | None:
    m = TS.match(line)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _fmt_duration(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    total = int(round(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} dia(s)")
    if hours or days:
        parts.append(f"{hours} h")
    if minutes or hours or days:
        parts.append(f"{minutes} min")
    parts.append(f"{secs} s")
    return ", ".join(parts)


def _timing_from_loss_rows(rows: list[dict], steps_per_epoch: int) -> dict:
    if len(rows) < 2:
        return {}
    t0 = datetime.strptime(rows[0]["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    t1 = datetime.strptime(rows[-1]["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    total_seconds = (t1 - t0).total_seconds()
    deltas: list[float] = []
    for a, b in zip(rows, rows[1:]):
        ta = datetime.strptime(a["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        tb = datetime.strptime(b["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        dstep = b["step_in_epoch"] - a["step_in_epoch"]
        if dstep > 0:
            deltas.append((tb - ta).total_seconds() / dstep)
    mean_s = statistics.mean(deltas) if deltas else None
    median_s = statistics.median(deltas) if deltas else None
    eta = mean_s * steps_per_epoch if mean_s else None
    return {
        "first_timestamp": rows[0]["timestamp"],
        "last_timestamp": rows[-1]["timestamp"],
        "last_step_in_epoch": rows[-1]["step_in_epoch"],
        "wall_clock_total_seconds": round(total_seconds, 1),
        "wall_clock_total_human": _fmt_duration(total_seconds),
        "seconds_per_step_mean": round(mean_s, 2) if mean_s else None,
        "seconds_per_step_median": round(median_s, 2) if median_s else None,
        "estimated_full_epoch_seconds": round(eta, 1) if eta else None,
        "estimated_full_epoch_human": _fmt_duration(eta) if eta else None,
    }


def _find_latest_run_start(lines: list[str]) -> int:
    """Line index of TRAIN: start with init_local (fixed checkpoint pipeline)."""
    last = 0
    for i, line in enumerate(lines):
        if "TRAIN: start" in line and "init_local=" in line:
            last = i
    return last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument(
        "--through_checkpoint_step",
        type=int,
        default=None,
        help="Report training window through this checkpoint step (default: all steps in latest run).",
    )
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    log_path = exp_dir / "train.log"
    manifest_path = exp_dir / "run_manifest.json"
    stats_path = exp_dir / "prep" / "dataset_stats.json"
    infer_meta = exp_dir / "outputs" / "infer_run.json"
    out_md = exp_dir / "artifacts" / "REPORT.md"
    out_json = exp_dir / "artifacts" / "report.json"

    phase("REPORT: build experiment summary")
    if not log_path.is_file():
        log(f"ERROR: missing {log_path}")
        return 1

    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    run_start = _find_latest_run_start(lines)
    session_lines = lines[run_start:]

    hparams: dict = {}
    train_meta: dict = {}
    for line in session_lines[:30]:
        hm = HPARAMS.search(line)
        if hm:
            hparams = {
                "num_epochs": int(hm.group(1)),
                "batch_size": int(hm.group(2)),
                "grad_accum": int(hm.group(3)),
                "learning_rate": float(hm.group(4)),
                "log_every": int(hm.group(5)),
                "precision": hm.group(6),
                "attn_implementation": hm.group(7),
                "num_workers": int(hm.group(8)),
                "save_top_k": int(hm.group(9)),
                "save_every_steps": int(hm.group(10)) if hm.group(10) else None,
                "speaker_name": hm.group(11),
            }
            hparams["effective_batch_size"] = hparams["batch_size"] * hparams["grad_accum"]
        sm = TRAIN_START.search(line)
        if sm:
            train_meta = {
                "train_jsonl": sm.group(1),
                "num_samples": int(sm.group(2)),
                "init_model_path": sm.group(3),
                "init_local": sm.group(4) or "",
                "output_dir": sm.group(5),
            }

    if manifest_path.is_file():
        with open(manifest_path, encoding="utf-8") as f:
            hparams = {**hparams, **(json.load(f).get("train") or {})}

    loss_rows: list[dict] = []
    checkpoints: list[dict] = []

    for i, line in enumerate(session_lines):
        lm = TRAIN_LOSS.search(line)
        if lm:
            loss_val = lm.group(5)
            loss_rows.append(
                {
                    "line_index": run_start + i,
                    "timestamp": TS.match(line).group(1) if TS.match(line) else "",
                    "epoch": int(lm.group(1)),
                    "step_in_epoch": int(lm.group(2)),
                    "steps_per_epoch": int(lm.group(3)),
                    "global_step": int(lm.group(4)),
                    "loss": None if loss_val == "nan" else float(loss_val),
                    "loss_is_nan": loss_val == "nan",
                }
            )
        cm = CHECKPOINT.search(line)
        if cm:
            checkpoints.append(
                {
                    "timestamp": TS.match(line).group(1) if TS.match(line) else "",
                    "path": cm.group(1),
                    "step": int(cm.group(2)),
                    "speaker": cm.group(3),
                }
            )

    if not loss_rows:
        log("WARNING: no TRAIN loss lines in latest run session")
        return 1

    steps_per_epoch = loss_rows[0]["steps_per_epoch"]
    timing_full = _timing_from_loss_rows(loss_rows, steps_per_epoch)

    timing_through_ckpt = None
    if args.through_checkpoint_step is not None:
        ckpt_rows = [r for r in loss_rows if r["step_in_epoch"] <= args.through_checkpoint_step]
        if ckpt_rows:
            # include last point before/at checkpoint window
            timing_through_ckpt = _timing_from_loss_rows(ckpt_rows, steps_per_epoch)
            timing_through_ckpt["through_checkpoint_step"] = args.through_checkpoint_step

    dataset_stats = {}
    if stats_path.is_file():
        with open(stats_path, encoding="utf-8") as f:
            dataset_stats = json.load(f)

    infer_section = None
    if infer_meta.is_file():
        with open(infer_meta, encoding="utf-8") as f:
            infer_section = json.load(f)

    nan_count = sum(1 for r in loss_rows if r["loss_is_nan"])

    report = {
        "experiment_dir": str(exp_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_session": {
            "train_start_line_1based": run_start + 1,
            "steps_per_epoch": steps_per_epoch,
            "progress_fraction": round(loss_rows[-1]["step_in_epoch"] / steps_per_epoch, 4),
        },
        "dataset": dataset_stats,
        "train_meta": train_meta,
        "hyperparameters": hparams,
        "timing": {
            **timing_full,
            "note": "Tempos derivados de timestamps entre linhas TRAIN (log_every); cada ponto cobre N steps do DataLoader.",
        },
        "timing_through_checkpoint": timing_through_ckpt,
        "checkpoints_saved": checkpoints,
        "loss_summary": {
            "first_loss": loss_rows[0]["loss"],
            "last_loss": loss_rows[-1]["loss"],
            "nan_logged_points": nan_count,
        },
        "inference": infer_section,
    }

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md = []
    md.append("# Relatório do experimento — pb_001\n")
    md.append(f"*Gerado em:* {report['generated_at_utc']}\n")

    md.append("## 1. Objetivo\n")
    md.append(
        "Fine-tune do **Qwen3-TTS-12Hz-1.7B-Base** para sotaque/voz **pb_sotaque** "
        "(dataset `filtered_char`, ref `segment_0.wav`).\n"
    )

    md.append("## 2. Dataset e pré-processamento\n")
    if dataset_stats:
        md.append(f"- Amostras no treino (com codes): **{dataset_stats.get('num_samples', '—')}**")
        md.append(f"- Ref de áudio: `{dataset_stats.get('ref_audio', '—')}`")
        dur = dataset_stats.get("duration_seconds") or {}
        if dur:
            md.append(
                f"- Duração total do áudio (stats): **{dur.get('total', 0):.0f} s** "
                f"(média **{dur.get('mean', 0):.2f} s**/amostra)"
            )
    md.append("")

    md.append("## 3. Hiperparâmetros de treino\n")
    md.append("| Parâmetro | Valor |")
    md.append("|-----------|-------|")
    hp = report["hyperparameters"]
    rows = [
        ("Modelo inicial", train_meta.get("init_model_path", "—")),
        ("Speaker", hp.get("speaker_name", "—")),
        ("Épocas configuradas", hp.get("num_epochs", "—")),
        ("Batch size (por GPU)", hp.get("batch_size", "—")),
        ("Gradient accumulation", hp.get("grad_accum", "—")),
        ("Batch efetivo", hp.get("effective_batch_size", "—")),
        ("Learning rate", hp.get("learning_rate", hp.get("lr", "—"))),
        ("Precision", hp.get("precision", "—")),
        ("Attention", hp.get("attn_implementation", hp.get("attn_impl", "—"))),
        ("DataLoader workers", hp.get("num_workers", "—")),
        ("Log a cada N steps", hp.get("log_every", "—")),
        ("Checkpoint a cada N steps", hp.get("save_every_steps", "—")),
        ("Checkpoints mantidos (top-k)", hp.get("save_top_k", "—")),
        ("Steps por época", steps_per_epoch),
        ("Amostras", train_meta.get("num_samples", "—")),
    ]
    for k, v in rows:
        md.append(f"| {k} | {v} |")
    md.append("")

    md.append("## 4. Tempo de execução\n")
    tm = report["timing"]
    rs = report["run_session"]

    def _append_timing_block(title: str, block: dict) -> None:
        md.append(f"### {title}\n")
        md.append(f"- **Início (1º log):** {block.get('first_timestamp', '—')}")
        md.append(f"- **Fim (último log na janela):** {block.get('last_timestamp', '—')}")
        if block.get("last_step_in_epoch"):
            md.append(
                f"- **Último step na janela:** **{block['last_step_in_epoch']}** / **{steps_per_epoch}**"
            )
        md.append(
            f"- **Tempo total (parede):** **{block.get('wall_clock_total_human', '—')}** "
            f"({block.get('wall_clock_total_seconds', 0):.0f} s)"
        )
        if block.get("seconds_per_step_mean"):
            md.append(
                f"- **Tempo médio por step:** ~**{block['seconds_per_step_mean']:.1f} s** "
                f"(mediana ~{block['seconds_per_step_median']:.1f} s)"
            )
        if block.get("estimated_full_epoch_human"):
            md.append(f"- **Estimativa 1 época completa:** ~**{block['estimated_full_epoch_human']}**")
        md.append("")

    _append_timing_block("4.1 Até o último log (run em andamento ou completo)", tm)
    md.append(
        f"- **Progresso atual:** **{loss_rows[-1]['step_in_epoch']}** / **{steps_per_epoch}** "
        f"({100 * rs['progress_fraction']:.1f}% da época)"
    )
    tck = report.get("timing_through_checkpoint")
    if tck:
        _append_timing_block(f"4.2 Até o checkpoint step {tck.get('through_checkpoint_step', 15000)}", tck)
    md.append(f"*{tm.get('note', '')}*\n")

    md.append("## 5. Checkpoints gravados\n")
    if checkpoints:
        md.append("| Step | Timestamp (UTC) | Speaker |")
        md.append("|------|-----------------|---------|")
        for c in checkpoints:
            md.append(f"| {c['step']} | {c['timestamp']} | {c['speaker']} |")
    else:
        md.append("_Nenhum checkpoint encontrado no log desta sessão._")
    md.append("")

    md.append("## 6. Loss (resumo)\n")
    ls = report["loss_summary"]
    md.append(f"- Primeira loss logada: **{ls['first_loss']}**")
    md.append(f"- Última loss logada: **{ls['last_loss']}**")
    if ls["nan_logged_points"]:
        md.append(f"- Pontos com **loss=nan** no log: **{ls['nan_logged_points']}**")
    md.append("- Gráficos: `artifacts/train_loss.png`, `artifacts/train_loss_smoothed.png`")
    md.append("- CSV: `artifacts/train_metrics.csv`")
    md.append("")

    md.append("## 7. Inferência (outputs)\n")
    if infer_section:
        md.append(f"- Speaker: **{infer_section.get('speaker')}**")
        md.append(f"- Idioma: **{infer_section.get('language')}**")
        md.append("- Arquivos: `outputs/step_<N>_frase<M>.wav` (ver `outputs/manifest.csv`)")
        for ck in infer_section.get("checkpoints", []):
            md.append(f"  - step **{ck['step']}**: {', '.join(ck.get('outputs', []))}")
    else:
        md.append("_Sem `outputs/infer_run.json` — rodar infer_checkpoints_by_phrase.py._")
    md.append("")

    md.append("## 8. Questões / limitações para discussão no relatório\n")
    md.append(
        "- Treino **recomeça do modelo base** em `RESUME_EXPERIMENT=1` (não restaura pesos no meio da época)."
    )
    md.append(
        "- Inferência usa `generate_custom_voice(speaker=pb_sotaque)` (slot 3000); "
        "treino injeta embedding dinâmico de `ref_audio` — caminhos diferentes."
    )
    md.append(
        "- Sotaque pode ser sutil vs. baseline PT do Qwen; comparar `outputs/` com áudio base."
    )
    if nan_count:
        md.append(
            "- Apareceram **NaN** na loss após ~step 17150 — investigar estabilidade / LR / mixed precision."
        )
    md.append("")

    out_md.write_text("\n".join(md), encoding="utf-8")
    log(f"wrote {out_md}")
    log(f"wrote {out_json}")
    phase("REPORT: done")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("build_experiment_report")
    raise SystemExit(main_guard(main, "build_experiment_report"))
