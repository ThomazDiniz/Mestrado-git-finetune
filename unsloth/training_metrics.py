"""
Graficos de perda (por step e por epoca) e agregacao de estatisticas de treino.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def plot_loss_by_step(loss_rows: list[dict], output_png: Path) -> None:
    """Train / eval vs global step (mesma figura, duas series)."""
    train_x, train_y = [], []
    eval_x, eval_y = [], []
    for row in loss_rows:
        step = int(row.get("step", 0))
        if row.get("loss", "") != "" and row["loss"] is not None:
            train_x.append(step)
            train_y.append(float(row["loss"]))
        ev = row.get("eval_loss", "")
        if ev != "" and ev is not None:
            eval_x.append(step)
            eval_y.append(float(ev))

    plt.figure(figsize=(11, 5))
    if train_x:
        plt.plot(train_x, train_y, label="train_loss", alpha=0.9)
    if eval_x:
        plt.plot(eval_x, eval_y, "o-", label="eval_loss", alpha=0.85)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("Loss por step")
    plt.grid(True, alpha=0.3)
    if train_x or eval_x:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def _parse_epoch_num(row: dict) -> int | None:
    ep = row.get("epoch", "")
    if ep == "" or ep is None:
        return None
    try:
        return int(round(float(ep)))
    except (TypeError, ValueError):
        return None


def plot_loss_by_epoch(loss_rows: list[dict], output_png: Path) -> None:
    """
    Media da loss de treino por epoca (pontos logados na epoca) e eval_loss por epoca.
    Eixo X = indice de epoca (inteiro).
    """
    train_by_ep: dict[int, list[float]] = defaultdict(list)
    eval_by_ep: dict[int, float] = {}
    for row in loss_rows:
        ei = _parse_epoch_num(row)
        if ei is None:
            continue
        if row.get("loss", "") != "" and row["loss"] is not None:
            train_by_ep[ei].append(float(row["loss"]))
        ev = row.get("eval_loss", "")
        if ev != "" and ev is not None:
            eval_by_ep[ei] = float(ev)

    epochs_sorted = sorted(set(train_by_ep.keys()) | set(eval_by_ep.keys()))
    if not epochs_sorted:
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, "Sem dados por epoca para plotar", ha="center", va="center")
        plt.axis("off")
        plt.savefig(output_png, dpi=150)
        plt.close()
        return

    xs_train = [e for e in epochs_sorted if e in train_by_ep]
    ys_train = [sum(train_by_ep[e]) / len(train_by_ep[e]) for e in xs_train]
    xs_eval = [e for e in epochs_sorted if e in eval_by_ep]
    ys_eval = [eval_by_ep[e] for e in xs_eval]

    plt.figure(figsize=(11, 5))
    if xs_train:
        plt.plot(xs_train, ys_train, "o-", label="train_loss (media dos logs na epoca)")
    if xs_eval:
        plt.plot(xs_eval, ys_eval, "s-", label="eval_loss")
    plt.xlabel("epoca")
    plt.ylabel("loss")
    plt.title("Loss por epoca")
    plt.grid(True, alpha=0.3)
    if xs_train or xs_eval:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.close()


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def build_training_stats(
    hyperparameters: dict[str, Any],
    *,
    loss_rows: list[dict],
    step_rows: list[dict],
    epoch_rows: list[dict],
    total_wall_time_seconds: float,
    global_steps: int,
    train_runtime_seconds: float | None = None,
    script_name: str,
) -> dict[str, Any]:
    """Monta dicionario para training_stats.json (parametros + tempos agregados)."""
    step_secs = [float(r["seconds"]) for r in step_rows if "seconds" in r]
    epoch_secs = [float(r["seconds"]) for r in epoch_rows if "seconds" in r]

    last_train: float | None = None
    last_eval: float | None = None
    for row in reversed(loss_rows):
        if last_eval is None and row.get("eval_loss", "") != "" and row["eval_loss"] is not None:
            last_eval = float(row["eval_loss"])
        if last_train is None and row.get("loss", "") != "" and row["loss"] is not None:
            last_train = float(row["loss"])
        if last_train is not None and last_eval is not None:
            break

    avg_step_from_durations = _mean(step_secs)
    avg_epoch_from_durations = _mean(epoch_secs)
    num_epochs_done = len(epoch_rows)
    sum_epoch_secs = sum(epoch_secs) if epoch_secs else None

    total_over_steps = None
    if global_steps > 0 and total_wall_time_seconds > 0:
        total_over_steps = total_wall_time_seconds / global_steps

    timing = {
        "total_experiment_wall_seconds": round(total_wall_time_seconds, 6),
        "train_runtime_seconds": round(train_runtime_seconds, 6) if train_runtime_seconds is not None else None,
        "global_optimizer_steps": int(global_steps),
        "avg_seconds_per_step_total_wall_over_steps": round(total_over_steps, 8)
        if total_over_steps is not None
        else None,
        "avg_seconds_per_step_mean_of_step_durations": round(avg_step_from_durations, 8)
        if avg_step_from_durations is not None
        else None,
        "num_epochs_recorded": num_epochs_done,
        "avg_seconds_per_epoch_mean_of_epoch_durations": round(avg_epoch_from_durations, 6)
        if avg_epoch_from_durations is not None
        else None,
        "sum_epoch_seconds": round(sum_epoch_secs, 6) if sum_epoch_secs is not None else None,
        "epoch_durations_seconds": [round(float(r["seconds"]), 6) for r in epoch_rows],
    }

    loss_summary = {
        "last_logged_train_loss": last_train,
        "last_eval_loss": last_eval,
    }

    return {
        "script": script_name,
        "hyperparameters": hyperparameters,
        "timing": timing,
        "loss_summary": loss_summary,
    }


def write_training_stats(path: Path, stats: dict[str, Any]) -> None:
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def write_training_stats_human_readable(path: Path, stats: dict[str, Any]) -> None:
    """Versao legivel para training_stats.txt."""
    lines = [
        f"script: {stats.get('script', '')}",
        "",
        "[hyperparameters]",
    ]
    for k, v in sorted(stats.get("hyperparameters", {}).items()):
        lines.append(f"  {k} = {v!r}")
    lines.extend(["", "[timing]"])
    for k, v in sorted(stats.get("timing", {}).items()):
        if k == "epoch_durations_seconds":
            lines.append(f"  {k} = {v}")
            continue
        lines.append(f"  {k} = {v!r}")
    lines.extend(["", "[loss_summary]"])
    for k, v in stats.get("loss_summary", {}).items():
        lines.append(f"  {k} = {v!r}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def namespace_to_hyperparameters(args: Any) -> dict[str, Any]:
    """Namespace argparse -> dict serializavel (Paths como str)."""
    d: dict[str, Any] = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            d[k] = str(v.resolve()) if v else str(v)
        else:
            d[k] = v
    return d
