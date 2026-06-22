#!/usr/bin/env python3
"""
Extrai métricas do Lightning/TensorBoard, agrega todas as pasta version_*,
exporta CSVs separados (perda/tempo por step e por época sintética)
e PNGs em subpastas plots/ e metrics/.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from tensorboard.backend.event_processing import event_accumulator


def version_sort_key(path: Path) -> int:
    m = re.search(r"version_(\d+)$", path.name)
    return int(m.group(1)) if m else -1


def discover_log_dirs(run_root: Path) -> list[Path]:
    tb = run_root / "tensorboard"
    if tb.is_dir():
        versions = sorted([p for p in tb.iterdir() if p.is_dir() and p.name.startswith("version_")], key=version_sort_key)
        if versions:
            return versions
    # fallback: pastas que contêm tfevents
    parents = sorted({p.parent for p in run_root.rglob("events.out.tfevents.*")})
    return sorted(parents, key=lambda x: str(x))


def load_merged_scalar_points(run_root: Path) -> dict[str, list[tuple[int, float, float]]]:
    """Por tag: lista (step, value, wall_time), deduplica step mantendo entrada com wall_time mais recente."""
    raw: dict[str, list[tuple[int, float, float]]] = defaultdict(list)

    log_dirs = discover_log_dirs(run_root)
    print(f"[synthesize_artifacts] TensorBoard: {len(log_dirs)} pasta(s) de eventos sob {run_root}", flush=True)
    for li, log_dir in enumerate(log_dirs, start=1):
        print(f"[synthesize_artifacts] a carregar scalars ({li}/{len(log_dirs)}): {log_dir}", flush=True)
        ea = event_accumulator.EventAccumulator(str(log_dir), size_guidance={event_accumulator.SCALARS: 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            for s in ea.Scalars(tag):
                raw[tag].append((int(round(s.step)), float(s.value), float(s.wall_time)))

    merged: dict[str, list[tuple[int, float, float]]] = {}
    for tag, pts in raw.items():
        best: dict[int, tuple[float, float]] = {}
        for st, val, wt in pts:
            if st not in best or wt >= best[st][1]:
                best[st] = (val, wt)
        merged[tag] = [(s, best[s][0], best[s][1]) for s in sorted(best)]
    return merged


def pick_tag(candidates: Iterable[str], available: set[str]) -> str | None:
    for c in candidates:
        if c in available:
            return c
    for a in sorted(available):
        for needle in ("loss", "Loss"):
            if needle in a and "learning" not in a.lower():
                return a
    return None


def mean(xs: list[float]) -> float | None:
    if not xs:
        return None
    return sum(xs) / len(xs)


def bin_by_epoch(steps_vals: list[tuple[int, float]], steps_per_epoch: int) -> list[tuple[int, float, int]]:
    """→ (época 1‑based, loss_médio, pontos_agrupados)."""
    if steps_per_epoch <= 0 or not steps_vals:
        return []
    buckets: dict[int, list[float]] = {}
    for st, v in steps_vals:
        ep = max(0, (st - 1) // steps_per_epoch) if st > 0 else 0
        buckets.setdefault(ep, []).append(v)
    out = []
    for ep in sorted(buckets):
        vals = buckets[ep]
        out.append((ep + 1, sum(vals) / len(vals), len(vals)))
    return out


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def deltas_between_steps(points: list[tuple[int, float, float]]) -> list[list]:
    rows = []
    prev = points[0]
    for idx, cur in enumerate(points[1:], start=1):
        ds = cur[2] - prev[2]
        if ds > 0:
            rows.append([idx, prev[0], cur[0], f"{ds:.6f}"])
        prev = cur
    return rows


def try_plot(series_step: dict[str, list[tuple[int, float]]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    for key, pts in series_step.items():
        if not pts:
            continue
        steps, vals = zip(*sorted(pts, key=lambda z: z[0]))
        plt.figure(figsize=(10, 4))
        plt.plot(steps, vals, linewidth=1)
        plt.xlabel("step (global)")
        plt.ylabel(key)
        plt.title(f"{key} por step")
        plt.tight_layout()
        fname = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key) + "_by_step.png"
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()


def plot_epoch_rows(rows: list[tuple], ylabel: str, title: str, out_path: Path) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.plot(eps, vals, marker="o", linewidth=1)
    plt.xlabel("época (sintética)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    args = p.parse_args()

    print(
        f"[synthesize_artifacts] início | run_root={args.run_root} | steps_per_epoch={args.steps_per_epoch}",
        flush=True,
    )
    merged = load_merged_scalar_points(args.run_root)
    all_tags = set(merged)
    if not merged:
        raise SystemExit(f"Nenhum scalar TensorBoard em {args.run_root} (pastas esperadas …/tensorboard/version_*)")

    print(
        f"[synthesize_artifacts] scalars agregados: {len(all_tags)} tags únicas; a exportar CSV/PNG…",
        flush=True,
    )

    train_tag = pick_tag(
        ["train/loss", "train/loss_step", "loss/train", "train_loss", "train/loss_epoch"],
        all_tags,
    )
    eval_tag = pick_tag(
        ["val/loss", "val/loss_epoch", "eval/loss", "eval_loss", "val_loss"],
        all_tags,
    )

    metrics = args.out_dir / "metrics"
    plots = args.out_dir / "plots"

    series_step_plot: dict[str, list[tuple[int, float]]] = {}

    train_points = merged.get(train_tag or "", [])
    eval_points = merged.get(eval_tag or "", [])
    train_points_sorted = sorted(train_points, key=lambda z: z[0])
    eval_points_sorted = sorted(eval_points, key=lambda z: z[0])

    if train_tag and train_points_sorted:
        write_csv(
            metrics / "train_loss_by_step.csv",
            ["global_step", "loss", "wall_time_unix"],
            [[s, f"{v:.8f}", f"{wt:.6f}"] for s, v, wt in train_points_sorted],
        )
        series_step_plot[train_tag] = [(s, v) for s, v, _ in train_points_sorted]

        drows = deltas_between_steps(train_points_sorted)
        write_csv(metrics / "training_wall_time_between_logged_steps.csv", ["pair_index", "step_from", "step_to", "delta_seconds"], drows)
        deltas = []
        for r in drows:
            deltas.append(float(r[3]))
        step_dt_stats = {
            "seconds_between_train_log_events_mean": mean(deltas),
            "seconds_between_train_log_events_n": len(deltas),
            "note": "Intervalo entre eventos de log de treino (depende de log_every_n_steps).",
        }
    else:
        step_dt_stats = {"note": "Sem série de treino detectada."}

    if eval_tag and eval_points_sorted:
        write_csv(
            metrics / "eval_loss_by_step.csv",
            ["global_step", "eval_loss", "wall_time_unix"],
            [[s, f"{v:.8f}", f"{wt:.6f}"] for s, v, wt in eval_points_sorted],
        )
        series_step_plot[eval_tag] = [(s, v) for s, v, _ in eval_points_sorted]

    epoch_train_rows: list[tuple] = []
    epoch_eval_rows: list[tuple] = []
    epoch_time_rows: list[list] = []

    if args.steps_per_epoch > 0 and train_points_sorted:
        btr = bin_by_epoch([(s, v) for s, v, _ in train_points_sorted], args.steps_per_epoch)
        epoch_train_rows = [(e, v, c) for e, v, c in btr]
        write_csv(
            metrics / "train_loss_synthetic_epoch.csv",
            ["synthetic_epoch", "mean_train_loss", "num_points_in_epoch"],
            [[e, f"{v:.8f}", c] for e, v, c in epoch_train_rows],
        )
        plot_epoch_rows(
            [(e, v) for e, v, _ in epoch_train_rows],
            train_tag or "train_loss",
            "Perda média de treino por época sintética",
            plots / "train_loss_mean_by_epoch.png",
        )

    if args.steps_per_epoch > 0 and eval_points_sorted:
        ber = bin_by_epoch([(s, v) for s, v, _ in eval_points_sorted], args.steps_per_epoch)
        epoch_eval_rows = [(e, v, c) for e, v, c in ber]
        if epoch_eval_rows:
            write_csv(
                metrics / "eval_loss_synthetic_epoch.csv",
                ["synthetic_epoch", "mean_eval_loss", "num_points_in_epoch"],
                [[e, f"{v:.8f}", c] for e, v, c in epoch_eval_rows],
            )
            plot_epoch_rows(
                [(e, v) for e, v, _ in epoch_eval_rows],
                eval_tag or "eval_loss",
                "eval_loss médio por época sintética",
                plots / "eval_loss_mean_by_epoch.png",
            )

        # tempo de treino estimado por época sintética (somatório dos deltas entre logs entre steps dessa época)
        ep_to_dts: dict[int, list[float]] = {}
        for prev, cur in zip(train_points_sorted, train_points_sorted[1:]):
            st_prev, _, wt_prev = prev
            st_cur, _, wt_cur = cur
            ds = wt_cur - wt_prev
            if ds <= 0:
                continue
            ep = max(0, (st_cur - 1) // args.steps_per_epoch) if st_cur > 0 else 0
            ep_to_dts.setdefault(ep, []).append(ds)
        for ep, dts in sorted(ep_to_dts.items()):
            epoch_time_rows.append([ep + 1, f"{sum(dts):.3f}", len(dts)])
        if epoch_time_rows:
            write_csv(
                metrics / "estimated_train_wall_seconds_per_synthetic_epoch.csv",
                ["synthetic_epoch", "seconds_sum_between_logged_steps", "num_intervals_summed"],
                epoch_time_rows,
            )
            plot_epoch_rows(
                [(int(r[0]), float(r[1])) for r in epoch_time_rows],
                "soma segundos (aprox.)",
                "Tempo entre logs de treino somado por época sintética",
                plots / "estimated_train_seconds_by_epoch.png",
            )

    twall = []
    total_wall_note = {}
    if len(train_points_sorted) >= 2:
        wt0 = train_points_sorted[0][2]
        wt1 = train_points_sorted[-1][2]
        twall = wt1 - wt0
        total_wall_note = {
            "approx_wall_span_train_logs_seconds": round(twall, 2),
            "approx_wall_span_train_logs_hours": round(twall / 3600, 4),
            "train_log_steps_range": [train_points_sorted[0][0], train_points_sorted[-1][0]],
        }

    epoch_time_mean_from_rows = (
        mean([float(r[1]) for r in epoch_time_rows]) if epoch_time_rows else None
    )

    timing = {
        **step_dt_stats,
        **total_wall_note,
        "seconds_per_epoch_mean_from_sums": epoch_time_mean_from_rows,
        "synthetic_epochs_count": len(epoch_time_rows),
        "train_scalar_tag": train_tag,
        "eval_scalar_tag": eval_tag,
        "steps_per_epoch_synthetic_definition": args.steps_per_epoch or None,
        "tensorboard_tags_found": sorted(all_tags),
    }
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "timing_summary.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try_plot(series_step_plot, plots)

    # Compatível com artefatos antigos na raíz de artifacts
    (args.out_dir / "timing_and_tags.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[synthesize_artifacts] concluído → {args.out_dir}/metrics e …/plots", flush=True)


if __name__ == "__main__":
    main()
