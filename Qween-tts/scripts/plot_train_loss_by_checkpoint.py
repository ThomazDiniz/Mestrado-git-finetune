#!/usr/bin/env python3
"""Training loss curves truncated at each saved checkpoint step."""

from __future__ import annotations

import argparse
import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np

from logutil import log, phase

LOSS_RE = re.compile(
    r"TRAIN: epoch\s+(\d+)\s+step\s+(\d+)/(\d+)\s+global_step≈(\d+)\s+loss=([0-9.]+|nan)"
)
CKPT_RE = re.compile(r"CHECKPOINT: wrote .+/checkpoint-step-(\d+)")


def _find_latest_run_start(lines: list[str]) -> int:
    last = 0
    for i, line in enumerate(lines):
        if "TRAIN: start" in line and "init_local=" in line:
            last = i
    return last


def _load_loss_from_log(log_path: str) -> tuple[list[dict], list[int]]:
    text = open(log_path, encoding="utf-8", errors="ignore").read().splitlines()
    start = _find_latest_run_start(text)
    rows: list[dict] = []
    ckpt_steps: list[int] = []
    for line in text[start:]:
        m = LOSS_RE.search(line)
        if m:
            lv = m.group(5)
            if lv == "nan":
                continue
            rows.append(
                {
                    "epoch": int(m.group(1)),
                    "step_in_epoch": int(m.group(2)),
                    "global_step": int(m.group(4)),
                    "loss": float(lv),
                }
            )
        cm = CKPT_RE.search(line)
        if cm:
            ckpt_steps.append(int(cm.group(1)))
    return rows, sorted(set(ckpt_steps))


def _load_loss_from_csv(csv_path: str) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("loss") in ("", "nan", None):
                continue
            rows.append(
                {
                    "epoch": int(r["epoch"]),
                    "step_in_epoch": int(r["step_in_epoch"]),
                    "global_step": int(r["global_step"]),
                    "loss": float(r["loss"]),
                }
            )
    return rows


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if len(y) < window:
        return y.copy()
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def _plot_loss_subset(
    rows: list[dict],
    through_step: int,
    ckpt_steps: list[int],
    out_path: str,
    smooth_window: int,
) -> None:
    sub = [r for r in rows if r["step_in_epoch"] <= through_step]
    if len(sub) < 2:
        log(f"SKIP plot: too few points for step<={through_step}")
        return

    xs = np.array([r["step_in_epoch"] for r in sub], dtype=float)
    ys = np.array([r["loss"] for r in sub], dtype=float)
    ys_s = _smooth(ys, smooth_window)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(xs, ys, linewidth=0.7, alpha=0.45, color="C0", label="loss (log)")
    ax.plot(xs, ys_s, linewidth=1.4, color="C1", label=f"media movel (janela~{smooth_window})")

    for ck in ckpt_steps:
        if ck <= through_step:
            ax.axvline(ck, color="green", linestyle="--", alpha=0.55, linewidth=1)
            ax.text(ck, ax.get_ylim()[1] * 0.98, f"ckpt {ck}", rotation=90, va="top", fontsize=8)

    ax.set_title(f"Loss de treino ate checkpoint step {through_step}")
    ax.set_xlabel("step na epoca (dataloader)")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log(f"wrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file", default="", help="train.log (latest run with init_local)")
    ap.add_argument("--metrics_csv", default="", help="optional CSV instead of log")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--checkpoint_steps",
        default="5000,10000,15000",
        help="Comma-separated checkpoint steps to plot (default: from log or this list)",
    )
    ap.add_argument("--smooth_window", type=int, default=50)
    args = ap.parse_args()

    phase("LOSS_PLOTS: curva de perda por checkpoint")
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt_steps: list[int] = []
    if args.metrics_csv and os.path.isfile(args.metrics_csv):
        rows = _load_loss_from_csv(args.metrics_csv)
        ckpt_steps = [int(x) for x in args.checkpoint_steps.split(",") if x.strip()]
        log(f"loaded {len(rows)} points from {args.metrics_csv}")
    elif args.log_file and os.path.isfile(args.log_file):
        rows, ckpt_steps = _load_loss_from_log(args.log_file)
        if not ckpt_steps:
            ckpt_steps = [int(x) for x in args.checkpoint_steps.split(",") if x.strip()]
        log(f"loaded {len(rows)} points from latest run in {args.log_file}")
    else:
        log("ERROR: provide --log_file or --metrics_csv")
        return 1

    if not rows:
        log("ERROR: no loss points")
        return 1

    # Combined overview
    xs = np.array([r["step_in_epoch"] for r in rows], dtype=float)
    ys = np.array([r["loss"] for r in rows], dtype=float)
    ys_s = _smooth(ys, args.smooth_window)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(xs, ys, linewidth=0.6, alpha=0.4, color="C0", label="loss")
    ax.plot(xs, ys_s, linewidth=1.5, color="C1", label="media movel")
    for ck in ckpt_steps:
        if ck <= xs.max():
            ax.axvline(ck, color="green", linestyle="--", alpha=0.6, linewidth=1.2)
            ax.text(ck, ax.get_ylim()[1] * 0.97, f"{ck}", rotation=90, va="top", fontsize=8)
    ax.set_title("Loss de treino (run atual) — checkpoints marcados")
    ax.set_xlabel("step na epoca")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    overview = os.path.join(args.out_dir, "train_loss_with_checkpoints.png")
    fig.savefig(overview, dpi=150)
    plt.close(fig)
    log(f"wrote {overview}")

    for ck in ckpt_steps:
        out = os.path.join(args.out_dir, f"train_loss_through_step_{ck:06d}.png")
        _plot_loss_subset(rows, ck, ckpt_steps, out, args.smooth_window)

    phase("LOSS_PLOTS: done")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("plot_train_loss_by_checkpoint")
    raise SystemExit(main_guard(main, "plot_train_loss_by_checkpoint"))
