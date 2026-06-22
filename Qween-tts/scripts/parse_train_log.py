import argparse
import csv
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt

from logutil import log, phase


TS_PREFIX = re.compile(r"^\[([\d]{4}-[\d]{2}-[\d]{2}T[\d:.]+Z)\]\s+")
LOSS_RE = re.compile(
    r"TRAIN: epoch\s+(\d+)\s+step\s+(\d+)/(\d+)\s+global_step≈(\d+)\s+loss=([0-9.]+|nan)"
)
CKPT_RE = re.compile(r"CHECKPOINT: wrote (.+?) \(model\.safetensors")
CKPT_STEP_RE = re.compile(r"checkpoint-step-(\d+)")
# Backward-compatible: older log lines from finetune runs
LOSS_RE_LEGACY = re.compile(r"Epoch\s+(\d+)\s+\|\s+Step\s+(\d+)\s+\|\s+Loss:\s+([0-9.]+)")


def _find_latest_run_start(lines: list[str]) -> int:
    last = 0
    for i, line in enumerate(lines):
        if "TRAIN: start" in line and "init_local=" in line:
            last = i
    return last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    phase("ARTIFACTS: parse train.log -> CSV + plot")
    log(f"reading {args.log_file}")

    os.makedirs(args.out_dir, exist_ok=True)

    lines = open(args.log_file, "r", encoding="utf-8", errors="ignore").read().splitlines()
    run_start = _find_latest_run_start(lines) if any("init_local=" in ln for ln in lines) else 0
    parse_lines = lines[run_start:] if run_start else lines

    rows = []
    ckpt_rows = []
    for line in parse_lines:
        if line.startswith("#"):
            continue
        ts_m = TS_PREFIX.match(line)
        ts = ts_m.group(1) if ts_m else ""
        m = LOSS_RE.search(line)
        if m:
            lv = m.group(5)
            if lv == "nan":
                continue
            rows.append(
                {
                    "timestamp": ts,
                    "epoch": int(m.group(1)),
                    "step_in_epoch": int(m.group(2)),
                    "steps_per_epoch": int(m.group(3)),
                    "global_step": int(m.group(4)),
                    "loss": float(lv),
                }
            )
            continue
        ck = CKPT_RE.search(line)
        if ck and ts:
            ckpt_rows.append({"timestamp": ts, "checkpoint_path": ck.group(1).strip()})
            continue
        m2 = LOSS_RE_LEGACY.search(line)
        if m2:
            rows.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "epoch": int(m2.group(1)),
                    "step_in_epoch": int(m2.group(2)),
                    "steps_per_epoch": "",
                    "global_step": "",
                    "loss": float(m2.group(3)),
                }
            )

    csv_path = os.path.join(args.out_dir, "train_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["timestamp", "epoch", "step_in_epoch", "steps_per_epoch", "global_step", "loss"],
        )
        w.writeheader()
        w.writerows(rows)

    if ckpt_rows:
        ckpt_csv = os.path.join(args.out_dir, "checkpoints.csv")
        with open(ckpt_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["timestamp", "checkpoint_path"])
            w.writeheader()
            w.writerows(ckpt_rows)
        log(f"wrote {ckpt_csv} ({len(ckpt_rows)} saves)")

    if rows:
        xs = [int(r["step_in_epoch"]) for r in rows]
        ys = [float(r["loss"]) for r in rows]

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(xs, ys, linewidth=0.8, alpha=0.9, color="C0", label="Perda")
        for c in ckpt_rows:
            name = os.path.basename(c["checkpoint_path"])
            m_ck = CKPT_STEP_RE.search(name)
            if m_ck:
                ax.axvline(int(m_ck.group(1)), color="gray", linestyle="--", alpha=0.45, linewidth=1)
        ax.set_title("Perda no treinamento")
        ax.set_xlabel("Step")
        ax.set_ylabel("Perda")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig_path = os.path.join(args.out_dir, "train_loss.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        log(f"wrote plot {fig_path}")

        # Smoothed view (rolling mean) for readability on long runs
        if len(ys) >= 20:
            window = min(50, max(10, len(ys) // 100))
            smooth = []
            for i in range(len(ys)):
                lo = max(0, i - window // 2)
                hi = min(len(ys), i + window // 2 + 1)
                smooth.append(sum(ys[lo:hi]) / (hi - lo))
            fig2, ax2 = plt.subplots(figsize=(12, 4.5))
            ax2.plot(xs, smooth, color="C1", linewidth=1.2, label=f"média móvel (janela≈{window})")
            ax2.set_title("Perda no treinamento (suavizada)")
            ax2.set_xlabel("Step")
            ax2.set_ylabel("Perda")
            ax2.grid(True, alpha=0.25)
            ax2.legend(loc="upper right")
            fig2.tight_layout()
            smooth_path = os.path.join(args.out_dir, "train_loss_smoothed.png")
            fig2.savefig(smooth_path, dpi=150)
            plt.close(fig2)
            log(f"wrote plot {smooth_path}")

    if not rows:
        log("WARNING: no TRAIN loss lines matched in log (check format or empty train stage)")
    else:
        log(f"wrote {csv_path} ({len(rows)} points) + train_loss.png")
    phase("ARTIFACTS: metrics export finished")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("parse_train_log")
    raise SystemExit(main_guard(main, "parse_train_log"))

