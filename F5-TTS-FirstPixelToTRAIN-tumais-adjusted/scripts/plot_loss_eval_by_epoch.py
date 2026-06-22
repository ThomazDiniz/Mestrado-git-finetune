import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    repo_root = Path(__file__).resolve().parents[1]
    report_dir = repo_root / "ckpts" / "filtered" / "experiment_report"
    loss_epoch_csv = report_dir / "loss_by_epoch.csv"
    eval_summary_csv = report_dir / "post_eval_filtered_vs_original_summary.csv"

    # Train loss por época
    epochs = []
    mean_loss = []
    with loss_epoch_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            mean_loss.append(float(row["mean_loss"]))

    # Eval por checkpoint final de cada época (model_17642/model_35284/model_52926)
    ckpt_to_epoch = {
        "model_17642.pt": 1,
        "model_35284.pt": 2,
        "model_52926.pt": 3,
    }
    eval_epoch = {}
    with eval_summary_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row["model"]
            if model in ckpt_to_epoch:
                eval_epoch[ckpt_to_epoch[model]] = float(row["mean_corr_vs_checkpoint_original"])

    e_epochs = sorted(eval_epoch.keys())
    e_corr = [eval_epoch[e] for e in e_epochs]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(epochs, mean_loss, marker="o", linewidth=2, color="#1f77b4", label="Mean train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean train loss", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(epochs)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(e_epochs, e_corr, marker="o", linewidth=2, color="#d62728", label="Eval corr")
    ax2.set_ylabel("Eval corr", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0.0, 1.0)

    for ep, corr in zip(e_epochs, e_corr):
        ax2.annotate(f"{corr:.4f}", (ep, corr), textcoords="offset points", xytext=(4, 6), fontsize=8, color="#d62728")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.title("Loss and eval by epoch (filtered)")
    plt.tight_layout()

    out = report_dir / "loss_eval_by_epoch_overlay.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
