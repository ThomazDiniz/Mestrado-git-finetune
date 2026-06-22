"""Regenerate loss-by-epoch plots from existing CSVs."""

import csv
import shutil
from pathlib import Path


def _read_epoch_mean_losses(exp_dir: Path) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    with (exp_dir / "epoch_timing.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((int(row["epoch"]), float(row["mean_loss"])))
    return rows


def _read_epoch_first_losses(exp_dir: Path) -> list[tuple[int, float]]:
    step_loss: dict[int, float] = {}
    with (exp_dir / "loss_by_step.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step_loss[int(row["global_step"])] = float(row["loss"])

    epochs: list[tuple[int, float]] = []
    prev_end = 0
    with (exp_dir / "epoch_timing.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            first_step = prev_end + 1
            if first_step not in step_loss:
                raise KeyError(f"Missing loss for step {first_step} (epoch {epoch})")
            epochs.append((epoch, step_loss[first_step]))
            prev_end = int(row["global_step_end"])
    return epochs


def _save_line_plot(
    epochs_data: list[tuple[int, float]],
    out_path: Path,
    ylabel: str,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [e for e, _ in epochs_data]
    losses = [l for _, l in epochs_data]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, losses, marker="o", linewidth=1.2, color="#1f77b4")
    ax.set_xlabel("Época")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_by_epoch(ckpt_project: str) -> None:
    repo = Path(__file__).resolve().parents[1]
    ckpt_dir = repo / "ckpts" / ckpt_project
    exp_dir = ckpt_dir / "experiment_report"
    graphics_dir = ckpt_dir / "graphics"
    graphics_dir.mkdir(parents=True, exist_ok=True)

    mean_data = _read_epoch_mean_losses(exp_dir)
    first_step_data = _read_epoch_first_losses(exp_dir)

    with (exp_dir / "loss_by_epoch.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "mean_loss"])
        w.writerows(mean_data)

    with (exp_dir / "loss_by_epoch_first_step.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss"])
        w.writerows(first_step_data)

    mean_png = graphics_dir / "loss_by_epoch.png"
    first_png = graphics_dir / "loss_by_epoch_first_step.png"

    _save_line_plot(mean_data, mean_png, "Perda", "Perda de treino por época")
    _save_line_plot(
        first_step_data,
        first_png,
        "Perda",
        "Perda de treino por época (primeiro step)",
    )

    shutil.copy2(mean_png, exp_dir / "loss_by_epoch.png")
    shutil.copy2(first_png, exp_dir / "loss_by_epoch_first_step.png")

    print(f"Wrote {mean_png}")
    print(f"Wrote {first_png}")
    print(f"Epoch 1 mean loss: {mean_data[0][1]:.4f}")
    print(f"Epoch 1 first-step loss: {first_step_data[0][1]:.4f}")


if __name__ == "__main__":
    plot_loss_by_epoch("filtered_zero_experiment")
