#!/usr/bin/env python3
"""Evaluation plots from synthesized WAVs (per checkpoint / per frase)."""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from logutil import log, phase

WAV_RE = re.compile(r"^step_(\d+)_frase(\d+)\.wav$", re.I)


def _load_wavs(out_dir: str) -> dict[int, dict[int, tuple[np.ndarray, int, str]]]:
    """step -> frase -> (audio, sr, path)."""
    data: dict[int, dict[int, tuple[np.ndarray, int, str]]] = defaultdict(dict)
    for name in sorted(os.listdir(out_dir)):
        m = WAV_RE.match(name)
        if not m:
            continue
        step, frase = int(m.group(1)), int(m.group(2))
        path = os.path.join(out_dir, name)
        audio, sr = sf.read(path, always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        data[step][frase] = (audio.astype(np.float32), sr, path)
    return dict(data)


def _metrics(audio: np.ndarray, sr: int) -> dict:
    dur = len(audio) / sr
    rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
    peak = float(np.max(np.abs(audio)))
    return {"duration_s": dur, "sample_rate": sr, "rms": rms, "peak": peak}


def _plot_waveforms_by_frase(
    data: dict[int, dict[int, tuple[np.ndarray, int, str]]],
    steps: list[int],
    out_path: str,
) -> None:
    frases = sorted({f for d in data.values() for f in d})
    nrows, ncols = len(frases), len(steps)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.2 * nrows), squeeze=False)
    fig.suptitle("Eval: waveform por frase (linhas) e checkpoint (colunas)", fontsize=12)

    for ri, frase in enumerate(frases):
        for ci, step in enumerate(steps):
            ax = axes[ri][ci]
            if frase not in data.get(step, {}):
                ax.set_visible(False)
                continue
            audio, sr, _ = data[step][frase]
            t = np.arange(len(audio)) / sr
            ax.plot(t, audio, linewidth=0.5, color="C0")
            ax.set_xlim(0, t[-1] if len(t) else 1)
            ax.set_ylim(-1.05, 1.05)
            if ri == 0:
                ax.set_title(f"step {step}")
            if ci == 0:
                ax.set_ylabel(f"frase {frase}")
            if ri == nrows - 1:
                ax.set_xlabel("tempo (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_spectrogram_grid(
    data: dict[int, dict[int, tuple[np.ndarray, int, str]]],
    steps: list[int],
    out_path: str,
) -> None:
    frases = sorted({f for d in data.values() for f in d})
    nrows, ncols = len(frases), len(steps)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 2.8 * nrows), squeeze=False)
    fig.suptitle("Eval: espectrograma (frase x checkpoint)", fontsize=12)

    for ri, frase in enumerate(frases):
        for ci, step in enumerate(steps):
            ax = axes[ri][ci]
            if frase not in data.get(step, {}):
                ax.set_visible(False)
                continue
            audio, sr, _ = data[step][frase]
            ax.specgram(audio, NFFT=512, Fs=sr, noverlap=256, cmap="magma")
            if ri == 0:
                ax.set_title(f"step {step}")
            if ci == 0:
                ax.set_ylabel(f"frase {frase}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_checkpoint(
    data: dict[int, dict[int, tuple[np.ndarray, int, str]]],
    step: int,
    art_dir: str,
) -> None:
    frases = sorted(data[step].keys())
    fig, axes = plt.subplots(len(frases), 2, figsize=(12, 2.2 * len(frases)), squeeze=False)
    fig.suptitle(f"Eval checkpoint step {step}", fontsize=12)

    for i, frase in enumerate(frases):
        audio, sr, path = data[step][frase]
        t = np.arange(len(audio)) / sr
        ax_w = axes[i][0]
        ax_w.plot(t, audio, linewidth=0.55)
        ax_w.set_ylabel(f"frase {frase}")
        ax_w.set_xlabel("s")
        ax_w.set_ylim(-1.05, 1.05)

        ax_s = axes[i][1]
        ax_s.specgram(audio, NFFT=512, Fs=sr, noverlap=256, cmap="magma")
        m = _metrics(audio, sr)
        ax_w.set_title(f"dur={m['duration_s']:.2f}s rms={m['rms']:.3f}", fontsize=9)

    fig.tight_layout()
    out = os.path.join(art_dir, f"eval_checkpoint_step_{step}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def _plot_duration_bars(rows: list[dict], out_path: str) -> None:
    steps = sorted({r["step"] for r in rows})
    frases = sorted({r["frase"] for r in rows})
    x = np.arange(len(frases))
    width = 0.8 / max(len(steps), 1)

    fig, ax = plt.subplots(figsize=(10, 4))
    for i, step in enumerate(steps):
        ys = []
        for frase in frases:
            match = [r for r in rows if r["step"] == step and r["frase"] == frase]
            ys.append(match[0]["duration_s"] if match else 0)
        ax.bar(x + i * width, ys, width=width, label=f"step {step}")

    ax.set_xticks(x + width * (len(steps) - 1) / 2)
    ax.set_xticklabels([f"frase {f}" for f in frases])
    ax.set_ylabel("duracao (s)")
    ax.set_title("Eval: duracao da sintese por frase e checkpoint")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", required=True)
    ap.add_argument("--artifacts_dir", required=True)
    ap.add_argument(
        "--baseline_wav",
        default="",
        help="Optional baseline WAV for frase1 comparison (e.g. output/pre_finetune_baseline_case_01.wav)",
    )
    args = ap.parse_args()

    phase("EVAL_PLOTS: outputs WAVs")
    os.makedirs(args.artifacts_dir, exist_ok=True)

    data = _load_wavs(args.outputs_dir)
    if not data:
        log(f"ERROR: no step_*_frase*.wav in {args.outputs_dir}")
        return 1

    steps = sorted(data.keys())
    log(f"checkpoints: {steps}, frases: 1..{max(max(d.keys()) for d in data.values())}")

    rows: list[dict] = []
    for step in steps:
        for frase, (audio, sr, path) in sorted(data[step].items()):
            m = _metrics(audio, sr)
            rows.append(
                {
                    "step": step,
                    "frase": frase,
                    "file": os.path.basename(path),
                    **m,
                }
            )

    csv_path = os.path.join(args.artifacts_dir, "eval_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {csv_path}")

    _plot_waveforms_by_frase(
        data, steps, os.path.join(args.artifacts_dir, "eval_waveforms_by_frase.png")
    )
    _plot_spectrogram_grid(
        data, steps, os.path.join(args.artifacts_dir, "eval_spectrograms_by_frase.png")
    )
    _plot_duration_bars(rows, os.path.join(args.artifacts_dir, "eval_duration_by_checkpoint.png"))

    for step in steps:
        _plot_per_checkpoint(data, step, args.artifacts_dir)

    if args.baseline_wav and os.path.isfile(args.baseline_wav):
        audio, sr = sf.read(args.baseline_wav, always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        fig, axes = plt.subplots(1, len(steps) + 1, figsize=(4 * (len(steps) + 1), 3))
        axes[0].plot(np.arange(len(audio)) / sr, audio, linewidth=0.55)
        axes[0].set_title("baseline frase1")
        for i, step in enumerate(steps, start=1):
            if 1 in data[step]:
                a, s, _ = data[step][1]
                axes[i].plot(np.arange(len(a)) / s, a, linewidth=0.55)
            axes[i].set_title(f"step {step} frase1")
        fig.suptitle("Eval: frase 1 — baseline vs checkpoints")
        fig.tight_layout()
        p = os.path.join(args.artifacts_dir, "eval_frase1_baseline_vs_checkpoints.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        log(f"wrote {p}")

    log(
        "wrote eval_waveforms_by_frase.png, eval_spectrograms_by_frase.png, "
        "eval_duration_by_checkpoint.png, eval_checkpoint_step_<N>.png"
    )
    phase("EVAL_PLOTS: done")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("plot_eval_outputs")
    raise SystemExit(main_guard(main, "plot_eval_outputs"))
