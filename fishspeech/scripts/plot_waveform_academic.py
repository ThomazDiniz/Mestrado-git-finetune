#!/usr/bin/env python3
"""
Visualização académica da forma de onda de um sinal de fala.

Dependências:
  pip install librosa matplotlib soundfile

Uso:
  python plot_waveform_academic.py
  python plot_waveform_academic.py caminho/audio.wav
  python plot_waveform_academic.py --input outro.wav --output figura.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import librosa


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera waveform.png estilo dissertação a partir de um .wav.")
    parser.add_argument(
        "audio",
        nargs="?",
        default="fala.wav",
        help="Caminho do ficheiro de áudio (default: fala.wav).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="waveform.png",
        help="Nome do ficheiro PNG de saída (default: waveform.png).",
    )
    args = parser.parse_args()

    y, sr = librosa.load(args.audio, sr=None, mono=True)

    duration = librosa.get_duration(y=y, sr=sr)
    t = np.linspace(0.0, duration, num=len(y), endpoint=False)

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "0.25",
            "axes.labelcolor": "0.1",
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
        }
    )

    fig, ax = plt.subplots(figsize=(12, 4), dpi=120)
    # Azul escuro discreto (~#1a3366); use "black" se preferir preto estrito.
    ax.plot(t, y, color="#16243a", linewidth=0.45, linestyle="-", rasterized=True)

    ax.set_title("Forma de onda de um sinal de fala", fontweight="normal", pad=10)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")

    ax.set_xlim(0.0, duration)
    y_max = np.max(np.abs(y)) + 1e-9
    ax.set_ylim(-y_max, y_max)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(args.output, dpi=300, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.close()
    print(f"Guardado: {args.output} (fonte: {args.audio})")


if __name__ == "__main__":
    main()
