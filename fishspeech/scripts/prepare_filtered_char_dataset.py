#!/usr/bin/env python3
"""
Converte filtered_char (metadata.csv + wavs/) para o layout Fish Speech:
  data/<speaker_id>/<stem>.wav + <stem>.lab

Emite estatísticas de leitura / aproveitamento / descarte (JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

PROGRESS_EVERY = 5000


@dataclass
class Stats:
    lines_read: int = 0
    kept: int = 0
    discarded: dict[str, int] = field(default_factory=dict)

    def add_discard(self, reason: str) -> None:
        self.discarded[reason] = self.discarded.get(reason, 0) + 1


def safe_stem(segment_id: str) -> str:
    s = segment_id.strip()
    if not re.fullmatch(r"[\w\-]+", s):
        raise ValueError("invalid_segment_id")
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/workspace/project/filtered_char/metadata.csv"),
    )
    parser.add_argument(
        "--wav-dir",
        type=Path,
        default=Path("/workspace/project/filtered_char/wavs"),
    )
    parser.add_argument(
        "--output-data-dir",
        type=Path,
        required=True,
        help="Diretório raiz Fish Speech (ex.: .../prep/data)",
    )
    parser.add_argument(
        "--speaker-id",
        type=str,
        default="PB_PARAIBA",
        help='Pasta sob data/ ex.: data/PB_PARAIBA"',
    )
    parser.add_argument(
        "--relative-wav-prefix",
        type=str,
        default="wavs",
        help="Somente para metadado no JSON — caminho relativo ao filtered_char.",
    )
    args = parser.parse_args()

    out_spk = args.output_data_dir / args.speaker_id
    out_spk.mkdir(parents=True, exist_ok=True)

    stats = Stats()

    if not args.metadata.is_file():
        raise SystemExit(f"metadata não encontrado: {args.metadata}")
    if not args.wav_dir.is_dir():
        raise SystemExit(f"pasta wavs não encontrada: {args.wav_dir}")

    sep = "|"
    t0 = time.perf_counter()
    print(
        f"[prepare_dataset] início | metadata={args.metadata} | destino={out_spk}",
        flush=True,
    )
    body = args.metadata.read_text(encoding="utf-8", errors="replace")
    lines_all = body.splitlines()
    print(
        f"[prepare_dataset] ficheiro carregado ({len(lines_all)} linhas brutas); processando e criando .lab/symlinks…",
        flush=True,
    )
    for raw in lines_all:
        line = raw.strip()
        if not line:
            continue
        stats.lines_read += 1
        if sep not in line:
            stats.add_discard("invalid_line_no_separator")
            continue
        segment_id, text = line.split(sep, 1)
        segment_id = segment_id.strip()
        text = text.strip()
        if not segment_id:
            stats.add_discard("empty_segment_id")
            continue
        if not text:
            stats.add_discard("empty_text")
            continue
        try:
            stem = safe_stem(segment_id)
        except ValueError:
            stats.add_discard("invalid_segment_id")
            continue

        wav_src = args.wav_dir / f"{stem}.wav"
        if not wav_src.is_file():
            stats.add_discard("missing_wav")
            continue

        wav_dst = out_spk / f"{stem}.wav"
        lab_dst = out_spk / f"{stem}.lab"

        if wav_dst.exists() or lab_dst.exists():
            wav_dst.unlink(missing_ok=True)
            lab_dst.unlink(missing_ok=True)

        try:
            os.symlink(wav_src.resolve(), wav_dst)
        except OSError:
            import shutil

            shutil.copy2(wav_src, wav_dst)

        lab_dst.write_text(text + "\n", encoding="utf-8")
        stats.kept += 1
        if stats.kept % PROGRESS_EVERY == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[prepare_dataset] … {stats.kept} segmentos aceites | linhas_metadata_lidas={stats.lines_read} | {elapsed:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(
        f"[prepare_dataset] concluído em {elapsed:.1f}s | aceites={stats.kept} | lidos={stats.lines_read} | descartados={sum(stats.discarded.values())}",
        flush=True,
    )

    dataset = {
        "metadata_path": str(args.metadata),
        "wav_dir": str(args.wav_dir),
        "output_data_dir": str(args.output_data_dir),
        "speaker_id": args.speaker_id,
        "relative_wav_prefix": args.relative_wav_prefix,
        "language": "pt-BR",
        "finetune_language_note": (
            "Todos os segmentos válidos são transcrições em português do Brasil (Paraíba). "
            "O fine-tuning text2semantic ajusta o LLaMA do Fish Speech 1.5 a essa distribuição; "
            "o modelo pré-treinado já inclui português entre os idiomas cobertos oficialmente."
        ),
        "lines_read": stats.lines_read,
        "accepted_segments": stats.kept,
        "discarded": stats.discarded,
        "total_discarded": sum(stats.discarded.values()),
    }
    args.output_data_dir.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.output_data_dir.parent / "dataset_stats.json"
    report_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dataset, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
