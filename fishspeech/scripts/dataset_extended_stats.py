#!/usr/bin/env python3
"""
Estatísticas extras do corpus (texto + durações) para relatório; reforça contexto pt-BR.
Opcionalmente restringe às mesmas linhas utilizáveis pelo treino (metadata + wav existente).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

_PROGRESS_EVERY = 8000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--wav-dir", type=Path, default=None, help="Se definido: só conta segmentos com .wav aqui.")
    ap.add_argument("--duration-json", type=Path, default=None)
    ap.add_argument("--dataset-stats-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    texts: list[str] = []
    stems_kept: list[str] = []
    sep = "|"

    t0 = time.perf_counter()
    print("[dataset_extended_stats] a ler metadata e filtrar por .wav…", flush=True)
    meta_lines = args.metadata.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"[dataset_extended_stats] {len(meta_lines)} linhas; a processar…", flush=True)

    for raw in meta_lines:
        line = raw.strip()
        if not line or sep not in line:
            continue
        segment_id, t = line.split(sep, 1)
        segment_id = segment_id.strip()
        t = t.strip()
        if not segment_id or not t:
            continue
        stem = segment_id  # igual prepare_filtered_char: regex validada lá; aqui verificação leve por wav
        if args.wav_dir is not None:
            if not (args.wav_dir / f"{stem}.wav").is_file():
                continue
        texts.append(t)
        stems_kept.append(stem)
        n_cur = len(texts)
        if n_cur % _PROGRESS_EVERY == 0:
            print(
                f"[dataset_extended_stats] … {n_cur} utterances após filtro wav",
                flush=True,
            )

    print(
        f"[dataset_extended_stats] corpus filtrado em {time.perf_counter() - t0:.1f}s | n={len(texts)}",
        flush=True,
    )

    n = len(texts)
    char_lens = [len(t) for t in texts]
    word_lens = [len(re.findall(r"\S+", t)) for t in texts]

    pt_markers = ("ão", "ões", "nh", "lh", "ç", " que ", " não ", " pra ", " tá ", " cadê ")
    marker_hits = sum(1 for t in texts if any(m in t.lower() for m in pt_markers))

    durations: list[float] | None = None
    if args.duration_json and args.duration_json.is_file():
        blob = json.loads(args.duration_json.read_text(encoding="utf-8"))
        d = blob.get("duration")
        if isinstance(d, list) and stems_kept:
            # duration.json típico: lista paralela aos segment_ids por ordem; se não parear, só resume global
            try:
                # tentativa por sufixo numérico segment_N → índice N (comum neste projeto)
                idx_pairs: list[float] = []
                for stem in stems_kept:
                    m = re.match(r"segment_(\d+)$", stem)
                    if m:
                        ii = int(m.group(1))
                        if 0 <= ii < len(d):
                            idx_pairs.append(float(d[ii]))
                if len(idx_pairs) >= max(1, n // 2):
                    durations = idx_pairs
                else:
                    durations = [float(x) for x in d[:n]] if len(d) >= n else None
            except (ValueError, TypeError):
                durations = None
        elif isinstance(d, list):
            durations = [float(x) for x in d]

    ds_note = None
    if args.dataset_stats_json and args.dataset_stats_json.is_file():
        ds_note = json.loads(args.dataset_stats_json.read_text(encoding="utf-8"))

    filt_note = (
        "Apenas segmentos com ficheiro .wav correspondente sob --wav-dir (alinha ao que pode ser treinado)."
        if args.wav_dir
        else "Todas as linhas de metadata com texto não vazio."
    )

    out = {
        "experiment_language": "pt-BR",
        "filter_note": filt_note,
        "language_notes": (
            "Corpus transcrito em português do Brasil (Paraíba / filtered_char). "
            "O fine-tuning text2semantic ajusta texto+fala nesse mesmo idioma; Fish Speech 1.5 já cobre "
            "português ao nível de modelo multilingual (card oficial)."
        ),
        "utterances_used_for_stats": n,
        "chars_per_line": _summary(char_lens),
        "words_per_line": _summary(word_lens),
        "lines_flagged_pt_heuristic_pct": round(100 * marker_hits / n, 2) if n else 0.0,
    }

    if durations and len(durations) == n:
        out["durations_seconds_paired_subset"] = _summary(durations)
        out["estimated_total_audio_hours_paired_subset"] = round(sum(durations) / 3600, 4)
    elif durations:
        out["durations_seconds_raw_file"] = _summary(durations)
        out["estimated_total_audio_hours_raw_file"] = round(sum(durations) / 3600, 4)

    if ds_note:
        out["paired_dataset_stats_summary"] = {
            k: ds_note[k]
            for k in ("lines_read", "accepted_segments", "total_discarded", "speaker_id", "language")
            if k in ds_note
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def _summary(xs: list[float] | list[int]) -> dict:
    if not xs:
        return {}
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 4),
        "stdev": round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
        "median": round(statistics.median(xs), 4),
    }


if __name__ == "__main__":
    main()
