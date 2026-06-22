#!/usr/bin/env python3
"""Monta manifesto para audição: referência vs. inferências por checkpoint (+ baseline opcional)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-wav", type=Path, required=True)
    ap.add_argument("--reference-transcript-path", type=Path, required=True)
    ap.add_argument("--inference-dir", type=Path, required=True)
    ap.add_argument("--synth-text-path", type=Path, required=True, help="Texto alvo (todas as frases pt-BR)")
    ap.add_argument("--baseline-dir", type=Path, default=None, help="Se definido, inclui baseline_phrase_*.wav")
    ap.add_argument("--baseline-wav", type=Path, default=None, help="Legado: um único WAV baseline")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    synth_text = args.synth_text_path.read_text(encoding="utf-8", errors="replace").strip()
    ref_tr = args.reference_transcript_path.read_text(encoding="utf-8", errors="replace").strip()

    inferred = sorted(args.inference_dir.glob("step_*.wav"))
    entries = []
    for p in inferred:
        entries.append({"checkpoint_audio_file": p.name, "path": str(p.resolve())})

    baseline_list: list[str] = []
    if args.baseline_dir is not None and args.baseline_dir.is_dir():
        baseline_list = [str(p.resolve()) for p in sorted(args.baseline_dir.glob("baseline_phrase_*.wav"))]
    legacy_baseline = None
    if args.baseline_wav and args.baseline_wav.is_file():
        legacy_baseline = str(args.baseline_wav.resolve())

    man = {
        "language": "pt-BR",
        "purpose": "Comparar voz de referência (prompt) com saídas sintetizadas (5 frases) ao longo do finetune.",
        "reference_audio": str(args.reference_wav.resolve()),
        "reference_transcript_prompt": ref_tr[:2000] + ("…" if len(ref_tr) > 2000 else ""),
        "synthesis_target_text_ptbr": synth_text[:8000] + ("…" if len(synth_text) > 8000 else ""),
        "checkpoint_audio_files": entries,
        "baseline_pretrained_phrases": baseline_list,
        "baseline_pretrained_legacy_single": legacy_baseline,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
