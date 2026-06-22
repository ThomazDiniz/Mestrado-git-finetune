"""
Precomputa tokens de audio Orpheus (pos-encoder SNAC) para JSONL TTS.

Grava o campo `precomputed_audio_token_ids` (lista de inteiros) em cada linha.
No treino (`train_unsloth_tts_from_checkpoint.py`), use os JSONL gerados com
`--precomputed-snac-audio-only` para nao carregar o codec SNAC na GPU/CPU.

Requisitos nos WAVs: mono, taxa == --expected-sr (padrao 24000 Hz), como em
`prepare_unsloth_tts_dataset.py` / `orpheus_snac_utils.load_wav_mono_float`.

O texto continua a ser tokenizado no treino com o tokenizer do modelo base;
o mesmo cache serve para diferentes adapters/LMs Orpheus-compatíveis com o
mesmo mapeamento SNAC -> IDs Orpheus (hubertsiuzdak/snac_24khz).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from orpheus_snac_utils import load_snac, wav_path_to_audio_llm_token_ids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precomputa SNAC -> precomputed_audio_token_ids para JSONL TTS Unsloth/Orpheus."
    )
    p.add_argument(
        "--train-jsonl",
        type=Path,
        required=True,
        help="JSONL de treino (mesmo formato que prepare_unsloth_tts_dataset: text, audio, source/speaker_id).",
    )
    p.add_argument(
        "--valid-jsonl",
        type=Path,
        required=True,
        help="JSONL de validacao.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Pasta de saida (train.jsonl, valid.jsonl, manifest).",
    )
    p.add_argument("--snac-repo", type=str, default="hubertsiuzdak/snac_24khz")
    p.add_argument("--snac-device", type=str, default=None, help="cuda/cpu; vazio=auto")
    p.add_argument("--expected-sr", type=int, default=24000, help="Taxa dos WAVs (Hz); Orpheus/SNAC 24k.")
    p.add_argument("--max-train-samples", type=int, default=0, help="0 = todas as linhas do train.")
    p.add_argument("--max-valid-samples", type=int, default=0, help="0 = todas as linhas do valid.")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Se a linha ja tiver precomputed_audio_token_ids valido, nao reencoda.",
    )
    return p.parse_args()


def _process_jsonl(
    in_path: Path,
    out_path: Path,
    snac_model,
    device: torch.device,
    expected_sr: int,
    max_samples: int,
    skip_existing: bool,
    stats: dict[str, int],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    lines_out = 0
    with tmp_path.open("w", encoding="utf-8") as fout:
        for line_num, line in enumerate(in_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                stats["drop_empty_line"] += 1
                continue
            try:
                raw: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                stats["drop_bad_json"] += 1
                continue

            text = str(raw.get("text", "")).strip()
            audio_path = str(raw.get("audio", "")).strip()
            if not text or not audio_path:
                stats["drop_missing_text_or_audio"] += 1
                continue
            wav = Path(audio_path)
            if not wav.is_file():
                stats["drop_audio_not_found"] += 1
                continue

            existing = raw.get("precomputed_audio_token_ids")
            if skip_existing and isinstance(existing, list) and len(existing) > 0:
                fout.write(json.dumps(raw, ensure_ascii=False) + "\n")
                lines_out += 1
                stats["skipped_existing"] += 1
                if max_samples > 0 and lines_out >= max_samples:
                    break
                continue

            try:
                audio_ids = wav_path_to_audio_llm_token_ids(
                    wav, snac_model, device, expected_sr=expected_sr
                )
            except Exception as e:
                stats["drop_snac_error"] += 1
                print(
                    f"[WARN] SNAC falhou linha {line_num} ({wav}): {e}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            raw["precomputed_audio_token_ids"] = audio_ids.cpu().tolist()
            fout.write(json.dumps(raw, ensure_ascii=False) + "\n")
            lines_out += 1
            stats["encoded_ok"] += 1

            if lines_out % 200 == 0:
                print(f"  ... {in_path.name}: {lines_out} linhas gravadas", flush=True)

            if max_samples > 0 and lines_out >= max_samples:
                break

    tmp_path.replace(out_path)


def main() -> int:
    args = parse_args()
    if not args.train_jsonl.is_file():
        raise SystemExit(f"Nao encontrado: {args.train_jsonl}")
    if not args.valid_jsonl.is_file():
        raise SystemExit(f"Nao encontrado: {args.valid_jsonl}")

    device = torch.device(
        args.snac_device if args.snac_device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[INFO] Dispositivo SNAC: {device}", flush=True)
    print(f"[INFO] Carregando SNAC: {args.snac_repo}", flush=True)
    snac_model = load_snac(args.snac_repo, device=str(device))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_train = args.output_dir / "train.jsonl"
    out_valid = args.output_dir / "valid.jsonl"

    stats_t: dict[str, int] = {
        "drop_empty_line": 0,
        "drop_bad_json": 0,
        "drop_missing_text_or_audio": 0,
        "drop_audio_not_found": 0,
        "drop_snac_error": 0,
        "encoded_ok": 0,
        "skipped_existing": 0,
    }
    stats_v = {k: 0 for k in stats_t}

    print(f"[INFO] Processando train -> {out_train}", flush=True)
    _process_jsonl(
        args.train_jsonl,
        out_train,
        snac_model,
        device,
        args.expected_sr,
        args.max_train_samples,
        args.skip_existing,
        stats_t,
    )
    print(f"[INFO] Processando valid -> {out_valid}", flush=True)
    _process_jsonl(
        args.valid_jsonl,
        out_valid,
        snac_model,
        device,
        args.expected_sr,
        args.max_valid_samples,
        args.skip_existing,
        stats_v,
    )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "snac_repo": args.snac_repo,
        "expected_sr": args.expected_sr,
        "precomputed_field": "precomputed_audio_token_ids",
        "train_source": str(args.train_jsonl.resolve()),
        "valid_source": str(args.valid_jsonl.resolve()),
        "train_output": str(out_train.resolve()),
        "valid_output": str(out_valid.resolve()),
        "stats_train": stats_t,
        "stats_valid": stats_v,
        "train_hint": (
            "python train_unsloth_tts_from_checkpoint.py "
            f"--train-jsonl {out_train} --valid-jsonl {out_valid} "
            "--precomputed-snac-audio-only ..."
        ),
    }
    man_path = args.output_dir / "snac_precompute_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print(f"[OK] Saida: {args.output_dir.resolve()}")
    print(f"  train stats: {stats_t}")
    print(f"  valid stats: {stats_v}")
    print(f"  manifest: {man_path}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
