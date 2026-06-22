import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepara manifestos train/valid para fine-tune TTS com Unsloth."
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=Path("data/cuts_manifest.csv"),
        help="CSV com colunas de texto e caminho do audio.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path("data"),
        help="Pasta raiz com os arquivos .wav cortados.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/unsloth_tts_ready"),
        help="Pasta de saida para os arquivos de treino.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.5,
        help="Descarta audios menores que este valor (segundos).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=22.0,
        help="Descarta audios maiores que este valor (segundos).",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.02,
        help="Percentual para validacao.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed do split train/valid.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Limita total de amostras para teste rapido (0 = sem limite).",
    )
    parser.add_argument(
        "--target-sample-rate",
        type=int,
        default=24000,
        help="Taxa alvo (Hz) para Orpheus/SNAC; padrao 24000.",
    )
    parser.add_argument(
        "--no-resample-audio",
        action="store_true",
        help="Mantem caminhos dos WAV originais (nao grava audio_24k/).",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = text.replace("...", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_audio_path(audio_root: Path, out_wav_path: str) -> Path | None:
    if not out_wav_path:
        return None
    candidate = Path(out_wav_path)
    direct = audio_root.parent / candidate
    if direct.exists():
        return direct.resolve()

    by_name = audio_root / Path(out_wav_path).name
    if by_name.exists():
        return by_name.resolve()

    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ensure_24k_mono_wav(
    src: Path, out_dir: Path, target_sr: int
) -> tuple[Path, str]:
    """
    Garante WAV mono PCM16 a target_sr Hz.
    Retorna (caminho_final, acao): "keep" (original serve), "cached" (ja existia em audio_24k),
    "wrote" (gravado agora).
    """
    info = sf.info(str(src))
    sr = int(info.samplerate)
    ch = int(info.channels)
    if sr == target_sr and ch == 1:
        return src.resolve(), "keep"

    out_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(str(src.resolve()).encode("utf-8")).hexdigest()[:16]
    dst = out_dir / f"{key}_{src.name}"
    if dst.exists():
        return dst.resolve(), "cached"

    data, sr_read = sf.read(str(src), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if int(sr_read) != target_sr:
        data = resample_poly(data, target_sr, int(sr_read)).astype("float32")
    sf.write(str(dst), data, target_sr, subtype="PCM_16")
    return dst.resolve(), "wrote"


def _apply_audio_resample(rows: list[dict], output_dir: Path, target_sr: int) -> tuple[int, int]:
    """Atualiza campo audio em-place; retorna (n_fontes_sem_gravacao_nova, n_fontes_gravadas_agora)."""
    out_audio = output_dir / "audio_24k"
    cache: dict[str, Path] = {}
    reused = 0
    written = 0
    for sample in rows:
        src = Path(sample["audio"])
        key = str(src.resolve())
        if key not in cache:
            final, action = _ensure_24k_mono_wav(src, out_audio, target_sr)
            cache[key] = final
            if action == "wrote":
                written += 1
            else:
                reused += 1
        sample["audio"] = str(cache[key])
        sample["sample_rate_file"] = target_sr
        if cache[key] != Path(key):
            sample["source_audio_path"] = key
    return reused, written


def main() -> int:
    args = parse_args()
    if not args.manifest_csv.exists():
        raise SystemExit(f"Manifest CSV nao encontrado: {args.manifest_csv}")
    if not args.audio_root.exists():
        raise SystemExit(f"Pasta de audio nao encontrada: {args.audio_root}")
    if not (0.0 < args.valid_ratio < 0.5):
        raise SystemExit("--valid-ratio deve estar entre 0 e 0.5")

    kept: list[dict] = []
    dropped_missing_audio = 0
    dropped_bad_text = 0
    dropped_bad_duration = 0

    with args.manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_text = row.get("text", "")
            text = normalize_text(raw_text)
            if len(text) < 3:
                dropped_bad_text += 1
                continue

            try:
                duration = float(row.get("duration_effective_sec", "0") or 0.0)
            except ValueError:
                duration = 0.0
            if duration < args.min_duration or duration > args.max_duration:
                dropped_bad_duration += 1
                continue

            audio_path = resolve_audio_path(args.audio_root, row.get("out_wav_path", ""))
            if audio_path is None:
                dropped_missing_audio += 1
                continue

            speaker = (row.get("speaker", "") or "unknown").strip().rstrip(":")
            sample = {
                "source": speaker if speaker else "unknown",
                "text": text,
                "audio": str(audio_path),
                "speaker_id": speaker if speaker else "unknown",
                "duration_sec": duration,
            }
            kept.append(sample)

    if args.max_samples > 0:
        kept = kept[: args.max_samples]

    if len(kept) < 20:
        raise SystemExit(
            f"Amostras validas insuficientes ({len(kept)}). Ajuste filtros de duracao."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_resample_audio:
        print(
            f"[INFO] Ajustando audio para {args.target_sample_rate} Hz mono (Orpheus/SNAC)...",
            flush=True,
        )
        reused, written = _apply_audio_resample(kept, args.output_dir, args.target_sample_rate)
        print(
            f"[INFO] Audio: {reused} ficheiros-fonte sem gravacao nova (OK ou cache), "
            f"{written} WAVs gravados em {args.output_dir / 'audio_24k'}",
            flush=True,
        )
    else:
        print("[INFO] Reamostragem desativada (--no-resample-audio).", flush=True)

    random.seed(args.seed)
    random.shuffle(kept)
    valid_count = max(1, int(len(kept) * args.valid_ratio))
    valid_rows = kept[:valid_count]
    train_rows = kept[valid_count:]
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "valid.jsonl", valid_rows)

    prompts = [row["text"] for row in valid_rows[:20]]
    with (args.output_dir / "smoke_prompts.txt").open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(p + "\n")

    print("=" * 80)
    print("Dataset pronto para fine-tune (formato JSONL).")
    if not args.no_resample_audio:
        print(f"Audio alinhado a Orpheus: {args.target_sample_rate} Hz mono (campo sample_rate_file).")
    print(f"Total mantido: {len(kept)}")
    print(f"Train: {len(train_rows)} | Valid: {len(valid_rows)}")
    print(f"Descartado (audio ausente): {dropped_missing_audio}")
    print(f"Descartado (texto invalido): {dropped_bad_text}")
    print(f"Descartado (duracao fora de faixa): {dropped_bad_duration}")
    print(f"Saida: {args.output_dir.resolve()}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
