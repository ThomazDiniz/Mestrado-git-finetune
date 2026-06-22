"""
Reamostra arquivos de audio referenciados no JSONL para 24 kHz mono (recomendado para pipeline SNAC/Orpheus).
Gera arquivos em output_dir/audio_24k/ e novos train.jsonl / valid.jsonl.

Teste (apenas 50 arquivos unicos):
  python resample_jsonl_to_24k.py --input-dir data/unsloth_tts_ready --output-dir data/unsloth_tts_ready_24k --max-unique-audio 50

Completo (demorado, muito disco):
  python resample_jsonl_to_24k.py --input-dir data/unsloth_tts_ready --output-dir data/unsloth_tts_ready_24k
"""

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as F

TARGET_SR = 24000


def resample_file(src: Path, dst: Path, target_sr: int) -> None:
    data, sr = sf.read(str(src), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    t = torch.from_numpy(data)
    if int(sr) != target_sr:
        t = F.resample(t, int(sr), target_sr)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), t.numpy(), target_sr, subtype="PCM_16")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=Path("data/unsloth_tts_ready"))
    ap.add_argument("--output-dir", type=Path, default=Path("data/unsloth_tts_ready_24k"))
    ap.add_argument("--target-sr", type=int, default=TARGET_SR)
    ap.add_argument(
        "--max-unique-audio",
        type=int,
        default=0,
        help="0 = todos. >0 = para teste: reamostra so os primeiros N arquivos unicos; demais linhas marcam audio_24k_not_applied.",
    )
    args = ap.parse_args()

    out_audio = args.output_dir / "audio_24k"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seen: dict[str, Path] = {}

    def process_jsonl(name: str) -> None:
        path_in = args.input_dir / f"{name}.jsonl"
        if not path_in.exists():
            raise SystemExit(f"Faltando: {path_in}")
        lines_out: list[dict] = []
        for line in path_in.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            apth = Path(str(row["audio"]))
            key = str(apth.resolve())
            if key not in seen:
                if args.max_unique_audio and len(seen) >= args.max_unique_audio:
                    new_row = dict(row)
                    new_row["audio_24k_not_applied"] = True
                    lines_out.append(new_row)
                    continue
                h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
                safe = f"{h}_{apth.name}"
                dst = out_audio / safe
                resample_file(apth, dst, args.target_sr)
                seen[key] = dst
            new_row = dict(row)
            new_row["audio"] = str(seen[key].resolve())
            new_row["sample_rate_file"] = args.target_sr
            lines_out.append(new_row)
        out_path = args.output_dir / f"{name}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in lines_out) + "\n",
            encoding="utf-8",
        )
        print(f"[OK] {out_path} ({len(lines_out)} linhas)")

    process_jsonl("train")
    process_jsonl("valid")
    (args.output_dir / "README.txt").write_text(
        f"Reamostragem alvo: {args.target_sr} Hz mono PCM16.\n"
        f"Arquivos em: {out_audio}\n"
        f"Arquivos unicos: {len(seen)}\n",
        encoding="utf-8",
    )
    print(f"[OK] Arquivos de audio unicos reamostrados: {len(seen)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
