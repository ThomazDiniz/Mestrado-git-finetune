"""
Valida o dataset JSONL para TTS: arquivos de audio existentes, taxa de amostragem,
canais, duracao, texto UTF-8, alinhamento com o esperado pelo ecossistema HF/Unsloth
(campo `text` + coluna/alias `audio` com caminho para WAV/FLAC).

Uso:
  python validate_tts_dataset.py --train-jsonl data/unsloth_tts_ready/train.jsonl --valid-jsonl data/unsloth_tts_ready/valid.jsonl
  python validate_tts_dataset.py --strict-sample-rate
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Valida train/valid JSONL para TTS")
    ap.add_argument("--train-jsonl", type=Path, default=Path("data/unsloth_tts_ready/train.jsonl"))
    ap.add_argument("--valid-jsonl", type=Path, default=Path("data/unsloth_tts_ready/valid.jsonl"))
    ap.add_argument("--expected-sample-rate", type=int, default=24000, help="24 kHz = Orpheus/SNAC comum")
    ap.add_argument("--strict-sample-rate", action="store_true", help="Falha se SR != expected")
    ap.add_argument(
        "--max-check",
        type=int,
        default=0,
        help="0 = percorre todas as linhas. N>0 = so as primeiras N linhas de cada split (teste rapido).",
    )
    ap.add_argument("--report-out", type=Path, default=Path("data/unsloth_tts_ready/validation_report.json"))
    args = ap.parse_args()

    failed = False
    issues: list[dict] = []
    duration_bucket = Counter()
    sr_dist = Counter()
    channels_dist = Counter()

    def check_split(name: str, path: Path) -> None:
        nonlocal failed
        if not path.exists():
            print(f"[ERRO] {name} nao encontrado: {path}", file=sys.stderr)
            failed = True
            return
        data = _read_jsonl(path)
        for i, row in enumerate(data):
            if args.max_check and i >= args.max_check:
                break
            text = (row.get("text") or "").strip()
            audio = row.get("audio")
            if not text:
                issues.append({"split": name, "line": i, "severity": "error", "issue": "texto vazio"})
                failed = True
            if not audio:
                issues.append(
                    {"split": name, "line": i, "severity": "error", "issue": "campo audio ausente"}
                )
                failed = True
                continue
            ap = Path(str(audio))
            if not ap.exists():
                issues.append(
                    {
                        "split": name,
                        "line": i,
                        "severity": "error",
                        "issue": f"arquivo inexistente: {audio}",
                    }
                )
                failed = True
                continue
            try:
                info = sf.info(str(ap))
            except Exception as e:
                issues.append(
                    {"split": name, "line": i, "severity": "error", "issue": f"soundfile falhou: {e}"}
                )
                failed = True
                continue
            ch = int(info.channels)
            sr = int(info.samplerate)
            dur = float(info.duration)
            channels_dist[ch] += 1
            sr_dist[sr] += 1
            if dur < 0.5 or dur > 60:
                issues.append(
                    {
                        "split": name,
                        "line": i,
                        "severity": "warn",
                        "issue": f"duracao suspeita: {dur:.2f}s (arquivo {ap.name})",
                    }
                )
            if args.strict_sample_rate and sr != args.expected_sample_rate:
                issues.append(
                    {
                        "split": name,
                        "line": i,
                        "severity": "error",
                        "issue": f"SR={sr} esperado {args.expected_sample_rate} ({ap.name})",
                    }
                )
                failed = True
            b = f"{int(dur // 5) * 5}-{int(dur // 5) * 5 + 5}s"
            duration_bucket[b] += 1
            dmeta = row.get("duration_sec")
            if dmeta is not None:
                try:
                    if abs(float(dmeta) - dur) > 1.0:
                        issues.append(
                            {
                                "split": name,
                                "line": i,
                                "severity": "warn",
                                "issue": f"duration_sec no JSON ({dmeta}) difere muito de {dur:.2f}s",
                            }
                        )
                except (TypeError, ValueError):
                    pass

    print("=" * 80)
    print("Validacao de dataset TTS (JSONL)")
    print("Formato esperado por tutoriais Unslot/HF: cada linha com 'text' e 'audio' (path).")
    print("=" * 80)

    for split_name, p in (("train", args.train_jsonl), ("valid", args.valid_jsonl)):
        check_split(split_name, p)
        n = len(_read_jsonl(p)) if p.exists() else 0
        print(f"[{split_name}] amostras no arquivo: {n}")

    print("\n[RESUMO] canais (todos arquivos checados):", dict(channels_dist))
    print("[RESUMO] taxa de amostragem:", dict(sr_dist))
    print("[RESUMO] faixas de duracao (aprox.):", dict(duration_bucket.most_common(10)))
    if issues:
        print(f"\n[AVISOS/ERROS] {len(issues)} itens (mostrando ate 20):")
        for it in issues[:20]:
            print(" ", it)
        if len(issues) > 20:
            print("  ...")
    else:
        print("\nNenhum problema critico de leitura reportado no escopo do validador.")

    print("\n" + "=" * 80)
    print(
        "NOTA: Para treino TTS Orpheus de qualidade, alem de texto+WAV, o modelo aprende "
        "a prever tokens de audio (codec SNAC) apos a parte textual. O script "
        "train_unsloth_tts_from_checkpoint_manual.py atual usa so texto no loop de perda; "
        "o campo 'audio' do JSONL e valido para dados, mas ainda nao e usado nesse treino."
    )
    print("=" * 80)

    report = {
        "train_jsonl": str(args.train_jsonl),
        "valid_jsonl": str(args.valid_jsonl),
        "issues_count": len(issues),
        "issues_sample": issues[:200],
        "channel_distribution": {str(k): v for k, v in channels_dist.items()},
        "sample_rate_distribution": {str(k): v for k, v in sr_dist.items()},
        "duration_buckets": {k: v for k, v in duration_bucket.most_common()},
        "pass": not failed,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRelatorio escrito: {args.report_out.resolve()}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
