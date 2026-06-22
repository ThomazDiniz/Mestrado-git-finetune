import csv
from pathlib import Path

from f5_tts.api import F5TTS


TEXTS_5 = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]


def _list_last3_ckpts(ckpt_dir: Path) -> list[Path]:
    pts = sorted(
        ckpt_dir.glob("model_*.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    # Keep only numbered checkpoints + model_last
    pts = [p for p in pts if p.name == "model_last.pt" or p.name.startswith("model_")]
    # last 3 by mtime
    return pts[:3]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "ckpts" / "filtered"
    out_dir = ckpt_dir / "outputs" / "report_last3"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_audio = repo_root / "PB_0991.wav"
    if not ref_audio.exists():
        raise FileNotFoundError(f"Missing reference audio: {ref_audio}")
    ref_text = "Fabiana hesitou, resmungou como fazia sempre que ele dirigia uma palavra."

    vocab_file = repo_root / "data" / "filtered_char" / "vocab.txt"
    if not vocab_file.exists():
        raise FileNotFoundError(f"Missing vocab: {vocab_file}")

    ckpts = _list_last3_ckpts(ckpt_dir)
    if len(ckpts) < 3:
        raise RuntimeError(f"Expected at least 3 checkpoints in {ckpt_dir}, found {len(ckpts)}")

    # Load models once
    tts_by_name: dict[str, F5TTS] = {}
    cols: list[str] = []
    checkpoint_original = repo_root / "ckpts" / "firstpixelptbr" / "model_last.safetensors"
    for p in ckpts:
        col = p.name  # keep exact filename for report
        cols.append(col)
        print(f"[load] {col} -> {p}")
        tts_by_name[col] = F5TTS(
            model_type="F5-TTS",
            ckpt_file=str(p),
            vocab_file=str(vocab_file),
            use_ema=False,
        )

    if checkpoint_original.exists():
        col = "checkpoint_original"
        cols.append(col)
        print(f"[load] {col} -> {checkpoint_original}")
        tts_by_name[col] = F5TTS(
            model_type="F5-TTS",
            ckpt_file=str(checkpoint_original),
            vocab_file=str(vocab_file),
            use_ema=False,
        )
    else:
        print(f"[warn] checkpoint_original not found: {checkpoint_original}")

    rows: list[dict[str, str]] = []
    for i, text in enumerate(TEXTS_5, start=1):
        row: dict[str, str] = {"texto": text}
        for col in cols:
            stem = Path(col).stem if col.endswith(".pt") else col
            out_wav = out_dir / f"filtered_{stem}_line{i:02d}.wav"
            print(f"[infer] {col} | line {i:02d}")
            tts_by_name[col].infer(
                ref_file=str(ref_audio),
                ref_text=ref_text,
                gen_text=text,
                file_wave=str(out_wav),
                nfe_step=32,
                speed=1.0,
                remove_silence=False,
                seed=1234 + i,
            )
            row[col] = out_wav.name
        rows.append(row)

    csv_path = out_dir / "inferencias_last3.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["texto"] + cols)
        w.writeheader()
        w.writerows(rows)

    print(f"Done. Outputs: {out_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
