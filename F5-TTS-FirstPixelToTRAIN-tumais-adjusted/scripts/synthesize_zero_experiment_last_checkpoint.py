import csv
import shutil
from pathlib import Path

from f5_tts.api import F5TTS


TEXTS_5 = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]

REF_TEXT = "Fabiana hesitou, resmungou como fazia sempre que ele dirigia uma palavra."


def _latest_checkpoint(ckpt_dir: Path) -> Path:
    """Prefer model_last.pt; otherwise highest step in model_<n>.pt."""
    last = ckpt_dir / "model_last.pt"
    if last.is_file():
        return last
    numbered = [p for p in ckpt_dir.glob("model_*.pt") if p.name != "model_last.pt"]
    if not numbered:
        raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")

    def step_key(p: Path) -> int:
        digits = "".join(c for c in p.stem if c.isdigit())
        return int(digits) if digits else 0

    return max(numbered, key=step_key)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "ckpts" / "filtered_zero_experiment"
    out_dir = ckpt_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_audio = repo_root / "PB_0991.wav"
    if not ref_audio.exists():
        raise FileNotFoundError(f"Missing reference audio: {ref_audio}")

    vocab_file = repo_root / "data" / "filtered_char" / "vocab.txt"
    if not vocab_file.exists():
        raise FileNotFoundError(f"Missing vocab: {vocab_file}")

    ckpt = _latest_checkpoint(ckpt_dir)
    ckpt_name = ckpt.name
    stem = ckpt.stem
    print(f"[load] {ckpt_name} -> {ckpt}")

    ref_copy = out_dir / "PB_0991_ref.wav"
    shutil.copy2(ref_audio, ref_copy)
    print(f"[ref] copied -> {ref_copy}")

    tts = F5TTS(
        model_type="F5-TTS",
        ckpt_file=str(ckpt),
        vocab_file=str(vocab_file),
        use_ema=False,
    )

    rows: list[dict[str, str]] = []
    for i, text in enumerate(TEXTS_5, start=1):
        out_wav = out_dir / f"zero_{stem}_line{i:02d}.wav"
        print(f"[infer] {ckpt_name} | line {i:02d}")
        tts.infer(
            ref_file=str(ref_audio),
            ref_text=REF_TEXT,
            gen_text=text,
            file_wave=str(out_wav),
            nfe_step=32,
            speed=1.0,
            remove_silence=False,
            seed=1234 + i,
        )
        rows.append({"texto": text, ckpt_name: out_wav.name})

    csv_path = out_dir / "inferencias_5_frases.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["texto", ckpt_name])
        w.writeheader()
        w.writerows(rows)

    print(f"Done. Outputs: {out_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
