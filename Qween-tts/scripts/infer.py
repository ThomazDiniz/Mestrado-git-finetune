import argparse
import glob
import os
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from logutil import log, phase


PROMPTS = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]


def _dtype_from_str(s: str):
    s = s.lower().strip()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def _list_checkpoints(run_dir: str) -> list[str]:
    # Created by our training: checkpoint-epoch-XYZ
    pats = [
        os.path.join(run_dir, "checkpoint-epoch-*"),
        os.path.join(run_dir, "checkpoint-*"),
    ]
    out: list[str] = []
    for p in pats:
        out.extend(glob.glob(p))
    out = [p for p in out if os.path.isdir(p)]
    out.sort()
    return out


def _safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s)[:128]


def run_model(model_id: str, device: str, dtype, attn_impl: str, speaker: str, out_dir: str, tag: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log(f"INFER: loading model tag={tag!r} path={model_id}")
    tts = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map=device,
        dtype=dtype,
        attn_implementation=attn_impl,
    )
    log(f"INFER: generating {len(PROMPTS)} WAVs for tag={tag!r}")
    for i, text in enumerate(PROMPTS, start=1):
        wavs, sr = tts.generate_custom_voice(text=text, speaker=speaker)
        out_path = os.path.join(out_dir, f"{tag}_case_{i:02d}.wav")
        sf.write(out_path, wavs[0], sr)
        log(f"INFER: wrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--speaker", default="pb_sotaque")
    ap.add_argument("--baseline_model", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    dtype = _dtype_from_str(args.dtype)

    phase("INFERENCE: baseline + checkpoints → WAV")
    log(f"out_dir={args.out_dir} run_dir={args.run_dir} speaker={args.speaker}")

    # Baseline
    run_model(
        model_id=args.baseline_model,
        device=args.device,
        dtype=dtype,
        attn_impl=args.attn_implementation,
        speaker=args.speaker,
        out_dir=args.out_dir,
        tag="baseline",
    )

    # Checkpoints
    ckpts = _list_checkpoints(args.run_dir)
    log(f"INFER: found {len(ckpts)} checkpoint dir(s) under run_dir")
    for ckpt in ckpts:
        tag = _safe_name(os.path.basename(ckpt))
        run_model(
            model_id=ckpt,
            device=args.device,
            dtype=dtype,
            attn_impl=args.attn_implementation,
            speaker=args.speaker,
            out_dir=args.out_dir,
            tag=tag,
        )

    # Save prompts used (auditability)
    prompts_path = os.path.join(args.out_dir, "prompts.txt")
    with open(prompts_path, "w", encoding="utf-8") as f:
        for p in PROMPTS:
            f.write(p + "\n")
    log(f"INFER: wrote {prompts_path}")
    phase("INFERENCE: finished")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("infer")
    raise SystemExit(main_guard(main, "infer"))

