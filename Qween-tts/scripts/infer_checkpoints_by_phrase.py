#!/usr/bin/env python3
"""Synthesize fixed phrases per checkpoint-step with step_N_fraseM.wav naming."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from datetime import datetime, timezone

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from logutil import log, phase

PHRASES = [
    "Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.",
    "Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.",
    "O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.",
    "Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.",
    "A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.",
]

STEP_DIR_RE = re.compile(r"checkpoint-step-(\d+)$")


def _dtype_from_str(s: str):
    s = s.lower().strip()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def _list_step_checkpoints(run_dir: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for path in glob.glob(os.path.join(run_dir, "checkpoint-step-*")):
        if not os.path.isdir(path):
            continue
        name = os.path.basename(path.rstrip("/\\"))
        m = STEP_DIR_RE.match(name)
        if not m:
            continue
        safetensors = os.path.join(path, "model.safetensors")
        if not os.path.isfile(safetensors):
            log(f"SKIP: missing model.safetensors in {path}")
            continue
        out.append((int(m.group(1)), path))
    out.sort(key=lambda x: x[0])
    return out


def _verify_checkpoint(ckpt_path: str, speaker: str) -> dict:
    cfg_path = os.path.join(ckpt_path, "config.json")
    st_path = os.path.join(ckpt_path, "model.safetensors")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"missing config.json in {ckpt_path}")
    if not os.path.isfile(st_path):
        raise FileNotFoundError(f"missing model.safetensors in {ckpt_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("tts_model_type") != "custom_voice":
        raise ValueError(f"{ckpt_path}: tts_model_type={cfg.get('tts_model_type')!r} (need custom_voice)")
    talker = cfg.get("talker_config") or {}
    spk_id = talker.get("spk_id") or {}
    if speaker not in spk_id:
        raise ValueError(f"{ckpt_path}: speaker {speaker!r} not in spk_id={spk_id}")
    return {
        "checkpoint_dir": ckpt_path,
        "model_safetensors": st_path,
        "tts_model_type": cfg["tts_model_type"],
        "spk_id": spk_id,
        "speaker_slot": spk_id[speaker],
    }


def _verify_runtime(tts: Qwen3TTSModel, speaker: str) -> dict:
    if tts.model.tts_model_type != "custom_voice":
        raise ValueError(f"loaded model type {tts.model.tts_model_type!r} != custom_voice")
    supported = sorted(tts.get_supported_speakers())
    if speaker.lower() not in {s.lower() for s in supported}:
        raise ValueError(f"speaker {speaker!r} not in get_supported_speakers()={supported}")
    spk_id = dict(tts.model.config.talker_config.spk_id)
    return {"supported_speakers": supported, "runtime_spk_id": spk_id}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--speaker", default="pb_sotaque")
    ap.add_argument(
        "--language",
        default="Portuguese",
        help="Language passed to generate_custom_voice (PT-BR finetune).",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prompts_path = os.path.join(args.out_dir, "frases.txt")
    with open(prompts_path, "w", encoding="utf-8") as f:
        for i, p in enumerate(PHRASES, start=1):
            f.write(f"frase{i}: {p}\n")

    ckpts = _list_step_checkpoints(args.run_dir)
    if not ckpts:
        log(f"ERROR: no checkpoint-step-* with model.safetensors under {args.run_dir}")
        return 1

    dtype = _dtype_from_str(args.dtype)
    phase(f"INFER: {len(ckpts)} checkpoint(s) x {len(PHRASES)} frases -> {args.out_dir}")

    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "speaker": args.speaker,
        "language": args.language,
        "device": args.device,
        "dtype": args.dtype,
        "checkpoints": [],
    }

    manifest_lines = [
        "timestamp_utc,checkpoint_dir,step,frase_idx,out_file,speaker,language,text"
    ]

    for step, ckpt_path in ckpts:
        meta = _verify_checkpoint(ckpt_path, args.speaker)
        log(
            f"INFER: checkpoint step={step} dir={ckpt_path} "
            f"speaker={args.speaker} slot={meta['speaker_slot']} language={args.language}"
        )

        tts = Qwen3TTSModel.from_pretrained(
            ckpt_path,
            device_map=args.device,
            dtype=dtype,
            attn_implementation=args.attn_implementation,
        )
        runtime = _verify_runtime(tts, args.speaker)
        log(f"INFER: runtime OK supported_speakers={runtime['supported_speakers']}")

        ckpt_record = {**meta, **runtime, "step": step, "outputs": []}

        for frase_idx, text in enumerate(PHRASES, start=1):
            out_name = f"step_{step}_frase{frase_idx}.wav"
            out_path = os.path.join(args.out_dir, out_name)
            log(
                f"INFER: generate step={step} frase={frase_idx} "
                f"speaker={args.speaker!r} lang={args.language!r}"
            )
            wavs, sr = tts.generate_custom_voice(
                text=text,
                speaker=args.speaker,
                language=args.language,
            )
            sf.write(out_path, wavs[0], sr)
            log(f"INFER: wrote {out_path}")
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            manifest_lines.append(
                f"{ts},{ckpt_path},{step},{frase_idx},{out_name},{args.speaker},{args.language},{text!r}"
            )
            ckpt_record["outputs"].append(out_name)

        run_meta["checkpoints"].append(ckpt_record)
        del tts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_lines) + "\n")

    meta_path = os.path.join(args.out_dir, "infer_run.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    log(f"INFER: wrote {manifest_path}, {meta_path}, {prompts_path}")
    phase("INFER: finished")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("infer_checkpoints_by_phrase")
    raise SystemExit(main_guard(main, "infer_checkpoints_by_phrase"))
