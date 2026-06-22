import argparse
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftConfig, PeftModel
from scipy.io import wavfile
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class TTSModelSpec:
    key: str
    adapter_repo: str
    preferred_subfolder: Optional[str] = None
    base_model_override: Optional[str] = None


TTS_MODELS = {
    "lgris": TTSModelSpec(
        key="lgris",
        adapter_repo="lgris/orpheusTTS-BRSpeech",
        preferred_subfolder="checkpoint-100000",
    ),
    "artoo": TTSModelSpec(
        key="artoo",
        adapter_repo="ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia TTS com Orpheus e salvamento de WAV."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        help="lgris, artoo, all ou custom (com --adapter-path).",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Repositorio HF ou pasta local de adapter/checkpoint para modo custom.",
    )
    parser.add_argument(
        "--adapter-name",
        type=str,
        default="custom",
        help="Nome usado no prefixo dos arquivos em modo custom.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Override opcional do modelo base ao carregar adapter custom.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Uma unica frase (use aspas se tiver espacos).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Varias frases em uma execucao (prioridade sobre --prompt).",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=None,
        help="Arquivo UTF-8 com uma frase por linha.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/audio")
    parser.add_argument(
        "--fixed-output-prefix",
        type=str,
        default=None,
        help=(
            "Se definido, salva WAVs como {prefix}_frase01.wav, ... "
            "(sem timestamp). Ignorado se vazio."
        ),
    )
    parser.add_argument("--speaker", type=str, default="")
    parser.add_argument("--max-audio-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-time", type=float, default=600.0)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--backend", choices=["transformers", "auto"], default="transformers")
    return parser.parse_args()


def print_runtime_info() -> None:
    print("=" * 80)
    print("[INFO] Ambiente de execucao")
    print(f"[INFO] torch: {torch.__version__}")
    print(f"[INFO] cuda_available: {torch.cuda.is_available()}")
    print(f"[INFO] cuda_device_count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[INFO] cuda_device: {torch.cuda.get_device_name(0)}")
    print("=" * 80)


def _choose_adapter_subfolder(spec: TTSModelSpec) -> Optional[str]:
    local_root = Path(spec.adapter_repo)
    if local_root.exists():
        preferred = local_root / (spec.preferred_subfolder or "") / "adapter_model.safetensors"
        if spec.preferred_subfolder and preferred.exists():
            return spec.preferred_subfolder

        root_sf = local_root / "adapter_model.safetensors"
        root_bin = local_root / "adapter_model.bin"
        if root_sf.exists() or root_bin.exists():
            return None

        checkpoint_dirs = []
        for p in local_root.glob("checkpoint-*"):
            try:
                step = int(p.name.split("-")[-1])
            except ValueError:
                continue
            if (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists():
                checkpoint_dirs.append((step, p.name))
        if checkpoint_dirs:
            checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
            return checkpoint_dirs[0][1]
        return spec.preferred_subfolder

    api = HfApi()
    files = api.list_repo_files(repo_id=spec.adapter_repo, repo_type="model")

    if spec.preferred_subfolder:
        adapter_path = f"{spec.preferred_subfolder}/adapter_model.safetensors"
        if adapter_path in files:
            return spec.preferred_subfolder

    if "adapter_model.safetensors" in files or "adapter_model.bin" in files:
        return None

    checkpoint_re = re.compile(r"^checkpoint-(\d+)/adapter_model\.(?:safetensors|bin)$")
    checkpoints = []
    for rel_path in files:
        match = checkpoint_re.match(rel_path)
        if match:
            checkpoints.append((int(match.group(1)), rel_path.split("/")[0]))

    if checkpoints:
        checkpoints.sort(key=lambda x: x[0], reverse=True)
        return checkpoints[0][1]
    return spec.preferred_subfolder


def _download_adapter_dir(spec: TTSModelSpec, resolved_subfolder: Optional[str]) -> str:
    local_root = Path(spec.adapter_repo)
    if local_root.exists():
        return str(local_root / resolved_subfolder) if resolved_subfolder else str(local_root)

    if resolved_subfolder:
        allow_patterns = [
            f"{resolved_subfolder}/adapter_config.json",
            f"{resolved_subfolder}/adapter_model.safetensors",
            f"{resolved_subfolder}/adapter_model.bin",
            f"{resolved_subfolder}/special_tokens_map.json",
            f"{resolved_subfolder}/tokenizer_config.json",
            f"{resolved_subfolder}/tokenizer.json",
        ]
    else:
        allow_patterns = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
        ]

    local_repo = snapshot_download(
        repo_id=spec.adapter_repo,
        repo_type="model",
        allow_patterns=allow_patterns,
    )
    return os.path.join(local_repo, resolved_subfolder) if resolved_subfolder else local_repo


def _load_tts_model(spec: TTSModelSpec):
    resolved_subfolder = _choose_adapter_subfolder(spec)
    if resolved_subfolder:
        print(f"[{spec.key}] Adapter/checkpoint: {resolved_subfolder}")
    else:
        print(f"[{spec.key}] Adapter na raiz do repositorio")

    adapter_path = _download_adapter_dir(spec, resolved_subfolder)
    peft_config = PeftConfig.from_pretrained(adapter_path)
    base_model_id = spec.base_model_override or peft_config.base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def _resolve_prompts(args: argparse.Namespace) -> list[str]:
    def _sanitize_prompt(text: str) -> str:
        # Normaliza Unicode (acentos) e remove caracteres de controle invisiveis.
        t = unicodedata.normalize("NFC", text.strip())
        t = "".join(ch for ch in t if (ch == "\t" or ord(ch) >= 32))
        return t

    if args.prompts_file:
        path = Path(args.prompts_file)
        if not path.exists():
            raise SystemExit(f"Arquivo de frases nao encontrado: {path}")
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        prompts = [_sanitize_prompt(line) for line in lines if line.strip()]
        if prompts:
            return prompts
        raise SystemExit(f"Arquivo de frases vazio: {path}")
    if args.prompts:
        return [_sanitize_prompt(p) for p in args.prompts if p.strip()]
    if args.prompt and args.prompt.strip():
        return [_sanitize_prompt(args.prompt)]
    raise SystemExit("Informe --prompt ou --prompts (uma ou mais frases).")


def _decode_tokens_to_audio(generated_ids: torch.Tensor, snac_model: SNAC) -> torch.Tensor:
    token_to_find = 128257
    token_to_remove = 128258

    token_indices = (generated_ids == token_to_find).nonzero(as_tuple=True)
    if len(token_indices[1]) > 0:
        last_occurrence_idx = token_indices[1][-1].item()
        cropped_tensor = generated_ids[:, last_occurrence_idx + 1 :]
    else:
        cropped_tensor = generated_ids

    processed = cropped_tensor[0][cropped_tensor[0] != token_to_remove]
    if processed.numel() < 7:
        raise RuntimeError("Tokens de audio insuficientes para decodificar WAV.")

    new_length = (processed.numel() // 7) * 7
    processed = processed[:new_length] - 128266
    code_list = processed.tolist()

    layer_1 = []
    layer_2 = []
    layer_3 = []
    for i in range((len(code_list) + 1) // 7):
        layer_1.append(code_list[7 * i])
        layer_2.append(code_list[7 * i + 1] - 4096)
        layer_3.append(code_list[7 * i + 2] - (2 * 4096))
        layer_3.append(code_list[7 * i + 3] - (3 * 4096))
        layer_2.append(code_list[7 * i + 4] - (4 * 4096))
        layer_3.append(code_list[7 * i + 5] - (5 * 4096))
        layer_3.append(code_list[7 * i + 6] - (6 * 4096))

    cb = int(getattr(snac_model, "codebook_size", 4096))
    hi = cb - 1

    def _clamp(seq: list[int]) -> list[int]:
        return [max(0, min(hi, int(v))) for v in seq]

    layer_1 = _clamp(layer_1)
    layer_2 = _clamp(layer_2)
    layer_3 = _clamp(layer_3)

    codes = [
        torch.tensor(layer_1, dtype=torch.long).unsqueeze(0),
        torch.tensor(layer_2, dtype=torch.long).unsqueeze(0),
        torch.tensor(layer_3, dtype=torch.long).unsqueeze(0),
    ]
    return snac_model.decode(codes)


def _save_wav(audio_tensor: torch.Tensor, output_path: Path) -> None:
    audio = audio_tensor.detach().squeeze().cpu().float().numpy()
    audio = audio.clip(-1.0, 1.0)
    audio_int16 = (audio * 32767.0).astype("int16")
    wavfile.write(str(output_path), 24000, audio_int16)


def _synthesize_one_prompt(
    spec: TTSModelSpec,
    model,
    tokenizer,
    prompt: str,
    prompt_index: int,
    args: argparse.Namespace,
    snac_model: SNAC,
) -> bool:
    try:
        print(f"[{spec.key}] Frase {prompt_index}: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
        print(f"[{spec.key}] [2/4] Preparando entrada...")
        full_prompt = f"{args.speaker}: {prompt}" if args.speaker else prompt
        encoded = tokenizer(full_prompt, return_tensors="pt")
        model_device = next(model.parameters()).device
        input_ids = encoded["input_ids"].to(model_device)
        start_token = torch.tensor([[128259]], dtype=torch.int64, device=model_device)
        end_tokens = torch.tensor([[128009, 128260]], dtype=torch.int64, device=model_device)
        input_ids = torch.cat([start_token, input_ids, end_tokens], dim=1)
        attention_mask = torch.ones_like(input_ids, dtype=torch.int64)

        print(f"[{spec.key}] [3/4] Gerando tokens de audio...")
        generation_kwargs = {
            "max_length": int(input_ids.shape[1] + args.max_audio_tokens),
            "do_sample": not args.no_sample,
            "repetition_penalty": 1.1,
            "eos_token_id": 128258,
            "use_cache": True,
            "max_time": args.max_time,
        }
        if not args.no_sample:
            generation_kwargs["temperature"] = args.temperature
            generation_kwargs["top_p"] = args.top_p

        t_gen = time.monotonic()
        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
        print(
            f"[{spec.key}] [3/4] OK em {time.monotonic() - t_gen:.1f}s (tokens={generated_ids.shape[1]})"
        )

        print(f"[{spec.key}] [4/4] Decodificando e salvando WAV...")
        audio_tensor = _decode_tokens_to_audio(generated_ids, snac_model)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if getattr(args, "fixed_output_prefix", None):
            stem = args.fixed_output_prefix.strip()
            output_path = output_dir / f"{stem}_frase{prompt_index:02d}.wav"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / f"{spec.key}_p{prompt_index}_{timestamp}.wav"
        _save_wav(audio_tensor, output_path)
        print(f"[{spec.key}] WAV salvo em: {output_path.resolve()}")
        return True
    except Exception as err:
        print(f"[{spec.key}] ERRO: {err}")
        print(
            f"[{spec.key}] Dica: aumente --max-audio-tokens (ex: 800) e --max-time (ex: 900)."
        )
        return False


def synthesize_model_for_prompts(
    spec: TTSModelSpec, prompts: list[str], args: argparse.Namespace, snac_model: SNAC
) -> int:
    print("=" * 80)
    print(f"[{spec.key}] Iniciando inferencia TTS ({len(prompts)} frase(s))")
    try:
        t0 = time.monotonic()
        print(f"[{spec.key}] [1/4] Carregando modelo TTS...")
        model, tokenizer = _load_tts_model(spec)
        print(f"[{spec.key}] [1/4] OK em {time.monotonic() - t0:.1f}s")
    except Exception as err:
        print(f"[{spec.key}] ERRO ao carregar modelo: {err}")
        return 0

    ok = 0
    for idx, prompt in enumerate(prompts, start=1):
        ok += int(_synthesize_one_prompt(spec, model, tokenizer, prompt, idx, args, snac_model))

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def main() -> int:
    args = parse_args()
    args.model = args.model.lower().strip()
    valid_models = {"lgris", "artoo", "all", "custom"}
    if args.model not in valid_models:
        raise SystemExit(f"--model invalido: {args.model}. Use: lgris, artoo, all, custom.")

    custom_spec = None
    if args.model == "custom":
        if not args.adapter_path:
            raise SystemExit("Modo custom exige --adapter-path.")
        custom_spec = TTSModelSpec(
            key=args.adapter_name.strip() or "custom",
            adapter_repo=args.adapter_path,
            base_model_override=args.base_model,
        )

    prompts = _resolve_prompts(args)
    print_runtime_info()
    print(f"[INFO] {len(prompts)} frase(s) para sintetizar.")
    print("[INFO] Carregando decoder SNAC (hubertsiuzdak/snac_24khz)...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to("cpu")

    if args.model == "all":
        specs = [TTS_MODELS["lgris"], TTS_MODELS["artoo"]]
    elif args.model == "custom":
        specs = [custom_spec]
    else:
        specs = [TTS_MODELS[args.model]]

    total_ok = 0
    total_jobs = len(specs) * len(prompts)
    for spec in specs:
        total_ok += synthesize_model_for_prompts(spec, prompts, args, snac_model)

    print("=" * 80)
    print(f"Arquivos gerados com sucesso: {total_ok}/{total_jobs}")
    return 0 if total_ok == total_jobs else 1


if __name__ == "__main__":
    sys.exit(main())
