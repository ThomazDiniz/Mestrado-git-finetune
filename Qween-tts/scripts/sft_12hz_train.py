import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone

import torch
from accelerate import Accelerator
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig


# We reuse upstream dataset helpers by importing from the vendored repo clone if present.
# As a fallback, we import from the pip package layout (qwen_tts doesn't ship finetuning dataset).
def _import_dataset():
    # Prefer: /opt/Qwen3-TTS/finetuning/dataset.py (cloned in the Dockerfile)
    import importlib.util

    candidate = "/opt/Qwen3-TTS/finetuning/dataset.py"
    if os.path.exists(candidate):
        spec = importlib.util.spec_from_file_location("qwen3tts_finetune_dataset", candidate)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore
            return mod
    raise RuntimeError(
        "Could not locate upstream finetuning dataset.py. "
        "Expected /opt/Qwen3-TTS/finetuning/dataset.py (did the Docker build clone Qwen3-TTS?)."
    )


target_speaker_embedding = None


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_init_model_dir(init_model_path: str) -> str:
    """Return a local directory suitable for shutil.copytree (HF hub IDs → cache snapshot)."""
    if os.path.isdir(init_model_path):
        return os.path.abspath(init_model_path)
    from huggingface_hub import snapshot_download

    return snapshot_download(init_model_path)


def _write_checkpoint(
    *,
    accelerator: Accelerator,
    model: torch.nn.Module,
    init_model_dir: str,
    output_model_path: str,
    checkpoint_name: str,
    speaker_name: str,
) -> str:
    global target_speaker_embedding

    output_dir = os.path.join(output_model_path, checkpoint_name)
    shutil.copytree(init_model_dir, output_dir, dirs_exist_ok=True)

    input_config_file = os.path.join(init_model_dir, "config.json")
    output_config_file = os.path.join(output_dir, "config.json")
    with open(input_config_file, "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    config_dict["tts_model_type"] = "custom_voice"
    talker_config = config_dict.get("talker_config", {})
    talker_config["spk_id"] = {speaker_name: 3000}
    talker_config["spk_is_dialect"] = {speaker_name: False}
    config_dict["talker_config"] = talker_config
    with open(output_config_file, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    unwrapped_model = accelerator.unwrap_model(model)
    state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

    drop_prefix = "speaker_encoder"
    for k in [k for k in state_dict.keys() if k.startswith(drop_prefix)]:
        del state_dict[k]

    if target_speaker_embedding is None:
        raise RuntimeError("target_speaker_embedding is unset; run at least one training step before saving.")

    weight = state_dict["talker.model.codec_embedding.weight"]
    state_dict["talker.model.codec_embedding.weight"][3000] = (
        target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
    )
    save_path = os.path.join(output_dir, "model.safetensors")
    save_file(state_dict, save_path)
    accelerator.print(
        f"[{_ts()}] CHECKPOINT: wrote {output_dir} (model.safetensors, speaker={speaker_name})"
    )
    return output_dir


def _retain_checkpoints(accelerator: Accelerator, saved: list[str], save_top_k: int) -> None:
    while len(saved) > save_top_k:
        to_remove = saved.pop(0)
        try:
            shutil.rmtree(to_remove)
            accelerator.print(f"Removed old checkpoint (retention): {to_remove}")
        except Exception as e:
            accelerator.print(f"Failed to remove old checkpoint {to_remove}: {e}")


def main() -> int:
    global target_speaker_embedding

    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--output_model_path", type=str, default="output")
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--num_epochs", type=int, default=1)
    ap.add_argument("--speaker_name", type=str, default="speaker_test")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--attn_implementation", type=str, default="sdpa")
    ap.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--save_top_k", type=int, default=6)
    ap.add_argument(
        "--save_every_steps",
        type=int,
        default=5000,
        help="Save checkpoint every N dataloader steps (0 = disabled; epoch-end save always runs).",
    )
    ap.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Stop after this many dataloader steps (still saves checkpoint at epoch end). For smoke tests.",
    )
    args = ap.parse_args()

    os.makedirs(args.output_model_path, exist_ok=True)

    init_model_dir = _resolve_init_model_dir(args.init_model_path)

    mixed_precision = "no"
    dtype = torch.float32
    if args.precision == "bf16":
        mixed_precision = "bf16"
        dtype = torch.bfloat16
    elif args.precision == "fp16":
        mixed_precision = "fp16"
        dtype = torch.float16

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision=mixed_precision,
        log_with="tensorboard",
        project_dir=os.path.join(args.output_model_path, "tensorboard"),
    )

    dataset_mod = _import_dataset()
    TTSDataset = dataset_mod.TTSDataset

    accelerator.print(f"[{_ts()}] TRAIN: loading weights from {args.init_model_path} (dtype={dtype})…")
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.init_model_path,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
    )
    accelerator.print(f"[{_ts()}] TRAIN: weights loaded")
    config = AutoConfig.from_pretrained(args.init_model_path)

    with open(args.train_jsonl, "r", encoding="utf-8") as f:
        train_data = [json.loads(line) for line in f if line.strip()]

    accelerator.print(
        f"[{_ts()}] TRAIN: start | jsonl={args.train_jsonl} samples={len(train_data)} "
        f"init={args.init_model_path} init_local={init_model_dir} out={args.output_model_path}"
    )
    accelerator.print(
        f"[{_ts()}] TRAIN: hparams epochs={args.num_epochs} batch={args.batch_size} "
        f"grad_accum={args.grad_accum} lr={args.lr} log_every={args.log_every} "
        f"precision={args.precision} attn={args.attn_implementation} workers={args.num_workers} "
        f"save_top_k={args.save_top_k} save_every_steps={args.save_every_steps} "
        f"speaker={args.speaker_name}"
        + (f" max_train_steps={args.max_train_steps}" if args.max_train_steps is not None else "")
    )

    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(qwen3tts.model, optimizer, train_dataloader)
    model.train()

    steps_per_epoch = len(train_dataloader)
    step_ckpts_per_epoch = (
        steps_per_epoch // args.save_every_steps if args.save_every_steps > 0 else 0
    )
    min_checkpoints = args.num_epochs + step_ckpts_per_epoch * args.num_epochs
    if args.save_top_k < min_checkpoints:
        raise ValueError(
            f"save_top_k ({args.save_top_k}) must be >= {min_checkpoints} "
            f"(num_epochs={args.num_epochs} + ~{step_ckpts_per_epoch} step saves/epoch × epochs). "
            "Increase SAVE_TOP_K or lower SAVE_EVERY_STEPS."
        )
    accelerator.print(
        f"[{_ts()}] TRAIN: dataloader ready | steps_per_epoch={steps_per_epoch} "
        f"(effective batch ≈ {args.batch_size * args.grad_accum}) "
        f"| expected step checkpoints/epoch≈{step_ckpts_per_epoch}"
    )
    accelerator.print(
        f"[{_ts()}] TRAIN: tensorboard dir={os.path.join(args.output_model_path, 'tensorboard')}"
    )

    saved_checkpoints: list[str] = []

    for epoch in range(args.num_epochs):
        accelerator.print(
            f"[{_ts()}] TRAIN: —— epoch {epoch + 1}/{args.num_epochs} —— "
            f"({steps_per_epoch} optimizer steps expected)"
        )
        t0 = time.time()
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                input_ids = batch["input_ids"]
                codec_ids = batch["codec_ids"]
                ref_mels = batch["ref_mels"]
                text_embedding_mask = batch["text_embedding_mask"]
                codec_embedding_mask = batch["codec_embedding_mask"]
                attention_mask = batch["attention_mask"]
                codec_0_labels = batch["codec_0_labels"]
                codec_mask = batch["codec_mask"]

                speaker_embedding = model.speaker_encoder(ref_mels.to(model.device).to(model.dtype)).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                input_text_embedding = model.talker.model.text_embedding(input_text_ids) * text_embedding_mask
                input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                for i in range(1, 16):
                    codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                outputs = model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=True,
                )

                hidden_states = outputs.hidden_states[0][-1]
                talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                talker_codec_ids = codec_ids[codec_mask]

                sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(
                    talker_codec_ids, talker_hidden_states
                )

                loss = outputs.loss + 0.3 * sub_talker_loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                optimizer.zero_grad()

            global_step = epoch * steps_per_epoch + step
            if step % args.log_every == 0 or step == 0:
                accelerator.print(
                    f"[{_ts()}] TRAIN: epoch {epoch} step {step + 1}/{steps_per_epoch} "
                    f"global_step≈{global_step} loss={loss.item():.4f}"
                )

            completed_step = global_step + 1
            if (
                args.save_every_steps > 0
                and completed_step % args.save_every_steps == 0
                and accelerator.is_main_process
            ):
                ckpt_name = f"checkpoint-step-{completed_step:06d}"
                out = _write_checkpoint(
                    accelerator=accelerator,
                    model=model,
                    init_model_dir=init_model_dir,
                    output_model_path=args.output_model_path,
                    checkpoint_name=ckpt_name,
                    speaker_name=args.speaker_name,
                )
                saved_checkpoints.append(out)
                _retain_checkpoints(accelerator, saved_checkpoints, args.save_top_k)

            if args.max_train_steps is not None and (step + 1) >= args.max_train_steps:
                accelerator.print(
                    f"[{_ts()}] TRAIN: max_train_steps={args.max_train_steps} reached — ending epoch early"
                )
                break

        epoch_s = time.time() - t0
        accelerator.print(
            f"[{_ts()}] TRAIN: epoch {epoch} finished in {epoch_s:.1f}s "
            f"({steps_per_epoch} steps)"
        )

        if accelerator.is_main_process:
            output_dir = _write_checkpoint(
                accelerator=accelerator,
                model=model,
                init_model_dir=init_model_dir,
                output_model_path=args.output_model_path,
                checkpoint_name=f"checkpoint-epoch-{epoch:03d}",
                speaker_name=args.speaker_name,
            )
            saved_checkpoints.append(output_dir)
            _retain_checkpoints(accelerator, saved_checkpoints, args.save_top_k)

    accelerator.print(
        f"[{_ts()}] TRAIN: all epochs complete | kept checkpoints ≤{args.save_top_k} "
        f"(see {args.output_model_path})"
    )
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("sft_12hz_train")
    raise SystemExit(main_guard(main, "sft_12hz_train"))

