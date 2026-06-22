import argparse
import json

from qwen_tts import Qwen3TTSTokenizer

from logutil import log, phase


BATCH_INFER_NUM = 32


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--tokenizer_model_path", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    ap.add_argument("--input_jsonl", type=str, required=True)
    ap.add_argument("--output_jsonl", type=str, required=True)
    args = ap.parse_args()

    phase("PREP: tokenizer encode → audio_codes")
    log(f"device={args.device} tokenizer={args.tokenizer_model_path}")
    log(f"loading tokenizer…")
    tokenizer = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_model_path, device_map=args.device)
    log("tokenizer loaded")

    total_lines = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_lines.append(json.loads(line))

    n_total = len(total_lines)
    log(f"input_jsonl: {args.input_jsonl} (samples={n_total}) batch_size={BATCH_INFER_NUM}")

    final_lines = []
    batch_lines = []
    batch_audios = []
    for line in total_lines:
        batch_lines.append(line)
        batch_audios.append(line["audio"])

        if len(batch_lines) >= BATCH_INFER_NUM:
            enc_res = tokenizer.encode(batch_audios)
            for code, obj in zip(enc_res.audio_codes, batch_lines):
                obj["audio_codes"] = code.cpu().tolist()
                final_lines.append(obj)
            batch_lines.clear()
            batch_audios.clear()
            log(f"PREP codes progress: encoded {len(final_lines)}/{n_total} samples")

    if batch_audios:
        enc_res = tokenizer.encode(batch_audios)
        for code, obj in zip(enc_res.audio_codes, batch_lines):
            obj["audio_codes"] = code.cpu().tolist()
            final_lines.append(obj)
        log(f"PREP codes progress: encoded {len(final_lines)}/{n_total} samples (final batch)")

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for obj in final_lines:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    log(f"PREP done: train_with_codes → {args.output_jsonl} (n={len(final_lines)})")
    phase("PREP: tokenizer stage finished")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("prepare_codes")
    raise SystemExit(main_guard(main, "prepare_codes"))

