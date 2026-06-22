import argparse
import json
import os
from datetime import datetime, timezone

from logutil import log, phase


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--init_model_path", required=True)
    ap.add_argument("--tokenizer_model_path", required=True)
    ap.add_argument("--speaker_name", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--num_epochs", required=True)
    ap.add_argument("--batch_size", required=True)
    ap.add_argument("--accum", required=True)
    ap.add_argument("--lr", required=True)
    ap.add_argument("--num_workers", required=True)
    ap.add_argument("--log_every", required=True)
    ap.add_argument("--attn_impl", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--save_top_k", required=True)
    ap.add_argument("--save_every_steps", default="5000")
    args = ap.parse_args()

    phase("INIT: run_manifest.json (resolved env)")
    exp_dir = args.exp_dir
    os.makedirs(exp_dir, exist_ok=True)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exp_dir": exp_dir,
        "dataset_dir": args.dataset_dir,
        "models": {
            "init_model_path": args.init_model_path,
            "tokenizer_model_path": args.tokenizer_model_path,
        },
        "train": {
            "speaker_name": args.speaker_name,
            "device": args.device,
            "num_epochs": int(args.num_epochs),
            "batch_size": int(args.batch_size),
            "accum": int(args.accum),
            "lr": float(args.lr),
            "num_workers": int(args.num_workers),
            "log_every": int(args.log_every),
            "attn_impl": args.attn_impl,
            "precision": args.precision,
            "save_top_k": int(args.save_top_k),
            "save_every_steps": int(args.save_every_steps),
        },
    }

    out_path = os.path.join(exp_dir, "run_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    log(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("write_run_manifest")
    raise SystemExit(main_guard(main, "write_run_manifest"))

