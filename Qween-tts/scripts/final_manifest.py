import argparse
import json
import os
from datetime import datetime, timezone

from logutil import log, phase


def list_files(root: str) -> list[str]:
    out: list[str] = []
    if not os.path.exists(root):
        return out
    for base, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(base, fn)
            out.append(os.path.relpath(p, root))
    out.sort()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--artifacts_dir", required=True)
    ap.add_argument("--inference_dir", required=True)
    args = ap.parse_args()

    phase("FINAL: outputs manifest")
    log(f"scanning prep/run/artifacts/inference under {args.exp_dir}")

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exp_dir": args.exp_dir,
        "contents": {
            "prep": list_files(args.prep_dir),
            "run": list_files(args.run_dir),
            "artifacts": list_files(args.artifacts_dir),
            "inference": list_files(args.inference_dir),
        },
    }
    out_path = os.path.join(args.exp_dir, "outputs_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    for k, v in manifest["contents"].items():
        log(f"manifest {k}: {len(v)} file(s)")
    log(f"wrote {out_path}")
    phase("FINAL: pipeline summary written")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("final_manifest")
    raise SystemExit(main_guard(main, "final_manifest"))

