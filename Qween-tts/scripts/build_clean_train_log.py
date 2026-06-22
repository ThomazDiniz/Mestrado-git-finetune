#!/usr/bin/env python3
"""Build a readable train.log slice (original untouched)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from logutil import log, phase

TS_LINE = re.compile(r"^\[[\d]{4}-[\d]{2}-[\d]{2}T[^\]]+\]\s+")
FETCHING = re.compile(r"^\s*Fetching \d+ files:")
PROGRESS_BAR = re.compile(r"^\s*\d+%\|")
FLASH_BANNER = re.compile(r"^\*{4,}\s*$")
DEPRECATION = re.compile(r"^`torch_dtype` is deprecated")
ACCELERATE_WARN = re.compile(r"UserWarning:.*tensorboard")
RUN_HEADER = "=== Qween-TTS finetune ==="
TRAIN_START = re.compile(r"TRAIN: start \|")
INIT_LOCAL = "init_local="
CKPT_15K = re.compile(
    r"CHECKPOINT: wrote .*/checkpoint-step-015000 \(model\.safetensors"
)


def _is_noise(line: str) -> bool:
    s = line.rstrip("\n\r")
    if not s.strip():
        return True
    if FETCHING.search(s) or PROGRESS_BAR.search(s):
        return True
    if FLASH_BANNER.match(s):
        return True
    if DEPRECATION.search(s) or ACCELERATE_WARN.search(s):
        return True
    if s.strip().startswith("Warning: flash-attn"):
        return True
    return False


def _find_run_start(lines: list[str]) -> int:
    """Last finetune header that is followed by TRAIN: start with init_local (fixed checkpoint save)."""
    last_header = 0
    for i, line in enumerate(lines):
        if RUN_HEADER in line:
            last_header = i
    for i in range(last_header, len(lines)):
        if TRAIN_START.search(lines[i]) and INIT_LOCAL in lines[i]:
            # Include ========== TRAIN ========== a few lines above if present
            for j in range(i, max(0, i - 30), -1):
                if "========== TRAIN ==========" in lines[j]:
                    return j
            return max(last_header, i - 5)
    return last_header


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file", required=True)
    ap.add_argument("--out_file", required=True)
    ap.add_argument(
        "--through_checkpoint_step",
        type=int,
        default=15000,
        help="Include log through CHECKPOINT for this global step (default 15000).",
    )
    args = ap.parse_args()

    phase("CLEAN_LOG: build trimmed train log")
    src = Path(args.log_file)
    text = src.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines(keepends=True)

    start = _find_run_start(lines)
    end = start
    ckpt_pat = re.compile(
        rf"CHECKPOINT: wrote .*/checkpoint-step-{args.through_checkpoint_step:06d} "
    )
    for i in range(start, len(lines)):
        if ckpt_pat.search(lines[i]):
            end = i
            break

    if end <= start:
        log(f"WARNING: checkpoint step {args.through_checkpoint_step} not found; using last CHECKPOINT line")
        for i in range(start, len(lines)):
            if "CHECKPOINT: wrote" in lines[i]:
                end = i

    out_lines: list[str] = []
    out_lines.append(
        f"# Clean train log derived from {src.name}\n"
        f"# Source lines {start + 1}-{end + 1} (1-based), run with init_local, "
        f"through checkpoint-step-{args.through_checkpoint_step:06d}\n"
        f"# Original log unchanged: {src}\n\n"
    )

    kept = 0
    for i in range(start, end + 1):
        line = lines[i]
        if _is_noise(line):
            continue
        out_lines.append(line if line.endswith("\n") else line + "\n")
        kept += 1

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8")
    log(f"wrote {out_path} ({kept} lines from {end - start + 1} source lines)")
    phase("CLEAN_LOG: done")
    return 0


if __name__ == "__main__":
    from logutil import log_script_start, main_guard

    log_script_start("build_clean_train_log")
    raise SystemExit(main_guard(main, "build_clean_train_log"))
