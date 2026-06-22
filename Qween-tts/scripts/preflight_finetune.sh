#!/usr/bin/env bash
# Quick checks before a multi-day train. Exit 0 = OK to start finetune.sh.
set -euo pipefail

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
fail() { echo "[$(ts)] PREFLIGHT FAIL: $*" >&2; exit 1; }
ok() { echo "[$(ts)] PREFLIGHT OK: $*"; }

ROOT="/workspace"
cd "${ROOT}"

echo "[$(ts)] ========== PREFLIGHT =========="

# 1) Shell scripts must be LF (CR breaks: set -o pipefail)
for sh in scripts/finetune.sh scripts/test_checkpoint_smoke.sh scripts/preflight_finetune.sh; do
  [[ -f "${sh}" ]] || fail "missing ${sh}"
  if grep -q $'\r' "${sh}"; then
    fail "${sh} has CRLF line endings — run scripts/windows/Normalize-ShellScripts.ps1 or git add --renormalize"
  fi
  bash -n "${sh}" || fail "bash -n ${sh}"
done
ok "shell scripts LF + syntax"

# 2) Trainer + dataset module
python -c "
import ast, sys
from pathlib import Path
ast.parse(Path('scripts/sft_12hz_train.py').read_text(encoding='utf-8'))
import importlib.util
spec = importlib.util.spec_from_file_location('d', '/opt/Qwen3-TTS/finetuning/dataset.py')
assert spec and spec.loader, 'missing /opt/Qwen3-TTS/finetuning/dataset.py'
" || fail "python import / syntax"
ok "sft_12hz_train.py + dataset.py"

# 3) HF init path resolves to local dir (same as checkpoint copytree)
python -c "
import os, sys
sys.path.insert(0, '/workspace/scripts')
from sft_12hz_train import _resolve_init_model_dir
p = os.environ.get('INIT_MODEL_PATH', 'Qwen/Qwen3-TTS-12Hz-1.7B-Base')
d = _resolve_init_model_dir(p)
assert os.path.isdir(d), d
assert os.path.isfile(os.path.join(d, 'config.json')), d
print('init_local=', d)
" || fail "HF init_model_path → local directory"
ok "init_model_path resolves for copytree"

# 4) save_top_k vs steps (pb_001 scale)
python -c "
import json, os
run_name = os.environ.get('RUN_NAME', 'pb_001')
codes = f'/workspace/experiments/{run_name}/prep/train_with_codes.jsonl'
if not os.path.isfile(codes):
    print('skip save_top_k math (no codes jsonl yet)')
else:
    n = sum(1 for line in open(codes, encoding='utf-8') if line.strip())
    batch = int(os.environ.get('BATCH_SIZE', '2'))
    epochs = int(os.environ.get('NUM_EPOCHS', '1'))
    every = int(os.environ.get('SAVE_EVERY_STEPS', '5000'))
    topk = int(os.environ.get('SAVE_TOP_K', '5'))
    steps = (n + batch - 1) // batch
    step_ckpts = steps // every if every > 0 else 0
    need = epochs + step_ckpts * epochs
    assert topk >= need, f'SAVE_TOP_K={topk} < need {need} (steps/epoch≈{steps}, step_ckpts/epoch≈{step_ckpts})'
    print(f'samples={n} steps/epoch≈{steps} step_ckpts/epoch≈{step_ckpts} need_save_top_k>={need} have={topk}')
" || fail "SAVE_TOP_K too small for this dataset"
ok "SAVE_TOP_K sufficient"

# 5) Resume sentinels when RESUME_EXPERIMENT=1
if [[ "${RESUME_EXPERIMENT:-0}" == "1" ]]; then
  rn="${RUN_NAME:-pb_001}"
  prep="/workspace/experiments/${rn}/prep"
  [[ -f "${prep}/dataset_stats.json" ]] || fail "RESUME: missing ${prep}/dataset_stats.json"
  [[ -s "${prep}/train_with_codes.jsonl" ]] || fail "RESUME: empty train_with_codes.jsonl"
  ok "resume prep sentinels"
fi

echo "[$(ts)] ========== PREFLIGHT PASSED =========="
