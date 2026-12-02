#!/usr/bin/env bash
# Env-3 Arbiter stage (boss 2026-12-02): ONE fine-tune of r2b on the env-3 rows only, round-two recipe (arbiter_v4b.yaml:
# r16, 2 epochs, packed, images + proprio), init from lora_r16_r2b/final. VALIDATION stage.
#   finetune_env3rl.sh <labels dir (with train.jsonl / val.jsonl)>
set -uo pipefail
M=$1; ARB=/workspace/venv_arbiter/bin/python; L=/workspace/logs/envs; OUT=/workspace/runs/arbiter/lora_r16_r2b_env3rl_ft
cd /workspace/cove_envs
OMP_NUM_THREADS=8 PYTHONPATH=/workspace/cove_envs $ARB -m cove.arbiter.train_lora --config configs/arbiter_v4b.yaml \
  --train $M/train.jsonl --val $M/val.jsonl --out $OUT --init-adapter /workspace/runs/arbiter/lora_r16_r2b/final --max-steps 2105 > $L/env3rl_ft.log 2>&1
echo "ft exit $? $(date -u +%H:%M)" >> $L/env3rl_ft.log
md5sum $OUT/final/adapter.safetensors >> $L/env3rl_ft.log
echo FT_DONE >> $L/env3rl_ft.log
