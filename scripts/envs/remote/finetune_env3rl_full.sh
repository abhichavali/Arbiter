#!/usr/bin/env bash
# VARIANT B (boss 2026-12-02, VALIDATION): full fine-tune of r2b on the env-3 rows (v13_k1_proprio2), round-two recipe
# (arbiter_v4b.yaml, 2 epochs, packed), run to its normal end with calibration. Tag env3rl_ft_full.
set -uo pipefail
M=/workspace/data/env3_rl_half/labels/v13_k1_proprio2; ARB=/workspace/venv_arbiter/bin/python; L=/workspace/logs/envs; OUT=/workspace/runs/arbiter/lora_r16_r2b_env3rl_ft_full
cd /workspace/cove_envs
OMP_NUM_THREADS=8 PYTHONPATH=/workspace/cove_envs $ARB -m cove.arbiter.train_lora --config configs/arbiter_v4b.yaml \
  --train $M/train.jsonl --val $M/val.jsonl --out $OUT --init-adapter /workspace/runs/arbiter/lora_r16_r2b/final > $L/env3rl_ft_full.log 2>&1
echo "ft_full exit $? $(date -u +%H:%M)" >> $L/env3rl_ft_full.log
md5sum $OUT/final/adapter.safetensors >> $L/env3rl_ft_full.log
echo FT_FULL_DONE >> $L/env3rl_ft_full.log
