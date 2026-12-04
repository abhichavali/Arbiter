#!/usr/bin/env bash
# training chain after v3b: v4b (images + proprioception) then v4a (aux privileged targets, training only)
set -uo pipefail
cd /workspace/cove
L=/workspace/logs/pipeline
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
until grep -q V3B_DONE $L/v3b.log 2>/dev/null && ! tmux has-session -t =v3b 2>/dev/null; do sleep 60; done
tr() { name=$1 cfg=$2 M=$3 OUT=$4
  echo "$name start $(date)"; wc -l $M/train.jsonl
  OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 $ARB -m cove.arbiter.train_lora --config $cfg --train $M/train.jsonl --val $M/val.jsonl --out $OUT > $L/lora_$name.log 2>&1; echo "$name exit $? $(date)"
  [ -d $OUT/best ] && cp $OUT/final/temperatures.json $OUT/best/ 2>/dev/null
  echo "${name^^}_DONE"; }
tr v4b configs/arbiter_v4b.yaml /workspace/data/merged_v3/labels/v13proprio /workspace/runs/arbiter/lora_r16_v4b_proprio
tr v4a configs/arbiter_v4a.yaml /workspace/data/merged_v3/labels/v13aux /workspace/runs/arbiter/lora_r16_v4a
echo TRAIN2_DONE
