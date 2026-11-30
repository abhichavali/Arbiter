#!/usr/bin/env bash
# Train one LeRobot policy on the VLA demo dataset (venv_vla). Every argument after NAME is passed to lerobot-train.
#   bash scripts/vla/train.sh NAME DATASET_ROOT --policy.type=act --policy.chunk_size=50 --steps=60000 --batch_size=32
set -uo pipefail
NAME=$1; DS=$2; shift 2
export HF_HOME=/workspace/.cache/huggingface PYTHONUNBUFFERED=1 COVE_AV_THREADS=${COVE_AV_THREADS:-2}
L=/workspace/logs/vla; O=/workspace/runs/vla/train/$NAME
mkdir -p $L /workspace/runs/vla/train
echo "$(date -u) [cove.vla.train_entry = lerobot-train + dav1d threads $COVE_AV_THREADS] lerobot-train --dataset.repo_id=local/cove_vla --dataset.root=$DS --output_dir=$O --job_name=$NAME --policy.push_to_hub=false $*" | tee $L/train_${NAME}.cmd
T0=$(date +%s)
PYTHONPATH=/workspace/cove_vla /workspace/venv_vla/bin/python -m cove.vla.train_entry --dataset.repo_id=local/cove_vla --dataset.root=$DS --output_dir=$O --job_name=$NAME \
  --policy.push_to_hub=false --policy.device=cuda "$@" > $L/train_${NAME}.log 2>&1
RC=$?
echo "train $NAME exit $RC gpu_h $(python3 -c "print(round(($(date +%s)-$T0)/3600,3))") $(date -u)" | tee -a $L/train_${NAME}.cmd
exit $RC
