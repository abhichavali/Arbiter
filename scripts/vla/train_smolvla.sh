#!/usr/bin/env bash
# SmolVLA fine-tune = the documented command (huggingface.co/docs/lerobot/en/smolvla, checked 2026-11-30):
#   lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=... --rename_map='{...: camera1, ...: camera2}'
#     --batch_size=64 --steps=20000 --output_dir=... --job_name=... --policy.device=cuda
# Deviations (all recorded in the run log): local dataset (--dataset.root, no Hub), --policy.push_to_hub=false and no
# trackio; cove.vla.train_entry = lerobot-train with PyAV/dav1d decode threads capped (box pids limit); DataLoader
# --num_workers (loader only); extra args after DS (e.g. --steps / --batch_size for variants) are appended and logged.
#   bash scripts/vla/train_smolvla.sh NAME DATASET_ROOT [extra lerobot-train args]
set -uo pipefail
NAME=$1; DS=$2; shift 2
exec bash /workspace/cove_vla/scripts/vla/train.sh $NAME $DS --policy.path=lerobot/smolvla_base \
  '--rename_map={"observation.images.head_left": "observation.images.camera1", "observation.images.head_right": "observation.images.camera2"}' \
  --batch_size=64 --steps=20000 --num_workers=16 --save_freq=5000 --log_freq=100 "$@"
