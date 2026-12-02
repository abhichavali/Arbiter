#!/usr/bin/env bash
# Final seam chains (variant launcher with optional TASKS arg 3) (boss 2026-12-01): nominal + perturbed, 64 eps/task, same episode seeds for every chain,
# per-episode log on. Args: OUTNAME CHAIN (comma list rl:<skill>:<policy.pt> | scr:<scripted>)
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
OUT=/workspace/runs/envs/seam_final/$1; mkdir -p $OUT
echo "seam start $1 $(date -u +%H:%M) chain=$2" >> /workspace/logs/envs/seam_final.log
$COVE_PY scripts/envs/seam_check.py --pilot /workspace/runs/envs/skills/pilot --n 64 --out $OUT --video 0 \
  --chain "$2" --episode_log on ${3:+--tasks $3} < /dev/null >> /workspace/logs/envs/seam_final_$1.log 2>&1
echo "seam done $1 $(date -u +%H:%M) rc=$?" >> /workspace/logs/envs/seam_final.log
