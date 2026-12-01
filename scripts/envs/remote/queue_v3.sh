#!/usr/bin/env bash
# Settle-window pilot retrain (boss 2026-12-01): hover -> grasp from RL hover -> place from RL hover+grasp, then the
# nominal + perturbed seam chain; then (if the chain clears the bar) mass production is queued by queue_mass.sh.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
$COVE_PY scripts/envs/skill_pipeline.py --dir $V --only hover_aligned_for_grasp > $L/v3_hover.log 2>&1
H=$V/train/hover_aligned_for_grasp/policy.pt
$COVE_PY scripts/envs/skill_pipeline.py --dir $V --only grasp_and_lift --recipe_extra="--rl_prefix reach_above=hover_aligned_for_grasp:$H" > $L/v3_grasp.log 2>&1
G=$V/train/grasp_and_lift/policy.pt
$COVE_PY scripts/envs/skill_pipeline.py --dir $V --only place_at_destination --recipe_extra="--rl_prefix reach_above=hover_aligned_for_grasp:$H,grasp=grasp_and_lift:$G" > $L/v3_place.log 2>&1
$COVE_PY scripts/envs/seam_check.py --pilot $V --n 64 --video 3 --out /workspace/runs/envs/seam_v3 > $L/seam_v3.log 2>&1
echo V3_DONE >> $L/seam_v3.log
