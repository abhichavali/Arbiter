#!/usr/bin/env bash
# Last in the boss's priority order: re-authors (Sonnet-diagnosed) of recenter / recover_tipped and lift_clear_r1,
# each only if preflight passes and before the 24 GPU-h deadline.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
R=/workspace/runs/envs/skills/reauthor; V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
DEADLINE=$(date -u -d "2026-12-01 21:30" +%s)
until grep -q "REAUTHOR_DONE" $L/reauthor_place.log 2>/dev/null; do sleep 120; done   # stream A free
for s in carry_high_above_dest_r1 lift_clear_of_placed_obj_r1 recenter_held_obj_over_dest_after_ee_bump_r1 recover_tipped_and_place_on_high_dest_r1; do
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "DEADLINE: not started $s" >> $L/prio2.log; continue; }
  $COVE_PY scripts/envs/skill_pipeline.py --dir $R --only $s --recipe_extra="$H" >> $L/prio2.log 2>&1
done
echo PRIO2_DONE >> $L/prio2.log
