#!/usr/bin/env bash
# retreat_r1 (re-author after failed preflight) and regrasp_r1 (re-author after 0.0 training), budget permitting.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
R=/workspace/runs/envs/skills/reauthor; V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
DEADLINE=$(date -u -d "2026-12-01 21:30" +%s)
until grep -q PRIO_DONE $L/prio.log 2>/dev/null; do sleep 120; done
for s in retreat_empty_gripper_to_safe_height_r1 regrasp_slipped_obj_on_counter_and_lift_r1; do
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "DEADLINE: not started $s" >> $L/prio3.log; continue; }
  $COVE_PY scripts/envs/skill_pipeline.py --dir $R --only $s --recipe_extra="$H" >> $L/prio3.log 2>&1
done
echo PRIO3_DONE >> $L/prio3.log
