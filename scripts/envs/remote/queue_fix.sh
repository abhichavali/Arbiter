#!/usr/bin/env bash
# Re-run the 2 skills whose training crashed before starting (start case referenced an unavailable predecessor:
# grasp_and_lift, grasp_low_cup_or_box_and_lift); fixed uniformly by train.py's scripted substitution. Not re-authors.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
M=/workspace/runs/envs/skills/mass; V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
until grep -q MASS_DONE $L/mass_gate.log 2>/dev/null; do sleep 120; done
for s in carry_high_above_dest regrasp_slipped_obj_on_counter_and_lift; do
  mv $M/train/$s $M/train/${s}_CRASHED1 2>/dev/null; mv $M/train/$s.log $M/train/${s}_CRASHED1.log 2>/dev/null
  $COVE_PY scripts/envs/skill_pipeline.py --dir $M --only $s --recipe_extra="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt" >> $L/mass_fix.log 2>&1
done
echo FIX_DONE >> $L/mass_fix.log
