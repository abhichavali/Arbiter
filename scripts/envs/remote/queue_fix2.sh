#!/usr/bin/env bash
# Re-run 3 skills that crashed before training: dangling predecessor references (descend_around_obj,
# coarse_reapproach_obj -> scripted reach_above) and a success template using a float param only given as a default
# (now filled from param_defaults). Infrastructure fixes, uniform; not re-authors.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
M=/workspace/runs/envs/skills/mass; V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
until grep -q REAUTHOR2_DONE $L/reauthor2.log 2>/dev/null; do sleep 120; done
for s in carry_high_above_dest retreat_empty_gripper_to_safe_height pick_and_place_on_high_dest; do
  k=1; while [ -e $M/train/${s}_CRASHED$k ]; do k=$((k+1)); done
  mv $M/train/$s $M/train/${s}_CRASHED$k 2>/dev/null; mv $M/train/$s.log $M/train/${s}_CRASHED$k.log 2>/dev/null
  $COVE_PY scripts/envs/skill_pipeline.py --dir $M --only $s --recipe_extra="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt" >> $L/mass_fix2.log 2>&1
done
echo FIX2_DONE >> $L/mass_fix2.log
