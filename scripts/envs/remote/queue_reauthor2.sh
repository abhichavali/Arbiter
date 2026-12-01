#!/usr/bin/env bash
# Re-author attempts (one each) for the two mass skills that never trained (teacher success 0.0 for 450 iterations).
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
V=/workspace/runs/envs/skills/v3; R=/workspace/runs/envs/skills/reauthor; L=/workspace/logs/envs
until grep -q FIX_DONE $L/mass_fix.log 2>/dev/null; do sleep 120; done
for s in grasp_tall_cylinder_and_lift_r1 grasp_box_by_long_sides_and_lift_r1; do
  $COVE_PY scripts/envs/skill_pipeline.py --dir $R --only $s --recipe_extra="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt" >> $L/reauthor2.log 2>&1
done
echo REAUTHOR2_DONE >> $L/reauthor2.log
