#!/usr/bin/env bash
# Boss priority order (2026-12-01) for the second stream; every trained spec passes PREFLIGHT first; no new training
# starts after DEADLINE (skill-production cap 24 GPU-h). Stream A (env_reauthor) runs grasp_and_lift_r1, place_r1.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
M=/workspace/runs/envs/skills/mass; R=/workspace/runs/envs/skills/reauthor; V=/workspace/runs/envs/skills/v3; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
DEADLINE=$(date -u -d "2026-12-01 21:30" +%s)
RECIPE="--scene kitchen --teacher_library cove.skills.round2_library:library_upright_trained --robust recipe_env3 --num_envs 64 --rollout_steps 32 --teacher_iters 450 --early_stop 0.85 --student_iters 100 --eval_episodes 256"
until grep -q FIX_DONE $L/mass_fix.log 2>/dev/null; do sleep 60; done
# retroactive preflight on the five 0.0 / near-0 failures (evidence only)
for s in grasp_tall_cylinder_and_lift grasp_box_by_long_sides_and_lift recenter_held_obj_over_dest_after_ee_bump lift_clear_of_placed_obj recover_tipped_and_place_on_high_dest; do
  mkdir -p $M/preflight_retro/$s
  $COVE_PY -m cove.skills.rl.train --spec $M/verified/$s.json --out $M/preflight_retro/$s $RECIPE $H --preflight > $M/preflight_retro/$s/preflight.log 2>&1
done
echo RETRO_PREFLIGHT_DONE >> $L/prio.log
run() { d=$1; s=$2
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "DEADLINE: not started $s" >> $L/prio.log; return; }
  if [ -e $d/train/$s ]; then k=1; while [ -e $d/train/${s}_CRASHED$k ]; do k=$((k+1)); done
    mv $d/train/$s $d/train/${s}_CRASHED$k; mv $d/train/$s.log $d/train/${s}_CRASHED$k.log 2>/dev/null; fi
  $COVE_PY scripts/envs/skill_pipeline.py --dir $d --only $s --recipe_extra="$H" >> $L/prio.log 2>&1; }
run $M carry_high_above_dest
run $M retreat_empty_gripper_to_safe_height
run $R grasp_tall_cylinder_and_lift_r1
run $R grasp_box_by_long_sides_and_lift_r1
run $M pick_and_place_on_high_dest
echo PRIO_DONE >> $L/prio.log
