#!/usr/bin/env bash
# Multi-draw re-score (boss 2026-12-02): SECONDARY, eval only. For each skill one extra start-bank draw at seed base
# $1 (50000 or 60000): eval_v4_s<base>_{control,noslip}.json on the same saved bank. Stops cleanly: before each skill
# it checks /workspace/runs/envs/STOP_V4 (create it to stop after the current skill).
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs/multidraw.log; BASE=$1
ORDER="hover_aligned_for_grasp hover_over_dest reapproach_pushed_obj_mid grasp_lying_obj_and_lift place_at_destination_r1 retreat_empty_gripper_to_safe_height_r1 close_on_obj_from_hover_r1 place_held_on_shelf_r1 lift_held_obj grasp_and_lift_r1 carry_held_to_above_rack_r1 grasp_tall_cylinder_and_lift_r1 release_and_open_v2pred"
for sk in $ORDER; do
  [ -f /workspace/runs/envs/STOP_V4 ] && { echo "s$BASE STOPPED before $sk $(date -u +%H:%M)" >> $L; break; }
  CMD=$(python3 -c "import json; print(json.load(open('$S/multidraw_cmds.json'))['$sk'][1])")
  echo "s$BASE start $sk $(date -u +%H:%M)" >> $L
  $COVE_PY -m $CMD --rescore --eval_variant noslip --with_control --variant_tag v4_s$BASE --variant_seed_base $BASE \
    --episode_log off < /dev/null > /workspace/logs/envs/multidraw_${sk}_$BASE.log 2>&1
  echo "s$BASE done $sk rc=$? $(date -u +%H:%M)" >> $L
done
echo "s${BASE}_DONE" >> $L
