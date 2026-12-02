#!/usr/bin/env bash
# SECONDARY eval variant eval_v3_noslip (boss 2026-12-02) on every eval_v2-era trained policy, eval only (--rescore
# --eval_variant noslip), one at a time as a light third process. Never touches eval.json / eval_v2.json / ledgers.
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs/noslip.log
ORDER="lift_held_obj_r1 grasp_and_lift_r1 grasp_tall_cylinder_and_lift_r1 lift_held_obj close_on_obj_from_hover hover_aligned_for_grasp hover_over_dest reapproach_pushed_obj_mid grasp_lying_obj_and_lift place_at_destination_r1 retreat_empty_gripper_to_safe_height_r1 place_held_on_shelf_r1"
REST=$(python3 -c "import json; r=json.load(open('$S/noslip_cmds.json')); o='$ORDER'.split(); print(' '.join(k for k in sorted(r) if k not in o))")
for sk in $ORDER $REST; do
  CMD=$(python3 -c "import json; print(json.load(open('$S/noslip_cmds.json'))['$sk'][1])")
  echo "noslip start $sk $(date -u +%H:%M)" >> $L
  $COVE_PY -m $CMD --rescore --eval_variant noslip --episode_log off < /dev/null > /workspace/logs/envs/noslip_$sk.log 2>&1
  echo "noslip done $sk rc=$? $(date -u +%H:%M)" >> $L
done
echo NOSLIP_ALL_DONE >> $L
