#!/usr/bin/env bash
# eval_v3_noslip + eval_v3_control on the same saved fresh bank (boss 2026-12-02), secondary, eval only, one at a time.
# First the 5 named skills + the 7 passed (noslip + control); then the rest noslip-only while time remains before
# 07:30 UTC (a skill starts only if >= 25 min remain). Never touches eval.json / eval_v2.json / ledgers.
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs/noslip.log
END=$(date -u -d "2026-12-02 07:30" +%s)
A="lift_held_obj_r1 grasp_and_lift_r1 grasp_tall_cylinder_and_lift_r1 lift_held_obj close_on_obj_from_hover hover_aligned_for_grasp hover_over_dest reapproach_pushed_obj_mid grasp_lying_obj_and_lift place_at_destination_r1 retreat_empty_gripper_to_safe_height_r1 place_held_on_shelf_r1"
B=$(python3 -c "import json; r=json.load(open('$S/noslip_cmds.json')); o='$A'.split(); print(' '.join(k for k in sorted(r) if k not in o))")
run() { sk=$1; shift
  [ $(( END - $(date -u +%s) )) -ge 1500 ] || { echo "noslip NOT STARTED $sk (cutoff)" >> $L; return; }
  CMD=$(python3 -c "import json; print(json.load(open('$S/noslip_cmds.json'))['$sk'][1])")
  out=$(echo "$CMD" | grep -o -- "--out [^ ]*" | cut -d" " -f2)
  for f in eval_v3_noslip.json episodes_v3_noslip.json; do  # earlier run without a saved bank: kept, renamed
    [ -f $out/$f ] && [ ! -f $out/eval_v3_bank.pkl ] && mv $out/$f $out/${f%.json}_run1.json
  done
  echo "noslip start $sk $* $(date -u +%H:%M)" >> $L
  $COVE_PY -m $CMD --rescore --eval_variant noslip --episode_log off "$@" < /dev/null > /workspace/logs/envs/noslip_$sk.log 2>&1
  echo "noslip done $sk rc=$? $(date -u +%H:%M)" >> $L
}
for sk in $A; do run $sk --with_control; done
for sk in $B; do run $sk; done
echo NOSLIP_CTRL_DONE >> $L
