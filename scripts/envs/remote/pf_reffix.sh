#!/usr/bin/env bash
# Corrected check-(iii) references (boss ruling 2026-12-02), preflight only, one at a time, 64 envs.
# Each line of the list: NAME VARIANT REF(comma list). Output: round2/preflight_reffix/<NAME>__<VARIANT>/
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; R=$S/round2; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$S/v3/train/hover_aligned_for_grasp/policy.pt"
RECIPE="--scene kitchen --teacher_library cove.skills.round2_library:library_upright_trained --robust recipe_env3 --num_envs 64 --rollout_steps 32 --teacher_iters 450 --early_stop 0.85 --student_iters 100 --eval_episodes 256"
while read n v ref; do
  out=$R/preflight_reffix/${n}__$v; mkdir -p $out
  echo "R start $n $v ref=$ref $(date -u +%H:%M)" >> $L/round2.log
  $COVE_PY -m cove.skills.rl.train --spec $R/verified_pending/$n.json --out $out $RECIPE $H --preflight --preflight_ref "$ref" < /dev/null > $out/preflight.log 2>&1
  echo "R done $n $v $(date -u +%H:%M) $(grep -o '"pass": [a-z]*' $out/preflight.json | head -1)" >> $L/round2.log
done < ${1}
echo R_DONE >> $L/round2.log
