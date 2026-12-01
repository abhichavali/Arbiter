#!/usr/bin/env bash
# preflight-only batch for Ember predicates awaiting boss sign-off (no training, no verifier call)
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$S/v3/train/hover_aligned_for_grasp/policy.pt"
while read d n; do
  echo "P start $n $(date -u +%H:%M)" >> $L/round2.log
  $COVE_PY scripts/envs/skill_pipeline.py --dir $S/$d --only $n --preflight_only --verified_dir $S/$d/verified_pending --recipe_extra="$H" < /dev/null >> $L/round2_P.log 2>&1
done < ${1:-$S/round2/pf_list.txt}
echo P_PF_DONE >> $L/round2.log
