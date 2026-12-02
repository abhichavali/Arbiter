#!/usr/bin/env bash
# preflight ONE AT A TIME (boss: training throughput first) for boss-approved Ember predicates, in the boss queue order;
# a spec that passes preflight is moved verified_pending -> verified and appended to round2/order.txt (dir:name);
# a failure is held (ledger row failed_preflight), never trained, never loosened.
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs
H="--rl_prefix reach_above=hover_aligned_for_grasp:$S/v3/train/hover_aligned_for_grasp/policy.pt"
q() { d=$1; n=$2
  if grep "\"skill\": \"$n\"" $S/$d/ledger.jsonl | tail -1 | grep -q preflight_passed_pending_signoff; then
    cp $S/$d/verified_pending/$n.json $S/$d/verified/$n.json
    flock $S/round2/queue.lock bash -c "echo $d:$n >> $S/round2/order.txt"
    echo "P QUEUED $d:$n $(date -u +%H:%M)" >> $L/round2.log
  else echo "P HELD $d:$n (preflight failed) $(date -u +%H:%M)" >> $L/round2.log; fi; }
while read d n; do
  echo "P start $n $(date -u +%H:%M)" >> $L/round2.log
  $COVE_PY scripts/envs/skill_pipeline.py --dir $S/$d --only $n --preflight_only --verified_dir $S/$d/verified_pending --recipe_extra="$H" < /dev/null >> $L/round2_P.log 2>&1
  q $d $n
done < ${1:-$S/round2/pf_list2.txt}
echo P2_PF_DONE >> $L/round2.log
