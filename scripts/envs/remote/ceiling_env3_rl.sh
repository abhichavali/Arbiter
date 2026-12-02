#!/usr/bin/env bash
# Env-3 Arbiter-stage ceilings (boss 2026-12-02): validation seeds only, crossed 4 tasks x 5 disturbances,
# Layer 1 = ember_stage (Muse Ember via the local relay, reasoning low, 2 frames 384 px), planner latency 145 steps.
#   ceiling_env3_rl.sh "<method:N> ..."   e.g. "oracle:20 greedy_foresight:60 no_recovery_chain:60"
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_envs
export COVE_PLANNER_RELAY=http://127.0.0.1:18777/v1/chat/completions COVE_EMBER_REASONING=low
L=/workspace/logs/envs; O=/workspace/runs/envs/eval/env3_rl; mkdir -p $O; PORT=6390
export COVE_DATA_CONFIG=configs/env3/data_baseline_scoring_rl.yaml
$COVE_PY -m cove.eval.branch_server --port $PORT --num-envs 1024 > $L/env3rl_bs.log 2>&1 & BS=$!
until grep -q "ready on" $L/env3rl_bs.log || ! kill -0 $BS 2>/dev/null; do sleep 5; done
export COVE_DATA_CONFIG=configs/env3/data_rl.yaml
EV="--exp disturbance_recovery --backend isaac --config configs/env3/eval_rl.yaml --planner ember_stage --set eval_split=val --set num_envs=10 --set loop.planner_latency_steps=145 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set branch_remote=127.0.0.1:$PORT --set episode_offset=0"
for MN in $1; do
  M=${MN%%:*}; N=${MN#*:}; tag=${M}_val${N}
  t0=$(date +%s)
  $COVE_PY -m cove.eval.run $EV --set episodes.test=$N --set experiments.disturbance_recovery.methods=[$M] --set experiments.disturbance_recovery.reference=$M --set variant=env3rl_$tag --out $O/$tag > $L/env3rl_$tag.log 2>&1
  echo "$M N=$N exit $? wall_s $(( $(date +%s) - t0 )) $(date -u +%H:%M)" >> $L/env3rl_ceiling.log
done
kill -9 $BS 2>/dev/null
echo CEILING_DONE >> $L/env3rl_ceiling.log
