#!/usr/bin/env bash
# Skill-library ceiling for a new environment (envs branch, box 2): oracle + greedy foresight on the crossed
# validation set, sonnet_stage planner, round-two eval settings, baseline scoring (branch server loads
# configs/<env>/data_baseline_scoring.yaml: escalate/retreat scored from their rollouts).
#   scripts/envs/remote/ceiling.sh env2 [N=40] [OFFSET=0] [METHODS="oracle greedy_foresight"]
set -uo pipefail
ENV=$1; N=${2:-40}; OFF=${3:-0}; METHODS=${4:-"oracle greedy_foresight"}
source /workspace/cove_env.sh >/dev/null
T=/workspace/cove_envs
export PYTHONUNBUFFERED=1 PYTHONPATH=$T
cd $T
L=/workspace/logs/envs; O=/workspace/runs/envs/eval/$ENV; mkdir -p $L $O /workspace/data/$ENV
PORT=${PORT:-$((6300 + ${ENV#env} * 10 + OFF / 20))}
export COVE_DATA_CONFIG=configs/$ENV/data_baseline_scoring.yaml
echo "branch server config $COVE_DATA_CONFIG: $($COVE_PY -c 'from cove.data.config import load_config; c=load_config(); print(c.collect.scene, "escalate_q", c.label.escalate_q, "retreat_q", c.label.retreat_q)')"
echo "pin $ENV $($COVE_PY -c "from cove.eval.provenance import code_md5_env; print(code_md5_env('$ENV'))")"
$COVE_PY -m cove.eval.branch_server --port $PORT --num-envs 1024 > $L/${ENV}_bs_$PORT.log 2>&1 & BS=$!
until grep -q "ready on" $L/${ENV}_bs_$PORT.log || ! kill -0 $BS 2>/dev/null; do sleep 5; done
export COVE_DATA_CONFIG=configs/$ENV/data.yaml
EV="--exp disturbance_recovery --backend isaac --config configs/$ENV/eval.yaml --data-root /workspace/data/$ENV --planner sonnet_stage --set eval_split=val --set num_envs=13 --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set branch_remote=127.0.0.1:$PORT --set episodes.test=$N --set episode_offset=$OFF"
for M in $METHODS; do
  tag=${M%%_*}_val${N}_off${OFF}
  $COVE_PY -m cove.eval.run $EV --set experiments.disturbance_recovery.methods=[$M] --set experiments.disturbance_recovery.reference=$M --set variant=${ENV}_$tag --out $O/$tag > $L/${ENV}_$tag.log 2>&1
  echo "$ENV $M exit $? $(date)"
done
kill -9 $BS 2>/dev/null
echo CEILING_DONE $ENV
