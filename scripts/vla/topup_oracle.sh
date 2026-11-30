#!/usr/bin/env bash
# Oracle (PRIVILEGED, baseline-scoring branch server, MockPlanner tracked stage, no API) demos for one (task, kind)
# cell on TRAIN seeds (eval_split=train, distinct offset per call).  bash scripts/vla/topup_oracle.sh TASK KIND N OFFSET
set -uo pipefail
source /workspace/cove_env.sh >/dev/null
TASK=$1; KIND=$2; N=$3; OFF=$4
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_vla
cd /workspace/cove_vla
L=/workspace/logs/vla; O=${TOPUP_OUT:-/workspace/data/vla_topup/demos_oracle}
mkdir -p $L $O
if ! grep -q "ready on" $L/topup_bs.log 2>/dev/null || ! pgrep -f "branch_server --port 6262" >/dev/null; then
  COVE_DATA_CONFIG=configs/round2/data_baseline_scoring.yaml $COVE_PY -m cove.eval.branch_server --port 6262 --num-envs 1024 > $L/topup_bs.log 2>&1 &
  until grep -q "ready on" $L/topup_bs.log; do sleep 5; done
fi
export COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
$COVE_PY -m cove.vla.collect --config configs/round2/eval_upright_trained.yaml --backend isaac --out $O --method oracle \
  --n $N --offset $OFF --kinds $KIND --set "tasks=[$TASK]" --set num_envs=11 --set planner=mock \
  --set loop.planner_stage=tracked --set loop.planner_latency_steps=65 --set render_hw=[512,512] \
  --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false \
  --set branch_remote=127.0.0.1:6262 > $L/topup_${TASK}_${KIND}_$OFF.log 2>&1
echo "topup $TASK $KIND exit $? $(date -u)"
