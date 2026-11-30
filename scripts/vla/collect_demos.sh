#!/usr/bin/env bash
# VLA baseline demos: r2b Arbiter stack (MockPlanner, TRACKED = privileged stage; no API calls) on TRAIN seeds
# 110000.. (eval_split=train, offset 10000), crossed 4 tasks x 6 kinds (none + 5 disturbances), round-two eval config.
# Two collectors share one Arbiter server (r2b, the pinned arbiter tree /workspace/cove). Resumable per batch.
#   bash scripts/vla/collect_demos.sh N_PER_PROC   (default 600 -> 1200 episodes)
set -uo pipefail
source /workspace/cove_env.sh >/dev/null
N=${1:-600}
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_vla COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
cd /workspace/cove_vla
L=/workspace/logs/vla; O=/workspace/data/vla/demos_r2b; ARB=/workspace/venv_arbiter/bin/python
CK=/workspace/runs/arbiter/lora_r16_r2b/final; ACFG=configs/arbiter_v4b_eval_eager.yaml
mkdir -p $L $O
# wait for the round-two test to end (GPU is not ours before)
until grep -qE "TEST_R2_DONE|STOPPED" /workspace/logs/pipeline/test_r2.log 2>/dev/null; do sleep 60; done
echo "test_r2 ended $(date -u)"; sleep 30
for port in 6111 6112; do pkill -f -- "--port $port" && echo "killed leftover server on $port"; done; sleep 10
echo "md5 $($COVE_PY -c 'from cove.eval.provenance import code_md5, code_md5_v2; print(code_md5(), code_md5_v2())' 2>/dev/null | tail -1)"
(cd /workspace/cove && COVE_DATA_CONFIG=/workspace/cove_vla/configs/round2/data_upright_trained.yaml $ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port 6201 --config $ACFG > $L/demo_arb.log 2>&1) &
until grep -q listening $L/demo_arb.log; do sleep 5; done
COMMON="--config configs/round2/eval_upright_trained.yaml --backend isaac --out $O --method cove_arbiter --n $N --set num_envs=13 --set planner=mock --set loop.planner_stage=tracked --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set methods.cove_arbiter.remote=127.0.0.1:6201"
$COVE_PY -m cove.vla.collect $COMMON --offset 10000 > $L/demo_a.log 2>&1 &
A=$!
sleep 90
$COVE_PY -m cove.vla.collect $COMMON --offset $((10000 + N)) > $L/demo_b.log 2>&1 &
B=$!
wait $A; echo "collector a exit $? $(date -u)"; wait $B; echo "collector b exit $? $(date -u)"
pkill -f -- "--port 6201"
echo DEMOS_DONE
