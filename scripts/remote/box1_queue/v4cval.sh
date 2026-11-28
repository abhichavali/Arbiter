#!/usr/bin/env bash
# v4c val48 (sonnet_stage, same 48 val episodes) after v4c training; after the Arbiter test (done)
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; export PYTHONUNBUFFERED=1; cd /workspace/cove
L=/workspace/logs/pipeline; O=/workspace/runs/eval/val48
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
until grep -q V4C_DONE $L/train3.log; do sleep 60; done
while pgrep -fa "cove.eval.run |cove.eval.branch_server|cove.eval.arbiter_server" | grep -v pgrep >/dev/null; do sleep 30; done
CK=/workspace/runs/arbiter/lora_r16_v4c_aux_proprio/final
$ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port 6081 --config configs/arbiter_v4b_eval_eager.yaml > $L/v4cval.srv.log 2>&1 &
S=$!; until grep -q listening $L/v4cval.srv.log || ! kill -0 $S 2>/dev/null; do sleep 5; done
$COVE_PY -m cove.eval.run --exp disturbance_recovery --backend isaac --data-root /workspace/data/merged_v2 --planner sonnet_stage --set eval_split=val --set episode_offset=24 --set num_envs=25 --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set episodes.test=48 --set methods.cove_arbiter.remote=127.0.0.1:6081 --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter --set variant=v4c --out $O/v4c > $L/v4cval.log 2>&1; echo "v4c val48 exit $? $(date)"
kill -9 $S; echo V4CVAL_DONE
