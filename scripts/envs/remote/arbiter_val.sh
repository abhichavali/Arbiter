#!/usr/bin/env bash
# Arbiter on a new environment's crossed validation set with the round-two eval settings (same as /workspace/r2a_val60.sh
# on box 1: sonnet_stage, latency 65, done_keeps_current, escalate_on_argmax=false, 512 render, 13 envs). The Arbiter
# server runs from the main tree exactly as in the round-two test (configs/arbiter_v4b_eval_eager.yaml).
#   scripts/envs/remote/arbiter_val.sh env2 /workspace/runs/arbiter/lora_r16_r2b/final r2b_zeroshot [N=60] [PORT=6401]
set -uo pipefail
ENV=$1; CK=$2; TAG=$3; N=${4:-60}; PORT=${5:-6401}
source /workspace/cove_env.sh >/dev/null
T=/workspace/cove_envs; ARB=/workspace/venv_arbiter/bin/python; ACFG=configs/arbiter_v4b_eval_eager.yaml
export PYTHONUNBUFFERED=1 PYTHONPATH=$T
L=/workspace/logs/envs; O=/workspace/runs/envs/eval/$ENV; mkdir -p $L $O
[ -f $CK/adapter.safetensors ] || { echo "no adapter at $CK"; exit 1; }
echo "adapter md5 $(md5sum $CK/adapter.safetensors | cut -d' ' -f1); arbiter-tree md5 $(cd /workspace/cove && cat cove/arbiter/*.py $ACFG | md5sum | cut -d' ' -f1)"
(cd /workspace/cove && COVE_DATA_CONFIG=/workspace/cove_round2/configs/round2/data_upright_trained.yaml \
   $ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port $PORT --config $ACFG > $L/${ENV}_${TAG}_srv.log 2>&1) &
until grep -q listening $L/${ENV}_${TAG}_srv.log 2>/dev/null; do sleep 5; done
cd $T
echo "pin $ENV $($COVE_PY -c "from cove.eval.provenance import code_md5_env; print(code_md5_env('$ENV'))")"
export COVE_DATA_CONFIG=configs/$ENV/data.yaml
$COVE_PY -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/$ENV/eval.yaml --data-root /workspace/data/$ENV --planner sonnet_stage --set eval_split=val --set num_envs=13 --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set episodes.test=$N --set methods.cove_arbiter.remote=127.0.0.1:$PORT --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter --set variant=${ENV}_${TAG}_val$N --out $O/${TAG}_val$N > $L/${ENV}_${TAG}_val$N.log 2>&1
echo "$ENV $TAG val$N exit $? $(date)"
pkill -9 -f "arbiter_server --model d3_lora --checkpoint $CK --port $PORT"
echo ARBVAL_DONE $ENV $TAG
