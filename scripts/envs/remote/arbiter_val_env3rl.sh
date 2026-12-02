#!/usr/bin/env bash
# Env-3 Arbiter stage (boss 2026-12-02) VALIDATION: Arbiter on the val60 episodes (same as the ceilings): ember_stage via
# the local relay, latency 145, same switching overrides, RL library. Arbiter server from the main tree (v4b eval config).
#   arbiter_val_env3rl.sh <adapter dir> <tag> [N=60] [PORT=6411]
set -uo pipefail
CK=$1; TAG=$2; N=${3:-60}; PORT=${4:-6411}
source /workspace/cove_env.sh >/dev/null
T=/workspace/cove_envs; ARB=/workspace/venv_arbiter/bin/python; ACFG=configs/arbiter_v4b_eval_eager.yaml
export PYTHONUNBUFFERED=1 PYTHONPATH=$T COVE_PLANNER_RELAY=http://127.0.0.1:18777/v1/chat/completions COVE_EMBER_REASONING=low
L=/workspace/logs/envs; O=/workspace/runs/envs/eval/env3_rl; mkdir -p $L $O
echo "adapter md5 $(md5sum $CK/adapter.safetensors | cut -d\" \" -f1)" > $L/env3rl_${TAG}_meta.txt
(cd /workspace/cove && COVE_DATA_CONFIG=/workspace/cove_round2/configs/round2/data_upright_trained.yaml \
   $ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port $PORT --config $ACFG > $L/env3rl_${TAG}_srv.log 2>&1) &
until grep -q listening $L/env3rl_${TAG}_srv.log 2>/dev/null; do sleep 5; done
cd $T; export COVE_DATA_CONFIG=configs/env3/data_rl.yaml
t0=$(date +%s)
$COVE_PY -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/env3/eval_rl.yaml --planner ember_stage --set eval_split=val --set num_envs=10 --set loop.planner_latency_steps=145 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set episode_offset=0 --set episodes.test=$N --set methods.cove_arbiter.remote=127.0.0.1:$PORT --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter ${EXTRA:-} --set variant=env3rl_${TAG}_val${N}_VALIDATION --out $O/${TAG}_val$N > $L/env3rl_${TAG}_val$N.log 2>&1
echo "$TAG val$N exit $? wall_s $(( $(date +%s) - t0 )) $(date -u +%H:%M)" >> $L/env3rl_arbval.log
pkill -9 -f "arbiter_server --model d3_lora --checkpoint $CK --port $PORT"
echo ARBVAL_DONE $TAG >> $L/env3rl_arbval.log
