#!/usr/bin/env bash
# no_recovery_chain 60 as a second process alongside greedy (boss 2026-12-02); same settings/episodes as ceiling_env3_rl.sh
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_envs
export COVE_PLANNER_RELAY=http://127.0.0.1:18777/v1/chat/completions COVE_EMBER_REASONING=low COVE_DATA_CONFIG=configs/env3/data_rl.yaml
L=/workspace/logs/envs; O=/workspace/runs/envs/eval/env3_rl; tag=no_recovery_chain_val60
t0=$(date +%s)
$COVE_PY -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/env3/eval_rl.yaml --planner ember_stage --set eval_split=val --set num_envs=10 --set loop.planner_latency_steps=145 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false --set branch_remote=127.0.0.1:6390 --set episode_offset=0 --set episodes.test=60 --set experiments.disturbance_recovery.methods=[no_recovery_chain] --set experiments.disturbance_recovery.reference=no_recovery_chain --set variant=env3rl_$tag --out $O/$tag > $L/env3rl_${tag}_parallel.log 2>&1
echo "no_recovery_chain PARALLEL N=60 exit $? wall_s $(( $(date +%s) - t0 )) $(date -u +%H:%M)" >> $L/env3rl_ceiling.log
