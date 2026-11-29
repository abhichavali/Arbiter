#!/usr/bin/env bash
# Branch server for the greedy-foresight demo clips (port 6261, 64 branch envs; the val60 run used 1024 on 6250).
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_demo COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
cd /workspace/cove_demo
exec $COVE_PY -m cove.eval.branch_server --port ${DEMO_BRANCH_PORT:-6261} --num-envs ${DEMO_BRANCH_ENVS:-64}
