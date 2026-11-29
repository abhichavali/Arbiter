#!/usr/bin/env bash
# Demo Arbiter server (port 6095): best round-two checkpoint, served READ-ONLY from the main tree like the val60 runs.
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_demo COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
CK=${DEMO_CK:-/workspace/runs/arbiter/lora_r16_r2a/final}
cd /workspace/cove && exec /workspace/venv_arbiter/bin/python -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK \
  --port ${DEMO_ARB_PORT:-6095} --config configs/arbiter_v4b_eval_eager.yaml
