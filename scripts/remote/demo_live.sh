#!/usr/bin/env bash
# Live demo web page on 127.0.0.1:8765 (reach it with: ssh -p 16260 -L 8765:127.0.0.1:8765 root@89.221.67.169)
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_demo COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
cd /workspace/cove_demo
exec $COVE_PY -m cove.demo.server --backend isaac --port ${DEMO_PORT:-8765} --remote 127.0.0.1:${DEMO_ARB_PORT:-6095} \
  --checkpoint-label ${DEMO_CK:-/workspace/runs/arbiter/lora_r16_r2a/final} --out /workspace/runs/demo/live \
  --ledger /workspace/runs/demo/api_ledger.jsonl --budget-usd 3.0 "$@"
