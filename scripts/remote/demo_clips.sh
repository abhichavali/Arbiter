#!/usr/bin/env bash
# Record + render demo clips (configs/demo/clips.json). Args are passed to cove.demo.clips record (e.g. --only a,b).
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_demo COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
cd /workspace/cove_demo
exec $COVE_PY -m cove.demo.clips record --backend isaac --spec configs/demo/clips.json --out /workspace/runs/demo/videos \
  --remote 127.0.0.1:${DEMO_ARB_PORT:-6095} --checkpoint-label ${DEMO_CK:-/workspace/runs/arbiter/lora_r16_r2a/final} \
  --ledger /workspace/runs/demo/api_ledger.jsonl --budget-usd 3.0 "$@"
