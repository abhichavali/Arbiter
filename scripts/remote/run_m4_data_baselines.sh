#!/usr/bin/env bash
# Milestone 4: data (collect -> branch -> label, MockPlanner) + baselines that need no trained Arbiter:
# greedy foresight, oracle, VLM-only (scripted chooser), random; train the CNN baseline.
#   bash scripts/remote/run_m4_data_baselines.sh [--smoke]
# Estimate: data 2-3 GPU-h, baselines (oracle + decomposition branching) 1.5-2 GPU-h, CNN 0.3 GPU-h; $0 API.
MILESTONE=m4; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${DATA}/v1${SUFFIX}"
data_pipeline "${ROOT}"
"${COVE_PY}" -m cove.data.stats --root "${ROOT}"
"${ARB_PY:-${COVE_PY}}" -m cove.arbiter.train_lora --tiny --train "$(latest_labels "${ROOT}" train)" \
  --val "$(latest_labels "${ROOT}" val)" --out "${RUNS}/arbiter/cnn_v1${SUFFIX}" --config configs/arbiter.yaml
eval_run disturbance_recovery --data-root "${ROOT}" \
  --set 'experiments.disturbance_recovery.methods=[greedy_foresight,oracle,vlm_only_1hz,random]' \
  --set experiments.disturbance_recovery.reference=oracle
