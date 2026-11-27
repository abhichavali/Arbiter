#!/usr/bin/env bash
# Milestone 6: RL students (noisy state) in the loop instead of scripted skills; recovery + seam gap again.
#   bash scripts/remote/run_m6_rl_integration.sh [--smoke]
# Estimate: 1.5-2 GPU-h; $0 API. Needs RL policies from milestone 2 (cove.skills.rl) wired into the library.
MILESTONE=m6; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${DATA}/v1${SUFFIX}"; LORA="${RUNS}/arbiter/lora_r16_v1${SUFFIX}"
serve_arbiter d3_lora "${LORA}/final" 6001
eval_run disturbance_recovery --data-root "${ROOT}" --set privileged_skills=false \
  --set methods.cove_arbiter.remote=127.0.0.1:6001 \
  --set 'experiments.disturbance_recovery.methods=[cove_arbiter,greedy_foresight,oracle]'
eval_run seam_gap --set experiments.seam_gap.evaluated_privileged=false
