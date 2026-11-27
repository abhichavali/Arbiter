#!/usr/bin/env bash
# Milestone 9: full evaluation (all experiments incl. 8 abstraction) -> gates -> RESULTS.md.
# Sonnet planner only for the headline methods (cost); everything else MockPlanner (DECISIONS #8).
#   bash scripts/remote/run_m9_full_eval.sh [--smoke]
# Estimate: 6-8 GPU-h (+ run_abstraction.sh if not done); API ~$6-10 (cove_arbiter + vlm_only with Sonnet).
MILESTONE=m9; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${DATA}/v1${SUFFIX}"; LORA="${RUNS}/arbiter/lora_r16_v1${SUFFIX}"
serve_arbiter d3_lora "${LORA}/final" 6001
serve_arbiter zero_shot_d3 - 6002
serve_arbiter cnn "${RUNS}/arbiter/cnn_v1${SUFFIX}/final" 6003
CK=(--data-root "${ROOT}" --set methods.cove_arbiter.remote=127.0.0.1:6001 --set methods.no_recovery.remote=127.0.0.1:6001
    --set methods.zero_shot_d3.remote=127.0.0.1:6002 --set methods.cnn.remote=127.0.0.1:6003)
eval_run fidelity
eval_run disturbance_recovery,contingency_ablation,generalization,calibration,scaling,seam_gap,latency "${CK[@]}"
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  OUT="${OUT}/sonnet" eval_run disturbance_recovery "${CK[@]}" --planner sonnet \
    --set 'experiments.disturbance_recovery.methods=[cove_arbiter,vlm_only_1hz]'
fi
[ -f "${RUNS}/eval/abstraction${SUFFIX}/abstraction.json" ] && cp "${RUNS}/eval/abstraction${SUFFIX}/abstraction.json" "${OUT}/"
GATE_ARGS=("${CK[@]}")
gates
"${COVE_PY}" -m cove.eval.report --results "${OUT}" --out RESULTS.md
