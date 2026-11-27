#!/usr/bin/env bash
# Milestone 5: COVE-Arbiter-4B (d3-mini + LoRA) and the KILL TEST. Gates: latency, LoRA > zero-shot, ECE,
# corrupted frames, kill test (Arbiter beats greedy foresight by >= 10 points). Stops on a failed gate.
#   bash scripts/remote/run_m5_arbiter_kill_test.sh [--smoke]
# Estimate: grad_check 0.2 GPU-h; LoRA 4-7 GPU-h (10k examples x 2 epochs x ~1.2 s; refuses > 12 h);
# calibration / generalization 0.5 GPU-h; disturbance recovery (8 methods x 48 episodes) 2 GPU-h; $0 API.
MILESTONE=m5; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${DATA}/v1${SUFFIX}"
LORA="${RUNS}/arbiter/lora_r16_v1${SUFFIX}"
"${ARB_PY}" -m cove.arbiter.grad_check --parity || die "d3-mini parity/gradient check failed"
train_arbiter "${ROOT}" "${LORA}"
serve_arbiter d3_lora "${LORA}/final" 6001
serve_arbiter zero_shot_d3 - 6002
serve_arbiter cnn "${RUNS}/arbiter/cnn_v1${SUFFIX}/final" 6003
CK=(--data-root "${ROOT}" --set methods.cove_arbiter.remote=127.0.0.1:6001
    --set methods.zero_shot_d3.remote=127.0.0.1:6002 --set methods.cnn.remote=127.0.0.1:6003
    # SigLIP head is not trained yet: leave it OUT of the method lists (never relabel another method as siglip)
    --set "experiments.calibration.methods=[cove_arbiter,zero_shot_d3,cnn]"
    --set "experiments.disturbance_recovery.methods=[cove_arbiter,greedy_foresight,oracle,vlm_only_1hz,zero_shot_d3,cnn,no_recovery]"
    --set methods.no_recovery.remote=127.0.0.1:6001)
eval_run calibration "${CK[@]}"
eval_run generalization "${CK[@]}"
eval_run latency "${CK[@]}"
eval_run disturbance_recovery "${CK[@]}"
GATE_ARGS=("${CK[@]}")
gates
