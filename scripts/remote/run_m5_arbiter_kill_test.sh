#!/usr/bin/env bash
# Milestone 5: COVE-Arbiter-4B (d3-mini + LoRA) and the KILL TEST. REMOTE 5090 ONLY.
#   bash scripts/remote/run_m5_arbiter_kill_test.sh [--smoke]
# Env knobs: ROOT (dataset), LORA (run dir), CNN (cnn run dir), SKIP_TRAIN=1, SKIP_OFFLINE=1, SKIP_CLOSED=1,
#   EVAL_SPLIT=test|val, METHODS (closed-loop list), EVAL_SETS (extra --set args), BRANCH_ENVS (1024)
# VRAM: one d3-mini server ~11 GB + Isaac eval (24 envs, cameras) ~8 GB + branch server ~4 GB; the zero-shot
# server is run in its own pass (two d3 servers + Isaac do not fit next to the skills worker).
MILESTONE=m5; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${ROOT:-${DATA}/v1${SUFFIX}}"
LORA="${LORA:-${RUNS}/arbiter/lora_r16_v1${SUFFIX}}"
CNN="${CNN:-${RUNS}/arbiter/cnn_v1${SUFFIX}}"
SPLIT="${EVAL_SPLIT:-test}"
[ "${SKIP_TRAIN:-0}" = 1 ] || train_arbiter "${ROOT}" "${LORA}"
BASE=(--data-root "${ROOT}" --set "eval_split=${SPLIT}")
if [ "${SKIP_OFFLINE:-0}" != 1 ]; then  # offline: top-1 / regret / ECE / Brier per question on held-out labels (no sim)
  serve_arbiter d3_lora "${LORA}/final" 6001
  serve_arbiter zero_shot_d3 - 6002
  serve_arbiter cnn "${CNN}/final" 6003
  eval_run calibration "${BASE[@]}" --set methods.cove_arbiter.remote=127.0.0.1:6001 \
    --set methods.zero_shot_d3.remote=127.0.0.1:6002 --set methods.cnn.remote=127.0.0.1:6003 \
    --set "experiments.calibration.methods=[cove_arbiter,zero_shot_d3,cnn]"
  kill_servers
fi
if [ "${SKIP_CLOSED:-0}" != 1 ]; then  # closed loop: disturbance recovery, paired across methods (identical seeds/schedules)
  serve_branch 6100 "${BRANCH_ENVS:-1024}"
  serve_arbiter d3_lora "${LORA}/final" 6001
  serve_arbiter cnn "${CNN}/final" 6003
  M="${METHODS:-[cove_arbiter,greedy_foresight,oracle,cnn,random,vlm_only_1hz,no_recovery]}"
  # shellcheck disable=SC2086
  eval_run disturbance_recovery "${BASE[@]}" --set branch_remote=127.0.0.1:6100 \
    --set methods.cove_arbiter.remote=127.0.0.1:6001 --set methods.no_recovery.remote=127.0.0.1:6001 \
    --set methods.cnn.remote=127.0.0.1:6003 --set "experiments.disturbance_recovery.methods=${M}" \
    --set experiments.disturbance_recovery.reference=cove_arbiter ${EVAL_SETS:-}
  kill_servers
fi
"${COVE_PY}" -m cove.eval.gates --results "${OUT}" --json "${OUT}/gates.json" || true
