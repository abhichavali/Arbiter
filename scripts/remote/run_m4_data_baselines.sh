#!/usr/bin/env bash
# Milestone 4: data (collect -> branch -> label, MockPlanner) + baselines that need no trained Arbiter:
# greedy foresight, oracle, VLM-only (scripted chooser), random; train the CNN baseline.
#   bash scripts/remote/run_m4_data_baselines.sh [--smoke]
# Env knobs: ROOT (dataset dir), DATA_CFG (data yaml), SKIP_DATA=1, SKIP_CNN=1, SKIP_EVAL=1, EVAL_SPLIT=test|val,
#   BRANCH_PORT (6100), BRANCH_ENVS (512), EVAL_SETS (extra --set args, space separated)
# Measured costs (2026-11-27): see the final report / RESULTS.md. $0 API (MockPlanner).
MILESTONE=m4; source "$(dirname "$0")/_eval_common.sh" "$@"
ROOT="${ROOT:-${DATA}/v1${SUFFIX}}"
C=(); [ -n "${DATA_CFG:-}" ] && C=(--config "${DATA_CFG}")
if [ "${SKIP_DATA:-0}" != 1 ]; then
  data_pipeline "${ROOT}" "${DATA_CFG:-}"
  say "branching fidelity (tolerance configs/data.yaml branch.fidelity_tol)"
  "${COVE_PY}" -m cove.data.branch --root "${ROOT}" --backend isaac --fidelity ${SMOKE_FLAG} "${C[@]}" \
    | tail -n1 > "${ROOT}/reports/fidelity.json" || die "fidelity check failed"
  cat "${ROOT}/reports/fidelity.json" | head -c 400; echo
  "${COVE_PY}" -m cove.data.stats --root "${ROOT}" ${SMOKE_FLAG} "${C[@]}"
fi
if [ "${SKIP_CNN:-0}" != 1 ]; then
  "${ARB_PY:-${COVE_PY}}" -m cove.arbiter.train_lora --tiny --train "$(latest_labels "${ROOT}" train)" \
    --val "$(latest_labels "${ROOT}" val)" --out "${RUNS}/arbiter/cnn_v1${SUFFIX}" --config configs/arbiter.yaml
fi
if [ "${SKIP_EVAL:-0}" != 1 ]; then
  BP="${BRANCH_PORT:-6100}"
  serve_branch "${BP}" "${BRANCH_ENVS:-512}"
  # shellcheck disable=SC2086
  eval_run disturbance_recovery --data-root "${ROOT}" --set "branch_remote=127.0.0.1:${BP}" \
    --set "eval_split=${EVAL_SPLIT:-test}" \
    --set 'experiments.disturbance_recovery.methods=[greedy_foresight,oracle,vlm_only_1hz,random]' \
    --set experiments.disturbance_recovery.reference=oracle ${EVAL_SETS:-}
  kill_servers
fi
