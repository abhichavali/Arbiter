#!/usr/bin/env bash
# Milestone 7: COVE co-evolution rounds (Muse Ember author via OPENROUTER_API_KEY, Sonnet 5.5 verifier writes success checks; budget-ledger guarded).
#   ROUNDS=2 bash scripts/remote/run_m7_coevolve.sh [--smoke]
# Estimate per round: admission 0.2 GPU-h, relabel 0.5-1 GPU-h, LoRA retrain 2-4 GPU-h, eval 1 GPU-h
# (~4-6 GPU-h); API ~$0.10-0.30 per round (author ~15k in / 4k out tokens + verifier calls).
MILESTONE=m7; source "$(dirname "$0")/_eval_common.sh" "$@"
[ -n "${ANTHROPIC_API_KEY:-}" ] || die "export ANTHROPIC_API_KEY in this shell first (Sonnet verifier)"
[ -n "${OPENROUTER_API_KEY:-}" ] || echo "WARNING: no OPENROUTER_API_KEY: Sonnet authors and a separate Sonnet context verifies (flagged same-model)"
# Runs in the Isaac env (admission / relabel / eval need the simulator); d3-mini LoRA training and serving are
# delegated to the Arbiter venv through $COVE_ARB_PY (exported by _eval_common.sh).
"${COVE_PY}" -m cove.coevolve.loop --run "${RUNS}/coevolve/r1${SUFFIX}" --data-root "${DATA}/v1${SUFFIX}" \
  --backend isaac --rounds "${ROUNDS:-2}" ${SMOKE_FLAG} ${LEVEL:+--level ${LEVEL}}
