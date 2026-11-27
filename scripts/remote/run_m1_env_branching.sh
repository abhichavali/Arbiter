#!/usr/bin/env bash
# Milestone 1: environment + branching fidelity gate. REMOTE 5090 ONLY.
#   bash scripts/remote/run_m1_env_branching.sh [--smoke]
# Estimate: ~0.5 GPU-h (smoke ~5 min), $0 API.
MILESTONE=m1; source "$(dirname "$0")/_eval_common.sh" "$@"
say "Isaac smoke"; "${COVE_PY}" scripts/remote/smoke_isaac.py
eval_run fidelity
gates
