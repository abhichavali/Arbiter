#!/usr/bin/env bash
# Milestone 3: Sonnet planner in the loop: latency per layer (7) + contingency mix (2) with the live planner.
# Needs ANTHROPIC_API_KEY in the shell (never written to disk). Budget ledger stops at configs/budget.yaml.
#   bash scripts/remote/run_m3_planner.sh [--smoke]
# Estimate: ~0.5 GPU-h; API ~$1-2 (24 episodes x ~12 calls x ~$0.003; smoke ~$0.10).
MILESTONE=m3; source "$(dirname "$0")/_eval_common.sh" "$@"
[ -n "${ANTHROPIC_API_KEY:-}" ] || die "export ANTHROPIC_API_KEY in this shell first"
"${COVE_PY}" -m pytest -q -m api tests/test_planner_live.py || die "live planner test failed"
# Arbiter stand-in = the CNN baseline from milestone 4 (the LoRA Arbiter only exists after milestone 5).
CNN=(--set methods.cove_arbiter.model=cnn --set "methods.cove_arbiter.checkpoint=${RUNS}/arbiter/cnn_v1${SUFFIX}/final")
eval_run latency --planner sonnet "${CNN[@]}"
eval_run contingency_ablation --planner sonnet "${CNN[@]}"
