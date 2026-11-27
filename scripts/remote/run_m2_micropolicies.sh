#!/usr/bin/env bash
# Milestone 2: RL micro-policies (start early, in the background) + seam-gap experiment (6).
#   bash scripts/remote/run_m2_micropolicies.sh [--smoke]
# Estimate: RL 4-8 GPU-h per specialist batch (train_skills.sh, owned by the skills package), seam gap ~0.3 GPU-h.
MILESTONE=m2; source "$(dirname "$0")/_eval_common.sh" "$@"
if [ "${SMOKE}" = 1 ]; then bash scripts/remote/train_skills.sh smoke; else
  nohup bash scripts/remote/train_skills.sh all > "${RUNS}/rl_all.log" 2>&1 &
  say "RL training started in background (log ${RUNS}/rl_all.log); seam gap below uses the scripted students"
fi
eval_run seam_gap
