#!/usr/bin/env bash
# Experiment 8 (KEY POINT): skill abstraction level. For each level (coarse / mid / fine) the FULL pipeline is
# run separately: collect -> branch -> label -> train Arbiter -> closed-loop eval on the same held-out seeds and
# identical disturbance schedules (paired across levels), plus greedy foresight + oracle per level.
# Plan of record: noisy-state scripted skills at every level first (privileged_skills=false); RL only for mid.
#   bash scripts/remote/run_abstraction.sh [--smoke]          LEVELS="coarse mid fine" (default)
# GPU-hour estimate per level (full / smoke):
#   coarse: data ~1.0 (few long options, cheap branching) + LoRA ~1.5 + eval ~1.0  = ~3.5 GPU-h  (smoke ~10 min)
#   mid   : data ~2.5 (reuses ${DATA}/v1 if present)    + LoRA ~4   + eval ~1.5  = ~4-8 GPU-h  (smoke ~10 min)
#   fine  : data ~4   (many short primitives: more states/options per episode) + LoRA ~5 + eval ~2 = ~11 GPU-h
#   total ~19-23 GPU-h full (each run stays under the 12 h cap; stop and ask if a level's plan exceeds it),
#   API $0 (MockPlanner for data and paired eval; add --planner sonnet for ~$3 per level if wanted).
MILESTONE=abstraction; source "$(dirname "$0")/_eval_common.sh" "$@"
"${COVE_PY}" -c "import cove.skills.levels" || die "cove/skills/levels.py missing (skills package)"
LEVELS="${LEVELS:-coarse mid fine}"
SETS=(); PORT=6010
for L in ${LEVELS}; do
  ROOT="${DATA}/level_${L}${SUFFIX}"
  CFG="${OUT}/data_${L}.yaml"
  "${COVE_PY}" - "$CFG" "$L" <<'PY'
import sys, yaml; d = yaml.safe_load(open("configs/data.yaml")); d["level"] = sys.argv[2]; d["privileged_skills"] = False
yaml.safe_dump(d, open(sys.argv[1], "w"))
PY
  data_pipeline "${ROOT}" "${CFG}"
  train_arbiter "${ROOT}" "${RUNS}/arbiter/lora_level_${L}${SUFFIX}"
  PORT=$((PORT + 1))
  serve_arbiter d3_lora "${RUNS}/arbiter/lora_level_${L}${SUFFIX}/final" "${PORT}"
  SETS+=(--set "experiments.abstraction.data_roots.${L}=${ROOT}"
         --set "experiments.abstraction.checkpoints.${L}=${RUNS}/arbiter/lora_level_${L}${SUFFIX}/final"
         --set "experiments.abstraction.remotes.${L}=127.0.0.1:${PORT}")
done
# Each level's Arbiter is served from the Arbiter venv (cove.eval.arbiter_server); the loop runs in the Isaac env.
eval_run abstraction "${SETS[@]}" --set "experiments.abstraction.levels=[${LEVELS// /,}]"
