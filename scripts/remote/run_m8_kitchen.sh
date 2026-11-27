#!/usr/bin/env bash
# Milestone 8: scale-up to the kitchen station scene. BLOCKED until cove/envs/scenes.py KITCHEN_STATION has tasks
# (it is a stub with tasks=()). Estimate once unblocked: data 3 GPU-h + LoRA 3 GPU-h + eval 1 GPU-h.
#   bash scripts/remote/run_m8_kitchen.sh [--smoke]
MILESTONE=m8; source "$(dirname "$0")/_eval_common.sh" "$@"
"${COVE_PY}" -c "from cove.envs.scenes import get_scene; import sys; sys.exit(0 if get_scene('kitchen_station').tasks else 3)" \
  || die "kitchen_station has no tasks yet (stub): author them first (milestone 8 prerequisite)"
CFG="${OUT}/data_kitchen.yaml"
"${COVE_PY}" - "$CFG" <<'PY'
import sys, yaml; d = yaml.safe_load(open("configs/data.yaml")); d["collect"]["scene"] = "kitchen_station"
yaml.safe_dump(d, open(sys.argv[1], "w"))
PY
data_pipeline "${DATA}/kitchen_v1${SUFFIX}" "${CFG}"
train_arbiter "${DATA}/kitchen_v1${SUFFIX}" "${RUNS}/arbiter/lora_kitchen_v1${SUFFIX}"
