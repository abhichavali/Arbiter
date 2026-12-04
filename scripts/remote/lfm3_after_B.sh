#!/usr/bin/env bash
# After B (lfm3_b12_r64ce) finishes in d1_sweep: the order-consistency stage B+OC and the order diagnostics.
# VALIDATION ONLY. REMOTE ONLY. Steps (each skipped when its output exists):
#   1. wait for B's offline JSON (d1_sweep writes /workspace/runs/lfm3/offline/b12_r64ce.json)
#   2. OC smoke (5 two-view steps, separate dir) -> s/step from the logged gpu_h of steps 3..5
#   3. OC train from B's final, --max-steps = OC_MINUTES (30) of wall time / s/step  -> final/, refit, val metrics
#   4. offline_eval M=1 of B+OC; shuffled pass (--present-shuffle 1) for B and B+OC; order checks
set -uo pipefail
PERSIST=/workspace
TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${PERSIST}/d1_env.sh" >/dev/null
cd "${TREE}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
R=${PERSIST}/runs/lfm3; LOGS=${PERSIST}/logs/lfm3; N1=${R}/n1
TR=${PERSIST}/data/r2_b12/labels/k1_proprio/train.jsonl; VAL=${PERSIST}/data/r2/labels/v13_k1_proprio/val.jsonl
B=${R}/lora_b12_r64ce; OC=${R}/lora_b12_r64ce_oc; CFG_B=configs/d1/lfm3_b12_r64ce.yaml; CFG_OC=configs/d1/lfm3_b12_r64ce_oc.yaml
say() { printf '[after_B %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
mkdir -p "${N1}" "${LOGS}"
until [ -s "${R}/offline/b12_r64ce.json" ]; do sleep 30; done
say "B offline JSON present"
if [ ! -s "${OC}/final/val_metrics.json" ]; then
  if [ ! -s "${R}/oc_smoke/smoke.json" ]; then
    say "OC smoke"
    "${D1_PY}" -m cove.arbiter.train_lora --config "${CFG_OC}" --train "${TR}" --val "${VAL}" --out "${R}/oc_smoke" --smoke \
      > "${LOGS}/oc_smoke.log" 2>&1 || { say "OC smoke FAILED"; tail -n 30 "${LOGS}/oc_smoke.log"; exit 1; }
  fi
  SPS=$("${D1_PY}" -c "
import json
L=[json.loads(l) for l in open('${R}/oc_smoke/train_log.jsonl') if '\"step\"' in l]
g={r['step']: r['gpu_h'] for r in L}
print((g[5]-g[3])/2*3600)")
  STEPS=$("${D1_PY}" -c "print(int(${OC_MINUTES:-30}*60/${SPS}))")
  say "OC: ${SPS} s per two-view step -> max_steps ${STEPS}"
  echo "{\"sec_per_step\": ${SPS}, \"max_steps\": ${STEPS}}" > "${R}/oc_plan.json"
  "${D1_PY}" -m cove.arbiter.train_lora --config "${CFG_OC}" --train "${TR}" --val "${VAL}" --out "${OC}" \
    --max-steps "${STEPS}" > "${LOGS}/train_oc.log" 2>&1 || { say "OC train FAILED"; tail -n 30 "${LOGS}/train_oc.log"; exit 1; }
  say "OC final written"
fi
ev() {  # name cfg adapter [extra args]
  local n=$1 c=$2 a=$3; shift 3
  [ -s "${N1}/$n.json" ] && return 0
  say "offline_eval $n"
  "${D1_PY}" -m cove.arbiter.offline_eval run --config "$c" --val "${VAL}" --adapter "$a" --name "$n" --out "${N1}/$n.json" "$@" \
    > "${LOGS}/$n.log" 2>&1 || { say "$n FAILED"; tail -n 20 "${LOGS}/$n.log"; return 1; }
  tail -n 1 "${LOGS}/$n.log"
}
ev oc_perm1 "${CFG_OC}" "${OC}/final"
ev r64ce_shuf1 "${CFG_B}" "${B}/final" --present-shuffle 1
ev oc_shuf1 "${CFG_OC}" "${OC}/final" --present-shuffle 1
"${D1_PY}" scripts/remote/lfm3_order_check.py "${N1}/order_r64ce.json" "${R}/offline/b12_r64ce.json" "${N1}/r64ce_shuf1.json" \
  > "${LOGS}/order_r64ce.log" 2>&1; cat "${LOGS}/order_r64ce.log"
"${D1_PY}" scripts/remote/lfm3_order_check.py "${N1}/order_oc.json" "${N1}/oc_perm1.json" "${N1}/oc_shuf1.json" \
  > "${LOGS}/order_oc.log" 2>&1; cat "${LOGS}/order_oc.log"
"${D1_PY}" scripts/remote/lfm3_n1_paired.py "${N1}/paired_oc_vs_B.json" "${R}/offline/b12_r64ce.json" "${N1}/oc_perm1.json" \
  > "${LOGS}/paired_oc_vs_B.log" 2>&1; cat "${LOGS}/paired_oc_vs_B.log"
say "AFTER_B_DONE"
