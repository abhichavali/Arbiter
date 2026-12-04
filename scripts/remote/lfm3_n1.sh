#!/usr/bin/env bash
# N1 (docs/D1_NOTES.md section 10): in-pass permutation ensemble, INFERENCE ONLY, VALIDATION ONLY. REMOTE ONLY.
# Scores an existing d1 adapter on the r2 val rows at M = 1 and 2 (M = 4 only when asked) with offline_eval; each pass
# writes both means (primary prob, plus <primary>_logitmean) and tokens_per_state. M = 1 must reproduce the adapter's
# earlier offline JSON (sanity). Then a row-aligned paired compare of the M passes (primary variants). Resumable (skips finished JSONs).
#
#   N1_NAME=b12 N1_CFG=configs/d1/arbiter_d1_b12.yaml N1_ADAPTER=/workspace/runs/arbiter/d1_lora_r16_b12/final \
#     bash scripts/remote/lfm3_n1.sh 1 2
set -uo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${PERSIST}/d1_env.sh" >/dev/null
cd "${TREE}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
NAME="${N1_NAME:?N1_NAME}"; CFG="${N1_CFG:?N1_CFG}"; AD="${N1_ADAPTER:?N1_ADAPTER}"
VAL="${N1_VAL:-${PERSIST}/data/r2/labels/v13_k1_proprio/val.jsonl}"
OUT="${N1_OUT:-${PERSIST}/runs/lfm3/n1}"; LOGS="${PERSIST}/logs/lfm3"
mkdir -p "${OUT}" "${LOGS}"
case "${VAL}" in *test*) echo "VAL must be a validation file"; exit 1;; esac
say() { printf '[lfm3_n1 %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
outs=()
for M in "$@"; do
  o="${OUT}/${NAME}_perm${M}.json"
  if [ ! -s "${o}" ]; then
    say "${NAME} M=${M} (GPU processes now: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l))"
    "${D1_PY}" -m cove.arbiter.offline_eval run --config "${CFG}" --val "${VAL}" --adapter "${AD}" \
      --name "${NAME}_perm${M}" --out "${o}" --choice-permutations "${M}" --permutation-mean prob \
      > "${LOGS}/n1_${NAME}_perm${M}.log" 2>&1 || { say "M=${M} FAILED"; tail -n 20 "${LOGS}/n1_${NAME}_perm${M}.log"; exit 1; }
  fi
  tail -n 1 "${LOGS}/n1_${NAME}_perm${M}.log"
  outs+=("${o}")
done
# row-aligned paired compare on all 1,232 rows (offline_eval compare would intersect the 606 unique state_ids)
"${D1_PY}" scripts/remote/glide_paired_rows.py "${outs[0]}" "${OUT}/paired_${NAME}.json" "${outs[@]:1}" \
  > "${LOGS}/n1_paired_${NAME}.log" 2>&1 && tail -n 8 "${LOGS}/n1_paired_${NAME}.log"
say "N1_DONE ${NAME} $*"
