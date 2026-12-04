#!/usr/bin/env bash
# VALIDATION-ONLY d1 variant sweep on batch-1 data (docs/D1_NOTES.md, sweep). REMOTE ONLY. Run from a tree that is
# NOT the d1q queue's (/workspace/cove_v2). Each variant: full v4b-recipe train (configs/d1/sweep_b1_<name>.yaml,
# 2 epochs, 1,870 steps), offline_eval of final/ on the r2 val rows, paired compare vs d1_b1 and d3_r2a. Resumable.
#
#   bash scripts/remote/d1_sweep.sh ctx img512 r32proj      # variants in order
#   WAIT_FOR_QUEUE_EXIT=1 bash scripts/remote/d1_sweep.sh order lr2e4   # start after d1q prints QUEUE_EXIT
#   bash scripts/remote/d1_sweep.sh latency:img512           # latency bench of a variant's adapter
#   D1V_SET=b12 bash scripts/remote/d1_sweep.sh rec2         # retrain on batch 1 + 2 (configs/d1/sweep_b12_<v>.yaml,
#                                                            # runs lora_b12_<v>, offline b12_<v>.json vs d1_b12 / d3_r2b)
#   D1V_CFG=lfm3 D1V_LABELS=lfm3 D1V_SET=b12 bash scripts/remote/d1_sweep.sh r64ce   # LFM3 variants
#       (configs/d1/lfm3_b12_<v>.yaml; label files *_lfm3 = the same rows + start_frame / happening records from
#       scripts/lfm3_enrich_labels.py; the b12 lfm3 train file is merged here from the r2 / r2b2 lfm3 files)
set -uo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # before d1_env.sh, which cd's into /workspace/cove
# shellcheck disable=SC1091
source "${PERSIST}/d1_env.sh" >/dev/null
cd "${TREE}"
say0() { printf '[d1_sweep] tree %s\n' "${TREE}"; }; say0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
RUNS="${PERSIST}/runs"; OUT="${D1V_OUT:-${RUNS}/d1v}"; LOGS="${D1V_LOGS:-${PERSIST}/logs/d1v}"  # box 2: runs/d1_sweep
CFGP="${D1V_CFG:-sweep}"   # config name prefix: configs/d1/<CFGP>_<SET>_<variant>.yaml
LS=""; [ "${D1V_LABELS:-}" = lfm3 ] && LS="_lfm3"   # label files with the LFM3 records (same rows)
VAL="${PERSIST}/data/r2/labels/v13_k1_proprio${LS}/val.jsonl"
SET="${D1V_SET:-b1}"
case "${SET}" in
  b1)  TR="${PERSIST}/data/r2/labels/v13_k1_proprio${LS}/train.jsonl"; PFX=""
       REF=("${RUNS}/d1/offline/d1_b1.json" "${RUNS}/d1/offline/d3_r2a.json") ;;
  b12) TR="${PERSIST}/data/r2_b12/labels/k1_proprio${LS}/train.jsonl"; PFX="b12_"
       REF=("${RUNS}/d1/offline/d1_b12.json" "${RUNS}/d1/offline/d3_r2b.json") ;;
  *) echo "D1V_SET must be b1 or b12"; exit 1 ;;
esac
if [ -n "${LS}" ] && [ "${SET}" = b12 ] && [ ! -s "${TR}" ]; then
  "${D1_PY}" scripts/remote/merge_labels.py --out "${TR}" "${PERSIST}/data/r2/labels/v13_k1_proprio${LS}/train.jsonl" \
    "${PERSIST}/data/r2b2/labels/v13_k1_proprio${LS}/train.jsonl" || { echo "lfm3 merge failed"; exit 1; }
fi
[ -z "${LS}" ] || { [ -s "${TR}" ] && [ -s "${VAL}" ]; } || { echo "missing ${TR} or ${VAL}"; exit 1; }
mkdir -p "${OUT}/offline" "${OUT}/latency" "${LOGS}"
say() { printf '[d1_sweep %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
if [ "${WAIT_FOR_QUEUE_EXIT:-0}" = 1 ]; then
  say "waiting for QUEUE_EXIT in ${PERSIST}/logs/d1_queue.log"
  start=$(wc -l < "${PERSIST}/logs/d1_queue.log")
  until tail -n +"$((start + 1))" "${PERSIST}/logs/d1_queue.log" | grep -q QUEUE_EXIT; do sleep 20; done
fi

variant() {
  local v="$1" cfg="configs/d1/${CFGP}_${SET}_$1.yaml" run="${OUT}/lora_${PFX}$1"
  [ -f "${cfg}" ] || { say "no ${cfg}"; return 1; }
  if [ ! -s "${run}/final/val_metrics.json" ]; then
    say "train ${v}"
    "${D1_PY}" -m cove.arbiter.train_lora --config "${cfg}" --train "${TR}" --val "${VAL}" --out "${run}" \
      >> "${LOGS}/train_${PFX}${v}.log" 2>&1 || { say "train ${v} FAILED"; tail -n 20 "${LOGS}/train_${PFX}${v}.log"; return 1; }
    [ -d "${run}/best" ] && cp "${run}/final/temperatures.json" "${run}/best/" 2>/dev/null
  fi
  local o="${OUT}/offline/${SET}_${v}.json"
  if [ ! -s "${o}" ]; then
    say "offline_eval ${v}"
    "${D1_PY}" -m cove.arbiter.offline_eval run --config "${cfg}" --val "${VAL}" --adapter "${run}/final" \
      --name "${SET}_${v}" --out "${o}" > "${LOGS}/offline_${PFX}${v}.log" 2>&1 || { say "offline ${v} FAILED"; return 1; }
  fi
  ls "${REF[@]}" >/dev/null 2>&1 || { say "no reference JSONs here: compare skipped"; return 0; }
  "${D1_PY}" -m cove.arbiter.offline_eval compare --ref "${SET}_${v}" --out "${OUT}/offline/compare_${SET}_${v}.json" \
    "${o}" "${REF[@]}" > "${LOGS}/compare_${PFX}${v}.log" 2>&1
  tail -n 6 "${LOGS}/compare_${PFX}${v}.log"
}

latency() {
  local v="$1" cfg="configs/d1/${CFGP}_${SET}_$1.yaml" run="${OUT}/lora_${PFX}$1"
  local hw; hw=$("${D1_PY}" -c "import yaml; print(yaml.safe_load(open('${cfg}'))['prompt']['image_hw'][0])")
  local nf; nf=$("${D1_PY}" -c "import yaml; p=yaml.safe_load(open('${cfg}'))['prompt']; print(p['n_frames'] + int(bool(p.get('start_frame'))))")
  say "latency ${v} (image ${hw} px; other GPU processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l))"
  "${D1_PY}" -m cove.arbiter.bench_latency --kind d1 --config "${cfg}" --lora "${run}/final" --readout-modes packed \
    --n-frames "${nf}" --stereo 0 --image-hw "${hw}" --K 16 --scenarios stream refresh --iters 200 --warmup 10 \
    --cpu-threads 8 --gc-freeze --proprio --out "${OUT}/latency/${SET}_${v}.json" > "${LOGS}/latency_${PFX}${v}.log" 2>&1
  tail -n 3 "${LOGS}/latency_${PFX}${v}.log"
}

for v in "$@"; do
  case "${v}" in
    latency:*) latency "${v#latency:}" ;;
    *) variant "${v}" ;;
  esac
done
say "SWEEP_DONE $*"
