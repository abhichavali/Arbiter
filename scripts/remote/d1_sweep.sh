#!/usr/bin/env bash
# VALIDATION-ONLY d1 variant sweep on batch-1 data (docs/D1_NOTES.md, sweep). REMOTE ONLY. Run from a tree that is
# NOT the d1q queue's (/workspace/cove_v2). Each variant: full v4b-recipe train (configs/d1/sweep_b1_<name>.yaml,
# 2 epochs, 1,870 steps), offline_eval of final/ on the r2 val rows, paired compare vs d1_b1 and d3_r2a. Resumable.
#
#   bash scripts/remote/d1_sweep.sh ctx img512 r32proj      # variants in order
#   WAIT_FOR_QUEUE_EXIT=1 bash scripts/remote/d1_sweep.sh order lr2e4   # start after d1q prints QUEUE_EXIT
#   bash scripts/remote/d1_sweep.sh latency:img512           # latency bench of a variant's adapter
set -uo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # before d1_env.sh, which cd's into /workspace/cove
# shellcheck disable=SC1091
source "${PERSIST}/d1_env.sh" >/dev/null
cd "${TREE}"
say0() { printf '[d1_sweep] tree %s\n' "${TREE}"; }; say0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
RUNS="${PERSIST}/runs"; OUT="${D1V_OUT:-${RUNS}/d1v}"; LOGS="${D1V_LOGS:-${PERSIST}/logs/d1v}"  # box 2: runs/d1_sweep
VAL="${PERSIST}/data/r2/labels/v13_k1_proprio/val.jsonl"
TR="${PERSIST}/data/r2/labels/v13_k1_proprio/train.jsonl"
REF=("${RUNS}/d1/offline/d1_b1.json" "${RUNS}/d1/offline/d3_r2a.json")
mkdir -p "${OUT}/offline" "${OUT}/latency" "${LOGS}"
say() { printf '[d1_sweep %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
if [ "${WAIT_FOR_QUEUE_EXIT:-0}" = 1 ]; then
  say "waiting for QUEUE_EXIT in ${PERSIST}/logs/d1_queue.log"
  start=$(wc -l < "${PERSIST}/logs/d1_queue.log")
  until tail -n +"$((start + 1))" "${PERSIST}/logs/d1_queue.log" | grep -q QUEUE_EXIT; do sleep 20; done
fi

variant() {
  local v="$1" cfg="configs/d1/sweep_b1_$1.yaml" run="${OUT}/lora_$1"
  [ -f "${cfg}" ] || { say "no ${cfg}"; return 1; }
  if [ ! -s "${run}/final/val_metrics.json" ]; then
    say "train ${v}"
    "${D1_PY}" -m cove.arbiter.train_lora --config "${cfg}" --train "${TR}" --val "${VAL}" --out "${run}" \
      >> "${LOGS}/train_${v}.log" 2>&1 || { say "train ${v} FAILED"; tail -n 20 "${LOGS}/train_${v}.log"; return 1; }
    [ -d "${run}/best" ] && cp "${run}/final/temperatures.json" "${run}/best/" 2>/dev/null
  fi
  local o="${OUT}/offline/b1_${v}.json"
  if [ ! -s "${o}" ]; then
    say "offline_eval ${v}"
    "${D1_PY}" -m cove.arbiter.offline_eval run --config "${cfg}" --val "${VAL}" --adapter "${run}/final" \
      --name "b1_${v}" --out "${o}" > "${LOGS}/offline_${v}.log" 2>&1 || { say "offline ${v} FAILED"; return 1; }
  fi
  ls "${REF[@]}" >/dev/null 2>&1 || { say "no reference JSONs here: compare skipped"; return 0; }
  "${D1_PY}" -m cove.arbiter.offline_eval compare --ref "b1_${v}" --out "${OUT}/offline/compare_b1_${v}.json" \
    "${o}" "${REF[@]}" > "${LOGS}/compare_${v}.log" 2>&1
  tail -n 6 "${LOGS}/compare_${v}.log"
}

latency() {
  local v="$1" cfg="configs/d1/sweep_b1_$1.yaml" run="${OUT}/lora_$1"
  local hw; hw=$("${D1_PY}" -c "import yaml; print(yaml.safe_load(open('${cfg}'))['prompt']['image_hw'][0])")
  say "latency ${v} (image ${hw} px; other GPU processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l))"
  "${D1_PY}" -m cove.arbiter.bench_latency --kind d1 --config "${cfg}" --lora "${run}/final" --readout-modes packed \
    --n-frames 2 --stereo 0 --image-hw "${hw}" --K 16 --scenarios stream refresh --iters 200 --warmup 10 \
    --cpu-threads 8 --gc-freeze --proprio --out "${OUT}/latency/b1_${v}.json" > "${LOGS}/latency_${v}.log" 2>&1
  tail -n 3 "${LOGS}/latency_${v}.log"
}

for v in "$@"; do
  case "${v}" in
    latency:*) latency "${v#latency:}" ;;
    *) variant "${v}" ;;
  esac
done
say "SWEEP_DONE $*"
