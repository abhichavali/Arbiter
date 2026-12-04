#!/usr/bin/env bash
# GLiDE-2B Arbiter experiments on the rented 5090 (REMOTE ONLY). Stages are resumable (skip work whose result file
# exists; FORCE=1 redoes it), log to ${LOGS}/<stage>*.log and write result JSONs under ${GOUT} (validation only).
#
#   bash scripts/remote/glide_run.sh check            # vendor parity (Glide.decide) + LoRA grads + overfit, A and B
#   bash scripts/remote/glide_run.sh zeroshot         # offline val: A (grafted vision) and B (as released, no images)
#   GLIDE_DATA=b12 bash scripts/remote/glide_run.sh train          # LoRA (variant A), smoke first, then full
#   GLIDE_DATA=b1 MAX_STEPS=300 bash scripts/remote/glide_run.sh train   # short b1 run (smoke/short window only)
#   GLIDE_DATA=b12 bash scripts/remote/glide_run.sh offline_eval   # val: final (+best), paired vs d1/d3 references
#   GLIDE_DATA=b12 bash scripts/remote/glide_run.sh latency        # N=2 mono 256 px K=16, gate p95 <= 80 ms
#   GLIDE_VARIANT=text ...                                         # variant B (no images) for train/offline/latency
#
# Variant A = "GLiDE-2B + grafted Qwen3.5-2B vision tower" (NOT a vendor configuration); B = "GLiDE-2B as released,
# no images". Needs scripts/remote/glide_bootstrap.sh (venv_glide, model dir, ${PERSIST}/glide_env.sh).
set -euo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "${PERSIST}/glide_env.sh" ] || { echo "missing ${PERSIST}/glide_env.sh: run scripts/remote/glide_bootstrap.sh"; exit 1; }
# shellcheck disable=SC1091
source "${PERSIST}/glide_env.sh"
cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
RUNS="${COVE_RUNS:-${PERSIST}/runs}"
DATA="${COVE_DATA:-${PERSIST}/data}"
GOUT="${GOUT:-${RUNS}/glide}"
LOGS="${GLIDE_LOGS:-${PERSIST}/logs/glide}"
V="${GLIDE_DATA:-b12}"
VAR="${GLIDE_VARIANT:-vis}"
case "${V}" in b1|b12) ;; *) echo "GLIDE_DATA must be b1 or b12"; exit 2;; esac
case "${VAR}" in vis|text) ;; *) echo "GLIDE_VARIANT must be vis or text"; exit 2;; esac
VAL="${GLIDE_VAL:-${DATA}/r2/labels/v13_k1_proprio/val.jsonl}"
TR_B1="${DATA}/r2/labels/v13_k1_proprio/train.jsonl"
TR_B12="${DATA}/r2_b12/labels/k1_proprio/train.jsonl"
SUF=""; [ "${VAR}" = text ] && SUF="_text"
CFG="configs/glide/arbiter_glide_${V}${SUF}.yaml"
[ "${VAR}" = text ] && [ "${V}" = b1 ] && CFG="configs/glide/arbiter_glide_b12_text.yaml"  # same settings, data via --train
CFG="${GLIDE_CFG:-${CFG}}"   # override (e.g. the budget-limited b1 run)
ZCFG_VIS="configs/glide/arbiter_glide_zeroshot.yaml"
ZCFG_TEXT="configs/glide/arbiter_glide_zeroshot_text.yaml"
RUN_DIR="${GLIDE_RUN_DIR:-${GOUT}/lora_r16_${V}${SUF}${MAX_STEPS:+_s${MAX_STEPS}}}"
TAG=""; case "${GLIDE_VAL:-}" in *first12ep*) TAG="_sub12ep";; esac   # val subset: first 12 of 24 episodes
NAME="glide_${V}${SUF}${MAX_STEPS:+_s${MAX_STEPS}}${TAG}"
REF="${GLIDE_REF_DIR:-${RUNS}/d1/offline}"   # read-only reference results (d1 / d3 rows on the same val file)
MIN_FREE_MB="${MIN_FREE_MB:-9000}"
mkdir -p "${GOUT}/check" "${GOUT}/offline" "${GOUT}/latency" "${LOGS}"
say() { printf '\n\033[1;36m[glide_run %s]\033[0m %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf '\033[1;31m[glide_run ERROR]\033[0m %s\n' "$*"; exit 1; }
done_json() { [ "${FORCE:-0}" != 1 ] && [ -s "$1" ]; }
need() { [ -f "$1" ] || die "missing $1"; }
case "${VAL}" in *test*) die "VAL must be a validation file";; esac
vram_ok() {  # never start next to other jobs without headroom (they must not OOM)
  local free; free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)"
  [ "${free}" -ge "${MIN_FREE_MB}" ] || die "only ${free} MiB free on the GPU (< ${MIN_FREE_MB}): not starting"
  say "GPU free ${free} MiB"
}

stage_check() {
  need "${TR_B1}"
  local v cfg out
  for v in vis text; do
    cfg="configs/glide/arbiter_glide_b1.yaml"; [ "${v}" = text ] && cfg="configs/glide/arbiter_glide_b12_text.yaml"
    out="${GOUT}/check/grad_check_${v}.json"
    if done_json "${out}" && grep -q '"passed": true' "${out}"; then say "check ${v}: done"; continue; fi
    vram_ok
    say "check ${v} -> ${out}"
    # parity prompts and overfit rows are TRAIN rows (nothing fitted on val)
    "${GLIDE_PY}" -m cove.arbiter.grad_check_glide --config "${cfg}" --data "${TR_B1}" --out "${out}" \
      > "${LOGS}/check_${v}.log" 2>&1 || { tail -n 40 "${LOGS}/check_${v}.log"; die "check ${v} failed"; }
    tail -n 25 "${LOGS}/check_${v}.log"
  done
}

offline_one() {  # offline_one <name> <config> [args...]
  local name="$1" cfg="$2"; shift 2
  local out="${GOUT}/offline/${name}.json"
  done_json "${out}" && { say "offline ${name}: done"; return 0; }
  vram_ok
  say "offline ${name} -> ${out}"
  "${GLIDE_PY}" -m cove.arbiter.offline_eval run --config "${cfg}" --val "${VAL}" --name "${name}" --out "${out}" "$@" \
    > "${LOGS}/offline_${name}.log" 2>&1 || { tail -n 30 "${LOGS}/offline_${name}.log"; die "offline ${name} failed"; }
  tail -n 1 "${LOGS}/offline_${name}.log"
}

refs() {  # existing reference result files (read-only)
  local r
  for r in d1_zeroshot_multiple d1_b1 d1_b12 d3_zeroshot d3_r2a d3_r2b; do
    [ -s "${REF}/${r}.json" ] && echo "${REF}/${r}.json"
  done
  return 0
}

stage_zeroshot() {
  need "${VAL}"
  offline_one glide_zeroshot_vis "${ZCFG_VIS}" --zero-shot
  offline_one glide_zeroshot_text "${ZCFG_TEXT}" --zero-shot
  mapfile -t R < <(refs)
  "${GLIDE_PY}" -m cove.arbiter.offline_eval compare --ref glide_zeroshot_vis --out "${GOUT}/offline/compare_zeroshot.json" \
    "${GOUT}/offline/glide_zeroshot_vis.json" "${GOUT}/offline/glide_zeroshot_text.json" "${R[@]}" \
    | tee "${LOGS}/compare_zeroshot.log"
}

stage_zeroshot_vis() {  # variant A only (time-boxed slots); val = GLIDE_VAL (full, or the 12-episode subset)
  need "${VAL}"
  offline_one "glide_zeroshot_vis${TAG}" "${ZCFG_VIS}" --zero-shot
  mapfile -t R < <(refs)
  "${GLIDE_PY}" -m cove.arbiter.offline_eval compare --ref "glide_zeroshot_vis${TAG}" \
    --out "${GOUT}/offline/compare_zeroshot_vis${TAG}.json" "${GOUT}/offline/glide_zeroshot_vis${TAG}.json" "${R[@]}" \
    | tee "${LOGS}/compare_zeroshot_vis${TAG}.log"
}

stage_train() {
  local tr="${TR_B1}"; [ "${V}" = b12 ] && tr="${TR_B12}"
  need "${tr}"; need "${VAL}"
  [ "${V}" = b12 ] && [ "$(wc -l < "${tr}")" != 22450 ] && die "${tr}: expected 22,450 rows"
  local res="${GOUT}/train_${NAME#glide_}.json" steps=()
  [ -n "${MAX_STEPS:-}" ] && steps=(--max-steps "${MAX_STEPS}")
  if done_json "${res}" && [ -s "${RUN_DIR}/final/val_metrics.json" ]; then say "train ${NAME}: done (${res})"; return 0; fi
  vram_ok
  if [ ! -s "${RUN_DIR}/smoke.json" ]; then
    say "train ${NAME}: smoke (${CFG}, ${tr})"
    "${GLIDE_PY}" -m cove.arbiter.train_lora --config "${CFG}" --train "${tr}" --val "${VAL}" --out "${RUN_DIR}" --smoke \
      > "${LOGS}/train_${NAME}_smoke.log" 2>&1 || { tail -n 30 "${LOGS}/train_${NAME}_smoke.log"; die "smoke failed"; }
    tail -n 2 "${LOGS}/train_${NAME}_smoke.log"
  fi
  [ "${SMOKE_ONLY:-0}" = 1 ] && { say "SMOKE_ONLY: stop"; return 0; }
  say "train ${NAME}: full run -> ${RUN_DIR} (resumes from ckpt/)"
  "${GLIDE_PY}" -m cove.arbiter.train_lora --config "${CFG}" --train "${tr}" --val "${VAL}" --out "${RUN_DIR}" "${steps[@]}" \
    >> "${LOGS}/train_${NAME}.log" 2>&1 || { tail -n 30 "${LOGS}/train_${NAME}.log"; die "train failed (rerun resumes)"; }
  [ -d "${RUN_DIR}/best" ] && cp "${RUN_DIR}/final/temperatures.json" "${RUN_DIR}/best/" 2>/dev/null || true
  "${GLIDE_PY}" - "${RUN_DIR}" "${res}" "${tr}" <<'PY'
import hashlib, json, sys
from pathlib import Path
run, res, tr = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
vm = json.loads((run / "final" / "val_metrics.json").read_text())
md5 = hashlib.md5((run / "final" / "adapter.safetensors").read_bytes()).hexdigest()
best = json.loads((run / "best" / "best_step.json").read_text()) if (run / "best" / "best_step.json").exists() else None
smoke = json.loads((run / "smoke.json").read_text()) if (run / "smoke.json").exists() else None
log = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if l.strip()]
out = {"run_dir": str(run), "train": tr, "final_adapter_md5": md5, "best_step": best, "smoke": smoke,
       "val_top1": vm["calibrated"]["choice"]["top1"], "val_brier_total_uncal": vm["uncalibrated"].get("brier_total"),
       "val_choice_ece_cal": vm["calibrated"]["choice"]["ece"], "temperatures": vm["temperatures"],
       "val_curve": [r for r in log if r.get("val")]}
res.write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("final_adapter_md5", "val_top1", "val_choice_ece_cal", "best_step")}))
PY
}

stage_offline_eval() {
  need "${VAL}"
  [ -s "${RUN_DIR}/final/adapter.safetensors" ] || die "no adapter at ${RUN_DIR}/final: run the train stage"
  offline_one "${NAME}" "${CFG}" --adapter "${RUN_DIR}/final"
  [ -s "${RUN_DIR}/best/adapter.safetensors" ] && offline_one "${NAME}_best" "${CFG}" --adapter "${RUN_DIR}/best"
  local runs=("${GOUT}/offline/${NAME}.json")
  [ -s "${GOUT}/offline/${NAME}_best.json" ] && runs+=("${GOUT}/offline/${NAME}_best.json")
  local z; for z in "glide_zeroshot_vis${TAG}" "glide_zeroshot_text${TAG}"; do
    [ -s "${GOUT}/offline/${z}.json" ] && runs+=("${GOUT}/offline/${z}.json"); done
  mapfile -t R < <(refs)
  say "compare -> ${GOUT}/offline/compare_${NAME}.json"
  "${GLIDE_PY}" -m cove.arbiter.offline_eval compare --ref "${NAME}" --out "${GOUT}/offline/compare_${NAME}.json" \
    "${runs[@]}" "${R[@]}" | tee "${LOGS}/compare_${NAME}.log"
}

bench_one() {  # bench_one <name> <config> [args...]
  local name="$1" cfg="$2"; shift 2
  local out="${GOUT}/latency/${name}.json" nf=2
  grep -q "n_frames: 0" "${cfg}" && nf=0
  done_json "${out}" && { say "latency ${name}: done"; return 0; }
  vram_ok
  say "latency ${name} -> ${out}"
  "${GLIDE_PY}" -m cove.arbiter.bench_latency --kind glide --config "${cfg}" --readout-modes per_question --n-frames "${nf}" \
    --stereo 0 --image-hw 256 --K 16 --scenarios stream refresh --iters "${BENCH_ITERS:-200}" --warmup 10 --cpu-threads 8 \
    --gc-freeze --proprio --no-fast --out "${out}" "$@" > "${LOGS}/latency_${name}.log" 2>&1 \
    || { tail -n 20 "${LOGS}/latency_${name}.log"; say "latency ${name} FAILED (see log)"; return 1; }
  tail -n 3 "${LOGS}/latency_${name}.log"
}

stage_latency() {
  local other; other="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  [ "${other}" = 0 ] || say "WARNING: ${other} other GPU process(es) running: latency is shared-GPU latency"
  if [ -s "${RUN_DIR}/final/adapter.safetensors" ]; then
    bench_one "${NAME}_eager" "${CFG}" --lora "${RUN_DIR}/final" || true
    bench_one "${NAME}_merged" "${CFG}" --lora "${RUN_DIR}/final" --glide-merge || true
  else
    local z="${ZCFG_VIS}"; [ "${VAR}" = text ] && z="${ZCFG_TEXT}"
    bench_one "glide_zeroshot_${VAR}" "${z}" || true
  fi
  ls "${GOUT}/latency/"*.json >/dev/null 2>&1 || die "no latency result"
}

STAGES=("$@")
[ ${#STAGES[@]} -gt 0 ] || { sed -n '2,14p' "$0"; exit 2; }
for s in "${STAGES[@]}"; do
  case "${s}" in
    check|zeroshot|zeroshot_vis|train|offline_eval|latency) "stage_${s}" ;;
    *) die "unknown stage ${s}" ;;
  esac
done
say "done: ${STAGES[*]}"
