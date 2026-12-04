#!/usr/bin/env bash
# d1-2B Arbiter experiments on the rented 5090 (REMOTE ONLY). Each stage is resumable (skips work whose result file
# exists; FORCE=1 redoes it), logs to ${LOGS}/<stage>*.log and writes a result JSON under ${D1OUT}.
#
#   bash scripts/remote/d1_run.sh check          # parity with system_one + LoRA grads + 20-step overfit
#   bash scripts/remote/d1_run.sh zeroshot       # offline val: d1 zero-shot (multiple-choice and softmax readouts)
#   D1_DATA=b1  bash scripts/remote/d1_run.sh train         # LoRA on batch 1 (= r2a's rows); smoke first, then full
#   D1_DATA=b12 bash scripts/remote/d1_run.sh train         # LoRA on batch 1 + batch 2 (merges the labels first)
#   D1_DATA=b1  bash scripts/remote/d1_run.sh offline_eval  # same val rows: d1 ft (final, best) + d3 zero-shot/r2a/r2b
#   D1_DATA=b1  bash scripts/remote/d1_run.sh latency       # deployed setting N=2 mono 256 px K=16 (+ proprio line)
#   bash scripts/remote/d1_run.sh all            # check zeroshot train offline_eval latency (stops at the first failure)
#   D1_DATA=b1  bash scripts/remote/d1_run.sh val60         # OPTIONAL closed loop (Isaac env + API key), see D1_NOTES
#
# Needs: scripts/remote/d1_bootstrap.sh (venv_d1, ${PERSIST}/d1_env.sh); data under ${DATA} (docs/D1_NOTES.md, upload);
# for the d3 rows also the d3 venv (WITH_D3=1 d1_bootstrap.sh, or bootstrap.sh) and the r2a/r2b adapters.
set -euo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
[ -f "${PERSIST}/d1_env.sh" ] || { echo "missing ${PERSIST}/d1_env.sh: run scripts/remote/d1_bootstrap.sh on the 5090"; exit 1; }
# shellcheck disable=SC1091
source "${PERSIST}/d1_env.sh"
cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
RUNS="${COVE_RUNS:-${PERSIST}/runs}"
DATA="${COVE_DATA:-${PERSIST}/data}"
D1OUT="${D1OUT:-${RUNS}/d1}"
LOGS="${D1_LOGS:-${PERSIST}/logs/d1}"
V="${D1_DATA:-b1}"
case "${V}" in b1|b12) ;; *) echo "D1_DATA must be b1 or b12"; exit 2;; esac
VAL="${D1_VAL:-${DATA}/r2/labels/v13_k1_proprio/val.jsonl}"   # 1,232 rows = r2a's val = r2b's (r2m_b) val rows
TR_B1="${DATA}/r2/labels/v13_k1_proprio/train.jsonl"           # 7,479 rows (r2a's training set)
TR_B2="${DATA}/r2b2/labels/v13_k1_proprio/train.jsonl"         # 14,971 rows (batch 2)
TR_B12="${DATA}/r2_b12/labels/k1_proprio/train.jsonl"          # merged b1 + b2 (stage data)
CFG="configs/d1/arbiter_d1_${V}.yaml"
ZCFG="configs/d1/arbiter_d1_zeroshot.yaml"
RUN_DIR="${RUNS}/arbiter/d1_lora_r16_${V}"
D3_CFG="configs/arbiter_v4b.yaml"                                 # r2a/r2b's recipe (packed terse, proprio)
D3_R2A="${D3_R2A:-${RUNS}/arbiter/lora_r16_r2a/final}"
D3_R2B="${D3_R2B:-${RUNS}/arbiter/lora_r16_r2b/final}"
R2B_MD5="baeb2f943e62ffb2b7be83ad5f64185f"
mkdir -p "${D1OUT}" "${LOGS}"
say() { printf '\n\033[1;36m[d1_run %s]\033[0m %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf '\033[1;31m[d1_run ERROR]\033[0m %s\n' "$*"; exit 1; }
done_json() { [ "${FORCE:-0}" != 1 ] && [ -s "$1" ]; }
need() { [ -f "$1" ] || die "missing $1 (see docs/D1_NOTES.md: data upload)"; }
case "${VAL}" in *test*) die "VAL must be a validation file";; esac

stage_check() {
  local out="${D1OUT}/check/grad_check_d1.json"
  if done_json "${out}" && grep -q '"passed": true' "${out}"; then say "check: done (${out})"; return 0; fi
  need "${TR_B1}"
  say "check -> ${out}"
  # parity prompts and the 8 overfit rows come from TRAIN rows (nothing is fitted on val)
  "${D1_PY}" -m cove.arbiter.grad_check_d1 --config "${CFG}" --data "${TR_B1}" --out "${out}" \
    > "${LOGS}/check.log" 2>&1 || { tail -n 30 "${LOGS}/check.log"; die "check failed (${out}, ${LOGS}/check.log)"; }
  tail -n 20 "${LOGS}/check.log"
}

stage_zeroshot() {
  need "${VAL}"
  local r
  for r in multiple softmax; do
    local name="d1_zeroshot_${r}" out="${D1OUT}/offline/d1_zeroshot_${r}.json"
    done_json "${out}" && { say "zeroshot ${r}: done"; continue; }
    say "zeroshot ${r} -> ${out}"
    "${D1_PY}" -m cove.arbiter.offline_eval run --config "${ZCFG}" --val "${VAL}" --zero-shot --readout "${r}" \
      --name "${name}" --out "${out}" > "${LOGS}/zeroshot_${r}.log" 2>&1 \
      || { tail -n 30 "${LOGS}/zeroshot_${r}.log"; die "zeroshot ${r} failed"; }
    tail -n 1 "${LOGS}/zeroshot_${r}.log"
  done
}

stage_data() {
  [ "${V}" = b12 ] || return 0
  if [ -s "${TR_B12}" ] && [ "$(wc -l < "${TR_B12}")" = 22450 ]; then say "data: ${TR_B12} present"; return 0; fi
  need "${TR_B1}"; need "${TR_B2}"
  say "data: merging batch 1 + batch 2 -> ${TR_B12}"
  "${D1_PY}" scripts/remote/merge_labels.py --out "${TR_B12}" "${TR_B1}" "${TR_B2}"
  "${D1_PY}" - "${TR_B12}" <<'EOF'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
miss = sum(not os.path.exists(r["frames_path"]) for r in rows)
splits = {r["split"] for r in rows}
print(f"merged rows {len(rows)} splits {splits} missing frames {miss}")
sys.exit(0 if len(rows) == 22450 and miss == 0 and splits == {"train"} else 1)
EOF
}

stage_train() {
  stage_data
  local tr="${TR_B1}"; [ "${V}" = b12 ] && tr="${TR_B12}"
  need "${tr}"; need "${VAL}"
  local res="${D1OUT}/train_${V}.json"
  if done_json "${res}" && [ -s "${RUN_DIR}/final/val_metrics.json" ]; then say "train ${V}: done (${res})"; return 0; fi
  if [ ! -s "${RUN_DIR}/smoke.json" ] || [ "${FORCE:-0}" = 1 ]; then
    say "train ${V}: smoke (${CFG}, ${tr})"
    "${D1_PY}" -m cove.arbiter.train_lora --config "${CFG}" --train "${tr}" --val "${VAL}" --out "${RUN_DIR}" --smoke \
      > "${LOGS}/train_${V}_smoke.log" 2>&1 || { tail -n 30 "${LOGS}/train_${V}_smoke.log"; die "smoke failed"; }
    tail -n 2 "${LOGS}/train_${V}_smoke.log"
  fi
  say "train ${V}: full run -> ${RUN_DIR} (resumes from ${RUN_DIR}/ckpt if present)"
  "${D1_PY}" -m cove.arbiter.train_lora --config "${CFG}" --train "${tr}" --val "${VAL}" --out "${RUN_DIR}" \
    >> "${LOGS}/train_${V}.log" 2>&1 || { tail -n 30 "${LOGS}/train_${V}.log"; die "train failed (rerun resumes)"; }
  [ -d "${RUN_DIR}/best" ] && cp "${RUN_DIR}/final/temperatures.json" "${RUN_DIR}/best/" 2>/dev/null || true
  "${D1_PY}" - "${RUN_DIR}" "${res}" "${tr}" <<'EOF'
import hashlib, json, sys
from pathlib import Path
run, res, tr = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
vm = json.loads((run / "final" / "val_metrics.json").read_text())
md5 = hashlib.md5((run / "final" / "adapter.safetensors").read_bytes()).hexdigest()
best = json.loads((run / "best" / "best_step.json").read_text()) if (run / "best" / "best_step.json").exists() else None
smoke = json.loads((run / "smoke.json").read_text()) if (run / "smoke.json").exists() else None
ledger = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if l.strip()]
out = {"run_dir": str(run), "train": tr, "final_adapter_md5": md5, "best_step": best, "smoke": smoke,
       "val_top1": vm["calibrated"]["choice"]["top1"], "val_brier_total_uncal": vm["uncalibrated"].get("brier_total"),
       "val_choice_ece_cal": vm["calibrated"]["choice"]["ece"], "temperatures": vm["temperatures"],
       "val_curve": [r for r in ledger if r.get("val")]}
res.parent.mkdir(parents=True, exist_ok=True)
res.write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("final_adapter_md5", "val_top1", "val_choice_ece_cal", "best_step")}))
EOF
}

offline_one() {  # offline_one <py> <name> <config> [args...]
  local py="$1" name="$2" cfg="$3"; shift 3
  local out="${D1OUT}/offline/${name}.json"
  done_json "${out}" && { say "offline ${name}: done"; return 0; }
  say "offline ${name} -> ${out}"
  "${py}" -m cove.arbiter.offline_eval run --config "${cfg}" --val "${VAL}" --name "${name}" --out "${out}" "$@" \
    > "${LOGS}/offline_${name}.log" 2>&1 || { tail -n 30 "${LOGS}/offline_${name}.log"; die "offline ${name} failed"; }
  tail -n 1 "${LOGS}/offline_${name}.log"
}

stage_offline_eval() {
  need "${VAL}"
  stage_zeroshot
  [ -s "${RUN_DIR}/final/adapter.safetensors" ] || die "no d1 adapter at ${RUN_DIR}/final: run the train stage"
  offline_one "${D1_PY}" "d1_${V}" "${CFG}" --adapter "${RUN_DIR}/final"
  [ -s "${RUN_DIR}/best/adapter.safetensors" ] && offline_one "${D1_PY}" "d1_${V}_best" "${CFG}" --adapter "${RUN_DIR}/best"
  local runs=("${D1OUT}/offline/d1_${V}.json" "${D1OUT}/offline/d1_zeroshot_multiple.json"
              "${D1OUT}/offline/d1_zeroshot_softmax.json")
  [ -s "${D1OUT}/offline/d1_${V}_best.json" ] && runs+=("${D1OUT}/offline/d1_${V}_best.json")
  if [ -n "${D3_PY:-}" ] && [ -x "${D3_PY}" ]; then
    offline_one "${D3_PY}" d3_zeroshot "${D3_CFG}" --kind d3 --zero-shot && runs+=("${D1OUT}/offline/d3_zeroshot.json")
    if [ -s "${D3_R2A}/adapter.safetensors" ]; then
      offline_one "${D3_PY}" d3_r2a "${D3_CFG}" --kind d3 --adapter "${D3_R2A}" && runs+=("${D1OUT}/offline/d3_r2a.json")
    else say "no r2a adapter at ${D3_R2A} (upload it, docs/D1_NOTES.md): skipped"; fi
    if [ -s "${D3_R2B}/adapter.safetensors" ]; then
      [ "$(md5sum "${D3_R2B}/adapter.safetensors" | cut -d' ' -f1)" = "${R2B_MD5}" ] || die "r2b adapter md5 differs from ${R2B_MD5}"
      offline_one "${D3_PY}" d3_r2b "${D3_CFG}" --kind d3 --adapter "${D3_R2B}" && runs+=("${D1OUT}/offline/d3_r2b.json")
    else say "no r2b adapter at ${D3_R2B}: skipped"; fi
  else
    say "no d3 venv (D3_PY): d3 rows skipped (WITH_D3=1 bash scripts/remote/d1_bootstrap.sh)"
  fi
  say "compare -> ${D1OUT}/offline/compare_${V}.json"
  "${D1_PY}" -m cove.arbiter.offline_eval compare --ref "d1_${V}" --out "${D1OUT}/offline/compare_${V}.json" "${runs[@]}" \
    | tee "${LOGS}/compare_${V}.log"
}

bench_one() {  # bench_one <name> [args...]
  local name="$1"; shift
  local out="${D1OUT}/latency/${name}.json"
  done_json "${out}" && { say "latency ${name}: done"; return 0; }
  say "latency ${name} -> ${out}"
  "${D1_PY}" -m cove.arbiter.bench_latency --kind d1 --config "${CFG}" --readout-modes packed --n-frames 2 --stereo 0 \
    --image-hw 256 --K 16 --scenarios stream refresh --iters "${BENCH_ITERS:-200}" --warmup 10 --cpu-threads 8 \
    --gc-freeze --proprio --out "${out}" "$@" > "${LOGS}/latency_${name}.log" 2>&1 \
    || { tail -n 20 "${LOGS}/latency_${name}.log"; say "latency ${name} FAILED (see log)"; return 1; }
  tail -n 3 "${LOGS}/latency_${name}.log"
}

stage_latency() {
  local other
  other="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  [ "${other}" = 0 ] || say "WARNING: ${other} other GPU process(es) running: latency is shared-GPU latency"
  bench_one d1_zeroshot_eager --config "${ZCFG}" --d1-calibration shipped || true   # fused, as served
  if [ -s "${RUN_DIR}/final/adapter.safetensors" ]; then
    bench_one "d1_${V}_eager" --lora "${RUN_DIR}/final" || true
    bench_one "d1_${V}_compiled" --lora "${RUN_DIR}/final" --d1-compile || true   # merge LoRA + runtime compile
  fi
  ls "${D1OUT}/latency/"*.json >/dev/null 2>&1 || die "no latency result"
}

stage_val60() {  # closed loop, crossed val60 (seeds 1000000..1000059): the r2a/r2b val60 command with the server swapped
  [ -f "${PERSIST}/cove_env.sh" ] || die "val60 needs the Isaac env (scripts/remote/bootstrap.sh)"
  [ -n "${ANTHROPIC_API_KEY:-}" ] || die "val60 uses the sonnet_stage judge: export ANTHROPIC_API_KEY in this shell"
  local model="${VAL60_MODEL:-d1_lora}" port="${VAL60_PORT:-6201}" ck=() acfg="${CFG}" tag="${V}"
  if [ "${model}" = zero_shot_d1 ]; then acfg="${VAL60_CONFIG:-${ZCFG}}"; tag=zeroshot; else ck=(--checkpoint "${RUN_DIR}/final"); fi
  local out="${D1OUT}/val60/${tag}"
  if done_json "${out}/summary.txt"; then say "val60 ${tag}: done"; cat "${out}/summary.txt"; return 0; fi
  mkdir -p "${out}"
  export COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
  "${D1_PY}" -m cove.eval.arbiter_server --model "${model}" "${ck[@]}" --config "${acfg}" --port "${port}" \
    > "${LOGS}/val60_${tag}.srv.log" 2>&1 &
  local srv=$!
  trap 'kill ${srv} 2>/dev/null || true' EXIT
  until grep -q listening "${LOGS}/val60_${tag}.srv.log"; do
    kill -0 "${srv}" 2>/dev/null || { tail -n 30 "${LOGS}/val60_${tag}.srv.log"; die "arbiter server died"; }; sleep 5
  done
  # shellcheck disable=SC1091
  (source "${PERSIST}/cove_env.sh" >/dev/null; cd "${REPO_DIR}"; "${COVE_PY}" -m cove.eval.run --exp disturbance_recovery \
    --backend isaac --config configs/round2/eval_upright_trained.yaml --data-root "${DATA}/r2" --planner sonnet_stage \
    --set eval_split=val --set num_envs="${NUM_ENVS:-13}" --set render_hw=[512,512] --set loop.planner_latency_steps=65 \
    --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false \
    --set episodes.test=60 --set methods.cove_arbiter.remote=127.0.0.1:"${port}" \
    --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter \
    --set require_code_md5_v2=2184933c5c7740f5afbfef564b69dc40 --set variant="d1_${tag}_val60" --out "${out}") \
    > "${LOGS}/val60_${tag}.log" 2>&1 || { tail -n 30 "${LOGS}/val60_${tag}.log"; die "val60 failed"; }
  kill "${srv}" 2>/dev/null || true
  "${D1_PY}" - "${out}" <<'EOF' | tee "${out}/summary.txt"
import glob, json, sys
o = [json.loads(l)["outcome"] for l in open(glob.glob(sys.argv[1] + "/traces/disturbance_recovery/cove_arbiter.jsonl")[0])]
print("d1 val60", sum(x["success"] for x in o), "/", len(o))
EOF
}

STAGES=("$@")
[ ${#STAGES[@]} -gt 0 ] || { sed -n '2,15p' "$0"; exit 2; }
[ "${STAGES[0]}" = all ] && STAGES=(check zeroshot train offline_eval latency)
for s in "${STAGES[@]}"; do
  case "${s}" in
    check|zeroshot|data|train|offline_eval|latency|val60) "stage_${s}" ;;
    *) die "unknown stage ${s}" ;;
  esac
done
say "done: ${STAGES[*]}"
