#!/usr/bin/env bash
# One time-boxed GLiDE slot on the shared 5090 (REMOTE ONLY), in the order agreed on 2026-12-04:
#   (1) micro-benchmark on the quiet GPU: zero-shot latency (K=16, 2 frames) and a 5-step b1 smoke (s/example)
#   (2) zero-shot variant A on val: all 1,232 rows, or, if the benchmark predicts > 45 min, the fixed subset
#       "first 12 of the 24 val episodes by sorted episode id, all their rows" (same subset for the fine-tune)
#   (3) variant-A LoRA on the b1 data, max_steps sized so training + final val + offline_eval + latency end by
#       DEADLINE; then offline_eval (paired compare) and the latency bench of the adapter.
# Start it only when the GPU is free of the priority jobs (WAIT_PIDS are waited for anyway).
#
#   DEADLINE=12:15 WAIT_PIDS="10660 10665" setsid nohup bash scripts/remote/glide_slot.sh > /workspace/logs/glide/slot.log 2>&1 &
set -uo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# shellcheck disable=SC1091
source "${PERSIST}/glide_env.sh"
cd "${REPO_DIR}"
DEADLINE="${DEADLINE:-12:15}"
GOUT="${PERSIST}/runs/glide"; LOGS="${PERSIST}/logs/glide"
VAL_FULL="${PERSIST}/data/r2/labels/v13_k1_proprio/val.jsonl"
VAL_SUB="${GOUT}/data/val_first12ep.jsonl"
say() { printf '\n[glide_slot %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
left() { echo $(( $(date -u -d "${DEADLINE}" +%s) - $(date -u +%s) )); }   # seconds to the deadline
mkdir -p "${GOUT}/data" "${LOGS}"

for p in ${WAIT_PIDS:-}; do
  while kill -0 "${p}" 2>/dev/null; do sleep 30; done
done
say "start; ${WAIT_PIDS:-no} pids gone; $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) used; $(left) s to ${DEADLINE}"

# ---------------------------------------------------------------- (0) check: vendor parity (conv and Linear patch
# embedding), grads, overfit -- A only (variant B dropped)
"${GLIDE_PY}" -m cove.arbiter.grad_check_glide --config configs/glide/arbiter_glide_b1.yaml \
  --data "${PERSIST}/data/r2/labels/v13_k1_proprio/train.jsonl" --out "${GOUT}/check/grad_check_vis.json" \
  > "${LOGS}/check_vis_run2.log" 2>&1 || say "check A: gate failed or error (see ${LOGS}/check_vis_run2.log)"
# ---------------------------------------------------------------- (1) micro-benchmark
BENCH="${GOUT}/latency/glide_zeroshot_vis.json"
BENCH_ITERS=40 GLIDE_VARIANT=vis bash scripts/remote/glide_run.sh latency || say "latency zero-shot failed"
P50=$("${GLIDE_PY}" -c "import json;r=json.load(open('${BENCH}'));print(max(x['p50_ms'] for x in r['rows']))" 2>/dev/null || echo 2000)
say "zero-shot latency p50 (worst scenario) ${P50} ms"

# ---------------------------------------------------------------- (2) zero-shot A on val (or the subset)
EST=$("${GLIDE_PY}" -c "print(int(1232 * ${P50} / 1000 * 1.3))")   # offline batches 2 states; 1.3 x margin
VAL="${VAL_FULL}"
if [ "${EST}" -gt 2700 ]; then
  "${GLIDE_PY}" - "${VAL_FULL}" "${VAL_SUB}" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
base = os.path.dirname(os.path.abspath(sys.argv[1]))
for r in rows:  # frame paths are relative to the labels file: make them absolute for the copy
    if not os.path.isabs(r["frames_path"]):
        r["frames_path"] = os.path.normpath(os.path.join(base, r["frames_path"]))
    assert os.path.exists(r["frames_path"]), r["frames_path"]
assert all(r["split"] == "val" for r in rows)
ep = lambda r: r["state_id"].rsplit("_t", 1)[0]
keep = set(sorted({ep(r) for r in rows})[:12])
sub = [r for r in rows if ep(r) in keep]
with open(sys.argv[2], "w") as f:
    for r in sub:
        f.write(json.dumps(r) + "\n")
print(f"subset: {len(keep)} of {len({ep(r) for r in rows})} episodes, {len(sub)} of {len(rows)} rows: {sorted(keep)}")
PY
  VAL="${VAL_SUB}"
fi
say "zero-shot val estimate ${EST} s -> VAL=${VAL}"
GLIDE_VAL="${VAL}" bash scripts/remote/glide_run.sh zeroshot_vis || say "zero-shot A failed"

# ---------------------------------------------------------------- (3) b1 LoRA sized to the time left
SMOKE_DIR="${GOUT}/lora_r16_b1_quiet_smoke"
if [ ! -s "${SMOKE_DIR}/smoke.json" ]; then
  "${GLIDE_PY}" -m cove.arbiter.train_lora --config configs/glide/arbiter_glide_b1_budget.yaml \
    --train "${PERSIST}/data/r2/labels/v13_k1_proprio/train.jsonl" --out "${SMOKE_DIR}" --smoke \
    > "${LOGS}/train_quiet_smoke.log" 2>&1 || say "quiet smoke failed"
fi
SPE=$("${GLIDE_PY}" -c "import json;print(json.load(open('${SMOKE_DIR}/smoke.json'))['sec_per_example'])" 2>/dev/null || echo 99)
NVAL=$(wc -l < "${VAL}")
# after training: final val pass in train_lora + offline_eval final + adapter latency bench + 8 min margin
TAIL=$("${GLIDE_PY}" -c "print(int(2 * ${NVAL} * ${P50} / 1000 * 1.3 + 300 + 480))")
STEPS=$("${GLIDE_PY}" -c "print(max(0, int(($(left) - ${TAIL}) / (8 * ${SPE}))))")
say "quiet smoke ${SPE} s/example; val rows ${NVAL}; tail ${TAIL} s; ${STEPS} steps fit before ${DEADLINE}"
if [ "${STEPS}" -lt 20 ]; then say "too little time for a fine-tune: stop"; exit 0; fi
[ "${STEPS}" -gt "${MAX_CAP:-3740}" ] && STEPS="${MAX_CAP:-3740}"   # 4 epochs of b1 at most
export GLIDE_DATA=b1 GLIDE_CFG=configs/glide/arbiter_glide_b1_budget.yaml MAX_STEPS="${STEPS}" GLIDE_VAL="${VAL}"
mkdir -p "${GOUT}/lora_r16_b1_s${STEPS}" && cp -n "${SMOKE_DIR}/smoke.json" "${GOUT}/lora_r16_b1_s${STEPS}/smoke.json"
bash scripts/remote/glide_run.sh train || say "train failed"
bash scripts/remote/glide_run.sh offline_eval || say "offline_eval failed"
BENCH_ITERS=60 bash scripts/remote/glide_run.sh latency || say "latency failed"
say "slot done; $(left) s to ${DEADLINE}"
