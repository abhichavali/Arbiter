#!/usr/bin/env bash
# d1 closed-loop TEST runner on the EVAL box (REMOTE ONLY). docs/D1_TEST_PLAN.md has the design.
#
#   bash scripts/remote/d1_test.sh pins                 # keyless: arbiter code / adapter md5s + model revisions per arm
#   bash scripts/remote/d1_test.sh smoke ARM [N]        # keyless: N VAL episodes, MOCK planner (wiring + wall time)
#   bash scripts/remote/d1_test.sh plumb ARM            # 12 VAL episodes, sonnet_stage (needs the API env)
#   bash scripts/remote/d1_test.sh test ARM OFFSET      # one 40-episode TEST block (needs the API env + FINAL predecl.)
#   bash scripts/remote/d1_test.sh queue                # every block in the FINAL pre-declaration's block_order
#
# ARM: d1_zeroshot | d1_lora_b12 | d3_zeroshot | d3_r2b.  OFFSET: 400 | 440 | 480 | 520 | 560.
# plumb / test / queue run inside tmux with ANTHROPIC_API_KEY and ANTHROPIC_WORKSPACE_ID already in the environment.
# This script never prints, logs or writes them (no `set -x`; the Arbiter server is started WITHOUT them) and refuses
# to run plumb / test / queue when either is unset. smoke and pins remove both from every child's environment.
#
# Test settings = the round-two Arbiter arm's (remote_backup/runs/eval/test_r2/arbiter_off*/ recorded config;
# reconstructed command checked field by field against it): configs/round2/eval_upright_trained.yaml, sonnet_stage,
# 13 envs, 512 px render, planner latency 65, done_keeps_current, no escalate-by-argmax, 40 episodes per block,
# require_code_md5 + require_code_md5_v2. Only the Arbiter server differs per arm.
set -euo pipefail
set +x
case "$-" in *x*) echo "refusing: xtrace on"; exit 1;; esac
PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HOME="${HF_HOME:-${PERSIST}/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml   # as the round-two runs and d1_run.sh val60
D1_PY="${D1_PY:-${PERSIST}/venv_d1/bin/python}"
D3_PY="${D3_PY:-${PERSIST}/venv_arbiter/bin/python}"
RUNS="${PERSIST}/runs"
TEST_ROOT="${RUNS}/eval/test_d1"
PREDECL="${TEST_ROOT}/PREDECLARED_D1.json"
LOGS="${PERSIST}/logs/d1_test"
DATA_ROOT="${PERSIST}/data/r2"
MD5_V1="d5a69f3f885683198300e962103eb15d"
MD5_V2="2184933c5c7740f5afbfef564b69dc40"
R2B_MD5="baeb2f943e62ffb2b7be83ad5f64185f"
SEED_BASE_TEST=2000000      # configs/round2 data: collect.seed_base.test (offset 400 -> seed 2000400)
N_BLOCK=40
mkdir -p "${LOGS}" "${TEST_ROOT}"
say() { printf '[d1_test %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die() { printf '[d1_test ERROR %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" >&2; exit 1; }

arm_spec() {  # sets PY MODEL CFG CK IDX for $1
  CK=""
  case "$1" in
    d1_zeroshot) PY="${D1_PY}"; MODEL=zero_shot_d1; CFG=configs/d1/arbiter_d1_zeroshot.yaml; IDX=0 ;;
    d1_lora_b12) PY="${D1_PY}"; MODEL=d1_lora; CFG=configs/d1/arbiter_d1_b12.yaml; IDX=1
                 CK="${RUNS}/arbiter/d1_lora_r16_b12/final" ;;
    d3_zeroshot) PY="${D3_PY}"; MODEL=zero_shot_d3; CFG=configs/arbiter_v4b_eval_eager.yaml; IDX=2 ;;
    d3_r2b)      PY="${D3_PY}"; MODEL=d3_lora; CFG=configs/arbiter_v4b_eval_eager.yaml; IDX=3
                 CK="${RUNS}/arbiter/lora_r16_r2b/final" ;;
    *) die "unknown arm '$1' (d1_zeroshot | d1_lora_b12 | d3_zeroshot | d3_r2b)" ;;
  esac
  [ -x "${PY}" ] || die "no server python ${PY} (scripts/remote/d1_bootstrap.sh / bootstrap.sh)"
  [ -f "${CFG}" ] || die "missing ${CFG}"
  if [ -n "${CK}" ]; then
    [ -s "${CK}/adapter.safetensors" ] || die "no adapter at ${CK} (${1}: copy it to this box first)"
    [ -s "${CK}/temperatures.json" ] || die "no temperatures.json in ${CK}"
  fi
  if [ "$1" = d3_r2b ]; then
    [ "$(md5sum "${CK}/adapter.safetensors" | cut -d' ' -f1)" = "${R2B_MD5}" ] || die "r2b adapter md5 differs from ${R2B_MD5}"
  fi
  return 0
}

need_api_env() {
  [ -n "${ANTHROPIC_API_KEY:-}" ] || die "ANTHROPIC_API_KEY is not set in this environment (tmux server env); refusing"
  [ -n "${ANTHROPIC_WORKSPACE_ID:-}" ] || die "ANTHROPIC_WORKSPACE_ID is not set in this environment; refusing"
}

isaac_env() { [ -f "${PERSIST}/cove_env.sh" ] || die "no ${PERSIST}/cove_env.sh (scripts/remote/bootstrap.sh)"; }

SRV_PID=""
stop_server() { [ -n "${SRV_PID}" ] && kill "${SRV_PID}" 2>/dev/null || true; [ -n "${SRV_PID}" ] && wait "${SRV_PID}" 2>/dev/null || true; SRV_PID=""; }
trap stop_server EXIT

start_server() {  # start_server PORT LOG   (arm_spec first). The server never gets the API env.
  local port="$1" log="$2" ck=()
  [ -n "${CK}" ] && ck=(--checkpoint "${CK}")
  if (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null; then die "port ${port} already in use"; fi
  env -u ANTHROPIC_API_KEY -u ANTHROPIC_WORKSPACE_ID "${PY}" -m cove.eval.arbiter_server --model "${MODEL}" "${ck[@]}" \
    --config "${CFG}" --port "${port}" > "${log}" 2>&1 &
  SRV_PID=$!
  until grep -q listening "${log}" 2>/dev/null; do
    kill -0 "${SRV_PID}" 2>/dev/null || { tail -n 30 "${log}"; SRV_PID=""; die "arbiter server died (${log})"; }
    sleep 5
  done
  say "arbiter server ${MODEL} on :${port} (pid ${SRV_PID})"
}

prov() {  # prov ARM OUTFILE   (arm_spec first)
  local ck=()
  [ -n "${CK}" ] && ck=(--checkpoint "${CK}")
  env -u ANTHROPIC_API_KEY -u ANTHROPIC_WORKSPACE_ID "${PY}" scripts/remote/d1_test_prov.py --arm "$1" --model "${MODEL}" \
    --config "${CFG}" "${ck[@]}" --out "$2" > /dev/null
}

# run_eval OUT LOG PORT VARIANT SPLIT N OFFSET PLANNER [extra --set ...]   -> eval exit code
run_eval() {
  local out="$1" log="$2" port="$3" variant="$4" split="$5" n="$6" off="$7" planner="$8"; shift 8
  local md5set=(--set require_code_md5_v2="${MD5_V2}") envs="${NUM_ENVS:-13}"
  [ "${split}" = test ] && { md5set=(--set require_code_md5="${MD5_V1}" --set require_code_md5_v2="${MD5_V2}"); envs=13; }
  local lab=(--set methods.cove_arbiter.model="${MODEL}")
  [ -n "${CK}" ] && [ "${MODEL}" != d3_lora ] && lab+=(--set methods.cove_arbiter.checkpoint="${CK}")
  # the round-two r2b arm recorded model d3_lora, checkpoint null: d3_r2b keeps exactly that
  isaac_env
  ( set +x
    # shellcheck disable=SC1091
    source "${PERSIST}/cove_env.sh" > /dev/null
    cd "${REPO_DIR}"
    "${COVE_PY}" -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/round2/eval_upright_trained.yaml \
      --data-root "${DATA_ROOT}" --planner "${planner}" \
      --set eval_split="${split}" --set episode_offset="${off}" --set num_envs="${envs}" --set render_hw=[512,512] \
      --set loop.planner_latency_steps=65 \
      --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false \
      --set episodes.test="${n}" --set methods.cove_arbiter.remote=127.0.0.1:"${port}" "${lab[@]}" \
      --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter \
      "${md5set[@]}" --set variant="${variant}" "$@" --out "${out}" ) > "${log}" 2>&1
}

summarize() {  # summarize OUT -> prints one line, writes OUT/summary.txt
  "${D1_PY}" - "$1" <<'EOF' | tee "$1/summary.txt"
import glob, json, sys
o = sys.argv[1]
j = json.load(open(glob.glob(o + "/disturbance_recovery__*.json")[0]))
m = j["methods"]["cove_arbiter"]
es = [json.loads(l)["outcome"] for l in open(o + "/traces/disturbance_recovery/cove_arbiter.jsonl") if l.strip()]
c = m.get("compute") or {}
sj = c.get("stage_judge") or {}
print(f"{j['variant']} split={j['split']} n={len(es)} success={sum(bool(e['success']) for e in es)} "
      f"seeds={min(e['seed'] for e in es)}..{max(e['seed'] for e in es)} wall_s={m.get('wall_s', 0):.0f} "
      f"s_per_ep={m.get('wall_s', 0) / max(len(es), 1):.1f} arb_p50_ms={c.get('p50_ms')} arb_p95_ms={c.get('p95_ms')} "
      f"judge_usd={sj.get('usd')} md5_v2={j['provenance']['code_md5_v2']} model={m['labels'].get('model')}")
EOF
}

block_complete() {  # block_complete OUT N FIRST_SEED SPLIT -> 0 if a full, valid result is there
  [ -d "$1" ] || return 1
  "${D1_PY}" - "$1" "$2" "$3" "$4" "${MD5_V2}" <<'EOF'
import glob, json, sys
o, n, s0, split, v2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
try:
    j = json.load(open(glob.glob(o + "/disturbance_recovery__*.json")[0]))
    es = [json.loads(l)["outcome"] for l in open(o + "/traces/disturbance_recovery/cove_arbiter.jsonl") if l.strip()]
except Exception:
    sys.exit(1)
ok = (len(es) == n and sorted(e["seed"] for e in es) == list(range(s0, s0 + n)) and j["split"] == split
      and j["provenance"]["code_md5_v2"] == v2 and j["methods"]["cove_arbiter"]["n"] == n)
sys.exit(0 if ok else 1)
EOF
}

predecl_check() {  # predecl_check ARM OFFSET PROVFILE -> refuses unless FINAL, block listed, pins equal
  [ -f "${PREDECL}" ] || die "no ${PREDECL}: the test needs the FINAL pre-declaration (docs/D1_TEST_PLAN.md)"
  "${D1_PY}" - "${PREDECL}" "$1" "$2" "$3" <<'EOF' || die "pre-declaration check failed (above)"
import json, sys
p, arm, off, prov = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
d = json.load(open(p))
st = str(d.get("status", ""))
if st.split()[:1] != ["FINAL"]:
    sys.exit(f"status is {st[:40]!r}, not FINAL: refusing")
order = [(str(a), int(o)) for a, o in d.get("block_order", [])]
if (arm, off) not in order:
    sys.exit(f"block ({arm}, {off}) is not in the pre-declared block_order")
pins = (d.get("arbiter_pins") or {}).get(arm)
if not pins:
    sys.exit(f"no arbiter_pins for {arm} in the pre-declaration (run `d1_test.sh pins`, add them before FINAL)")
pv = json.load(open(prov))
bad = {k: (v, pv.get(k)) for k, v in pins.items() if k in ("arbiter_code_md5", "adapter_md5", "temperatures_md5",
                                                            "config_md5", "code_md5_v2") and pv.get(k) != v}
if (pins.get("base_revision") and pv["base"].get("revision_pinned") != pins["base_revision"]):
    bad["base_revision"] = (pins["base_revision"], pv["base"].get("revision_pinned"))
if bad:
    sys.exit(f"pins differ from the pre-declaration: {bad}")
print(f"pre-declaration OK: FINAL, block ({arm}, {off}) listed, pins equal ({sorted(pins)})")
EOF
}

stage_pins() {
  local f="${RUNS}/d1/pins_$(date -u +%Y%m%dT%H%M%SZ).json" arm tmp
  mkdir -p "${RUNS}/d1"
  echo "{" > "${f}"
  local first=1
  for arm in d1_zeroshot d1_lora_b12 d3_zeroshot d3_r2b; do
    if ! (arm_spec "${arm}") 2>/dev/null; then say "pins ${arm}: not ready ($(arm_spec "${arm}" 2>&1 | tail -n1))"; continue; fi
    arm_spec "${arm}"
    tmp="$(mktemp)"; prov "${arm}" "${tmp}"
    [ "${first}" = 1 ] || echo "," >> "${f}"; first=0
    printf '"%s": ' "${arm}" >> "${f}"; cat "${tmp}" >> "${f}"; rm -f "${tmp}"
  done
  echo "}" >> "${f}"
  "${D1_PY}" - "${f}" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for a, r in d.items():
    print(a, {k: r.get(k) for k in ("arbiter_code_md5", "config_md5", "adapter_md5", "temperatures_md5", "code_md5_v2")},
          "base", r["base"].get("repo"), r["base"].get("revision_pinned"), "cached", r["base"].get("cached"),
          "transformers", r["server_packages"]["transformers"])
print("->", sys.argv[1])
EOF
}

stage_smoke() {  # keyless closed-loop wiring check on VAL seeds with the MOCK planner
  local arm="$1" n="${2:-13}"
  arm_spec "${arm}"; isaac_env
  local port=$((6300 + 10 * IDX + 9)) tag="${arm}_mock_n${n}_$(date -u +%Y%m%dT%H%M%SZ)"
  local out="${RUNS}/d1/smoke/${tag}"
  mkdir -p "$(dirname "${out}")"
  exec 9>"${LOGS}/gpu.lock"; flock 9
  unset ANTHROPIC_API_KEY ANTHROPIC_WORKSPACE_ID
  start_server "${port}" "${LOGS}/smoke_${tag}.srv.log"
  mkdir -p "${out}"; prov "${arm}" "${out}/arbiter_provenance.json"
  say "smoke ${arm}: ${n} VAL episodes, mock planner -> ${out}"
  local t0; t0=$(date +%s)
  run_eval "${out}" "${LOGS}/smoke_${tag}.log" "${port}" "d1_smoke_${arm}_mock" val "${n}" 0 mock \
    || { tail -n 40 "${LOGS}/smoke_${tag}.log"; die "smoke ${arm} failed"; }
  stop_server
  say "smoke ${arm}: process wall $(( $(date +%s) - t0 )) s (incl. Isaac start-up)"
  summarize "${out}"
}

stage_plumb() {  # 12 VAL episodes, sonnet_stage: wiring check only
  local arm="$1" n=12
  need_api_env; arm_spec "${arm}"; isaac_env
  local port=$((6300 + 10 * IDX + 8)) out="${RUNS}/d1/plumb/${arm}"
  if block_complete "${out}" "${n}" 1000000 val; then say "plumb ${arm}: done"; cat "${out}/summary.txt" 2>/dev/null || summarize "${out}"; return 0; fi
  if [ -e "${out}" ]; then local old="${out}_incomplete_$(date -u +%Y%m%dT%H%M%SZ)"; mv -T -n "${out}" "${old}"; say "plumb ${arm}: earlier attempt kept as ${old}"; fi
  exec 9>"${LOGS}/gpu.lock"; flock 9
  start_server "${port}" "${LOGS}/plumb_${arm}.srv.log"
  mkdir -p "${out}"; prov "${arm}" "${out}/arbiter_provenance.json"
  say "plumb ${arm}: ${n} VAL episodes (seeds 1000000..1000011), sonnet_stage -> ${out}"
  run_eval "${out}" "${LOGS}/plumb_${arm}.log" "${port}" "d1_plumb_${arm}" val "${n}" 0 sonnet_stage \
    || { tail -n 40 "${LOGS}/plumb_${arm}.log"; die "plumb ${arm} failed"; }
  stop_server
  summarize "${out}"
}

stage_test() {  # one 40-episode TEST block
  local arm="$1" off="$2"
  case "${off}" in 400|440|480|520|560) ;; *) die "OFFSET must be 400|440|480|520|560";; esac
  need_api_env; arm_spec "${arm}"; isaac_env
  local out="${TEST_ROOT}/${arm}_off${off}" s0=$((SEED_BASE_TEST + off)) oi=$(( (off - 400) / 40 ))
  local port=$((6300 + 10 * IDX + oi)) qlog="${LOGS}/queue.log"
  if block_complete "${out}" "${N_BLOCK}" "${s0}" test; then say "test ${arm} off${off}: complete"; cat "${out}/summary.txt" 2>/dev/null || summarize "${out}"; return 0; fi
  local pf; pf="$(mktemp)"; prov "${arm}" "${pf}"
  predecl_check "${arm}" "${off}" "${pf}"
  exec 9>"${LOGS}/gpu.lock"; flock 9
  local attempt
  for attempt in 1 2; do
    if [ -e "${out}" ]; then   # an incomplete block dir = an earlier failed attempt: never overwritten
      [ -e "${out}_FAILED1" ] && { echo "STOPPED ${arm} off${off}: second failure ($(date -u))" >> "${qlog}"
                                  mv -T -n "${out}" "${out}_FAILED2" 2>/dev/null || true
                                  die "block ${arm} off${off} failed twice: the test STOPS (infrastructure rule)"; }
      mv -T -n "${out}" "${out}_FAILED1"; [ -e "${out}" ] && die "could not rename ${out}"
      echo "INFRA RERUN ${arm} off${off} (was FAILED1) $(date -u)" >> "${qlog}"; say "INFRA RERUN ${arm} off${off}"
    fi
    start_server "${port}" "${LOGS}/test_${arm}_off${off}.srv.log"
    prov "${arm}" "${pf}"; predecl_check "${arm}" "${off}" "${pf}"   # pins re-checked with the server up
    mkdir -p "${out}"; cp "${pf}" "${out}/arbiter_provenance.json"; cp "${PREDECL}" "${out}/PREDECLARED_D1.json"
    echo "block ${arm} off${off} attempt ${attempt} start $(date -u)" >> "${qlog}"
    say "test ${arm} off${off} (seeds ${s0}..$((s0 + N_BLOCK - 1))) attempt ${attempt} -> ${out}"
    if run_eval "${out}" "${LOGS}/test_${arm}_off${off}.a${attempt}.log" "${port}" "test_d1_${arm}_off${off}" test \
         "${N_BLOCK}" "${off}" sonnet_stage && block_complete "${out}" "${N_BLOCK}" "${s0}" test; then
      stop_server
      summarize "${out}"
      echo "BLOCK_DONE ${arm} off${off} $(date -u) $(cat "${out}/summary.txt")" >> "${qlog}"
      rm -f "${pf}"; return 0
    fi
    stop_server
    tail -n 30 "${LOGS}/test_${arm}_off${off}.a${attempt}.log"
    echo "  ${arm} off${off} attempt ${attempt} FAILED $(date -u)" >> "${qlog}"
  done
  mv -T -n "${out}" "${out}_FAILED2" 2>/dev/null || true
  echo "STOPPED ${arm} off${off}: second failure ($(date -u))" >> "${qlog}"
  die "block ${arm} off${off} failed twice: the test STOPS (infrastructure rule)"
}

stage_queue() {
  need_api_env
  [ -f "${PREDECL}" ] || die "no ${PREDECL}"
  local items
  items="$("${D1_PY}" -c "
import json, sys
d = json.load(open('${PREDECL}'))
if str(d.get('status', '')).split()[:1] != ['FINAL']: sys.exit('pre-declaration is not FINAL')
for a, o in d['block_order']: print(a, int(o))")" || die "pre-declaration is not FINAL / unreadable"
  echo "queue start $(date -u)" >> "${LOGS}/queue.log"
  while read -r arm off; do
    [ -n "${arm}" ] || continue
    # each block in its own process (fresh fd 9 / trap); a refusal or second failure stops the queue
    bash "${BASH_SOURCE[0]}" test "${arm}" "${off}" || { echo "QUEUE STOPPED at ${arm} off${off} $(date -u)" >> "${LOGS}/queue.log"; die "queue stopped at ${arm} off${off}"; }
    if [ "${arm}" = d3_r2b ]; then   # pre-declared infrastructure pause: replication far below the original 32/40
      "${D1_PY}" - "${PREDECL}" "${TEST_ROOT}/${arm}_off${off}" <<'EOF' || { echo "QUEUE PAUSED after r2b replication $(date -u)" >> "${LOGS}/queue.log"; die "r2b replication below the pre-declared pause threshold: queue paused for an infrastructure check"; }
import glob, json, sys
d = json.load(open(sys.argv[1]))
thr = d.get("replication_pause_below")
es = [json.loads(l)["outcome"] for l in open(sys.argv[2] + "/traces/disturbance_recovery/cove_arbiter.jsonl") if l.strip()]
s = sum(bool(e["success"]) for e in es)
print(f"r2b replication {s}/40 (original 32/40; pause threshold {thr})")
sys.exit(1 if thr is not None and s < int(thr) else 0)
EOF
    fi
  done <<< "${items}"
  echo "TEST_D1_DONE $(date -u)" >> "${LOGS}/queue.log"
  say "queue done"
}

[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
case "$1" in
  pins)  stage_pins ;;
  smoke) [ $# -ge 2 ] || die "smoke ARM [N]"; stage_smoke "$2" "${3:-13}" ;;
  plumb) [ $# -eq 2 ] || die "plumb ARM"; stage_plumb "$2" ;;
  test)  [ $# -eq 3 ] || die "test ARM OFFSET"; stage_test "$2" "$3" ;;
  queue) stage_queue ;;
  *) die "unknown stage $1" ;;
esac
