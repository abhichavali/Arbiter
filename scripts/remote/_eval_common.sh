# Shared helpers for scripts/remote/run_*.sh. Sourced, not executed. REMOTE 5090 ONLY (AGENTS.md).
set -euo pipefail
PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${REPO_DIR}"
say() { printf '\n\033[1;36m[%s]\033[0m %s\n' "${MILESTONE:-run}" "$*"; }
die() { printf '\033[1;31m[%s ERROR]\033[0m %s\n' "${MILESTONE:-run}" "$*"; exit 1; }

# Refuse to run on a machine without the remote environment (no Isaac Lab / model downloads locally).
[ -f "${PERSIST}/cove_env.sh" ] || die "${PERSIST}/cove_env.sh missing: run scripts/remote/bootstrap.sh on the 5090 first"
# shellcheck disable=SC1091
source "${PERSIST}/cove_env.sh"
[ -n "${COVE_PY:-}" ] || die "COVE_PY not set"
ARB_PY="${COVE_ARB_PY:-}"
if [ -f "${PERSIST}/cove_arbiter_env.sh" ]; then
  # shellcheck disable=SC1091
  ARB_PY="$(bash -c "source ${PERSIST}/cove_arbiter_env.sh >/dev/null 2>&1; echo \${COVE_ARB_PY}")"
fi
export COVE_ARB_PY="${ARB_PY}"  # sweeps retrain / serve variants of a served Arbiter with it
export PYTHONUNBUFFERED=1  # progress lines reach the logs while jobs run
RUNS="${COVE_RUNS:-${PERSIST}/runs}"
DATA="${COVE_DATA:-${PERSIST}/data}"
SMOKE=0; SMOKE_FLAG=""
for a in "$@"; do [ "$a" = "--smoke" ] && SMOKE=1 && SMOKE_FLAG="--smoke"; done
STAMP="$(date +%Y%m%d_%H%M%S)"
SUFFIX=""; [ "${SMOKE}" = 1 ] && SUFFIX="_smoke"
OUT="${OUT_DIR:-${RUNS}/eval/${MILESTONE:-m}${SUFFIX}}"
mkdir -p "${OUT}" "${DATA}"

eval_run() {  # eval_run <exp> [extra args...]   (Isaac env; Arbiter models load in the same process)
  local exp="$1"; shift
  say "experiment ${exp} -> ${OUT}"
  "${EVAL_PY:-${COVE_PY}}" -m cove.eval.run --exp "${exp}" --backend isaac ${SMOKE_FLAG} --out "${OUT}" "$@"
}

gates() {  # DECISIONS #18: failed gate -> tuning sweep on VALIDATION first; stop and ask only after it
  say "gates (${OUT})"
  local rc=0
  "${COVE_PY}" -m cove.eval.gates --results "${OUT}" --json "${OUT}/gates.json" || rc=$?
  if [ "${rc}" = 3 ]; then
    for g in $("${COVE_PY}" -c "import json; print(' '.join(r['gate'] for r in json.load(open('${OUT}/gates.json')) if r['status']=='fail_pending_sweep'))"); do
      [ -f "configs/sweeps/${g}.yaml" ] || die "gate ${g} failed and configs/sweeps/${g}.yaml does not exist: stop and ask"
      say "gate ${g} failed: running sweep configs/sweeps/${g}.yaml (validation split)"
      eval_run "$("${COVE_PY}" -c "import yaml;print(yaml.safe_load(open('configs/sweeps/${g}.yaml'))['experiment'])")" \
        --sweep "configs/sweeps/${g}.yaml" "${GATE_ARGS[@]:-}"
    done
    rc=0; "${COVE_PY}" -m cove.eval.gates --results "${OUT}" --json "${OUT}/gates.json" || rc=$?
  fi
  [ "${rc}" = 0 ] || die "gate failed after its tuning sweep (or sweep over budget): STOP AND ASK the user."
}

data_pipeline() {  # data_pipeline <root> [data config yaml]   collect -> branch -> label (resumable, cached)
  local root="$1" cfg="${2:-}" c=()
  [ -n "${cfg}" ] && c=(--config "${cfg}")
  say "data pipeline -> ${root}"
  "${COVE_PY}" -m cove.data.collect --root "${root}" --backend isaac ${SMOKE_FLAG} "${c[@]}"
  "${COVE_PY}" -m cove.data.branch  --root "${root}" --backend isaac ${SMOKE_FLAG} "${c[@]}" \
    ${BRANCH_NUM_ENVS:+--num-envs ${BRANCH_NUM_ENVS}}
  "${COVE_PY}" -m cove.data.label   --root "${root}" ${SMOKE_FLAG} "${c[@]}"
}

latest_labels() {  # latest_labels <root> <split>
  ls -d "$1"/labels/v* 2>/dev/null | sort -V | tail -n1 | sed "s|\$|/$2.jsonl|"
}

train_arbiter() {  # train_arbiter <data_root> <out>   (Arbiter venv; smoke run first measures s/example)
  local root="$1" out="$2"
  [ -n "${ARB_PY}" ] || die "Arbiter venv missing (bootstrap without SKIP_ARBITER)"
  local tr va; tr="$(latest_labels "${root}" train)"; va="$(latest_labels "${root}" val)"
  "${ARB_PY}" -m cove.arbiter.train_lora --train "${tr}" --val "${va}" --out "${out}" --smoke
  if [ "${SMOKE}" = 0 ]; then
    "${ARB_PY}" -m cove.arbiter.train_lora --train "${tr}" --val "${va}" --out "${out}"  # refuses (exit 3) over the 12 h cap
  fi
}

SERVERS=()
serve_arbiter() {  # serve_arbiter <model> <checkpoint|-> <port>  -> d3-mini etc. in the Arbiter venv, used via
  local model="$1" ck="$2" port="$3" c=()  #   --set methods.<m>.remote=127.0.0.1:<port> from the Isaac-env loop
  [ "${ck}" != "-" ] && c=(--checkpoint "${ck}")
  [ -n "${ARB_PY}" ] || die "Arbiter venv missing"
  "${ARB_PY}" -m cove.eval.arbiter_server --model "${model}" "${c[@]}" --port "${port}" ${ARB_CONFIG:+--config ${ARB_CONFIG}} \
    > "${OUT}/arbiter_server_${port}.log" 2>&1 &
  SERVERS+=($!)
  say "arbiter server ${model} on :${port} (pid $!)"
}
serve_branch() {  # serve_branch <port> [num_envs] [extra args]  -> camera-less Isaac branch sim for greedy/oracle/decomposer
  local port="$1" nenv="${2:-512}"; shift 2 || shift $#
  "${COVE_PY}" -m cove.eval.branch_server --port "${port}" --num-envs "${nenv}" "$@" \
    > "${OUT}/branch_server_${port}.log" 2>&1 &
  SERVERS+=($!)
  say "branch server on :${port} B=${nenv} (pid $!)"
  for _ in $(seq 1 120); do grep -q "ready on" "${OUT}/branch_server_${port}.log" 2>/dev/null && return 0; sleep 2; done
  die "branch server did not come up (see ${OUT}/branch_server_${port}.log)"
}
kill_servers() {  # Isaac children may ignore SIGTERM during Kit teardown: escalate to SIGKILL (no hung GPU process)
  for p in "${SERVERS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  sleep 3
  for p in "${SERVERS[@]:-}"; do [ -n "$p" ] && kill -9 "$p" 2>/dev/null || true; done
  SERVERS=()
}
trap kill_servers EXIT
