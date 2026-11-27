#!/usr/bin/env bash
# RL micro-policy training on the remote RTX 5090 (never run Isaac locally: AGENTS.md).
#
#   source /workspace/cove_env.sh && cd /workspace/cove
#   bash scripts/remote/train_skills.sh smoke             # ~5 min: mock smoke + Isaac smoke (64 envs, 3+2 iters)
#   bash scripts/remote/train_skills.sh probe grasp       # ~10-15 min: 100 teacher iters, logs throughput
#   bash scripts/remote/train_skills.sh specialist grasp  # full teacher + student for one skill (background)
#   bash scripts/remote/train_skills.sh gc                # goal-conditioned policy over configs/skills.yaml rl.skills
#   bash scripts/remote/train_skills.sh all               # every specialist in rl.skills, sequentially
#   bash scripts/remote/train_skills.sh status            # tail logs + GPU-hour ledger total
#
# Every job is resumable (re-run the same command after preemption), checkpoints every 30 min
# (configs/budget.yaml) and appends GPU hours to ${COVE_RUNS}/gpu_ledger.jsonl. A run refuses to
# continue past gpu.max_hours_per_run (12 h): stop and ask.
#
# LEVEL=coarse|mid|fine (default mid) selects the skill abstraction level (cove/skills/levels.py);
# rl.skills_by_level in configs/skills.yaml lists the RL targets per level.
# Env overrides: NUM_ENVS (default 2048; IsaacSim is built with cameras=False for RL - use the
# probe to pick the largest B that keeps env-steps/s scaling), TEACHER_ITERS, STUDENT_ITERS, EXTRA_ARGS.
set -euo pipefail

: "${COVE_PY:?source /workspace/cove_env.sh first}"
RUNS="${COVE_RUNS:-/workspace/runs}"
NUM_ENVS="${NUM_ENVS:-2048}"
LEVEL="${LEVEL:-mid}"
EXTRA_ARGS="${EXTRA_ARGS:-} --level ${LEVEL}"
cd "$(dirname "$0")/../.."
mkdir -p "${RUNS}/rl"

skills_from_cfg() {
  LEVEL="${LEVEL}" "${COVE_PY}" - <<'EOF'
import os, yaml
rl = yaml.safe_load(open("configs/skills.yaml"))["rl"]
lv = os.environ.get("LEVEL", "mid")
print(",".join(rl.get("skills_by_level", {}).get(lv, rl["skills"])))
EOF
}

run_bg() {  # name, args...
  local name="$1"; shift
  name="${LEVEL}_${name}"
  local log="${RUNS}/rl/${name}.out"
  echo "starting ${name} -> ${log}"
  nohup "${COVE_PY}" -m cove.skills.rl.train --backend isaac --num_envs "${NUM_ENVS}" \
        --out "${RUNS}/rl/${name}" "$@" ${EXTRA_ARGS} >> "${log}" 2>&1 &
  echo $! > "${RUNS}/rl/${name}.pid"
}

case "${1:-}" in
  smoke)
    "${COVE_PY}" -m cove.skills.rl.train --skills grasp --backend mock --smoke --device cpu \
        --out "${RUNS}/rl/smoke_mock"
    "${COVE_PY}" -m cove.skills.rl.train --level coarse --skills pick --backend mock --smoke --device cpu \
        --out "${RUNS}/rl/smoke_mock_coarse"
    "${COVE_PY}" -m cove.skills.rl.train --level fine --skills descend_to,close_gripper --backend mock --smoke \
        --device cpu --out "${RUNS}/rl/smoke_mock_fine"
    "${COVE_PY}" -m cove.skills.rl.train --skills grasp,lift --backend isaac --smoke --num_envs 64 \
        --teacher_iters 3 --student_iters 2 --rollout_steps 16 --bank_per_case 16 --no_resume \
        --out "${RUNS}/rl/smoke_isaac" | tee "${RUNS}/rl/smoke_isaac.out"
    grep -h TRAIN_RESULT "${RUNS}/rl/smoke_isaac.out"
    ;;
  probe)  # short real run to measure env-steps/s and the time breakdown before committing GPU hours
    s="${2:?skill}"
    "${COVE_PY}" -m cove.skills.rl.train --skills "${s}" --backend isaac --num_envs "${NUM_ENVS}" \
        --teacher_iters "${TEACHER_ITERS:-100}" --stage teacher --out "${RUNS}/rl/probe_${LEVEL}_${s}" ${EXTRA_ARGS}
    "${COVE_PY}" - "${RUNS}/rl/probe_${LEVEL}_${s}/log.jsonl" <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])][-20:]
keys = sorted({k for r in recs for k in r if k.startswith("time/")})
tot = {k: sum(r.get(k, 0) for r in recs) / len(recs) for k in keys}
print("mean seconds per iteration:", json.dumps(tot, indent=1))
print("last success rates:", {k: v for k, v in recs[-1].items() if k.startswith("success/")})
EOF
    ;;
  specialist)
    s="${2:?skill}"
    run_bg "${s}" --skills "${s}" ${TEACHER_ITERS:+--teacher_iters ${TEACHER_ITERS}} \
        ${STUDENT_ITERS:+--student_iters ${STUDENT_ITERS}}
    ;;
  gc)
    run_bg "gc" --skills "$(skills_from_cfg)" ${TEACHER_ITERS:+--teacher_iters ${TEACHER_ITERS}} \
        ${STUDENT_ITERS:+--student_iters ${STUDENT_ITERS}}
    ;;
  all)  # sequential specialists in one background shell (one GPU)
    log="${RUNS}/rl/all.out"
    nohup bash -c "for s in \$(echo $(skills_from_cfg) | tr ',' ' '); do
        ${COVE_PY} -m cove.skills.rl.train --skills \$s --backend isaac --num_envs ${NUM_ENVS} \
          --out ${RUNS}/rl/${LEVEL}_\$s ${EXTRA_ARGS} || break; done" >> "${log}" 2>&1 &
    echo $! > "${RUNS}/rl/all.pid"; echo "started all -> ${log}"
    ;;
  status)
    for f in "${RUNS}"/rl/*.out; do echo "== ${f}"; tail -n 3 "${f}"; done
    "${COVE_PY}" - "${RUNS}/gpu_ledger.jsonl" <<'EOF'
import json, sys, collections
tot = collections.Counter()
for l in open(sys.argv[1]):
    r = json.loads(l); tot[r["job"]] += r["gpu_hours"]
print({k: round(v, 3) for k, v in tot.items()}, "total", round(sum(tot.values()), 3))
EOF
    ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
