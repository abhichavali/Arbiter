#!/usr/bin/env bash
# ROUND 4 (boss 2026-12-02): identical to queue_round3.sh except the stop-at-10 counter = scripts/envs/remote/count_passed.py
# (boss distinctness rulings via round2/count_rules.json) and the queue file round2/order4.txt.
# Round-2 production after the Anthropic credit stop (boss 2026-12-01 20:50 UTC). NO verifier call is made on the box:
#   dir:name     -> preflight + train on <dir>/verified/<name>.json (Sonnet predicate, or an Ember predicate the boss
#                   signed off and that was moved into verified/)
#   pf:dir:name  -> preflight ONLY on <dir>/verified_pending/<name>.json (Ember predicate awaiting boss sign-off)
# An empty queue waits (does not exit). Stops launching when 10 distinct skills have PASSED (eval_v2-era ledgers) or at
# the 34 GPU-h deadline.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; R2=$S/round2; V=$S/v3; L=/workspace/logs/envs
DEADLINE=$(date -u -d "2026-12-02 07:30" +%s)
H="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
STREAM=$1; WAITFOR=$2; WAITFILE=$3
until grep -q "$WAITFOR" $WAITFILE 2>/dev/null; do sleep 60; done
npassed() { python3 /workspace/cove_envs/scripts/envs/remote/count_passed.py $S; }
_unused() { cat <<PY
import json, glob
p=set()
for f in glob.glob("$S/*/ledger.jsonl"):
    if "/pilot/" in f or "/retrain/" in f: continue
    for l in open(f):
        if l.strip():
            r=json.loads(l)
            if r.get("outcome") in ("passed","robust"): p.add(r["skill"])
print(len(p))
PY
}
echo "$STREAM r4 up $(date -u +%H:%M)" >> $L/round2.log
while true; do
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "$STREAM DEADLINE" >> $L/round2.log; break; }
  n=$(npassed); [ "$n" -ge 10 ] && { echo "$STREAM TARGET REACHED ($n passed)" >> $L/round2.log; break; }
  item=$(flock $R2/queue.lock bash -c "head -1 $R2/order4.txt; sed -i 1d $R2/order4.txt")
  [ -z "$item" ] && { sleep 60; continue; }
  extra=""
  case "$item" in pf:*) item=${item#pf:}; extra="--preflight_only --verified_dir $S/${item%%:*}/verified_pending";; esac
  dir=${item%%:*}; s=${item#*:}
  echo "$STREAM start $s ($dir) ${extra:+[preflight-only]} $(date -u +%H:%M) passed=$n" >> $L/round2.log
  $COVE_PY scripts/envs/skill_pipeline.py --dir $S/$dir --only $s --recipe_extra="$H" $extra >> $L/round2_$STREAM.log 2>&1
done
echo "${STREAM}_R4_DONE" >> $L/round2.log
