#!/usr/bin/env bash
# Round-2 production (boss 2026-12-01): two streams pull from the Sonnet-ordered list (round2/order.txt) with flock;
# every spec: Sonnet verify -> preflight -> train (fixed recipe). Stops launching when 10 distinct skills have PASSED
# (eval_v2-era ledgers: v3, mass, reauthor, round2) or at the 34 GPU-h deadline. Items the earlier queues skipped
# at their 21:30 deadline are appended at the end.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; R2=$S/round2; V=$S/v3; L=/workspace/logs/envs
DEADLINE=$(date -u -d "2026-12-02 07:30" +%s)
H="--rl_prefix reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
STREAM=$1; WAITFOR=$2; WAITFILE=$3
until grep -q "$WAITFOR" $WAITFILE 2>/dev/null; do sleep 120; done
# items an earlier queue skipped at its 21:30 deadline go to the END of the round-2 order (once)
flock $R2/queue.lock bash -c "grep -ho 'DEADLINE: not started [a-z_0-9]*' $L/prio*.log 2>/dev/null | awk '{print \"reauthor:\" \$4}' | while read x; do grep -qx \"\$x\" $R2/order.txt $R2/order_appended.txt 2>/dev/null || { echo \"\$x\" >> $R2/order.txt; echo \"\$x\" >> $R2/order_appended.txt; }; done"
npassed() { $COVE_PY - <<PY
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
while true; do
  [ "$(date -u +%s)" -lt "$DEADLINE" ] || { echo "$STREAM DEADLINE" >> $L/round2.log; break; }
  n=$(npassed); [ "$n" -ge 10 ] && { echo "$STREAM TARGET REACHED ($n passed)" >> $L/round2.log; break; }
  item=$(flock $R2/queue.lock bash -c "head -1 $R2/order.txt; sed -i 1d $R2/order.txt")
  [ -z "$item" ] && { echo "$STREAM QUEUE EMPTY" >> $L/round2.log; break; }
  dir=${item%%:*}; s=${item#*:}
  echo "$STREAM start $s ($dir) $(date -u +%H:%M) passed=$n" >> $L/round2.log
  $COVE_PY scripts/envs/skill_pipeline.py --dir $S/$dir --only $s --recipe_extra="$H" >> $L/round2_$STREAM.log 2>&1
done
echo "${STREAM}_DONE" >> $L/round2.log
