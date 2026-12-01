#!/usr/bin/env bash
# Mass production (boss 2026-12-01): starts only if the v3 nominal seam chain >= 0.5 on >= 3 of 4 tasks.
# Two streams (queue order split even/odd). Start banks: scripted reach_above / grasp prefixes replaced by the v3 RL
# hover / grasp students when those passed (perturbed >= 0.60); other predecessors stay scripted (recorded).
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
V=/workspace/runs/envs/skills/v3; M=/workspace/runs/envs/skills/mass; L=/workspace/logs/envs
until grep -q V3_DONE $L/seam_v3.log 2>/dev/null; do sleep 120; done
ok=$($COVE_PY -c "
import json; d=json.load(open('/workspace/runs/envs/seam_v3/seam.json'))
print(sum(v['nominal']['task_success']>=0.5 for v in d['tasks'].values()))")
echo "chain tasks >= 0.5: $ok" > $L/mass_gate.log
[ "$ok" -ge 3 ] || { echo "GATE FAILED: report instead" >> $L/mass_gate.log; exit 0; }
MAP=""
passed() { $COVE_PY -c "
import json,sys
rows=[json.loads(l) for l in open('$V/ledger.jsonl') if l.strip()]
r=[x for x in rows if x['skill']=='$1' and 'eval' in x]
print(1 if r and r[-1]['eval'].get('pass') else 0)"; }
[ "$(passed hover_aligned_for_grasp)" = 1 ] && MAP="reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
[ "$(passed grasp_and_lift)" = 1 ] && MAP="${MAP:+$MAP,}grasp=grasp_and_lift:$V/train/grasp_and_lift/policy.pt"
echo "rl_prefix map: ${MAP:-none}" >> $L/mass_gate.log
EXTRA=""; [ -n "$MAP" ] && EXTRA="--rl_prefix $MAP"
mapfile -t ALL < <($COVE_PY -c "import json; print('\n'.join(json.load(open('$M/queue.json'))['order']))")
A=(); B=(); for i in "${!ALL[@]}"; do if (( i % 2 == 0 )); then A+=("${ALL[$i]}"); else B+=("${ALL[$i]}"); fi; done
( for s in "${A[@]}"; do $COVE_PY scripts/envs/skill_pipeline.py --dir $M --only $s --recipe_extra="$EXTRA" >> $L/mass_A.log 2>&1; done; echo STREAM_A_DONE >> $L/mass_A.log ) &
( for s in "${B[@]}"; do $COVE_PY scripts/envs/skill_pipeline.py --dir $M --only $s --recipe_extra="$EXTRA" >> $L/mass_B.log 2>&1; done; echo STREAM_B_DONE >> $L/mass_B.log ) &
wait
echo MASS_DONE >> $L/mass_gate.log
