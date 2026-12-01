#!/usr/bin/env bash
# One Ember re-author attempt per failed skill (boss rule): verify (Sonnet) + train after mass production; place_r1
# uses grasp_r1 as start-state predecessor only if grasp_r1 PASSED (rule 3), else the scripted grasp.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
V=/workspace/runs/envs/skills/v3; R=/workspace/runs/envs/skills/reauthor; L=/workspace/logs/envs
until grep -q MASS_DONE $L/mass_gate.log 2>/dev/null; do sleep 120; done
H="reach_above=hover_aligned_for_grasp:$V/train/hover_aligned_for_grasp/policy.pt"
$COVE_PY scripts/envs/skill_pipeline.py --dir $R --only grasp_and_lift_r1 --recipe_extra="--rl_prefix $H" > $L/reauthor_grasp.log 2>&1
P=$($COVE_PY -c "
import json
rows=[json.loads(l) for l in open('$R/ledger.jsonl') if l.strip()]
r=[x for x in rows if x['skill']=='grasp_and_lift_r1' and 'eval' in x]
print(1 if r and r[-1]['eval'].get('pass') else 0)")
MAP="$H"; [ "$P" = 1 ] && MAP="$H,grasp=grasp_and_lift_r1:$R/train/grasp_and_lift_r1/policy.pt"
$COVE_PY scripts/envs/skill_pipeline.py --dir $R --only place_at_destination_r1 --recipe_extra="--rl_prefix $MAP" > $L/reauthor_place.log 2>&1
echo REAUTHOR_DONE >> $L/reauthor_place.log
