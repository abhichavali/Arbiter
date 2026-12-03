#!/usr/bin/env bash
# Small fine-tune dataset for a new environment (envs branch, box 2): crossed scripted collection (train 144 + val 24
# episodes, no test-split collection), branching + labels with the round-two v2 recipe (configs/<env>/data.yaml:
# follow-up 250, 3 rollouts, escalate_q .05, retreat_q .03, goal_pos_extra_examples 3), proprioception text added
# exactly as for r2a/r2b (scripts/remote/add_proprio.py, label formula k=1). Resumable (collect/branch skip done work).
#   scripts/envs/remote/finetune_data.sh env2
set -uo pipefail
ENV=$1
source /workspace/cove_env.sh >/dev/null
T=/workspace/cove_envs; ARB=/workspace/venv_arbiter/bin/python
export PYTHONUNBUFFERED=1 PYTHONPATH=$T COVE_DATA_CONFIG=configs/env3/data_rl_half2.yaml
cd $T
L=/workspace/logs/envs; R=/workspace/data/env3_rl_half2; DC=configs/env3/data_rl_half2.yaml; mkdir -p $L $R
echo "pin $ENV $($COVE_PY -c "from cove.eval.provenance import code_md5_env; print(code_md5_env('$ENV'))") $(date)"
$COVE_PY -m cove.data.collect --root $R --backend isaac --config $DC --num-envs 64 > $L/${ENV}_collect.log 2>&1; rc=$?
echo "collect exit $rc $(date)"; [ $rc = 0 ] || exit 1
$COVE_PY -m cove.data.branch --root $R --backend isaac --config $DC --num-envs 2048 > $L/${ENV}_branch.log 2>&1; rc=$?
echo "branch exit $rc $(date)"; [ $rc = 0 ] || exit 1
$COVE_PY -m cove.data.label --root $R --config $DC > $L/${ENV}_label.log 2>&1; rc=$?
echo "label exit $rc $(date)"; [ $rc = 0 ] || exit 1
V=$(ls -d $R/labels/v* | grep -v _k1 | head -1); V=${V##*/}; mv $R/labels/$V $R/labels/${V}_k1
$COVE_PY -m cove.data.stats --root $R --config $DC > $L/${ENV}_stats.log 2>&1
$ARB $T/scripts/remote/add_proprio.py $R/labels/${V}_k1 $R/labels/${V}_k1_proprio > $L/${ENV}_proprio.log 2>&1
echo "proprio exit $? $(date)"
wc -l $R/labels/${V}_k1_proprio/*.jsonl
echo FT_DATA_DONE $ENV
