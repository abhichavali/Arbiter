#!/usr/bin/env bash
# Arbiter n=200 TEST (pre-declared, test200/PREDECLARED_TEST200.json). Starts when test200/ARBITER_SELECTED exists
# (one line: name|checkpoint|eval-config, chosen on val48 only and approved). Holds the isaacq queue (its preflight
# waits on the HOLD process), waits for the queue's running job, then runs blocks 100/148/196/244 (n 48/48/48/56) with
# the infrastructure rule: a crashed block is rerun whole once; a second failure stops the test (STOP_TEST_BLOCKS).
set -uo pipefail
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1
cd /workspace/cove
L=/workspace/logs/pipeline; T=/workspace/runs/eval/test200
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
until [ -f $T/ARBITER_SELECTED ]; do sleep 60; done
IFS='|' read -r NAME CK CFG < $T/ARBITER_SELECTED
MD5=$(python3 -c "import json; print(json.load(open('$T/PREDECLARED_TEST200.json'))['addendum_provenance']['required_code_md5'])")
COMMON="--backend isaac --data-root /workspace/data/merged_v2 --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false"
echo "arbiter test: $NAME $CK $CFG md5 $MD5 $(date)"
bash -c 'exec -a "cove.eval.arbiter_server HOLD_FOR_ARBITER_TEST" sleep 200000' & H=$!
strays() { pgrep -fa "cove.eval.run |cove.eval.branch_server|cove.eval.arbiter_server|cove.data.collect|cove.data.branch " | grep -v pgrep | grep -v HOLD_FOR_ARBITER_TEST || true; }
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{printf "%d", $1/1024}'; }
n=0; while :; do s=$(strays); f=$(free_gb); [ -z "$s" ] && [ "$f" -ge 17 ] && break
  [ $((n % 10)) = 0 ] && echo "preflight wait $(date +%T): free ${f}G; strays: ${s:-none}"; n=$((n+1)); sleep 30; done
pgrep -f cove.arbiter.train_lora >/dev/null && ENVS=13 || ENVS=25
echo "envs $ENVS"
$ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port 6071 --config $CFG > $L/arbtest.srv.log 2>&1 &
S=$!; until grep -q listening $L/arbtest.srv.log || ! kill -0 $S 2>/dev/null; do sleep 5; done
for b in 100:48 148:48 196:48 244:56; do off=${b%%:*}; nn=${b##*:}; out=$T/arbiter_off$off
  for attempt in 1 2; do
    [ -f $out/DONE ] && break
    [ -f $T/STOP_TEST_BLOCKS ] && break
    log=$L/arbtest_off$off.log
    $COVE_PY -m cove.eval.run --exp disturbance_recovery $COMMON --planner sonnet_stage --set require_code_md5=$MD5 --set eval_split=test --set episode_offset=$off --set num_envs=$ENVS --set episodes.test=$nn --set methods.cove_arbiter.remote=127.0.0.1:6071 --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter --set variant=test200_${NAME}_off$off --out $out > $log 2>&1; rc=$?
    echo "arbiter test off$off attempt $attempt exit $rc $(date)"
    if [ "$rc" = 0 ] && ls $out/disturbance_recovery__*.json >/dev/null 2>&1; then touch $out/DONE; break; fi
    k=1; while [ -e ${out}_FAILED$k ]; do k=$((k+1)); done
    [ -e $out ] && mv $out ${out}_FAILED$k || mkdir -p ${out}_FAILED$k; cp $log ${out}_FAILED$k/run.log
    echo "TEST BLOCK FAILED rc=$rc -> ${out}_FAILED$k (infrastructure re-run $k)"
    [ $k -ge 2 ] && echo "$(date -u +%FT%TZ) $out failed twice; test blocks stopped" >> $T/STOP_TEST_BLOCKS
    kill -0 $S 2>/dev/null || { $ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $CK --port 6071 --config $CFG > $L/arbtest.srv.log 2>&1 & S=$!; until grep -q listening $L/arbtest.srv.log || ! kill -0 $S 2>/dev/null; do sleep 5; done; }
  done
done
kill -9 $S; kill $H; echo ARBTEST_DONE
