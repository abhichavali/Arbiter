#!/usr/bin/env bash
# ONE Isaac job at a time on box 1, by priority:
#  1. val48 (sonnet_stage, 48 val eps, offset 24) of each newly trained Arbiter: v3b, v4b, v4a
#  2. oracle-24 rerun (the first one is VOID: skill-code contamination), after v3b val48
#  3. greedy_foresight n=200 TEST blocks (pre-declared; test200/APPROVED; code md5 pinned)
#  4. own-head (mock planner, planner_stage arbiter) n=24 val for v3b/v4b/v4a + greedy, lowest priority
# Rules: preflight before every Isaac job (no stray Isaac/branch/arbiter processes, enough free VRAM; else log+wait).
#  val runs: DONE only on success; failed -> <out>_FAILED<k>, retried; GAVE_UP after 2 failures.
#  TEST blocks (PREDECLARED_TEST200.json addendum_infrastructure): crashed block (rc!=0 or no result JSON) rerun whole
#  once on the same seeds; a second failure stops all test blocks (test200/STOP_TEST_BLOCKS) and is reported.
set -uo pipefail
source /workspace/cove_env.sh >/dev/null
export PYTHONUNBUFFERED=1
cd /workspace/cove
L=/workspace/logs/pipeline; O=/workspace/runs/eval/val48; T=/workspace/runs/eval/test200; mkdir -p $T
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
COMMON="--backend isaac --data-root /workspace/data/merged_v2 --set loop.planner_latency_steps=65 --set render_hw=[512,512] --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false"
VAL="$COMMON --set eval_split=val --set episode_offset=24"
MD5=$(python3 -c "import json; print(json.load(open('$T/PREDECLARED_TEST200.json'))['addendum_provenance']['required_code_md5'])")

strays() { pgrep -fa "cove.eval.run |cove.eval.branch_server|cove.eval.arbiter_server|cove.data.collect|cove.data.branch " | grep -v pgrep | grep -v -- "$1" || true; }
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{printf "%d", $1/1024}'; }
# preflight NEED_GB [allowed-pattern]: wait (logging) until no unexpected cove processes and >= NEED_GB free
preflight() { local need=$1 allow=${2:-__none__} pn=0 s f   # locals: must not clobber callers' variables (n!)
  while :; do s=$(strays "$allow"); f=$(free_gb)
    if [ -z "$s" ] && [ "$f" -ge "$need" ]; then return; fi
    [ $((pn % 10)) = 0 ] && echo "preflight wait $(date +%T): free ${f}G need ${need}G; strays: ${s:-none}"
    pn=$((pn+1)); sleep 30; done; }

# adopt: a run orphaned by a queue restart finishes first; then its leftover servers go
while pgrep -f "cove.eval.run " >/dev/null; do sleep 30; done
pkill -9 -f "cove.eval.arbiter_server --model d3_lora" 2>/dev/null
pkill -9 -f "cove.eval.branch_server --port 6150" 2>/dev/null; sleep 5
for d in $O/__none__; do  # (orphan adoption, unused) (started by the previous queue instance)
  if [ ! -f $d/DONE ] && ls $d/disturbance_recovery__*.json >/dev/null 2>&1; then touch $d/DONE; echo "adopted $d"; fi; done

n_eps() { cat $1/traces/disturbance_recovery/*.jsonl 2>/dev/null | wc -l; }
finish() { out=$1 rc=$2   # val runs (DONE only with a result JSON and >= 1 episode)
  if [ "$rc" = 0 ] && ls $out/*.json >/dev/null 2>&1 && [ "$(n_eps $out)" -gt 0 ]; then touch $out/DONE; return; fi
  k=1; while [ -e ${out}_FAILED$k ]; do k=$((k+1)); done
  [ -e $out ] && mv $out ${out}_FAILED$k || mkdir -p ${out}_FAILED$k
  echo "FAILED rc=$rc -> ${out}_FAILED$k"
  if [ $k -ge 2 ]; then mkdir -p $out; echo "gave up after $k failures" > $out/GAVE_UP; touch $out/DONE; fi; }
finish_test() { out=$1 rc=$2 log=$3   # test blocks: one automatic whole-block retry, then stop
  if [ "$rc" = 0 ] && ls $out/disturbance_recovery__*.json >/dev/null 2>&1 && [ "$(n_eps $out)" -gt 0 ]; then touch $out/DONE; return; fi
  k=1; while [ -e ${out}_FAILED$k ]; do k=$((k+1)); done
  [ -e $out ] && mv $out ${out}_FAILED$k || mkdir -p ${out}_FAILED$k
  cp $log ${out}_FAILED$k/run.log 2>/dev/null
  echo "TEST BLOCK FAILED rc=$rc -> ${out}_FAILED$k (infrastructure re-run $k)"
  if [ $k -ge 2 ]; then echo "$(date -u +%FT%TZ) $out failed twice; test blocks stopped" >> $T/STOP_TEST_BLOCKS; fi; }

BS=
bs_down() { pkill -9 -f "cove.eval.branch_server --port 6150" 2>/dev/null; BS=; sleep 5; }   # kills the python child too
bs_up() { [ -n "$BS" ] && kill -0 $BS 2>/dev/null && return; bs_down
  preflight 16; : > $L/q_bs.log; $COVE_PY -m cove.eval.branch_server --port 6150 --num-envs 1024 > $L/q_bs.log 2>&1 & BS=$!
  until grep -q "ready on" $L/q_bs.log || ! kill -0 $BS 2>/dev/null; do sleep 5; done; }
arb_run() { name=$1 ck=$2 cfg=$3 planner=$4 n=$5 out=$6 extra=${7:-}
  bs_down; preflight 17
  $ARB -m cove.eval.arbiter_server --model d3_lora --checkpoint $ck --port 6061 --config $cfg > $L/q_$name.srv.log 2>&1 &
  S=$!; until grep -q listening $L/q_$name.srv.log || ! kill -0 $S 2>/dev/null; do sleep 5; done
  $COVE_PY -m cove.eval.run --exp disturbance_recovery $VAL $planner --set num_envs=13 --set episodes.test=$n --set methods.cove_arbiter.remote=127.0.0.1:6061 --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter $extra --set variant=$name --out $out > $L/q_$name.log 2>&1; rc=$?; echo "$name exit $rc $(date)"
  kill -9 $S; sleep 5; finish $out $rc; }
bs_run() { out=$1 log=$2; shift 2   # an eval.run that uses the branch server (needs ~12 GB more beside it)
  bs_up; preflight 12 "cove.eval.branch_server --port 6150"
  $COVE_PY -m cove.eval.run --exp disturbance_recovery "$@" --set branch_remote=127.0.0.1:6150 --out $out > $log 2>&1; }
greedy_block() { off=$1 n=$2 out=$T/greedy_off$1 log=$L/q_greedy_test_off$1.log
  bs_run $out $log $COMMON --planner sonnet_stage --set require_code_md5=$MD5 --set eval_split=test --set episode_offset=$off --set num_envs=25 --set episodes.test=$n --set experiments.disturbance_recovery.methods=[greedy_foresight] --set experiments.disturbance_recovery.reference=greedy_foresight --set variant=test200_greedy_off$off
  rc=$?; echo "greedy test off$off exit $rc $(date)"; finish_test $out $rc $log; }

# name|checkpoint|eval config|ready-flag|log
MODELS="v3b|/workspace/runs/arbiter/lora_r16_v3b/final|configs/arbiter_v2_eval_eager.yaml|V3B_DONE|$L/v3b.log
v4b|/workspace/runs/arbiter/lora_r16_v4b_proprio/final|configs/arbiter_v4b_eval_eager.yaml|V4B_DONE|$L/train2.log
v4a|/workspace/runs/arbiter/lora_r16_v4a/final|configs/arbiter_v2_eval_eager.yaml|V4A_DONE|$L/train2.log"
GBLOCKS="100:48 148:48 196:48 244:56"   # test seeds 2000100..2000299 (n=200), fixed blocks
while true; do
  did=
  while IFS='|' read -r name ck cfg flag log; do
    if [ ! -f $O/$name/DONE ] && grep -q $flag $log 2>/dev/null; then
      arb_run $name $ck $cfg "--planner sonnet_stage" 48 $O/$name; did=1; break; fi
  done <<< "$MODELS"
  [ -n "$did" ] && continue
  if [ -f $O/v3b/DONE ] && [ ! -f $O/oracle/DONE ]; then   # rerun of the VOID (skill-contaminated) oracle-24
    bs_run $O/oracle $L/q_oracle_rerun.log $VAL --planner sonnet_stage --set num_envs=13 --set episodes.test=24 --set experiments.disturbance_recovery.methods=[oracle] --set experiments.disturbance_recovery.reference=oracle --set variant=oracle_rerun
    rc=$?; echo "oracle rerun exit $rc $(date)"; finish $O/oracle $rc; continue; fi
  if [ -f $T/APPROVED ] && [ ! -f $T/STOP_TEST_BLOCKS ]; then
    for b in $GBLOCKS; do off=${b%%:*}; n=${b##*:}
      if [ ! -f $T/greedy_off$off/DONE ]; then greedy_block $off $n; did=1; break; fi; done
    [ -n "$did" ] && continue
  fi
  while IFS='|' read -r name ck cfg flag log; do
    if [ -f $O/$name/DONE ] && [ ! -f $O/own_$name/DONE ]; then
      arb_run own_$name $ck $cfg "" 24 $O/own_$name; did=1; break; fi
  done <<< "$MODELS"
  [ -n "$did" ] && continue
  if [ -f $O/own_v3b/DONE ] && [ ! -f $O/own_greedy/DONE ]; then
    bs_run $O/own_greedy $L/q_own_greedy.log $VAL --set num_envs=13 --set episodes.test=24 --set experiments.disturbance_recovery.methods=[greedy_foresight] --set experiments.disturbance_recovery.reference=greedy_foresight --set variant=own_greedy
    rc=$?; echo "own_greedy exit $rc $(date)"; finish $O/own_greedy $rc; continue; fi
  [ -f $T/STOP_QUEUE ] && break
  bs_down; sleep 120
done
echo ISAACQ_DONE
