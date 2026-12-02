#!/usr/bin/env bash
# boss-approved light job 2026-12-02: carry_high_above_dest_r1 rescore (positions in episode records) + preflight rerun
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
S=/workspace/runs/envs/skills; L=/workspace/logs/envs/diag_carry_high.log
CMD=$(grep "\"skill\": \"carry_high_above_dest_r1\"" $S/reauthor/ledger.jsonl | grep "\"train\"" | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())[\"train\"][\"cmd\"])")
echo "rescore $(date -u +%H:%M)" >> $L
$COVE_PY -m $CMD --rescore < /dev/null >> $L 2>&1
H="--rl_prefix reach_above=hover_aligned_for_grasp:$S/v3/train/hover_aligned_for_grasp/policy.pt"
out=$S/reauthor/preflight_diag/carry_high_above_dest_r1; mkdir -p $out
echo "preflight $(date -u +%H:%M)" >> $L
$COVE_PY -m cove.skills.rl.train --spec $S/reauthor/verified/carry_high_above_dest_r1.json --out $out --scene kitchen --teacher_library cove.skills.round2_library:library_upright_trained --robust recipe_env3 --num_envs 64 --rollout_steps 32 --teacher_iters 450 --early_stop 0.85 --student_iters 100 --eval_episodes 256 $H --preflight < /dev/null > $out/preflight.log 2>&1
echo DIAG_CH_DONE >> $L
