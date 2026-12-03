#!/usr/bin/env bash
# DIAGNOSTIC (boss 2026-12-03, VALIDATION): after (a) ends, same full-fine-tune adapter + settings as (a), but
# grasp_lying_obj_and_lift withheld from the library (never offered; model untouched)
until grep -q "ARBVAL_DONE r2b_env3ft_full_calibrated_preplanfix_lopK3M10" /workspace/logs/envs/env3rl_arbval.log; do sleep 30; done
export COVE_ENV3_EXCLUDE=grasp_lying_obj_and_lift
EXTRA="--set loop.no_preplan_escalation=true --set loop.lop_k=3 --set loop.lop_m=10" bash /workspace/cove_envs/scripts/envs/remote/arbiter_val_env3rl.sh /workspace/runs/arbiter/lora_r16_r2b_env3rl_ft_full/final r2b_env3ft_full_calibrated_preplanfix_lopK3M10_noGraspLying_DIAGNOSTIC 60 6416
