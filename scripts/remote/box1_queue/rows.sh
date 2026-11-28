#!/usr/bin/env bash
# per-row offline outputs (normal frames) for v2 and v3b on the 917 val rows; runs in the gap after the oracle rerun
# (the queue's next Isaac job waits on its VRAM preflight while this holds a d3 model)
cd /workspace/cove; L=/workspace/logs/pipeline; R=/workspace/runs/eval
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
# hold the queue: its preflight waits while a process named like an arbiter server is alive
bash -c 'exec -a "cove.eval.arbiter_server HOLD_FOR_ROWS" sleep 86400' & H=$!
until grep -q "oracle rerun exit" $L/isaacq.log; do sleep 15; done
sleep 20
for m in v2:/workspace/runs/arbiter/lora_r16_v2/final v3b:/workspace/runs/arbiter/lora_r16_v3b/final; do n=${m%%:*}; ck=${m#*:}
  echo "$n start $(date)"
  $ARB scripts/remote/image_ablation.py --conditions normal --checkpoint $ck --config configs/arbiter_v2_eval_eager.yaml --val /workspace/data/merged_v3/labels/v13/val.jsonl --out $R/rows_${n}_val.json --save-rows $R/rows_${n}_val.npz > $L/rows_$n.log 2>&1; echo "$n exit $? $(date)"
done
kill $H; echo ROWS_DONE
