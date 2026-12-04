#!/usr/bin/env bash
# v4b latency in the quiet window right after v4a training ends, before v4a val48 (holds the isaacq queue)
cd /workspace/cove; L=/workspace/logs/pipeline; R=/workspace/runs/arbiter
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
bash -c 'exec -a "cove.eval.arbiter_server HOLD_FOR_BENCH" sleep 86400' & H=$!
until grep -q V4A_DONE $L/train2.log; do sleep 15; done
while pgrep -fa "cove.eval.run |cove.eval.branch_server|cove.arbiter.train_lora|cove.eval.arbiter_server --model" | grep -v pgrep >/dev/null; do sleep 15; done
echo "bench start $(date)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for p in "" "--proprio"; do tag=${p:-noproprio}; tag=${tag#--}
  timeout 600 $ARB -m cove.arbiter.bench_latency --lora $R/lora_r16_v4b_proprio/final --readout-modes packed --scenarios stream --n-frames 2 --stereo 0 --image-hw 256 --K 16 --iters 60 --warmup 5 --stages 3 --packed-style terse $p --out $R/latency_v4b_$tag.json > $L/bench_v4b_$tag.log 2>&1
  echo "$tag exit $? $(date)"; done
kill $H; echo BENCH_DONE
