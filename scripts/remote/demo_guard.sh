#!/usr/bin/env bash
# Frees the GPU for the pinned r2b val60 eval: when r2b training finishes (R2B_DONE in r2dg.log, r2bval then starts
# its own Arbiter server + 13-env Isaac within ~60 s), kill every demo process (demo Isaac + demo Arbiter server).
until grep -q R2B_DONE /workspace/logs/pipeline/r2dg.log 2>/dev/null; do sleep 15; done
echo "$(date -u) R2B_DONE seen: stopping demo processes" | tee -a /workspace/logs/demo/guard.log
pkill -9 -f "cove.demo.server" ; pkill -9 -f "cove.demo.clips" ; pkill -9 -f "arbiter_server --model d3_lora --checkpoint .* --port 6095"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv | tee -a /workspace/logs/demo/guard.log
