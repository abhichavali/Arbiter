#!/usr/bin/env bash
# image ablation (normal/grey/swap/earlier) of v3b, v4b, v4a through the val48 arbiter server of the same model
# (no extra VRAM); starts once the val48 run is in its 2nd chunk, so chunk-1 latency stays uncontended.
set -uo pipefail
cd /workspace/cove
L=/workspace/logs/pipeline; R=/workspace/runs/eval
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
for spec in "v3b|/workspace/data/merged_v3/labels/v13/val.jsonl" "v4b|/workspace/data/merged_v3/labels/v13proprio/val.jsonl" "v4a|/workspace/data/merged_v3/labels/v13/val.jsonl"; do
  name=${spec%%|*}; val=${spec##*|}
  out=$R/image_ablation_${name}_val.json
  [ -f $out ] && continue
  until [ -f $L/q_$name.log ] && [ "$(grep -ac 'cove_arbiter t=150 ' $L/q_$name.log)" -ge 2 ] && grep -q listening $L/q_$name.srv.log; do sleep 60; done
  echo "ablation $name start $(date)"
  $ARB scripts/remote/image_ablation.py --remote 127.0.0.1:6061 --checkpoint "served:$name" --config configs/arbiter_v2_eval_eager.yaml --val $val --train /workspace/data/merged_v3/labels/v13/train.jsonl --out $out --save-rows ${out%.json}_rows.npz > $L/image_ablation_$name.log 2>&1; echo "ablation $name exit $? $(date)"
done
echo ABLQ_DONE
