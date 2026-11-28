#!/usr/bin/env bash
# v4c (aux + proprioception), after v4a AND the v4b quiet latency bench
set -uo pipefail
cd /workspace/cove
L=/workspace/logs/pipeline; D=/workspace/data/merged_v3/labels; OUT=/workspace/runs/arbiter/lora_r16_v4c_aux_proprio
ARB=$(bash -c "source /workspace/cove_arbiter_env.sh >/dev/null 2>&1; echo \$COVE_ARB_PY")
mkdir -p $D/v13auxproprio
for s in train val test; do $ARB - <<PY
import json
a=[json.loads(l) for l in open("$D/v13aux/$s.jsonl")]; p=[json.loads(l) for l in open("$D/v13proprio/$s.jsonl")]
assert len(a)==len(p) and all(x["state_id"]==y["state_id"] for x,y in zip(a,p))
with open("$D/v13auxproprio/$s.jsonl","w") as f:
    for x,y in zip(a,p): x["proprio"]=y["proprio"]; f.write(json.dumps(x)+"\n")
print("$s", len(a))
PY
done
until grep -q BENCH_DONE $L/bench.log 2>/dev/null; do sleep 30; done
echo "v4c start $(date)"; wc -l $D/v13auxproprio/train.jsonl
OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 $ARB -m cove.arbiter.train_lora --config configs/arbiter_v4c.yaml --train $D/v13auxproprio/train.jsonl --val $D/v13auxproprio/val.jsonl --out $OUT > $L/lora_v4c.log 2>&1; echo "v4c exit $? $(date)"
[ -d $OUT/best ] && cp $OUT/final/temperatures.json $OUT/best/ 2>/dev/null
echo V4C_DONE
