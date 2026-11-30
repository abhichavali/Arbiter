#!/usr/bin/env bash
# Parallel LeRobotDataset conversion: K shards then merge.  bash scripts/vla/convert.sh DEMOS(comma list) OUT [K] [extra args]
set -uo pipefail
D=$1; OUT=$2; K=${3:-8}; shift 3 || true
export HF_HOME=/workspace/.cache/huggingface PYTHONPATH=/workspace/cove_vla PYTHONUNBUFFERED=1
cd /workspace/cove_vla
rm -rf $OUT ${OUT}_shard*
pids=""; roots=""
for i in $(seq 0 $((K-1))); do
  /workspace/venv_vla/bin/python -m cove.vla.to_lerobot --demos $D --root ${OUT}_shard$i --shard $i/$K --threads 4 --encoder-threads 4 "$@" > /workspace/logs/vla/convert_$(basename $OUT)_$i.log 2>&1 &
  pids="$pids $!"; roots="$roots${roots:+,}${OUT}_shard$i"
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "shard failed"; exit 1; }
/workspace/venv_vla/bin/python -m cove.vla.to_lerobot --demos $D --root $OUT --merge $roots && rm -rf ${OUT}_shard*
echo CONVERT_DONE $OUT
