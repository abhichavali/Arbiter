#!/usr/bin/env bash
# Run an Isaac command on the shared 5090, retrying on CUDA OOM (the d3-mini worker peaks ~25 GB).
#   bash scripts/remote/isaac_retry.sh LOG TIMEOUT_S [MIN_FREE_MB] -- $COVE_PY script.py args...
# Waits until MIN_FREE_MB (default 9000) are free, runs under `timeout`, retries up to 4 times if the
# log shows an out-of-memory / CUDA-context failure. Exit code = the command's.
set -uo pipefail
LOG="$1"; TO="$2"; shift 2
MINFREE=9000
if [ "$1" != "--" ]; then MINFREE="$1"; shift; fi
shift  # --
for attempt in 1 2 3 4; do
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    [ $((total - used)) -ge "$MINFREE" ] && break
    sleep 5
  done
  timeout "$TO" "$@" > "$LOG" 2>&1
  rc=$?
  if grep -q -E "out of memory|Failed to create primary CUDA context|CUDA_ERROR_OUT_OF_MEMORY" "$LOG" && [ $rc -ne 0 ]; then
    echo "[isaac_retry] attempt $attempt: CUDA OOM, retrying in 20 s" >&2
    sleep 20
    continue
  fi
  exit $rc
done
exit $rc
