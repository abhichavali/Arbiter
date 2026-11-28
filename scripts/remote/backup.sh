#!/usr/bin/env bash
# Pull everything worth keeping from the rented box to ./remote_backup/ (gitignored). Run LOCALLY.
#   scripts/remote/backup.sh HOST PORT            # weights, results, labels, branches, snapshots, logs
#   scripts/remote/backup.sh HOST PORT --frames   # also the camera frames (many GB)
# Safe to re-run: rsync only copies what changed. The d3-mini base model is NOT copied (AGENTS.md).
set -euo pipefail
HOST="$1"; PORT="$2"; FRAMES=0; [ "${3:-}" = "--frames" ] && FRAMES=1
DEST="$(cd "$(dirname "$0")/../.." && pwd)/remote_backup"; mkdir -p "${DEST}"
EX=(--exclude '.cache' --exclude 'venv_arbiter' --exclude 'isaaclab' --exclude 'cove/.venv' --exclude '*.partial.jsonl')
[ "${FRAMES}" = 0 ] && EX+=(--exclude 'frames/')
rsync -a --info=stats1 -e "ssh -p ${PORT}" "${EX[@]}" \
  "${HOST}:/workspace/runs" "${HOST}:/workspace/data" "${HOST}:/workspace/logs" "${DEST}/"
du -sh "${DEST}"
