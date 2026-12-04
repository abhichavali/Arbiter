#!/usr/bin/env bash
# rsync this repo to / results from the vast.ai box.
#
#   scripts/remote/sync.sh HOST PORT [REMOTE_DIR]          # push repo  (default REMOTE_DIR=/workspace/cove)
#   scripts/remote/sync.sh HOST PORT [REMOTE_DIR] --pull   # pull REMOTE_DIR/runs -> ./runs_remote/
#
# HOST is user@ip from the vast "Connect" dialog (e.g. root@123.45.67.89), PORT its SSH port.
# Extra ssh options via SSH_OPTS (e.g. SSH_OPTS="-i ~/.ssh/vast"). Never syncs .env / secrets.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 2; }
HOST="$1"; PORT="$2"; shift 2
REMOTE_DIR="/workspace/cove"
PULL=0
for a in "$@"; do
  case "$a" in
    --pull) PULL=1 ;;
    *) REMOTE_DIR="$a" ;;
  esac
done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH="ssh -p ${PORT} -o StrictHostKeyChecking=accept-new ${SSH_OPTS:-}"

if [ "${PULL}" -eq 1 ]; then
  mkdir -p "${ROOT}/runs_remote"
  rsync -avz --partial --progress -e "${SSH}" \
    --exclude '*.safetensors' --exclude 'checkpoints/' \
    "${HOST}:${REMOTE_DIR}/runs/" "${ROOT}/runs_remote/"
  exit 0
fi

# guard (oracle-24 contamination, 11-28): never push uncommitted skills/envs/data-config edits (another worker's
# experiments share this tree) unless explicitly forced
DIRTY="$(cd "${ROOT}" && git status --porcelain -- cove/skills cove/envs configs/skills.yaml configs/data.yaml 2>/dev/null || true)"
if [ -n "${DIRTY}" ] && [ "${FORCE_DIRTY_SKILLS:-0}" != "1" ]; then
  echo "REFUSING to sync: uncommitted changes in skills/envs/configs:"; echo "${DIRTY}"
  echo "(commit/revert them, or FORCE_DIRTY_SKILLS=1 if intended)"; exit 3
fi
${SSH} "${HOST}" "mkdir -p '${REMOTE_DIR}'"
rsync -avz --delete --partial -e "${SSH}" \
  --exclude '.venv/' --exclude 'runs/' --exclude 'runs_remote/' --exclude 'remote_backup/' --exclude 'outputs/' --exclude 'checkpoints/' \
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '.pytest_cache/' --exclude '*.egg-info/' \
  --exclude '.env' --exclude '.env.*' --exclude '*.npz' --exclude '*.pt' --exclude '*.safetensors' \
  "${ROOT}/" "${HOST}:${REMOTE_DIR}/"
REV="$(cd "${ROOT}" && git rev-parse HEAD 2>/dev/null || echo unknown)$(cd "${ROOT}" && [ -n "$(git status --porcelain 2>/dev/null)" ] && echo +dirty)"
${SSH} "${HOST}" "echo '${REV}' > '${REMOTE_DIR}/REVISION'"
echo "synced -> ${HOST}:${REMOTE_DIR}   next: ssh -p ${PORT} ${HOST} 'bash ${REMOTE_DIR}/scripts/remote/bootstrap.sh'"
