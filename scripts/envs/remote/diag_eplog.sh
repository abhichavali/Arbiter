#!/usr/bin/env bash
# diagnosis (boss 2026-12-01): re-run the eval of 3 failed skills with per-episode records (--rescore: no training,
# policy untouched; writes eval_v2.json + episodes_v2.json in the train dir)
source /workspace/cove_env.sh >/dev/null; cd /workspace/cove_envs; export PYTHONPATH=/workspace/cove_envs PYTHONUNBUFFERED=1
while read -r line; do
  out=$(echo "$line" | grep -o -- "--out [^ ]*" | cut -d" " -f2)
  echo "diag $out $(date -u +%H:%M)" >> /workspace/logs/envs/diag_eplog.log
  $COVE_PY -m $line --rescore --episode_log $out/episodes_v2.json < /dev/null >> /workspace/logs/envs/diag_eplog.log 2>&1
done < /workspace/runs/envs/skills/diag_cmds.txt
echo DIAG_DONE >> /workspace/logs/envs/diag_eplog.log
