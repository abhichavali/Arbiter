#!/usr/bin/env bash
# hand the Isaac queue over to the new isaacq.sh (preflight + test-block retry rule) at the end of the running v3b val48:
# the old instance is made to skip everything after v3b and exit; then the holds are removed and the new one starts.
O=/workspace/runs/eval/val48; T=/workspace/runs/eval/test200
while tmux has-session -t =isaacq 2>/dev/null; do sleep 30; done
for d in $O/oracle $O/own_v3b $O/own_greedy; do [ -f $d/HOLD ] && rm -rf $d; done
[ -f $T/APPROVED.hold ] && mv $T/APPROVED.hold $T/APPROVED
rm -f $T/STOP_QUEUE
mv /workspace/isaacq.sh /workspace/isaacq_old.sh; mv /workspace/isaacq_new.sh /workspace/isaacq.sh
echo "handoff $(date)" >> /workspace/logs/pipeline/isaacq.log
tmux new-session -d -s isaacq "bash /workspace/isaacq.sh >> /workspace/logs/pipeline/isaacq.log 2>&1"
