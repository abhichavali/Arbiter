#!/usr/bin/env bash
# handoff #2 (preflight clobbered the episode count n -> v4b val48 ran 0 episodes): let greedy block 244 finish under
# the old script, then rename the empty v4b run, drop the holds and start the fixed script.
O=/workspace/runs/eval/val48; T=/workspace/runs/eval/test200
while tmux has-session -t =isaacq 2>/dev/null; do sleep 30; done
for d in $O/own_v3b $O/own_v4b $O/own_greedy $O/oracle_hold; do [ -f $d/HOLD ] && rm -rf $d; done
[ -d $O/v4b ] && mv $O/v4b $O/v4b_FAILED1_zero_episodes_queue_bug
[ -f $T/APPROVED.hold ] && mv $T/APPROVED.hold $T/APPROVED
rm -f $T/STOP_QUEUE
mv /workspace/isaacq.sh /workspace/isaacq_old2.sh; mv /workspace/isaacq_new.sh /workspace/isaacq.sh
echo "handoff2 $(date)" >> /workspace/logs/pipeline/isaacq.log
tmux new-session -d -s isaacq "bash /workspace/isaacq.sh >> /workspace/logs/pipeline/isaacq.log 2>&1"
