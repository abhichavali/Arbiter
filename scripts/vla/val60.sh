#!/usr/bin/env bash
# Closed-loop crossed val60 (seeds 1000000..1000059, the same episodes as r2a/r2b/greedy val60) for one VLA variant.
#   bash scripts/vla/val60.sh NAME CHECKPOINT PORT "VLA_SPEC_EXTRA" ["SERVER_ARGS"] [N] [OFFSET] [KINDS_YAML]
# VLA_SPEC_EXTRA e.g. "infer_every: 10, exec: latest" (cove.vla.loop.VLAParams fields).
set -uo pipefail
source /workspace/cove_env.sh >/dev/null
exec 9>/workspace/logs/vla/eval.lock; flock 9   # one VLA eval at a time (GPU memory)
NAME=$1; CK=$2; PORT=$3; EXTRA=${4:-"infer_every: 10"}; SARGS=${5:-}; N=${6:-60}; OFF=${7:-0}; KINDS=${8:-}
export PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/cove_vla COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml
cd /workspace/cove_vla
L=/workspace/logs/vla; O=/workspace/runs/vla/val/$NAME
mkdir -p $L $O
(HF_HOME=/workspace/.cache/huggingface /workspace/venv_vla/bin/python -m cove.vla.server --policy lerobot --checkpoint $CK --port $PORT $SARGS > $L/val_${NAME}.srv.log 2>&1) &
until grep -q listening $L/val_${NAME}.srv.log; do sleep 3; grep -q Traceback $L/val_${NAME}.srv.log && { echo "server failed"; exit 1; }; done
echo "md5 $($COVE_PY -c 'from cove.eval.provenance import code_md5, code_md5_v2; print(code_md5(), code_md5_v2())' 2>/dev/null | tail -1)" | tee $O/md5.txt
md5sum $CK/model.safetensors | tee -a $O/md5.txt
KS=""; [ -n "$KINDS" ] && KS="--set disturbance_kinds=$KINDS"
$COVE_PY -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/round2/eval_upright_trained.yaml \
  --set eval_split=${SPLIT:-val} ${EXTRA_SET:-} --set num_envs=${NUM_ENVS:-13} --set render_hw=[512,512] --set episodes.test=$N --set episode_offset=$OFF $KS \
  --set "methods.vla={kind: vla_chunk, remote: '127.0.0.1:$PORT', $EXTRA}" \
  --set experiments.disturbance_recovery.methods=[vla] --set experiments.disturbance_recovery.reference=vla \
  --set require_code_md5_v2=2184933c5c7740f5afbfef564b69dc40 \
  --set variant=$NAME --out $O > $L/val_${NAME}.log 2>&1
echo "val60 $NAME exit $? $(date -u)"
pkill -f -- "cove.vla.server --policy lerobot --checkpoint $CK --port $PORT"
python3 -c "
import json,glob
d=json.load(open(glob.glob('$O/disturbance_recovery*.json')[0])); m=d['methods']['vla']
o=[json.loads(l)['outcome'] for l in open('$O/traces/disturbance_recovery/vla.jsonl')]
print('$NAME', sum(x['success'] for x in o), '/', len(o), 'by_kind', {k:v['success']['mean'] for k,v in m['by_disturbance'].items()})
" | tee $O/summary.txt
