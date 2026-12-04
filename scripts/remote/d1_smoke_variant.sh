#!/usr/bin/env bash
# Keyless closed-loop VALIDATION smoke of a d1 adapter under test (mock planner, val seeds 1000000..), via d1_test.sh's
# own `smoke` stage, without touching /workspace/cove or d1_test.sh: a shadow PERSIST root (symlinks to the box's envs and
# data) holding the adapter under the d1_lora_b12 arm name, and a shadow copy of this tree in which only that arm's
# config path is changed (and, with `lop`, the lack-of-progress trigger K=3, M=10 is appended to the eval command).
#
#   bash scripts/remote/d1_smoke_variant.sh NAME ADAPTER_DIR CONFIG [N=26] [lop]
#   e.g. bash scripts/remote/d1_smoke_variant.sh rec2 /workspace/runs/d1_sweep/lora_rec2/final configs/d1/sweep_b1_rec2.yaml 26
set -euo pipefail
NAME="$1"; CK="$2"; CFG="$3"; N="${4:-26}"; LOP="${5:-}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
W=/workspace
ROOT="${W}/smoke_${NAME}${LOP:+_lop}"
[ -s "${CK}/adapter.safetensors" ] && [ -s "${CK}/temperatures.json" ] || { echo "no adapter/temperatures in ${CK}"; exit 1; }
[ -f "${SRC}/${CFG}" ] || { echo "no ${CFG} in ${SRC}"; exit 1; }
mkdir -p "${ROOT}/runs/arbiter/d1_lora_r16_b12" "${ROOT}/runs/eval/test_d1" "${ROOT}/logs"
for f in cove_arbiter_env.sh cove_env.sh d1_env.sh data isaaclab venv_arbiter venv_d1 .cache; do
  [ -e "${W}/${f}" ] && ln -sfn "${W}/${f}" "${ROOT}/${f}"
done
rm -rf "${ROOT}/runs/arbiter/d1_lora_r16_b12/final"
cp -r "${CK}" "${ROOT}/runs/arbiter/d1_lora_r16_b12/final"
echo "adapter under test: ${CK} (md5 $(md5sum "${CK}/adapter.safetensors" | cut -d' ' -f1)), config ${CFG}, lop=${LOP:-off}; placed under the d1_lora_b12 arm name for a keyless VALIDATION smoke only" \
  > "${ROOT}/runs/arbiter/d1_lora_r16_b12/NOTE.txt"
rsync -a --delete --exclude .git --exclude '__pycache__' "${SRC}/" "${ROOT}/tree/"
T="${ROOT}/tree/scripts/remote/d1_test.sh"
sed -i "s#CFG=configs/d1/arbiter_d1_b12.yaml#CFG=${CFG}#" "${T}"
grep -q "CFG=${CFG}" "${T}" || { echo "arm config not replaced"; exit 1; }
if [ "${LOP}" = lop ]; then
  sed -i 's#"\$@" --out "\${out}" ) > "\${log}" 2>&1#"$@" --set loop.lop_k=3 --set loop.lop_m=10 --out "${out}" ) > "${log}" 2>\&1#' "${T}"
  grep -q "loop.lop_k=3" "${T}" || { echo "lop not inserted"; exit 1; }
fi
cd "${ROOT}/tree"
PERSIST_DIR="${ROOT}" bash scripts/remote/d1_test.sh smoke d1_lora_b12 "${N}" 2>&1 | tee "${ROOT}/logs/smoke_${NAME}.log"
echo "SMOKE_EXIT ${PIPESTATUS[0]}"
