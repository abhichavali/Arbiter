#!/usr/bin/env bash
# Demo videos from an eval results dir (REMOTE 5090: re-simulation needs the run's backend; AGENTS.md).
#
#   scripts/remote/make_demo.sh <results_dir> [exp] [methods] [picks]
#
#   exp      default disturbance_recovery (abstraction: methods are trace stems, e.g.
#            cove_arbiter__coarse__cove_arbiter,cove_arbiter__mid__cove_arbiter,cove_arbiter__fine__cove_arbiter)
#   methods  comma list of trace stems in <results>/traces/<exp>/; the FIRST is the reference the pick
#            rule ranks by (default cove_arbiter,greedy_foresight)
#   picks    space list of best|worst|median|recovery|random (default "median recovery worst"); every rule
#            is stated on the video's title card and in <out>/*.selection.json
#
# env: DEMO_OUT (default <results>/demo), RESIM=1 (re-simulate picked episodes with frame recording; 0 = use
# frames already in <results>/frames, else trace-only panels), FORMAT=auto|mp4|gif|webp, RATE=arbiter|control,
# DEMO_INSTALL_FFMPEG=1 (pip-install imageio-ffmpeg, a self-contained mp4 encoder, if no ffmpeg is found).
# Without any ffmpeg the videos are written as animated GIFs (Pillow).
set -euo pipefail
RESULTS="${1:?usage: make_demo.sh <results_dir> [exp] [methods] [picks]}"
EXP="${2:-disturbance_recovery}"
METHODS="${3:-cove_arbiter,greedy_foresight}"
PICKS="${4:-median recovery worst}"
RESULTS="$(cd "${RESULTS}" && pwd)"
MILESTONE=demo OUT_DIR="${DEMO_OUT:-${RESULTS}/demo}"
export MILESTONE OUT_DIR
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_eval_common.sh"  # remote guard + COVE_PY; sets OUT=${OUT_DIR}
PY="${EVAL_PY:-${COVE_PY}}"

[ -d "${RESULTS}/traces/${EXP}" ] || die "no traces in ${RESULTS}/traces/${EXP}"
if command -v ffmpeg >/dev/null 2>&1; then
  say "encoder: ffmpeg on PATH ($(command -v ffmpeg))"
elif "${PY}" -c "import imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()" >/dev/null 2>&1; then
  say "encoder: imageio_ffmpeg binary"
elif [ "${DEMO_INSTALL_FFMPEG:-0}" = 1 ] && "${PY}" -m pip install -q imageio-ffmpeg; then
  say "encoder: imageio_ffmpeg (installed now)"
else
  say "no ffmpeg (PATH or imageio_ffmpeg): videos fall back to animated GIF (set DEMO_INSTALL_FFMPEG=1 for mp4)"
fi
"${PY}" -c "import PIL" 2>/dev/null || die "Pillow missing in ${PY}"

RESIM_FLAG=""; [ "${RESIM:-1}" = 1 ] && RESIM_FLAG="--resim"
for pick in ${PICKS}; do
  say "${EXP}: ${METHODS} pick=${pick} -> ${OUT}"
  "${PY}" -m cove.eval.video --episodes-from "${RESULTS}" --exp "${EXP}" --methods "${METHODS}" --pick "${pick}" \
    ${RESIM_FLAG} --static --format "${FORMAT:-auto}" --rate "${RATE:-arbiter}" --out "${OUT}" \
    || say "pick=${pick} failed (continuing with the next rule)"
done
say "outputs:"
ls -1 "${OUT}"/*.{mp4,gif,webp,png,json} 2>/dev/null || true
