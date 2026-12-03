#!/usr/bin/env bash
# Fetch the LiquidAI/d1-2B SOURCE files (python, calibration.json, config/processor json) and its tokenizer at the
# pinned revision, for the CPU tests in tests/test_arbiter_d1.py. NEVER fetches model weights (model.safetensors).
#
#   scripts/d1_fetch_src.sh DEST     # -> DEST/src (python + json), DEST/tokenizer (tokenizer.json, tokenizer_config.json)
#   COVE_D1_SRC=DEST/src COVE_D1_TOKENIZER=DEST/tokenizer python -m pytest tests/test_arbiter_d1.py
set -euo pipefail
DEST="${1:?usage: scripts/d1_fetch_src.sh DEST}"
REV="${D1_REVISION:-8d1a2371d74692795ed438fef5c425f2978c80f0}"
BASE="https://huggingface.co/LiquidAI/d1-2B/resolve/${REV}"
SRC=(api.py attention.py box.py calibration.py depthwise.py grid.py integrations_lfm3.py json_spans.py lfm3.py media.py
     modeling_d1.py modeling_d1_lfm3_vl.py modeling_lfm3.py modeling_lfm3_vl.py native_lfm3.py native_lfm3_vl.py
     parsing.py pointer.py prompt.py runner.py slots.py configuration_lfm3.py configuration_lfm3_vl.py
     image_processing_lfm3_vl.py processing_lfm3_vl.py video_processing_lfm3_vl.py
     calibration.json config.json processor_config.json chat_template.jinja)
mkdir -p "${DEST}/src" "${DEST}/tokenizer"
for f in "${SRC[@]}"; do
  curl -sfL -o "${DEST}/src/${f}" "${BASE}/${f}" || { echo "failed: ${f}"; exit 1; }
done
for f in tokenizer.json tokenizer_config.json; do
  curl -sfL -o "${DEST}/tokenizer/${f}" "${BASE}/${f}" || { echo "failed: ${f}"; exit 1; }
done
echo "fetched ${#SRC[@]} source files + tokenizer into ${DEST} (revision ${REV}; no weights)"
