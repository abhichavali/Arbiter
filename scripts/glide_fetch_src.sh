#!/usr/bin/env bash
# Fetch the fastino/GLiDE-2B SOURCE files (the glide/ python package, decision/config json, tokenizer, chat template)
# at the pinned revision, for the CPU tests in tests/test_arbiter_glide.py. NEVER fetches weights (*.safetensors).
#
#   scripts/glide_fetch_src.sh DEST
#   COVE_GLIDE_SRC=DEST python -m pytest tests/test_arbiter_glide.py
set -euo pipefail
DEST="${1:?usage: scripts/glide_fetch_src.sh DEST}"
REV="${GLIDE_REVISION:-742ba093a930f229c0e01622aa1c421dc9e2b70b}"
BASE="https://huggingface.co/fastino/GLiDE-2B/resolve/${REV}"
FILES=(glide/__init__.py glide/images.py glide/model.py glide/nvfp4.py glide/prompt.py glide/server.py
       config.json decision_config.json tokenizer.json tokenizer_config.json chat_template.jinja LICENSE NOTICE)
mkdir -p "${DEST}/glide"
for f in "${FILES[@]}"; do
  curl -sfL -o "${DEST}/${f}" "${BASE}/${f}" || { echo "failed: ${f}"; exit 1; }
done
echo "fetched ${#FILES[@]} files into ${DEST} (revision ${REV}; no weights)"
