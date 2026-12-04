#!/usr/bin/env bash
# Idempotent setup of the d1-2B Arbiter venv on the rented 5090. NEVER run this on the local machine (AGENTS.md).
#
#   bash scripts/remote/d1_bootstrap.sh                 # d1 venv only
#   WITH_D3=1 bash scripts/remote/d1_bootstrap.sh       # also the d3-mini Arbiter venv (same pins as bootstrap.sh),
#                                                       # for the same-row d3 offline numbers, without Isaac
#   PREFETCH=1 bash scripts/remote/d1_bootstrap.sh      # also download LiquidAI/d1-2B at the pinned revision
#
# Its own venv (${PERSIST}/venv_d1, Python 3.12), separate from the d3 venv (transformers 5.17 + fla) and from Isaac's
# python: the model card requires transformers>=5.19 (config.json was written by 5.19.0, pinned here), torch,
# torchvision, pillow; peft/accelerate/safetensors for the LoRA. The repo is installed editable (-e) so
# `python -m cove.arbiter.*` runs from this tree. Writes ${PERSIST}/d1_env.sh (no secrets).
set -euo pipefail

PERSIST="${PERSIST_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
D1_VENV="${D1_VENV:-${PERSIST}/venv_d1}"
D1_PYTHON="${D1_PYTHON:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
D1_TORCH_SPEC="${D1_TORCH_SPEC:-torch==2.9.1 torchvision==0.24.1}"   # the d3 venv's torch: known good on this 5090
D1_TRANSFORMERS="${D1_TRANSFORMERS:-transformers==5.19.0}"
D1_PKGS="${D1_PKGS:-${D1_TRANSFORMERS} peft accelerate>=1.10 safetensors>=0.6 huggingface_hub>=1.0 pillow}"
D1_REPO="${D1_REPO:-LiquidAI/d1-2B}"
D1_REVISION="${D1_REVISION:-8d1a2371d74692795ed438fef5c425f2978c80f0}"
# d3 Arbiter venv: identical to scripts/remote/bootstrap.sh's (ARB_*), so d3 numbers come from the same stack
ARB_VENV="${ARB_VENV:-${PERSIST}/venv_arbiter}"
ARB_TORCH_SPEC="${ARB_TORCH_SPEC:-torch==2.9.1 torchvision==0.24.1}"
ARB_PKGS="${ARB_PKGS:-transformers==5.17.0 peft accelerate>=1.10 safetensors>=0.6 huggingface_hub>=1.0 flash-linear-attention==0.5.2 einops}"
LOG="${PERSIST}/d1_bootstrap.log"
mkdir -p "${PERSIST}"
exec > >(tee -a "${LOG}") 2>&1
say() { printf '\n\033[1;36m[d1_bootstrap]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[d1_bootstrap ERROR]\033[0m %s\n' "$*"; exit 1; }

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: run this on the GPU box only"
# Triton (the LFM3 conv kernel, torch.compile) builds a C helper at first use and needs Python.h
if command -v apt-get >/dev/null && ! dpkg -s python3.12-dev >/dev/null 2>&1; then
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  say "apt install python3.12-dev (Python.h for Triton)"
  ${SUDO} apt-get update -qq && DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq python3.12-dev \
    || die "python3.12-dev install failed: Triton kernels will not build"
fi
say "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n1)"
export HF_HOME="${HF_HOME:-${PERSIST}/.cache/huggingface}"
export PIP_CACHE_DIR="${PERSIST}/.cache/pip" UV_CACHE_DIR="${PERSIST}/.cache/uv"
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${PERSIST}/runs" "${PERSIST}/logs/d1"
if ! command -v uv >/dev/null; then
  say "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

# ---------------------------------------------------------------- d1 venv
[ -x "${D1_VENV}/bin/python" ] || { say "creating ${D1_VENV} (Python ${D1_PYTHON})"; uv venv --python "${D1_PYTHON}" --seed "${D1_VENV}"; }
if ! "${D1_VENV}/bin/python" -c "import torch,sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null; then
  say "d1 venv: ${D1_TORCH_SPEC}"
  # shellcheck disable=SC2086
  uv pip install --python "${D1_VENV}/bin/python" ${D1_TORCH_SPEC} --index-url "${TORCH_INDEX}"
fi
CONS="${PERSIST}/.d1_constraints.txt"
"${D1_VENV}/bin/python" -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision')))" > "${CONS}"
WANT_TF="${D1_TRANSFORMERS#transformers==}"
if ! "${D1_VENV}/bin/python" -c "
import importlib.metadata as m, sys
import cove, peft, accelerate, safetensors, PIL, torchvision
sys.exit(m.version('transformers') != '${WANT_TF}')" 2>/dev/null; then
  say "d1 venv: ${D1_PKGS} + -e ${REPO_DIR}[planner,dev]"
  # shellcheck disable=SC2086
  uv pip install --python "${D1_VENV}/bin/python" ${D1_PKGS} -e "${REPO_DIR}[planner,dev]" -c "${CONS}"
fi

# ---------------------------------------------------------------- optional d3 venv (no Isaac)
if [ "${WITH_D3:-0}" = 1 ]; then
  [ -x "${ARB_VENV}/bin/python" ] || { say "creating d3 venv ${ARB_VENV}"; uv venv --python 3.12 --seed "${ARB_VENV}"; }
  if ! "${ARB_VENV}/bin/python" -c "import torch,sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null; then
    # shellcheck disable=SC2086
    uv pip install --python "${ARB_VENV}/bin/python" ${ARB_TORCH_SPEC} --index-url "${TORCH_INDEX}"
  fi
  ACONS="${PERSIST}/.arbiter_constraints.txt"
  "${ARB_VENV}/bin/python" -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision')))" > "${ACONS}"
  if ! "${ARB_VENV}/bin/python" -c "
import importlib.metadata as m, sys
import cove, peft, accelerate, safetensors, einops, fla
sys.exit(m.version('transformers') != '5.17.0')" 2>/dev/null; then
    say "d3 venv: ${ARB_PKGS} + -e ${REPO_DIR}[planner,dev]"
    # shellcheck disable=SC2086
    uv pip install --python "${ARB_VENV}/bin/python" ${ARB_PKGS} -e "${REPO_DIR}[planner,dev]" -c "${ACONS}"
  fi
fi

# ---------------------------------------------------------------- env file (no secrets)
D3_PY_LINE="# no d3 venv (WITH_D3=1 or scripts/remote/bootstrap.sh makes ${ARB_VENV})"
[ -x "${ARB_VENV}/bin/python" ] && D3_PY_LINE="export D3_PY=${ARB_VENV}/bin/python"
cat > "${PERSIST}/d1_env.sh" <<EOF
# generated by scripts/remote/d1_bootstrap.sh -- d1-2B Arbiter env, contains NO secrets
source ${D1_VENV}/bin/activate
export D1_PY=${D1_VENV}/bin/python
${D3_PY_LINE}
export D1_REPO=${D1_REPO} D1_REVISION=${D1_REVISION}
export HF_HOME=${HF_HOME}
export PIP_CACHE_DIR=${PIP_CACHE_DIR} UV_CACHE_DIR=${UV_CACHE_DIR}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COVE_RUNS=${PERSIST}/runs
cd ${REPO_DIR}
EOF
say "wrote ${PERSIST}/d1_env.sh"

# ---------------------------------------------------------------- sanity
"${D1_VENV}/bin/python" - <<'EOF'
import importlib.metadata as m, sys
import torch
def v(p):
    try: return m.version(p)
    except Exception: return "n/a"
print(f"python {sys.version.split()[0]} | torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}"
      f" cap={torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
print(f"transformers {v('transformers')} | peft {v('peft')} | torchvision {v('torchvision')} | pillow {v('pillow')} | cove {v('cove')}")
if torch.cuda.is_available():
    q = torch.randn(1, 128, 4, 128, device="cuda", dtype=torch.bfloat16)
    try:  # the kernel d1's `set` attention uses (attention.py _varlen / causal_attention)
        out = torch.ops.aten._flash_attention_forward(q, q, q, None, None, 128, 128, 0.0, True, False, scale=None,
                                                      window_size_left=63, window_size_right=0)[0]
        print("aten._flash_attention_forward ok on this GPU", tuple(out.shape))
    except Exception as e:  # noqa: BLE001
        print(f"aten._flash_attention_forward FAILED ({type(e).__name__}: {e}): set model.flash: off in configs/d1/*.yaml")
EOF
if [ "${PREFETCH:-0}" = 1 ]; then
  say "prefetch ${D1_REPO}@${D1_REVISION}"
  "${D1_VENV}/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('${D1_REPO}', revision='${D1_REVISION}'))"
fi
say "done. Next: bash scripts/remote/d1_run.sh check   (see docs/D1_NOTES.md)"
