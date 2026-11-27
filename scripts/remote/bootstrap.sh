#!/usr/bin/env bash
# Idempotent setup for the rented vast.ai RTX 5090 box. NEVER run this on the local machine.
#
#   bash scripts/remote/bootstrap.sh            # auto-detect mode
#   COVE_MODE=pip bash scripts/remote/bootstrap.sh
#
# Modes
#   container : image nvcr.io/nvidia/isaac-lab:2.3.2 (Isaac Sim 5.1.0 at /isaac-sim, Isaac Lab at
#               /workspace/isaaclab, Kit python 3.11). Recommended. Detected via /isaac-sim/python.sh.
#   pip       : any Ubuntu 22.04+ CUDA image (e.g. vastai/pytorch). Installs Python 3.11 (uv),
#               isaacsim[all,extscache]==5.1.0 from pypi.nvidia.com, torch 2.7.0+cu128, Isaac Lab v2.3.2.
#
# Two Python environments, never mixed:
#   Isaac env    (sim, RL, data engine, planner): Isaac's python (container) or ${PERSIST}/venvs/isaac (pip),
#                torch pinned to Isaac's 2.7.0. Repo installed as -e .[planner,dev].  -> ${PERSIST}/cove_env.sh
#   Arbiter venv (d3-mini LoRA / latency / grad_check): ${PERSIST}/venv_arbiter, Python 3.12, its own
#                cu128 torch, transformers==5.17.0, flash-linear-attention==0.5.2, ...  -> ${PERSIST}/cove_arbiter_env.sh
#   Both share HF_HOME=${PERSIST}/.cache/huggingface and COVE_RUNS=${PERSIST}/runs.
#   SKIP_ARBITER=1 skips the Arbiter venv.
#
# Re-running is safe: every step checks before doing work. Writes ${PERSIST}/cove_env.sh which you
# `source` in every new shell. ANTHROPIC_API_KEY is never written anywhere by this script: export it
# yourself in the shell (or pass it through vast's env settings) when you need the planner.
set -euo pipefail

ISAACLAB_TAG="${ISAACLAB_TAG:-v2.3.2}"
ISAACSIM_VERSION="${ISAACSIM_VERSION:-5.1.0}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.7.0 torchvision==0.22.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
MIN_DRIVER="${MIN_DRIVER:-580.65.06}"
PERSIST="${PERSIST_DIR:-/workspace}"
ARB_VENV="${ARB_VENV:-${PERSIST}/venv_arbiter}"
ARB_PYTHON="${ARB_PYTHON:-3.12}"
ARB_TORCH_SPEC="${ARB_TORCH_SPEC:-torch==2.9.1 torchvision==0.24.1}"  # cu128 wheels; >= 2.8 per docs/D3_MINI_NOTES.md
ARB_PKGS="${ARB_PKGS:-transformers==5.17.0 peft accelerate>=1.10 safetensors>=0.6 huggingface_hub>=1.0 flash-linear-attention==0.5.2 einops}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG="${PERSIST}/bootstrap.log"
mkdir -p "${PERSIST}"
exec > >(tee -a "${LOG}") 2>&1

say() { printf '\n\033[1;36m[bootstrap]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[bootstrap WARN]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[bootstrap ERROR]\033[0m %s\n' "$*"; exit 1; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }

T0=$(date +%s)
say "repo=${REPO_DIR} persist=${PERSIST} isaaclab=${ISAACLAB_TAG} isaacsim=${ISAACSIM_VERSION}"

# ---------------------------------------------------------------- GPU / driver / Vulkan preflight
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: not a GPU container?"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' ')
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)
say "GPU: ${GPU} | driver ${DRIVER}"
ver_ge "${DRIVER}" "${MIN_DRIVER}" || warn "driver ${DRIVER} < ${MIN_DRIVER} (Isaac Sim 5.1 requirement). Rent a different host."
case ",${NVIDIA_DRIVER_CAPABILITIES:-}," in
  *,all,*|*graphics*) ;;
  *) warn "NVIDIA_DRIVER_CAPABILITIES='${NVIDIA_DRIVER_CAPABILITIES:-unset}' lacks 'graphics': RTX/Vulkan rendering will fail. Recreate the instance with -e NVIDIA_DRIVER_CAPABILITIES=all";;
esac
ICD=""
for f in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do [ -f "$f" ] && ICD="$f"; done
[ -n "${ICD}" ] && say "Vulkan ICD: ${ICD}" || warn "no NVIDIA Vulkan ICD json found (will try to create one)"

# ---------------------------------------------------------------- system packages
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
if command -v apt-get >/dev/null; then
  PKGS="git rsync tmux htop cmake build-essential curl ca-certificates libglib2.0-0 libgl1 libegl1 libglu1-mesa \
        libxt6 libxrender1 libxi6 libsm6 libice6 libxrandr2 libxinerama1 libxcursor1 vulkan-tools ncurses-term python3.12-dev"
  MISSING=""
  for p in ${PKGS}; do dpkg -s "$p" >/dev/null 2>&1 || MISSING="${MISSING} $p"; done
  if [ -n "${MISSING}" ]; then
    say "apt install:${MISSING}"
    ${SUDO} apt-get update -qq
    DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq --no-install-recommends ${MISSING} || warn "some apt packages failed"
  fi
fi
if [ -z "${ICD}" ] && ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 >/dev/null 2>&1; then
  ${SUDO} mkdir -p /etc/vulkan/icd.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}\n' \
    | ${SUDO} tee /etc/vulkan/icd.d/nvidia_icd.json >/dev/null
  say "wrote /etc/vulkan/icd.d/nvidia_icd.json"
fi

# ---------------------------------------------------------------- mode
MODE="${COVE_MODE:-}"
if [ -z "${MODE}" ]; then
  if [ -x /isaac-sim/python.sh ]; then MODE=container; else MODE=pip; fi
fi
say "mode: ${MODE}"

export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export HF_HOME="${PERSIST}/.cache/huggingface"
export PIP_CACHE_DIR="${PERSIST}/.cache/pip" UV_CACHE_DIR="${PERSIST}/.cache/uv"
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${PERSIST}/runs"

if ! command -v uv >/dev/null; then
  say "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

if [ "${MODE}" = container ]; then
  ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"
  if [ ! -x "${ISAACLAB_PATH}/isaaclab.sh" ]; then
    # /workspace may be shadowed by a vast volume mount: fall back to a fresh clone wired to /isaac-sim
    ISAACLAB_PATH="${PERSIST}/IsaacLab"
    [ -d "${ISAACLAB_PATH}/.git" ] || git clone --depth 1 --branch "${ISAACLAB_TAG}" https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_PATH}"
    ln -sfn /isaac-sim "${ISAACLAB_PATH}/_isaac_sim"
    (cd "${ISAACLAB_PATH}" && ./isaaclab.sh --install rsl_rl)
  fi
  PY="${ISAACLAB_PATH}/_isaac_sim/python.sh"
  PIP="${PY} -m pip"
else
  ISAACLAB_PATH="${PERSIST}/IsaacLab"
  VENV="${PERSIST}/venvs/isaac"
  if [ ! -x "${VENV}/bin/python" ]; then
    say "creating Python 3.11 venv at ${VENV}"
    uv venv --python 3.11 --seed "${VENV}"
  fi
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
  PY="${VENV}/bin/python"
  PIP="uv pip"
  if ! "${PY}" -c "import importlib.metadata as m,sys; sys.exit(m.version('isaacsim')!='${ISAACSIM_VERSION}')" 2>/dev/null; then
    say "pip install isaacsim[all,extscache]==${ISAACSIM_VERSION} (~10-15 GB, 10-20 min)"
    uv pip install "isaacsim[all,extscache]==${ISAACSIM_VERSION}" --extra-index-url https://pypi.nvidia.com
  fi
  if ! "${PY}" -c "import torch,sys; sys.exit(not torch.__version__.startswith('2.7.0'))" 2>/dev/null; then
    say "installing ${TORCH_SPEC} (${TORCH_INDEX})"
    # shellcheck disable=SC2086
    uv pip install -U ${TORCH_SPEC} --index-url "${TORCH_INDEX}"
  fi
  [ -d "${ISAACLAB_PATH}/.git" ] || git clone --depth 1 --branch "${ISAACLAB_TAG}" https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_PATH}"
  if ! "${PY}" -c "import isaaclab, isaaclab_rl, rsl_rl" 2>/dev/null; then
    say "Isaac Lab install (rsl_rl)"
    (cd "${ISAACLAB_PATH}" && ./isaaclab.sh --install rsl_rl)
  fi
fi

# ---------------------------------------------------------------- this repo (Isaac env)
# Pin Isaac's torch so nothing can upgrade it (that would break Isaac Sim's CUDA libs). The [train]
# extra (transformers/peft) is NOT installed here: the Arbiter has its own venv below.
CONSTRAINTS="${PERSIST}/.cove_constraints.txt"
"${PY}" - > "${CONSTRAINTS}" <<'EOF'
import importlib.metadata as m
for p in ("torch", "torchvision", "numpy"):
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
EOF
say "constraints: $(tr '\n' ' ' < "${CONSTRAINTS}")"
if ! "${PY}" -c "import cove, anthropic, rsl_rl, yaml, pytest" 2>/dev/null; then
  say "pip install -e ${REPO_DIR}[planner,dev] into the Isaac env"
  if [ "${MODE}" = pip ]; then
    uv pip install -e "${REPO_DIR}[planner,dev]" -c "${CONSTRAINTS}"
    "${PY}" -c "import rsl_rl" 2>/dev/null || uv pip install rsl-rl-lib -c "${CONSTRAINTS}"
  else
    ${PIP} install -e "${REPO_DIR}[planner,dev]" -c "${CONSTRAINTS}"
    "${PY}" -c "import rsl_rl" 2>/dev/null || ${PIP} install rsl-rl-lib -c "${CONSTRAINTS}"
  fi
fi

# ---------------------------------------------------------------- Arbiter venv (separate torch)
if [ "${SKIP_ARBITER:-0}" != 1 ]; then
  if [ ! -x "${ARB_VENV}/bin/python" ]; then
    say "creating Arbiter venv ${ARB_VENV} (Python ${ARB_PYTHON})"
    uv venv --python "${ARB_PYTHON}" --seed "${ARB_VENV}"
  fi
  if ! VIRTUAL_ENV="${ARB_VENV}" "${ARB_VENV}/bin/python" -c "import torch,sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null; then
    say "Arbiter venv: ${ARB_TORCH_SPEC} (${TORCH_INDEX})"
    # shellcheck disable=SC2086
    VIRTUAL_ENV="${ARB_VENV}" uv pip install --python "${ARB_VENV}/bin/python" ${ARB_TORCH_SPEC} --index-url "${TORCH_INDEX}"
  fi
  ARB_CONS="${PERSIST}/.arbiter_constraints.txt"
  "${ARB_VENV}/bin/python" -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision')))" > "${ARB_CONS}"
  if ! "${ARB_VENV}/bin/python" -c "
import importlib.metadata as m, sys
import cove, peft, accelerate, safetensors, einops, fla
sys.exit(m.version('transformers') != '5.17.0')" 2>/dev/null; then
    say "Arbiter venv: ${ARB_PKGS} + -e ${REPO_DIR}[planner,dev]"
    # shellcheck disable=SC2086
    uv pip install --python "${ARB_VENV}/bin/python" ${ARB_PKGS} -e "${REPO_DIR}[planner,dev]" -c "${ARB_CONS}"
  fi
  ARBF="${PERSIST}/cove_arbiter_env.sh"
  cat > "${ARBF}" <<EOF
# generated by scripts/remote/bootstrap.sh -- Arbiter (d3-mini) env, contains NO secrets
source ${ARB_VENV}/bin/activate
export COVE_ARB_PY=${ARB_VENV}/bin/python
export HF_HOME=${HF_HOME}
export PIP_CACHE_DIR=${PIP_CACHE_DIR} UV_CACHE_DIR=${UV_CACHE_DIR}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COVE_RUNS=${PERSIST}/runs
cd ${REPO_DIR}
EOF
  say "wrote ${ARBF}"
fi

# ---------------------------------------------------------------- env file (no secrets)
ENVF="${PERSIST}/cove_env.sh"
cat > "${ENVF}" <<EOF
# generated by scripts/remote/bootstrap.sh -- contains NO secrets
export COVE_MODE=${MODE}
export ISAACLAB_PATH=${ISAACLAB_PATH}
export COVE_PY=${PY}
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export HF_HOME=${HF_HOME}
export PIP_CACHE_DIR=${PIP_CACHE_DIR} UV_CACHE_DIR=${UV_CACHE_DIR}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COVE_RUNS=${PERSIST}/runs
$( [ "${MODE}" = pip ] && echo "source ${PERSIST}/venvs/isaac/bin/activate" )
alias cpy="\${COVE_PY}"
cd ${REPO_DIR}
# ANTHROPIC_API_KEY: export it in your shell yourself; never put it in this file.
EOF
say "wrote ${ENVF} (source it in new shells)"

# ---------------------------------------------------------------- sanity checks
say "sanity checks"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
command -v vulkaninfo >/dev/null && (vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverVersion|apiVersion" | head -n 6 || warn "vulkaninfo failed")
"${PY}" - <<'EOF'
import importlib.metadata as m, sys
def v(p):
    try: return m.version(p)
    except Exception: return "n/a"
import torch
print(f"python {sys.version.split()[0]} | torch {torch.__version__} cuda={torch.version.cuda} "
      f"available={torch.cuda.is_available()} arch={torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
print(f"isaacsim {v('isaacsim')} | isaaclab {v('isaaclab')} | rsl-rl-lib {v('rsl-rl-lib')} | "
      f"transformers {v('transformers')} | peft {v('peft')} | anthropic {v('anthropic')} | cove {v('cove')}")
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item(); print("cuda matmul ok (sm_120 kernels present)")
EOF
[ -f /isaac-sim/VERSION ] && say "Isaac Sim VERSION file: $(cat /isaac-sim/VERSION)"
[ -n "${ANTHROPIC_API_KEY:-}" ] && say "ANTHROPIC_API_KEY is set in this shell (not stored)" || say "ANTHROPIC_API_KEY not set (only needed for planner runs)"
if [ -x "${ARB_VENV}/bin/python" ]; then
  say "Arbiter venv"
  "${ARB_VENV}/bin/python" - <<'EOF'
import importlib.metadata as m, sys
def v(p):
    try: return m.version(p)
    except Exception: return "n/a"
import torch
print(f"python {sys.version.split()[0]} | torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"transformers {v('transformers')} | peft {v('peft')} | accelerate {v('accelerate')} | "
      f"flash-linear-attention {v('flash-linear-attention')} | einops {v('einops')} | cove {v('cove')}")
try:
    import fla  # noqa: F401
    print("fla import ok")
except Exception as e:
    print(f"fla import FAILED: {e}")
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16); (x @ x).float().sum().item(); print("bf16 matmul ok")
EOF
fi
df -h "${PERSIST}" | tail -n1
say "done in $(( $(date +%s) - T0 ))s. Next: see 'First hour on the box' in docs/REMOTE_SETUP.md"
