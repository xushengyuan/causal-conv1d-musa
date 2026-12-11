#!/usr/bin/env bash
# Build and install causal-conv1d for Moore Threads MUSA GPUs.
#
# Environment variables (all optional):
#   CONDA_ENV             conda env name to activate (default: pytorch,
#                         empty string = use the currently active env)
#   TORCH_MUSA_ARCH_LIST  target arch, e.g. 31 (default: auto-detect)
#   GCC_VERSION           libstdc++ major version to use (default: auto-detect)
#   MAX_JOBS              parallel compile jobs (default: number of CPUs)
set -euo pipefail

cd "$(dirname "$0")"

# --------------------------------------------------------------- conda env
CONDA_ENV="${CONDA_ENV-pytorch}"
if [[ -n "$CONDA_ENV" ]]; then
  CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || true)}"
  if [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
  else
    echo "warning: conda not found; using the currently active environment" >&2
  fi
fi

python -c "import torch, torch_musa; print('torch', torch.__version__, '| torch_musa', torch_musa.__version__)" 2>/dev/null ||
  { echo "error: torch/torch_musa not importable; activate the MUSA PyTorch environment first" >&2; exit 1; }

# ------------------------------------------------- libstdc++ (mcc toolchain)
# mcc's bundled clang may pick an incomplete gcc tree (e.g. gcc-12 while the
# C++ headers only exist for gcc-11), failing with "'cmath' file not found".
find_gcc_version() {
  local v
  for v in $(ls -1 /usr/lib/gcc/x86_64-linux-gnu/ 2>/dev/null | sort -n); do
    if [[ -d "/usr/include/c++/$v" && -e "/usr/lib/gcc/x86_64-linux-gnu/$v/libstdc++.so" ]]; then
      echo "$v"
      return 0
    fi
  done
  return 1
}

GCC_VERSION="${GCC_VERSION:-$(find_gcc_version || true)}"
if [[ -n "${GCC_VERSION}" ]]; then
  export CPLUS_INCLUDE_PATH="/usr/include/c++/${GCC_VERSION}:/usr/include/x86_64-linux-gnu/c++/${GCC_VERSION}:/usr/include/c++/${GCC_VERSION}/backward${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  export LIBRARY_PATH="/usr/lib/gcc/x86_64-linux-gnu/${GCC_VERSION}${LIBRARY_PATH:+:$LIBRARY_PATH}"
  echo "using libstdc++ from gcc-${GCC_VERSION}"
else
  echo "warning: no complete libstdc++ toolchain found; if mcc reports" >&2
  echo "         \"'cmath' file not found\", set CPLUS_INCLUDE_PATH/LIBRARY_PATH manually" >&2
fi

# --------------------------------------------------------------- build arch
# e.g. MTT S5000 -> mp_31. Omit to auto-detect from torch.musa.get_arch_list().
if [[ -z "${TORCH_MUSA_ARCH_LIST:-}" ]]; then
  TORCH_MUSA_ARCH_LIST="$(python -c 'import torch; print(";".join(torch.musa.get_arch_list()))' 2>/dev/null || true)"
  export TORCH_MUSA_ARCH_LIST
fi
echo "TORCH_MUSA_ARCH_LIST=${TORCH_MUSA_ARCH_LIST:-<auto>}"

rm -rf build dist_musa
python setup_musa.py bdist_wheel -d dist_musa
pip install --no-deps --force-reinstall dist_musa/*.whl

echo
echo "Installed causal-conv1d for MUSA. Verify with:"
echo "  python -c 'import torch_musa, causal_conv1d, causal_conv1d_cuda; print(causal_conv1d.__version__)'"
