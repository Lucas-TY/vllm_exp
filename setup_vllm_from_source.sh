#!/usr/bin/env bash
set -euo pipefail

# 使用当前唯一的 Python/conda 环境，不创建新环境。
# 若 PyTorch 或 CUDA 不可用，则退出并提示用户手动安装。
#
# 编译加速要点：
# - vLLM 的编译主要吃 CPU/内存，不吃 GPU；A100 只影响运行时，不会让编译更快。
# - 如果你只改 Python 代码（比如插桩），推荐使用 Python-only build：
#     VLLM_USE_PRECOMPILED=1 pip install --no-build-isolation -e .
#   这样复用预编译的 CUDA/C++ 扩展，基本不需要本地编译（但需要能下载 wheel）。
# - 如果必须改 C++/CUDA/kernels，再用 full build，并设置 MAX_JOBS/NVCC_THREADS 等。

echo "[INFO] Checking PyTorch installation in current environment..."

python - << 'EOF'
import sys
try:
    import torch
except ImportError:
    print("PyTorch not installed.")
    sys.exit(1)

if not torch.cuda.is_available():
    print("PyTorch found but CUDA is NOT available.")
    sys.exit(1)

print("PyTorch OK:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
try:
    print("CUDA device name:", torch.cuda.get_device_name(0))
    print("CUDA capability:", torch.cuda.get_device_capability(0))
except Exception:
    pass
EOF

if [ $? -ne 0 ]; then
    echo "[ERROR] PyTorch with CUDA is missing or invalid."
    echo "[ERROR] Please install PyTorch+CUDA manually, then rerun."
    exit 1
fi

WORKDIR=${1:-"$HOME/vllm_src"}
MODE=${2:-"full"} # full | python-only

if [[ "$MODE" != "full" && "$MODE" != "python-only" ]]; then
  echo "[ERROR] Invalid mode: $MODE (expected: full | python-only)"
  echo "[USAGE] bash setup_vllm_from_source.sh [WORKDIR] [full|python-only]"
  exit 2
fi

echo "[INFO] Using workdir: $WORKDIR"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [ ! -d vllm ]; then
    echo "[INFO] Cloning vllm repo..."
    git clone https://github.com/vllm-project/vllm.git
else
    echo "[INFO] vllm already exists. Pulling latest..."
    cd vllm
    git pull
    cd ..
fi

cd vllm
echo "[INFO] Installing vLLM (editable mode)..."
# When running as root, suppress pip's warning (configurable).
# Valid values: warn | ignore
export PIP_ROOT_USER_ACTION="${PIP_ROOT_USER_ACTION:-ignore}"

pip install --root-user-action="$PIP_ROOT_USER_ACTION" --upgrade pip

# Editable install via pyproject may require build-time tools in the current env
# when using --no-build-isolation.
python - << 'EOF'
import sys
try:
    import setuptools_scm  # noqa: F401
except Exception:
    sys.exit(1)
EOF
if [ $? -ne 0 ]; then
  echo "[INFO] Installing missing build dependency: setuptools_scm"
  pip install --root-user-action="$PIP_ROOT_USER_ACTION" -U setuptools_scm
fi

# Build speed knobs (safe defaults; can be overridden by env vars)
if command -v nproc >/dev/null 2>&1; then
  _CPU_JOBS="$(nproc)"
else
  _CPU_JOBS="8"
fi
export MAX_JOBS="${MAX_JOBS:-${_CPU_JOBS}}"
export NVCC_THREADS="${NVCC_THREADS:-2}"

# Limit CUDA arch to the current GPU to speed up compilation (A100 => 8.0).
# Only applies to full build.
if [[ "$MODE" == "full" && -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
  _ARCH="$(python - << 'EOF'
import torch
cap = torch.cuda.get_device_capability(0)
print(f"{cap[0]}.{cap[1]}")
EOF
)"
  export TORCH_CUDA_ARCH_LIST="$_ARCH"
fi

# Enable ccache friendliness if present.
if command -v ccache >/dev/null 2>&1; then
  export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-true}"
fi

echo "[INFO] MODE=$MODE MAX_JOBS=$MAX_JOBS NVCC_THREADS=$NVCC_THREADS TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-<unset>}"

if [[ "$MODE" == "python-only" ]]; then
  export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED:-1}"
  echo "[INFO] Python-only build enabled (VLLM_USE_PRECOMPILED=$VLLM_USE_PRECOMPILED)."
fi

# Use existing torch in the current environment; avoid fetching build deps.
pip install --root-user-action="$PIP_ROOT_USER_ACTION" --no-build-isolation -e .

echo "[INFO] vLLM source installation complete."
echo "[INFO] Modify Python source and restart server to take effect."
echo "[INFO] If you changed C++/CUDA/kernels, reinstall with: pip install --no-build-isolation -e ."
