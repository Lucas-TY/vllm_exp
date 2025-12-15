#!/usr/bin/env bash
set -euo pipefail

# Default vLLM tag/branch (override at runtime):
#   VLLM_VERSION=v0.10.2 bash setup_vllm_from_source.sh
#   VLLM_VERSION=main   bash setup_vllm_from_source.sh
#
# Optional source paths:
#   VLLM_SRC_ROOT=/workspace/vllm_src VLLM_REPO_DIR=/workspace/vllm_src/vllm bash setup_vllm_from_source.sh
VLLM_VERSION="${VLLM_VERSION:-v0.10.2}"
VLLM_SRC_ROOT="${VLLM_SRC_ROOT:-/workspace/vllm_src}"
VLLM_REPO_DIR="${VLLM_REPO_DIR:-${VLLM_SRC_ROOT}/vllm}"

echo "Using VLLM_VERSION=${VLLM_VERSION}"

# 0) Activate your conda env (skip if already active)
# conda activate vllm

# 1) Install build tools as needed (recommended: conda-forge)
# conda install -y -c conda-forge cmake ninja compilers
# pip install setuptools_scm
# # 2) Clone into /workspace
# mkdir -p "${VLLM_SRC_ROOT}"
# if [[ -d "${VLLM_REPO_DIR}/.git" ]]; then
#   cd "${VLLM_REPO_DIR}"
#   git fetch --tags --force
#   git checkout "${VLLM_VERSION}"
# else
#   git clone --branch "${VLLM_VERSION}" https://github.com/vllm-project/vllm.git "${VLLM_REPO_DIR}"
#   cd "${VLLM_REPO_DIR}"
# fi

export VLLM_USE_PRECOMPILED=1
pip install --no-build-isolation -e .
