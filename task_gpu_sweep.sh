#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

# Multi-GPU sweep helper.
#
# Requirements:
# - A multi-GPU machine with vLLM installed and model weights accessible.
# - Use tensor parallelism via --tensor-parallel-size (set by env var below).
#
# Example:
#   GPU_COUNTS="1 2 4" MODEL="Qwen/Qwen2.5-7B-Instruct" DATASET="datasets/mtbench.jsonl" QPS=10 bash task_gpu_sweep.sh

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
DATASET="${DATASET:-datasets/mtbench.jsonl}"
QPS="${QPS:-10}"
CONCURRENCY="${CONCURRENCY:-10}"
DURATION="${DURATION:-60}"
MAX_TOKENS="${MAX_TOKENS:-128}"

GPU_COUNTS_STR="${GPU_COUNTS:-1 2}"
read -r -a GPU_COUNTS <<<"${GPU_COUNTS_STR}"

for n in "${GPU_COUNTS[@]}"; do
  if [[ "${n}" -lt 1 ]]; then
    continue
  fi
  # Use the first N GPUs: 0,1,2,...  You can override by directly setting
  # CUDA_VISIBLE_DEVICES before calling this script.
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    ids=""
    for ((i = 0; i < n; i++)); do
      ids="${ids}${i},"
    done
    CUDA_VISIBLE_DEVICES="${ids%,}"
  fi
  export CUDA_VISIBLE_DEVICES

  echo "=============================="
  echo "[RUN] gpus=${n} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} tp=${n}"
  echo "=============================="

  DATASET="${DATASET}" \
  QPS="${QPS}" \
  CONCURRENCY="${CONCURRENCY}" \
  DURATION="${DURATION}" \
  MAX_TOKENS="${MAX_TOKENS}" \
  TENSOR_PARALLEL_SIZE="${n}" \
  RUN_TAG="gpu_sweep_g${n}" \
  bash task2.sh "${MODEL}"

  unset CUDA_VISIBLE_DEVICES
done
