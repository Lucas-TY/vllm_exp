#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-"meta-llama/Llama-2-7b-chat-hf"}
PORT=${2:-8000}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/server_${PORT}.log}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SKIP_CUDA_CHECK="${SKIP_CUDA_CHECK:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"

# Extra args can be provided as a space-separated string, e.g.
#   export EXTRA_SERVER_ARGS="--gpu-memory-utilization 0.85"
EXTRA_SERVER_ARGS_STR="${EXTRA_SERVER_ARGS:-}"
read -r -a EXTRA_SERVER_ARGS_ARR <<<"${EXTRA_SERVER_ARGS_STR}"

echo "[INFO] Starting vLLM on GPU=$CUDA_VISIBLE_DEVICES"
echo "[INFO] Model=$MODEL Port=$PORT"
echo "[INFO] max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS"
echo "[INFO] tensor_parallel_size=$TENSOR_PARALLEL_SIZE pipeline_parallel_size=$PIPELINE_PARALLEL_SIZE"
echo "[INFO] log_file=$LOG_FILE"
echo "[INFO] python_bin=$PYTHON_BIN"

# Fast-fail with a clear error if CUDA is not actually usable.
# In some container setups /dev/nvidia* may exist but CUDA driver calls fail,
# causing vLLM to abort with an unhelpful std::bad_alloc very early.
if [[ "${SKIP_CUDA_CHECK}" != "1" ]]; then
  set +e
  _cuda_check_out=""
  _cuda_check_rc=1
  for _try in 1 2 3; do
    _cuda_check_out="$("${PYTHON_BIN}" - <<'PY' 2>&1
import sys
try:
    import torch
except Exception as e:
    print(f"[ERROR] Failed to import torch: {e}")
    sys.exit(2)

try:
    avail = bool(torch.cuda.is_available())
    count = int(torch.cuda.device_count())
except Exception as e:
    print(f"[ERROR] CUDA probe failed: {e}")
    sys.exit(2)

print(f"[INFO] torch={torch.__version__} cuda_compiled={getattr(getattr(torch, 'version', None), 'cuda', None)}")
print(f"[INFO] torch.cuda.is_available()={avail} device_count={count} CUDA_VISIBLE_DEVICES={__import__('os').getenv('CUDA_VISIBLE_DEVICES')}")
if not avail or count <= 0:
    print("[ERROR] CUDA is not available in this environment; vLLM CUDA server cannot start.")
    print("[HINT] Ensure you are on a GPU-enabled runtime (driver + NVIDIA container runtime) and that CUDA is accessible inside the container.")
    sys.exit(3)
sys.exit(0)
PY
    )"
    _cuda_check_rc=$?
    if [[ ${_cuda_check_rc} -eq 0 ]]; then
      break
    fi
    sleep 1
  done
  set -e
  {
    echo "${_cuda_check_out}"
    echo "[INFO] /dev/nvidia*:"
    ls -lah /dev/nvidia* 2>&1 || true
    echo "[INFO] /proc/driver/nvidia/version:"
    cat /proc/driver/nvidia/version 2>&1 || true
    echo "[INFO] nvidia-smi:"
    (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L) 2>&1 || true
    (/usr/bin/nvidia-smi -L 2>/dev/null || true)
    (/usr/local/nvidia/bin/nvidia-smi -L 2>/dev/null || true)
  } >>"$LOG_FILE"
  if [[ ${_cuda_check_rc} -ne 0 ]]; then
    echo "${_cuda_check_out}" >&2
    exit "${_cuda_check_rc}"
  fi
fi

SERVER_ARGS=()
if [[ "${TENSOR_PARALLEL_SIZE}" != "1" ]]; then
  SERVER_ARGS+=(--tensor-parallel-size "${TENSOR_PARALLEL_SIZE}")
fi
if [[ "${PIPELINE_PARALLEL_SIZE}" != "1" ]]; then
  SERVER_ARGS+=(--pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}")
fi

exec "${PYTHON_BIN}" -m vllm.entrypoints.api_server \
  --model "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  "${SERVER_ARGS[@]}" \
  "${EXTRA_SERVER_ARGS_ARR[@]}" \
  > "$LOG_FILE" 2>&1
