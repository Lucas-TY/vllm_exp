#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-"meta-llama/Llama-2-7b-chat-hf"}
PORT=${2:-8000}

export CUDA_VISIBLE_DEVICES=0

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/server_${PORT}.log}"

# Extra args can be provided as a space-separated string, e.g.
#   export EXTRA_SERVER_ARGS="--gpu-memory-utilization 0.85"
EXTRA_SERVER_ARGS_STR="${EXTRA_SERVER_ARGS:-}"
read -r -a EXTRA_SERVER_ARGS_ARR <<<"${EXTRA_SERVER_ARGS_STR}"

echo "[INFO] Starting vLLM on GPU=$CUDA_VISIBLE_DEVICES"
echo "[INFO] Model=$MODEL Port=$PORT"
echo "[INFO] max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS"
echo "[INFO] log_file=$LOG_FILE"

python -m vllm.entrypoints.api_server \
  --model "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  "${EXTRA_SERVER_ARGS_ARR[@]}" \
  > "$LOG_FILE" 2>&1
