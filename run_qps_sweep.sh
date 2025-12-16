#!/usr/bin/env bash
set -euo pipefail

MODEL="meta-llama/Llama-2-7b-chat-hf"
PORT=8000
DATASET="${DATASET:-./datasets/mtbench.jsonl}"
if [[ ! -f "${DATASET}" ]]; then
  echo "[ERROR] Dataset file not found: ${DATASET}"
  echo "[HINT] Generate datasets first: bash ./datasets/mt.sh"
  exit 1
fi
DURATION=60
CONCURRENCY=10
MAX_TOKENS=128

export CUDA_VISIBLE_DEVICES=0

QPS_LIST=(2 5 10 20 40)
OUT_DIR="./exp_qps"
mkdir -p "$OUT_DIR"

for QPS in "${QPS_LIST[@]}"; do
  echo "=============================="
  echo "[INFO] Running QPS=$QPS"
  echo "=============================="

  SERVER_LOG="${OUT_DIR}/server_${QPS}.log"
  RESULT_CSV="${OUT_DIR}/res_${QPS}.csv"

  python -m vllm.entrypoints.api_server \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    > "$SERVER_LOG" 2>&1 &
  PID=$!

  sleep 20

  python benchmark_client.py \
    --server-url "http://127.0.0.1:${PORT}/generate" \
    --dataset "$DATASET" \
    --qps "$QPS" \
    --concurrency "$CONCURRENCY" \
    --duration "$DURATION" \
    --max-tokens "$MAX_TOKENS" \
    --output "$RESULT_CSV"

  kill $PID || true
  wait $PID || true
done

echo "[INFO] Completed QPS sweep."
