#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

# Avoid inheriting a stale OUT_DIR from the parent shell; `task2.sh` creates a
# unique run directory automatically.
unset OUT_DIR

# This script is an experiment runner. It:
# - runs a (model, dataset, QPS) sweep via `task2.sh`
# - optionally runs a small parallelism A/B
# - summarizes results via `make_plots.py` (figures require matplotlib)

# -------------------------
# Experiment configuration
# -------------------------
# NOTE: Do not hardcode secrets here. Set HF auth via environment variables:
#   export HF_TOKEN=...
#   export HUGGINGFACE_HUB_TOKEN=...

MODELS=("Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-3B-Instruct")
DATASETS=("datasets/mtbench.jsonl" "datasets/gsm8k.jsonl")
QPS_LIST=(2 5 10 20)
CONCURRENCY="${CONCURRENCY:-10}"
DURATION="${DURATION:-60}"
MAX_TOKENS="${MAX_TOKENS:-128}"

echo "[INFO] Models: ${MODELS[*]}"
echo "[INFO] Datasets: ${DATASETS[*]}"
echo "[INFO] QPS sweep: ${QPS_LIST[*]} (concurrency=${CONCURRENCY} duration=${DURATION}s max_tokens=${MAX_TOKENS})"

for dataset in "${DATASETS[@]}"; do
  if [[ ! -f "${PROJECT_DIR}/${dataset}" ]]; then
    echo "[ERROR] Dataset file not found: ${PROJECT_DIR}/${dataset}"
    echo "[HINT] Generate datasets first: bash ${PROJECT_DIR}/datasets/mt.sh"
    exit 1
  fi
done

for MODEL in "${MODELS[@]}"; do
  for DATASET in "${DATASETS[@]}"; do
    for QPS in "${QPS_LIST[@]}"; do
      echo "=============================="
      echo "[RUN] model=${MODEL} dataset=${DATASET} qps=${QPS}"
      echo "=============================="
      DATASET="${DATASET}" \
      QPS="${QPS}" \
      CONCURRENCY="${CONCURRENCY}" \
      DURATION="${DURATION}" \
      MAX_TOKENS="${MAX_TOKENS}" \
      bash task2.sh "${MODEL}"
    done
  done
done

# -------------------------
# Optional: parallelism A/B
# -------------------------
# Enable via:
#   RUN_PARALLELISM_AB=1 bash task_note.sh
RUN_PARALLELISM_AB="${RUN_PARALLELISM_AB:-0}"
if [[ "${RUN_PARALLELISM_AB}" == "1" ]]; then
  REP_MODEL="${REP_MODEL:-${MODELS[0]}}"
  REP_DATASET="${REP_DATASET:-${DATASETS[0]}}"
  REP_QPS="${REP_QPS:-10}"

  BATCH_TOKENS_LIST=(${BATCH_TOKENS_LIST:-1024 2048})
  for MAX_NUM_BATCHED_TOKENS in "${BATCH_TOKENS_LIST[@]}"; do
    echo "=============================="
    echo "[RUN] batching sweep: max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} model=${REP_MODEL} dataset=${REP_DATASET} qps=${REP_QPS}"
    echo "=============================="
    DATASET="${REP_DATASET}" \
    QPS="${REP_QPS}" \
    CONCURRENCY="${CONCURRENCY}" \
    DURATION="${DURATION}" \
    MAX_TOKENS="${MAX_TOKENS}" \
    MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
    bash task2.sh "${REP_MODEL}"
  done

  CHUNKED_PREFILL_LIST=(${CHUNKED_PREFILL_LIST:-False True})
  BASE_EXTRA_SERVER_ARGS="${BASE_EXTRA_SERVER_ARGS:-}"
  for ENABLE_CHUNKED_PREFILL in "${CHUNKED_PREFILL_LIST[@]}"; do
    extra_args="${BASE_EXTRA_SERVER_ARGS}"
    if [[ "${ENABLE_CHUNKED_PREFILL}" == "True" ]]; then
      extra_args="--enable-chunked-prefill ${extra_args}"
    else
      # vLLM may enable chunked prefill by default; force-disable for a clean A/B.
      extra_args="--no-enable-chunked-prefill ${extra_args}"
    fi
    echo "=============================="
    echo "[RUN] chunked prefill A/B: enable_chunked_prefill=${ENABLE_CHUNKED_PREFILL} model=${REP_MODEL} dataset=${REP_DATASET} qps=${REP_QPS}"
    echo "=============================="
    DATASET="${REP_DATASET}" \
    QPS="${REP_QPS}" \
    CONCURRENCY="${CONCURRENCY}" \
    DURATION="${DURATION}" \
    MAX_TOKENS="${MAX_TOKENS}" \
    RUN_TAG="chunked_prefill_${ENABLE_CHUNKED_PREFILL}" \
    EXTRA_SERVER_ARGS="${extra_args}" \
    bash task2.sh "${REP_MODEL}"
  done
fi

# -------------------------
# Summaries / figures
# -------------------------
# Outputs:
# - figures/summary_runs.csv
# - figures/task2_phase_breakdown/*.png (requires matplotlib)
# - figures/task3_curves/*.png (requires matplotlib)
# - figures/task4_bottleneck_share/*.png (requires matplotlib)
python make_plots.py

echo "[INFO] Find figures here:"
echo "  ${PROJECT_DIR}/figures/summary_runs.csv"
echo "  ${PROJECT_DIR}/figures/task2_phase_breakdown/"
echo "  ${PROJECT_DIR}/figures/task3_curves/"
echo "  ${PROJECT_DIR}/figures/task4_bottleneck_share/"
