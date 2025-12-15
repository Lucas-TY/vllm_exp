#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

# Avoid inheriting a stale OUT_DIR from the parent shell; task2.sh will name
# run directories automatically based on (time, model, dataset, qps, ...).
unset OUT_DIR

# =========================
# Task 1 (Deploy vLLM)
# =========================
# 目标：从 GitHub 源码安装并能修改/重启生效。
# 你已经用 setup_vllm_from_source.sh 完成。
# 交付物：安装脚本 + server 能启动的日志。

# =========================
# Task 2 (Instrument + Measure)
# =========================
# 目标：同时产出
# - e2e latency: exp_phase/run_*/e2e.csv
# - per-phase metrics: exp_phase/run_*/phase.jsonl
# - config snapshot: exp_phase/run_*/config.json
# - resource usage: exp_phase/run_*/gpu.csv + exp_phase/run_*/cpu.txt
#
# 先跑实验，再画图（把模型 HF 名字按需修改）。
#
# 说明：
# - Llama3 系列通常需要你已在 HF 同意条款 + 配好 HF_TOKEN/HUGGINGFACE_HUB_TOKEN。
# - Qwen3 的 HF repo 名字以你实际可下载为准。

MODELS=(
  "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.2-3B-Instruct"
  "Qwen/Qwen3-8B"
  "Qwen/Qwen3-14B"
)



if [[ -f datasets/mtbench.jsonl && -f datasets/gsm8k.jsonl ]]; then
  DATASETS=(
    "datasets/mtbench.jsonl"
    "datasets/gsm8k.jsonl"
  )
else
  echo "[ERROR] Required datasets not found:"
  echo "  ${PROJECT_DIR}/datasets/mtbench.jsonl"
  echo "  ${PROJECT_DIR}/datasets/gsm8k.jsonl"
  echo "[HINT] Generate them first: bash ${PROJECT_DIR}/datasets/mt.sh"
  exit 1
fi

# 负载（Task3 需要 >=2 个 QPS 点才会画出曲线）
QPS_LIST=(2 5 10 20)
CONCURRENCY="${CONCURRENCY:-10}"
DURATION="${DURATION:-60}"
MAX_TOKENS="${MAX_TOKENS:-128}"

echo "[INFO] Models: ${MODELS[*]}"
echo "[INFO] Datasets: ${DATASETS[*]}"
echo "[INFO] QPS sweep: ${QPS_LIST[*]} (concurrency=${CONCURRENCY} duration=${DURATION}s max_tokens=${MAX_TOKENS})"

# =========================
# Task 3 (Analyze factors)
# =========================
# 本脚本通过以下 sweep 覆盖 Task3 的主要因素：
# - Datasets: MT-Bench vs GSM8K
# - Arrival rate: QPS_LIST
# - Model type/size: MODELS
#
# 并行/批处理选项（single GPU 也能做）：
# - 用 MAX_NUM_BATCHED_TOKENS 作为一个“batching/parallelism”开关做对比（只在一个代表性场景跑，避免 run 数爆炸）。
#
# GPU count（多 GPU）：
# - 本脚本默认单 GPU（CUDA_VISIBLE_DEVICES=0）；如果老师要求多 GPU，需要在有多卡机器上另跑一组，并在报告注明。
#

for MODEL in "${MODELS[@]}"; do
  for DATASET in "${DATASETS[@]}"; do
    for QPS in "${QPS_LIST[@]}"; do
      echo "=============================="
      echo "[TASK2] Run: model=${MODEL} dataset=${DATASET} qps=${QPS}"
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

# =========================
# Task 3 (Parallelism option A/B)
# =========================
# 用一个代表性场景（模型#0 + dataset#0 + QPS=10）对比不同 batching 参数：
REP_MODEL="${MODELS[0]}"
REP_DATASET="${DATASETS[0]}"
REP_QPS="${REP_QPS:-10}"
BATCH_TOKENS_LIST=(${BATCH_TOKENS_LIST:-1024 2048})

for MAX_NUM_BATCHED_TOKENS in "${BATCH_TOKENS_LIST[@]}"; do
  echo "=============================="
  echo "[TASK3] Parallelism sweep: max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} model=${REP_MODEL} dataset=${REP_DATASET} qps=${REP_QPS}"
  echo "=============================="
  DATASET="${REP_DATASET}" \
  QPS="${REP_QPS}" \
  CONCURRENCY="${CONCURRENCY}" \
  DURATION="${DURATION}" \
  MAX_TOKENS="${MAX_TOKENS}" \
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
  bash task2.sh "${REP_MODEL}"
done

# =========================
# Task 3 (Analyze + Figures)
# =========================
# 目标：把 exp_phase/run_* 的结果汇总成图和总表，便于写报告。
#
# 输出位置：
# - 汇总表：figures/summary_runs.csv
# - Task2 图：figures/task2_phase_breakdown/*.png
# - Task3 图：figures/task3_curves/*.png
# - Bottleneck 图：figures/task4_bottleneck_share/*.png
python make_plots.py

echo "[INFO] Find figures here:"
echo "  ${PROJECT_DIR}/figures/summary_runs.csv"
echo "  ${PROJECT_DIR}/figures/task2_phase_breakdown/"
echo "  ${PROJECT_DIR}/figures/task3_curves/"
echo "  ${PROJECT_DIR}/figures/task4_bottleneck_share/"
