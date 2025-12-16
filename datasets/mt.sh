#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

# Generate MT-Bench + GSM8K JSONL prompts (used by `vllm_project/benchmark_client.py`).
#
# Requirements:
# - access to Hugging Face datasets (network/permissions)
# - python package: datasets

if ! python -c "import datasets" >/dev/null 2>&1; then
  echo "[INFO] Installing python package: datasets"
  pip install -U datasets
fi

echo "[INFO] Generating MT-Bench prompts..."
python datasets/prepare_hf_prompts.py \
  --dataset "philschmid/mt-bench" \
  --split train \
  --streaming \
  --join-turns \
  --limit 80 \
  --min-chars 20 \
  --max-chars 2000 \
  --out datasets/mtbench.jsonl

echo "[INFO] Generating GSM8K math prompts..."
python datasets/prepare_hf_prompts.py \
  --dataset "gsm8k" \
  --config "main" \
  --split test \
  --streaming \
  --limit 200 \
  --prompt-key "question" \
  --prompt-prefix "Question: " \
  --prompt-suffix $'\nAnswer:' \
  --min-chars 20 \
  --max-chars 4000 \
  --out datasets/gsm8k.jsonl

echo "[INFO] Validating outputs..."
wc -l datasets/mtbench.jsonl datasets/gsm8k.jsonl
head -n 1 datasets/mtbench.jsonl
head -n 1 datasets/gsm8k.jsonl
