#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-}"
if [[ -z "${MODEL}" ]]; then
  echo "[USAGE] bash task2.sh <MODEL_OR_LOCAL_PATH>"
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
cd "${PROJECT_DIR}"

PORT="${PORT:-8000}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS:-}"
AUTO_KILL_VLLM_ON_PORT="${AUTO_KILL_VLLM_ON_PORT:-1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"

# Hugging Face caches: keep them under the workspace by default to avoid
# filling the root filesystem (common cause of "No space left on device").
HF_CACHE_DIR="${HF_CACHE_DIR:-${PROJECT_DIR}/.hf_cache}"
export HF_HOME="${HF_HOME:-${HF_CACHE_DIR}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_CACHE_DIR}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_CACHE_DIR}/datasets}"
mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

# Optional: disable torch.compile / Dynamo-related compilation for stability.
# Useful when certain models/torch versions hit torch._dynamo errors.
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  if [[ "${EXTRA_SERVER_ARGS}" != *"--enforce-eager"* ]]; then
    EXTRA_SERVER_ARGS="--enforce-eager ${EXTRA_SERVER_ARGS}"
  fi
fi

DATASET="${DATASET:-datasets/mtbench.jsonl}"
if [[ ! -f "${PROJECT_DIR}/${DATASET}" ]]; then
  echo "[ERROR] Dataset file not found: ${PROJECT_DIR}/${DATASET}"
  echo "[HINT] Generate datasets first: bash ${PROJECT_DIR}/datasets/mt.sh"
  exit 1
fi
WARMUP_DURATION="${WARMUP_DURATION:-20}"
WARMUP_QPS="${WARMUP_QPS:-1}"
WARMUP_CONCURRENCY="${WARMUP_CONCURRENCY:-1}"
WARMUP_MAX_TOKENS="${WARMUP_MAX_TOKENS:-64}"

DURATION="${DURATION:-60}"
QPS="${QPS:-10}"
CONCURRENCY="${CONCURRENCY:-10}"
MAX_TOKENS="${MAX_TOKENS:-128}"

if [[ -z "${OUT_DIR:-}" ]]; then
  _ts="$(date +%Y%m%d_%H%M%S)"
  _model_slug="$(echo "${MODEL}" | tr '/:' '__' | tr -cd 'A-Za-z0-9._-')"
  _dataset_slug="$(basename "${DATASET}" | tr '/:' '__' | tr -cd 'A-Za-z0-9._-')"
  _run_tag_slug=""
  if [[ -n "${RUN_TAG:-}" ]]; then
    _run_tag_slug="$(echo "${RUN_TAG}" | tr '/:' '__' | tr -cd 'A-Za-z0-9._-')"
  fi
  if [[ -n "${_run_tag_slug}" ]]; then
    OUT_DIR="${PROJECT_DIR}/exp_phase/${_model_slug}__${_dataset_slug}__qps${QPS}__c${CONCURRENCY}__t${MAX_TOKENS}__mbt${MAX_NUM_BATCHED_TOKENS}__tp${TENSOR_PARALLEL_SIZE}__pp${PIPELINE_PARALLEL_SIZE}__${_run_tag_slug}__${_ts}"
  else
    OUT_DIR="${PROJECT_DIR}/exp_phase/${_model_slug}__${_dataset_slug}__qps${QPS}__c${CONCURRENCY}__t${MAX_TOKENS}__mbt${MAX_NUM_BATCHED_TOKENS}__tp${TENSOR_PARALLEL_SIZE}__pp${PIPELINE_PARALLEL_SIZE}__${_ts}"
  fi
fi
mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES
export VLLM_PHASE_LOG_PATH="${VLLM_PHASE_LOG_PATH:-${OUT_DIR}/phase.jsonl}"
export TENSOR_PARALLEL_SIZE
export PIPELINE_PARALLEL_SIZE

SERVER_LOG_PATH="${OUT_DIR}/server_${PORT}.log"
LOG_FILE="${SERVER_LOG_PATH}"

GPU_LOG_PATH="${OUT_DIR}/gpu.csv"
CPU_LOG_PATH="${OUT_DIR}/cpu.txt"
RESOURCE_SAMPLE_INTERVAL_S="${RESOURCE_SAMPLE_INTERVAL_S:-1}"
GPU_MONITOR_PID=""
CPU_MONITOR_PID=""
GPU_ERR_PATH="${OUT_DIR}/gpu.err"
CPU_ERR_PATH="${OUT_DIR}/cpu.err"

cleanup() {
  if [[ -n "${GPU_MONITOR_PID}" ]]; then
    kill "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${CPU_MONITOR_PID}" ]]; then
    kill "${CPU_MONITOR_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -f "${OUT_DIR}/server.pid" ]]; then
    _pid="$(cat "${OUT_DIR}/server.pid")"
    kill "${_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

export MODEL_ARG="$MODEL"
export DATASET_ARG="$DATASET"
export QPS_ARG="$QPS"
export CONCURRENCY_ARG="$CONCURRENCY"
export DURATION_ARG="$DURATION"
export MAX_TOKENS_ARG="$MAX_TOKENS"
export RUN_TAG_ARG="${RUN_TAG:-}"
export WARMUP_QPS_ARG="$WARMUP_QPS"
export WARMUP_CONCURRENCY_ARG="$WARMUP_CONCURRENCY"
export WARMUP_DURATION_ARG="$WARMUP_DURATION"
export WARMUP_MAX_TOKENS_ARG="$WARMUP_MAX_TOKENS"
export PORT_ARG="$PORT"
export SERVER_LOG_PATH="$SERVER_LOG_PATH"
export CONFIG_PATH="${OUT_DIR}/config.json"
export MAX_NUM_BATCHED_TOKENS_ARG="$MAX_NUM_BATCHED_TOKENS"
export EXTRA_SERVER_ARGS_ARG="$EXTRA_SERVER_ARGS"
export TENSOR_PARALLEL_SIZE_ARG="$TENSOR_PARALLEL_SIZE"
export PIPELINE_PARALLEL_SIZE_ARG="$PIPELINE_PARALLEL_SIZE"
export GPU_LOG_PATH="$GPU_LOG_PATH"
export CPU_LOG_PATH="$CPU_LOG_PATH"
export RESOURCE_SAMPLE_INTERVAL_S="$RESOURCE_SAMPLE_INTERVAL_S"

echo "[TASK1] (Deploy) vLLM should already be installed; we will only start/stop server here."
echo "[TASK2] (Measure) This run will emit: e2e.csv, phase.jsonl, config.json, and CPU/GPU logs."

python - <<'EOF'
import sys
try:
    import vllm  # noqa: F401
except Exception as e:
    print("[ERROR] vLLM is not importable in the current environment:", e)
    print("[HINT] Run: bash vllm_project/setup_vllm_from_source.sh ~/vllm_src python-only")
    sys.exit(1)
EOF

echo "[INFO] Starting vLLM server..."
if command -v lsof >/dev/null 2>&1; then
  _port_pids="$(lsof -ti "tcp:${PORT}" 2>/dev/null || true)"
  if [[ -n "${_port_pids}" ]]; then
    if [[ "${AUTO_KILL_VLLM_ON_PORT}" == "1" ]]; then
      for _p in ${_port_pids}; do
        if ps -p "${_p}" -o command= 2>/dev/null | grep -q "vllm.entrypoints.api_server"; then
          echo "[WARN] Killing existing vLLM server on port ${PORT} (pid=${_p})"
          kill "${_p}" >/dev/null 2>&1 || true
        else
          echo "[ERROR] Port ${PORT} is in use by non-vLLM process (pid=${_p})."
          echo "[HINT] Stop it or set PORT=... then rerun."
          exit 1
        fi
      done
      sleep 2
    else
      echo "[ERROR] Port ${PORT} already in use: ${_port_pids}"
      echo "[HINT] Stop the process or set AUTO_KILL_VLLM_ON_PORT=1"
      exit 1
    fi
  fi
fi

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS}" \
LOG_FILE="${LOG_FILE}" \
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE}" \
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE}" \
bash start_vllm_server.sh "$MODEL" "$PORT" >"${OUT_DIR}/nohup.out" 2>&1 &
echo $! >"${OUT_DIR}/server.pid"
SERVER_PID="$(cat "${OUT_DIR}/server.pid")"

echo "[INFO] Writing config.json..."
python - <<EOF
import json
import os
import platform
import subprocess
import sys
import time

def _git_rev(path: str) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    except Exception:
        return "unknown"

def _safe_env_flag(name: str) -> bool:
    return bool(os.getenv(name))

def _gpu_ids_from_visible_devices(cvd: str | None) -> list[str]:
    if not cvd:
        return []
    parts = [p.strip() for p in cvd.split(",") if p.strip()]
    return parts

try:
    import torch
except Exception:
    torch = None

try:
    import vllm
    vllm_version = getattr(vllm, "__version__", "unknown")
except Exception:
    vllm_version = "unknown"

cfg = {
    "ts": time.time(),
    "model": os.environ.get("MODEL_ARG"),
    "dataset": os.environ.get("DATASET_ARG"),
    "qps": float(os.environ.get("QPS_ARG")),
    "concurrency": int(os.environ.get("CONCURRENCY_ARG")),
    "duration_s": int(os.environ.get("DURATION_ARG")),
    "max_tokens": int(os.environ.get("MAX_TOKENS_ARG")),
    "run_tag": os.environ.get("RUN_TAG_ARG") or "",
    "warmup": {
        "qps": float(os.environ.get("WARMUP_QPS_ARG")),
        "concurrency": int(os.environ.get("WARMUP_CONCURRENCY_ARG")),
        "duration_s": int(os.environ.get("WARMUP_DURATION_ARG")),
        "max_tokens": int(os.environ.get("WARMUP_MAX_TOKENS_ARG")),
    },
    "server": {
        "host": "0.0.0.0",
        "port": int(os.environ.get("PORT_ARG")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_ids": _gpu_ids_from_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES")),
        "gpu_count": len(_gpu_ids_from_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))),
        "tensor_parallel_size": int(os.environ.get("TENSOR_PARALLEL_SIZE_ARG") or 1),
        "pipeline_parallel_size": int(os.environ.get("PIPELINE_PARALLEL_SIZE_ARG") or 1),
        "server_log_path": os.environ.get("SERVER_LOG_PATH"),
        "phase_log_path": os.environ.get("VLLM_PHASE_LOG_PATH"),
        "max_num_batched_tokens": int(os.environ.get("MAX_NUM_BATCHED_TOKENS_ARG")),
        "extra_server_args": os.environ.get("EXTRA_SERVER_ARGS_ARG") or "",
    },
    "software": {
        "python": sys.version,
        "platform": platform.platform(),
        "vllm_version": vllm_version,
        "vllm_git_rev": _git_rev("/teamspace/studios/this_studio/vllm_src/vllm"),
        "torch_version": getattr(torch, "__version__", None) if torch else None,
        "torch_cuda": getattr(getattr(torch, "version", None), "cuda", None) if torch else None,
    },
    "hf": {
        "hf_token_set": _safe_env_flag("HF_TOKEN"),
        "huggingface_hub_token_set": _safe_env_flag("HUGGINGFACE_HUB_TOKEN"),
        "hf_home": os.getenv("HF_HOME"),
        "hf_hub_cache": os.getenv("HF_HUB_CACHE"),
        "transformers_cache": os.getenv("TRANSFORMERS_CACHE"),
    },
    "resources": {
        "gpu_log_path": os.environ.get("GPU_LOG_PATH"),
        "cpu_log_path": os.environ.get("CPU_LOG_PATH"),
        "sample_interval_s": float(os.environ.get("RESOURCE_SAMPLE_INTERVAL_S") or 1),
    },
}

out_path = os.environ["CONFIG_PATH"]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
EOF

echo "[INFO] Waiting for /health..."
_healthy="0"
for _ in {1..200}; do
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "[ERROR] vLLM server process exited before becoming healthy (pid=${SERVER_PID})."
    echo "[HINT] Check logs:"
    echo "  ${SERVER_LOG_PATH}"
    echo "  ${OUT_DIR}/nohup.out"
    echo "[HINT] Last 80 lines of server log:"
    tail -n 80 "${SERVER_LOG_PATH}" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    _healthy="1"
    break
  fi
  sleep 2
done
if [[ "${_healthy}" != "1" ]]; then
  echo "[ERROR] Server did not become healthy on port ${PORT}."
  echo "[HINT] Check ${SERVER_LOG_PATH} and ${OUT_DIR}/nohup.out"
  exit 1
fi

echo "[INFO] Server log: ${SERVER_LOG_PATH}"
echo "[INFO] Phase JSONL: ${VLLM_PHASE_LOG_PATH}"

echo "[TASK2] (Measure) Start CPU/GPU resource monitors..."
if command -v nvidia-smi >/dev/null 2>&1; then
  # Note: some environments report utilization.gpu as 0 even while GPU is active.
  # power/clocks help validate activity when utilization is unreliable.
  nvidia-smi \
    --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,clocks.mem \
    --format=csv -l "${RESOURCE_SAMPLE_INTERVAL_S}" \
    >"${GPU_LOG_PATH}" 2>"${GPU_ERR_PATH}" &
  GPU_MONITOR_PID="$!"
else
  echo "[WARN] nvidia-smi not found; skip GPU monitoring."
fi

if command -v pidstat >/dev/null 2>&1; then
  pidstat -p "${SERVER_PID}" -ru -h "${RESOURCE_SAMPLE_INTERVAL_S}" >"${CPU_LOG_PATH}" 2>"${CPU_ERR_PATH}" &
  CPU_MONITOR_PID="$!"
else
  # Fallback lightweight sampler.
  (
    set +e
    while kill -0 "${SERVER_PID}" >/dev/null 2>&1; do
      date +%s
      ps -p "${SERVER_PID}" -o pid,pcpu,pmem,rss,vsz,etime,cmd --no-headers
      sleep "${RESOURCE_SAMPLE_INTERVAL_S}"
    done
  ) >"${CPU_LOG_PATH}" 2>"${CPU_ERR_PATH}" &
  CPU_MONITOR_PID="$!"
fi

echo "[INFO] Warmup..."
python benchmark_client.py \
  --server-url "http://127.0.0.1:${PORT}/generate" \
  --dataset "$DATASET" \
  --qps "$WARMUP_QPS" \
  --concurrency "$WARMUP_CONCURRENCY" \
  --duration "$WARMUP_DURATION" \
  --max-tokens "$WARMUP_MAX_TOKENS" \
  --output "${OUT_DIR}/warmup.csv"

echo "[INFO] Benchmark..."
python benchmark_client.py \
  --server-url "http://127.0.0.1:${PORT}/generate" \
  --dataset "$DATASET" \
  --qps "$QPS" \
  --concurrency "$CONCURRENCY" \
  --duration "$DURATION" \
  --max-tokens "$MAX_TOKENS" \
  --output "${OUT_DIR}/e2e.csv"

echo "[INFO] Stopping server..."
_pid="$(cat "${OUT_DIR}/server.pid")"
kill "${_pid}" >/dev/null 2>&1 || true
wait "${_pid}" >/dev/null 2>&1 || true

echo "[INFO] Done. Outputs:"
echo "  ${OUT_DIR}/config.json"
echo "  ${OUT_DIR}/e2e.csv"
echo "  ${OUT_DIR}/warmup.csv"
echo "  ${VLLM_PHASE_LOG_PATH}"
echo "  ${SERVER_LOG_PATH}"
echo "  ${GPU_LOG_PATH}"
echo "  ${CPU_LOG_PATH}"
echo "  ${GPU_ERR_PATH}"
echo "  ${CPU_ERR_PATH}"
