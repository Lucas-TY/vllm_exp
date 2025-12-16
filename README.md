# vLLM Phase Latency & Throughput Benchmark (Single GPU)

This repository is a compact report + artifact bundle for my vLLM internship experiment. The goal is to measure end-to-end latency and phase-level performance (profiling/prefill vs decode), then analyze how workload and configuration affect throughput and bottlenecks. Multi‑GPU experiments are intentionally omitted.

## 1) Deliverables mapped to the assignment requirements

### Measure latency and throughput (end-to-end + per-phase)
Each run produces a folder under `exp_phase/*/`:
- `e2e.csv`: end-to-end request latency measured on the client
- `phase.jsonl`: per-request phase metrics emitted on the server
  - `profiling_time_s`: prefill / prompt processing (the “profiling phase” in the assignment)
  - `decode_time_s`: token generation (the “decode phase”)
  - token counts and `prompt_tps / decode_tps`
- `gpu.csv`: sampled via `nvidia-smi` (util/mem/power)
- `cpu.txt`: sampled via `pidstat` or a `ps` fallback (best-effort)
- `config.json`: run configuration snapshot (model/dataset/QPS/concurrency/duration/etc.)

Aggregated table: `figures/summary_runs.csv`  
Figures:
- Phase breakdown (stacked): `figures/task2_phase_breakdown/`
- Curves (p95 / achieved rps / tokens/s): `figures/task3_curves/`
- Bottleneck share (phase fraction of server e2e): `figures/task4_bottleneck_share/`
- Resource curves (GPU/CPU sampling, best-effort): `figures/task5_resource_curves/`

Note: `task2.sh` runs a warmup before the benchmark; `phase.jsonl` contains both. In `make_plots.py`, benchmark records are filtered by `max_tokens_param == config.max_tokens` to avoid warmup skew.

### Analyze factors (datasets / arrival rate / model type / CPU / vLLM options)
Experiment matrix covered in this repo:
- Datasets (2): `datasets/mtbench.jsonl`, `datasets/gsm8k.jsonl`
- Arrival rate: `QPS_LIST=[2,5,10,20]` with fixed `CONCURRENCY=10`
- Model type/size (2): `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`
- CPU (optional): `avg_cpu_pct` in `summary_runs.csv` (sampling only; reference signal)

## 2) Experiment settings (fixed for fair comparison)

To keep comparisons clean, I fixed the main knobs:
- `CONCURRENCY=10`
- `DURATION=60s`
- `MAX_TOKENS=128`
- `QPS_LIST=[2,5,10,20]`

The prompt JSONL files are checked into `datasets/`. `datasets/mt.sh` is an optional script to regenerate them.

## 3) Results (key takeaways)

### Takeaway 1: 7B is slower and saturates earlier than 3B
Under the same workload and settings, 7B shows higher p95 latency and hits throughput limits sooner (achieved rps falls below target QPS at lower load).

Example on MTBench (`CONCURRENCY=10, DURATION=60s, MAX_TOKENS=128`):
- 3B: QPS=10 → p95≈0.969s, achieved≈10.00 req/s; QPS=20 → achieved≈10.88 req/s
- 7B: QPS=10 → p95≈1.624s, achieved≈6.53 req/s; QPS=20 → achieved≈6.58 req/s

Figures:
- `figures/task3_curves/curves_mtbench.jsonl_Qwen_Qwen2.5-3B-Instruct.png`
- `figures/task3_curves/curves_mtbench.jsonl_Qwen_Qwen2.5-7B-Instruct.png`

![MTBench curves (Qwen 3B)](figures/task3_curves/curves_mtbench.jsonl_Qwen_Qwen2.5-3B-Instruct.png)

![MTBench curves (Qwen 7B)](figures/task3_curves/curves_mtbench.jsonl_Qwen_Qwen2.5-7B-Instruct.png)

### Takeaway 2: Decode dominates (~97–98%) → decode is the bottleneck
Across both datasets, server e2e time is overwhelmingly dominated by decode. Prefill/profiling stays around a few to ~10ms, and queueing is negligible in these runs.

Figures:
- `figures/task4_bottleneck_share/bottleneck_mtbench.jsonl_Qwen_Qwen2.5-7B-Instruct.png`
- `figures/task2_phase_breakdown/` (see the folder for per-run stacked bars)

![Bottleneck share (MTBench, Qwen 7B)](figures/task4_bottleneck_share/bottleneck_mtbench.jsonl_Qwen_Qwen2.5-7B-Instruct.png)

Interpretation: these runs are decode compute-bound; the most direct way to improve throughput is to speed up decode (smaller models, inference optimization/quantization, or faster hardware).

### Takeaway 3: MTBench vs GSM8K looks similar at MAX_TOKENS=128
With a fixed output cap, both datasets show similar trends. To amplify dataset effects, longer prompts or longer generations would be more representative.

![GSM8K curves (Qwen 3B)](figures/task3_curves/curves_gsm8k.jsonl_Qwen_Qwen2.5-3B-Instruct.png)

![GSM8K curves (Qwen 7B)](figures/task3_curves/curves_gsm8k.jsonl_Qwen_Qwen2.5-7B-Instruct.png)

## 4) Instructions

- Run the full sweep (models/datasets/QPS): `bash task_note.sh`
- Run a single experiment: `DATASET=... QPS=... CONCURRENCY=... DURATION=... MAX_TOKENS=... bash task2.sh <MODEL>`
- Aggregate results and render figures: `python make_plots.py` (requires `matplotlib`)
