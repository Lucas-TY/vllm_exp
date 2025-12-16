#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def _p(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = int(math.floor((len(xs) - 1) * q))
    return xs[max(0, min(k, len(xs) - 1))]


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _maybe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def _extract_number(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if not s:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    return _maybe_float(m.group(0))


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    config: Path | None
    e2e_csv: Path
    warmup_csv: Path
    phase_jsonl: Path
    nohup_out: Path
    gpu_csv: Path
    cpu_txt: Path


@dataclass
class RunSummary:
    run_id: str
    out_dir: str
    model: str
    dataset: str
    qps_target: float
    concurrency: int
    duration_s: int
    max_tokens: int
    run_tag: str
    gpu_count: int
    tensor_parallel_size: int
    pipeline_parallel_size: int

    ok_requests: int
    total_requests: int
    achieved_rps: float
    avg_latency_s: float
    p50_latency_s: float
    p95_latency_s: float

    avg_profiling_s: float
    avg_decode_s: float
    avg_queued_s: float
    avg_server_e2e_s: float
    avg_other_s: float
    avg_prompt_tps: float
    avg_decode_tps: float
    prompt_tokens_per_s: float
    decode_tokens_per_s: float

    avg_gpu_util_pct: float
    avg_gpu_mem_used_mib: float
    avg_gpu_power_w: float
    avg_cpu_pct: float


def find_runs(exp_root: Path) -> list[RunPaths]:
    runs: list[RunPaths] = []
    for run_dir in sorted([p for p in exp_root.iterdir() if p.is_dir()]):
        e2e_csv = run_dir / "e2e.csv"
        if not e2e_csv.exists():
            continue
        config_path = run_dir / "config.json"
        config = config_path if config_path.exists() else None
        runs.append(
            RunPaths(
                run_dir=run_dir,
                config=config,
                e2e_csv=e2e_csv,
                warmup_csv=run_dir / "warmup.csv",
                phase_jsonl=run_dir / "phase.jsonl",
                nohup_out=run_dir / "nohup.out",
                gpu_csv=run_dir / "gpu.csv",
                cpu_txt=run_dir / "cpu.txt",
            )
        )
    return runs


def read_e2e_latencies(csv_path: Path) -> tuple[list[float], int, int]:
    latencies: list[float] = []
    ok = 0
    total = 0
    if not csv_path.exists():
        return latencies, ok, total
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            total += 1
            ok_flag = str(row.get("ok", "")).strip().lower() in ("true", "1", "yes")
            if not ok_flag:
                continue
            lat = _maybe_float(row.get("latency"))
            if lat is None:
                continue
            ok += 1
            latencies.append(lat)
    return latencies, ok, total


def read_phase_metrics(
    jsonl_path: Path,
    bench_max_tokens: int | None = None,
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    profiling_s: list[float] = []
    decode_s: list[float] = []
    queued_s: list[float] = []
    server_e2e_s: list[float] = []
    prompt_tps: list[float] = []
    decode_tps: list[float] = []
    prompt_tokens: list[float] = []
    decode_tokens: list[float] = []
    if not jsonl_path.exists():
        return profiling_s, decode_s, queued_s, server_e2e_s, prompt_tps, decode_tps, prompt_tokens, decode_tokens
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if bench_max_tokens is not None:
                mt = _maybe_float(obj.get("max_tokens_param"))
                if mt is not None and int(mt) != int(bench_max_tokens):
                    # `task2.sh` appends warmup + benchmark to the same phase JSONL.
                    # Filter to benchmark records by max_tokens (warmup uses a different value).
                    continue
            p = _maybe_float(obj.get("profiling_time_s"))
            d = _maybe_float(obj.get("decode_time_s"))
            q = _maybe_float(obj.get("queued_time_s"))
            e2e = _maybe_float(obj.get("e2e_latency_s"))
            pt = _maybe_float(obj.get("prompt_tps"))
            dt = _maybe_float(obj.get("decode_tps"))
            p_tok = _maybe_float(obj.get("num_prompt_tokens_prefill_kv_computed"))
            if p_tok is None:
                p_tok = _maybe_float(obj.get("num_prompt_tokens"))
            d_tok = _maybe_float(obj.get("num_generation_tokens_decode"))
            if d_tok is None:
                d_tok = _maybe_float(obj.get("num_generation_tokens"))
            if p is not None:
                profiling_s.append(p)
            if d is not None:
                decode_s.append(d)
            if q is not None:
                queued_s.append(q)
            if e2e is not None:
                server_e2e_s.append(e2e)
            if pt is not None:
                prompt_tps.append(pt)
            if dt is not None:
                decode_tps.append(dt)
            if p_tok is not None:
                prompt_tokens.append(p_tok)
            if d_tok is not None:
                decode_tokens.append(d_tok)
    return profiling_s, decode_s, queued_s, server_e2e_s, prompt_tps, decode_tps, prompt_tokens, decode_tokens


def read_gpu_metrics(gpu_csv_path: Path) -> tuple[list[float], list[float], list[float]]:
    util_pct: list[float] = []
    mem_used_mib: list[float] = []
    power_w: list[float] = []
    if not gpu_csv_path.exists():
        return util_pct, mem_used_mib, power_w
    try:
        with gpu_csv_path.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f, skipinitialspace=True)
            for row in r:
                # Normalize headers that include leading spaces / unit suffixes.
                norm = {str(k).strip(): v for k, v in row.items() if k is not None}
                util = _extract_number(norm.get("utilization.gpu [%]"))
                mem = _extract_number(norm.get("memory.used [MiB]"))
                pwr = _extract_number(norm.get("power.draw [W]"))
                if util is not None:
                    util_pct.append(util)
                if mem is not None:
                    mem_used_mib.append(mem)
                if pwr is not None:
                    power_w.append(pwr)
    except Exception:
        return util_pct, mem_used_mib, power_w
    return util_pct, mem_used_mib, power_w


def read_cpu_metrics(cpu_txt_path: Path) -> list[float]:
    # Supports both:
    # - fallback sampler: alternating timestamp lines + `ps -p ... -o pid,pcpu,pmem,...`
    # - pidstat output (best-effort parsing)
    pcpu: list[float] = []
    if not cpu_txt_path.exists():
        return pcpu
    try:
        for line in cpu_txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.isdigit():
                continue
            parts = s.split()
            if len(parts) >= 3 and parts[0].isdigit():
                v = _maybe_float(parts[1])
                if v is not None:
                    pcpu.append(v)
                    continue
            # pidstat-ish: try to pick a plausible %CPU token.
            nums = [_maybe_float(tok) for tok in parts]
            nums = [x for x in nums if x is not None]
            if nums:
                # Heuristic: %CPU often appears as a small-ish float; take max under 1000.
                candidates = [x for x in nums if 0 <= x <= 1000]
                if candidates:
                    pcpu.append(candidates[0])
    except Exception:
        return pcpu
    return pcpu


def summarize_run(paths: RunPaths) -> RunSummary | None:
    cfg: dict[str, Any] = {}
    if paths.config is not None:
        try:
            cfg = json.loads(paths.config.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to read {paths.config}: {e}", file=sys.stderr)
            cfg = {}

    model = str(cfg.get("model") or "")
    dataset = str(cfg.get("dataset") or "")
    qps_target = _maybe_float(cfg.get("qps"))
    concurrency = cfg.get("concurrency")
    duration_s = cfg.get("duration_s")
    max_tokens = cfg.get("max_tokens")
    run_tag = str(cfg.get("run_tag") or "")
    server_cfg = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
    gpu_count = int(server_cfg.get("gpu_count") or 0) if isinstance(server_cfg, dict) else 0
    if gpu_count <= 0 and isinstance(server_cfg, dict):
        cvd = server_cfg.get("cuda_visible_devices")
        if isinstance(cvd, str) and cvd.strip():
            gpu_count = len([p for p in cvd.split(",") if p.strip()])
    tensor_parallel_size = int(server_cfg.get("tensor_parallel_size") or 1) if isinstance(server_cfg, dict) else 1
    pipeline_parallel_size = int(server_cfg.get("pipeline_parallel_size") or 1) if isinstance(server_cfg, dict) else 1

    # Best-effort fallback for older runs without config.json.
    if not model and paths.nohup_out.exists():
        txt = paths.nohup_out.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"Model=([^\s]+)\s+Port=", txt)
        if m:
            model = m.group(1).strip()

    qps_target = float(qps_target) if qps_target is not None else float("nan")
    concurrency = int(concurrency) if isinstance(concurrency, (int, float, str)) and str(concurrency).isdigit() else 0
    duration_s = int(duration_s) if isinstance(duration_s, (int, float, str)) and str(duration_s).isdigit() else 0
    max_tokens = int(max_tokens) if isinstance(max_tokens, (int, float, str)) and str(max_tokens).isdigit() else 0

    e2e_lat, ok, total = read_e2e_latencies(paths.e2e_csv)
    achieved_rps = (ok / duration_s) if duration_s > 0 else float("nan")

    (
        profiling_s,
        decode_s,
        queued_s,
        server_e2e_s,
        prompt_tps,
        decode_tps,
        prompt_tokens,
        decode_tokens,
    ) = read_phase_metrics(paths.phase_jsonl, bench_max_tokens=max_tokens if max_tokens > 0 else None)
    gpu_util, gpu_mem, gpu_power = read_gpu_metrics(paths.gpu_csv)
    cpu_pcpu = read_cpu_metrics(paths.cpu_txt)

    run_id = paths.run_dir.name
    avg_q = _mean(queued_s)
    avg_p = _mean(profiling_s)
    avg_d = _mean(decode_s)
    avg_server_e2e = _mean(server_e2e_s)
    other = float("nan")
    if not math.isnan(avg_server_e2e) and not math.isnan(avg_q) and not math.isnan(avg_p) and not math.isnan(avg_d):
        other = max(0.0, avg_server_e2e - (avg_q + avg_p + avg_d))

    prompt_tok_s = (sum(prompt_tokens) / duration_s) if (duration_s > 0 and prompt_tokens) else float("nan")
    decode_tok_s = (sum(decode_tokens) / duration_s) if (duration_s > 0 and decode_tokens) else float("nan")
    return RunSummary(
        run_id=run_id,
        out_dir=str(paths.run_dir),
        model=model,
        dataset=dataset,
        qps_target=qps_target,
        concurrency=concurrency,
        duration_s=duration_s,
        max_tokens=max_tokens,
        run_tag=run_tag,
        gpu_count=gpu_count,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        ok_requests=ok,
        total_requests=total,
        achieved_rps=achieved_rps,
        avg_latency_s=_mean(e2e_lat),
        p50_latency_s=_p(e2e_lat, 0.50),
        p95_latency_s=_p(e2e_lat, 0.95),
        avg_profiling_s=avg_p,
        avg_decode_s=avg_d,
        avg_queued_s=avg_q,
        avg_server_e2e_s=avg_server_e2e,
        avg_other_s=other,
        avg_prompt_tps=_mean(prompt_tps),
        avg_decode_tps=_mean(decode_tps),
        prompt_tokens_per_s=prompt_tok_s,
        decode_tokens_per_s=decode_tok_s,
        avg_gpu_util_pct=_mean(gpu_util),
        avg_gpu_mem_used_mib=_mean(gpu_mem),
        avg_gpu_power_w=_mean(gpu_power),
        avg_cpu_pct=_mean(cpu_pcpu),
    )


def write_summary_csv(summaries: list[RunSummary], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "out_dir",
                "model",
                "dataset",
                "qps_target",
                "concurrency",
                "duration_s",
                "max_tokens",
                "run_tag",
                "gpu_count",
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "ok_requests",
                "total_requests",
                "achieved_rps",
                "avg_latency_s",
                "p50_latency_s",
                "p95_latency_s",
                "avg_profiling_s",
                "avg_decode_s",
                "avg_queued_s",
                "avg_server_e2e_s",
                "avg_other_s",
                "avg_prompt_tps",
                "avg_decode_tps",
                "prompt_tokens_per_s",
                "decode_tokens_per_s",
                "avg_gpu_util_pct",
                "avg_gpu_mem_used_mib",
                "avg_gpu_power_w",
                "avg_cpu_pct",
            ],
        )
        w.writeheader()
        for s in summaries:
            w.writerow(s.__dict__)


def _sanitize_filename(s: str) -> str:
    s = s.strip()
    if not s:
        return "unknown"
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    return s[:180]


def plot_all(summaries: list[RunSummary], out_root: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available, skip plots: {e}", file=sys.stderr)
        return []

    out_paths: list[Path] = []
    out_root.mkdir(parents=True, exist_ok=True)

    # Task2: per-run stacked phase bar (queued + profiling(prefill) + decode + other)
    task2_dir = out_root / "task2_phase_breakdown"
    task2_dir.mkdir(parents=True, exist_ok=True)
    for s in summaries:
        fig, ax = plt.subplots(figsize=(6, 4))
        q = 0.0 if math.isnan(s.avg_queued_s) else s.avg_queued_s
        prof = 0.0 if math.isnan(s.avg_profiling_s) else s.avg_profiling_s
        dec = 0.0 if math.isnan(s.avg_decode_s) else s.avg_decode_s
        other = 0.0 if math.isnan(s.avg_other_s) else s.avg_other_s

        x = ["avg server e2e"]
        ax.bar(x, [q], label="queued", color="#9ecae1")
        ax.bar(x, [prof], bottom=[q], label="profiling(prefill)", color="#4C78A8")
        ax.bar(x, [dec], bottom=[q + prof], label="decode", color="#F58518")
        if other > 0:
            ax.bar(x, [other], bottom=[q + prof + dec], label="other", color="#54A24B")
        ax.set_ylabel("seconds")
        ax.set_title(f"Server phase avg latency\n{Path(s.dataset).name} | qps={s.qps_target} | conc={s.concurrency}")
        ax.legend()
        out = task2_dir / f"{s.run_id}_{_sanitize_filename(s.model)}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)
        out_paths.append(out)

    # Task3: curves by (dataset, model) over QPS
    task3_dir = out_root / "task3_curves"
    task3_dir.mkdir(parents=True, exist_ok=True)

    # Task4-ish: bottleneck share / phase dominance visualization
    task4_dir = out_root / "task4_bottleneck_share"
    task4_dir.mkdir(parents=True, exist_ok=True)

    # Task5: resource curves (GPU/CPU) over QPS
    task5_dir = out_root / "task5_resource_curves"
    task5_dir.mkdir(parents=True, exist_ok=True)

    # Task6: chunked prefill A/B (bar charts)
    task6_dir = out_root / "task6_chunked_prefill_ab"
    task6_dir.mkdir(parents=True, exist_ok=True)

    by_key: dict[tuple[str, str, str, int, int, int], list[RunSummary]] = {}
    for s in summaries:
        if not s.dataset or not s.model or math.isnan(s.qps_target):
            continue
        by_key.setdefault(
            (s.dataset, s.model, s.run_tag, s.gpu_count, s.tensor_parallel_size, s.pipeline_parallel_size),
            [],
        ).append(s)
    for key, items in by_key.items():
        dataset, model, run_tag, gpu_count, tp, pp = key
        items = sorted(items, key=lambda x: x.qps_target)
        qps = [x.qps_target for x in items]
        p95 = [x.p95_latency_s for x in items]
        rps = [x.achieved_rps for x in items]
        prompt_tok_s = [x.prompt_tokens_per_s for x in items]
        decode_tok_s = [x.decode_tokens_per_s for x in items]

        fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
        axs[0].plot(qps, p95, marker="o")
        axs[0].set_ylabel("p95 e2e latency (s)")
        axs[0].grid(True, alpha=0.3)

        axs[1].plot(qps, rps, marker="o")
        axs[1].plot(qps, qps, linestyle="--", alpha=0.6, label="target QPS")
        axs[1].set_ylabel("achieved req/s")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend()

        axs[2].plot(qps, decode_tok_s, marker="o", label="decode tok/s")
        axs[2].plot(qps, prompt_tok_s, marker="o", label="prompt tok/s")
        axs[2].set_ylabel("tokens/s (aggregate)")
        axs[2].set_xlabel("target QPS")
        axs[2].grid(True, alpha=0.3)
        axs[2].legend()

        title = f"{Path(dataset).name} | {model}"
        if run_tag:
            title = f"{title}\n{run_tag}"
        fig.suptitle(title)
        tag_suffix = f"_{_sanitize_filename(run_tag)}" if run_tag else ""
        par_suffix = "" if (gpu_count, tp, pp) == (1, 1, 1) else f"_g{gpu_count}_tp{tp}_pp{pp}"
        out = task3_dir / f"curves_{Path(dataset).name}_{_sanitize_filename(model)}{par_suffix}{tag_suffix}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)
        out_paths.append(out)

        # Bottleneck share: queued vs profiling vs decode vs other (based on server e2e).
        queued = [0.0 if math.isnan(x.avg_queued_s) else x.avg_queued_s for x in items]
        prof = [0.0 if math.isnan(x.avg_profiling_s) else x.avg_profiling_s for x in items]
        dec = [0.0 if math.isnan(x.avg_decode_s) else x.avg_decode_s for x in items]
        other = [0.0 if math.isnan(x.avg_other_s) else x.avg_other_s for x in items]
        total = [q + p + d + o for q, p, d, o in zip(queued, prof, dec, other)]

        def _frac(part: list[float]) -> list[float]:
            out: list[float] = []
            for a, t in zip(part, total):
                out.append((a / t) if t > 0 else float("nan"))
            return out

        fq = _frac(queued)
        fp = _frac(prof)
        fd = _frac(dec)
        fo = _frac(other)
        fig2, axs2 = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
        axs2[0].plot(qps, fq, marker="o", label="queued")
        axs2[0].plot(qps, fp, marker="o", label="profiling")
        axs2[0].plot(qps, fd, marker="o", label="decode")
        if any(x > 0 for x in other):
            axs2[0].plot(qps, fo, marker="o", label="other")
        axs2[0].set_ylabel("fraction of server e2e")
        axs2[0].set_ylim(0, 1)
        axs2[0].grid(True, alpha=0.3)
        axs2[0].legend()

        axs2[1].plot(qps, queued, marker="o", label="queued")
        axs2[1].plot(qps, prof, marker="o", label="profiling(prefill)")
        axs2[1].plot(qps, dec, marker="o", label="decode")
        if any(x > 0 for x in other):
            axs2[1].plot(qps, other, marker="o", label="other")
        axs2[1].set_ylabel("avg phase time (s)")
        axs2[1].set_xlabel("target QPS")
        axs2[1].grid(True, alpha=0.3)
        axs2[1].legend()

        title2 = f"Bottleneck share\n{Path(dataset).name} | {model}"
        if run_tag:
            title2 = f"{title2}\n{run_tag}"
        fig2.suptitle(title2)
        out2 = task4_dir / f"bottleneck_{Path(dataset).name}_{_sanitize_filename(model)}{par_suffix}{tag_suffix}.png"
        fig2.tight_layout()
        fig2.savefig(out2, dpi=160)
        plt.close(fig2)
        out_paths.append(out2)

        # Resource curves.
        gu = [x.avg_gpu_util_pct for x in items]
        gm = [x.avg_gpu_mem_used_mib for x in items]
        gp = [x.avg_gpu_power_w for x in items]
        cp = [x.avg_cpu_pct for x in items]

        fig3, axs3 = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
        axs3[0][0].plot(qps, gu, marker="o")
        axs3[0][0].set_ylabel("avg GPU util (%)")
        axs3[0][0].grid(True, alpha=0.3)

        axs3[0][1].plot(qps, gm, marker="o")
        axs3[0][1].set_ylabel("avg GPU mem used (MiB)")
        axs3[0][1].grid(True, alpha=0.3)

        axs3[1][0].plot(qps, gp, marker="o")
        axs3[1][0].set_ylabel("avg GPU power (W)")
        axs3[1][0].set_xlabel("target QPS")
        axs3[1][0].grid(True, alpha=0.3)

        axs3[1][1].plot(qps, cp, marker="o")
        axs3[1][1].set_ylabel("avg CPU (%)")
        axs3[1][1].set_xlabel("target QPS")
        axs3[1][1].grid(True, alpha=0.3)

        title3 = f"Resource usage\n{Path(dataset).name} | {model}"
        if run_tag:
            title3 = f"{title3}\n{run_tag}"
        fig3.suptitle(title3)
        out3 = task5_dir / f"resources_{Path(dataset).name}_{_sanitize_filename(model)}{par_suffix}{tag_suffix}.png"
        fig3.tight_layout()
        fig3.savefig(out3, dpi=160)
        plt.close(fig3)
        out_paths.append(out3)

    # Chunked prefill A/B bar charts (compare False vs True at the same QPS).
    ab: dict[tuple[str, str, float, int, int, int], dict[str, RunSummary]] = {}
    for s in summaries:
        if not s.run_tag.startswith("chunked_prefill_"):
            continue
        if not s.dataset or not s.model or math.isnan(s.qps_target):
            continue
        ab.setdefault(
            (s.dataset, s.model, float(s.qps_target), s.gpu_count, s.tensor_parallel_size, s.pipeline_parallel_size),
            {},
        )[s.run_tag] = s

    for (dataset, model, qps_target, gpu_count, tp, pp), variants in sorted(ab.items()):
        s_false = variants.get("chunked_prefill_False")
        s_true = variants.get("chunked_prefill_True")
        if s_false is None or s_true is None:
            continue

        labels = ["False", "True"]
        x = [0, 1]
        width = 0.6

        def _val(v: float) -> float:
            return 0.0 if math.isnan(v) else float(v)

        p95 = [_val(s_false.p95_latency_s), _val(s_true.p95_latency_s)]
        rps = [_val(s_false.achieved_rps), _val(s_true.achieved_rps)]
        decode_tok_s = [_val(s_false.decode_tokens_per_s), _val(s_true.decode_tokens_per_s)]
        prefill_ms = [1000.0 * _val(s_false.avg_profiling_s), 1000.0 * _val(s_true.avg_profiling_s)]

        fig, axs = plt.subplots(2, 2, figsize=(9, 7))
        axs = axs.reshape(2, 2)

        def _bar(ax, ys, title, ylabel):
            bars = ax.bar(x, ys, width=width, color=["#4C78A8", "#F58518"])
            ax.set_xticks(x, labels)
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.grid(True, axis="y", alpha=0.25)
            for b, y in zip(bars, ys):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    y,
                    f"{y:.3g}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        _bar(axs[0][0], p95, "p95 end-to-end latency", "seconds")
        _bar(axs[0][1], rps, "achieved throughput", "req/s")
        _bar(axs[1][0], decode_tok_s, "decode throughput", "tokens/s (aggregate)")
        _bar(axs[1][1], prefill_ms, "prefill/profiling time", "ms")

        title = f"Chunked prefill A/B (QPS={qps_target})\n{Path(dataset).name} | {model}"
        if (gpu_count, tp, pp) != (1, 1, 1):
            title = f"{title}\ngpus={gpu_count} tp={tp} pp={pp}"
        fig.suptitle(title)

        out = task6_dir / f"chunked_prefill_ab_{Path(dataset).name}_{_sanitize_filename(model)}_qps{int(qps_target)}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)
        out_paths.append(out)

    return out_paths


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    os.environ.setdefault("MPLCONFIGDIR", str(project_dir / ".mplconfig"))
    exp_root = project_dir / "exp_phase"
    fig_root = project_dir / "figures"

    runs = find_runs(exp_root)
    if not runs:
        print(f"[ERROR] No runs found under {exp_root}", file=sys.stderr)
        return 2

    summaries: list[RunSummary] = []
    for r in runs:
        s = summarize_run(r)
        if s is not None:
            summaries.append(s)

    if not summaries:
        print("[ERROR] No valid runs to summarize.", file=sys.stderr)
        return 2

    write_summary_csv(summaries, fig_root / "summary_runs.csv")
    plot_all(summaries, fig_root)

    print(f"[OK] Wrote: {fig_root / 'summary_runs.csv'}")
    print(f"[OK] Figures under: {fig_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
