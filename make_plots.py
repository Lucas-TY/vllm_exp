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


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    config: Path | None
    e2e_csv: Path
    warmup_csv: Path
    phase_jsonl: Path
    nohup_out: Path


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

    ok_requests: int
    total_requests: int
    achieved_rps: float
    avg_latency_s: float
    p50_latency_s: float
    p95_latency_s: float

    avg_profiling_s: float
    avg_decode_s: float
    avg_prompt_tps: float
    avg_decode_tps: float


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


def read_phase_metrics(jsonl_path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    profiling_s: list[float] = []
    decode_s: list[float] = []
    prompt_tps: list[float] = []
    decode_tps: list[float] = []
    if not jsonl_path.exists():
        return profiling_s, decode_s, prompt_tps, decode_tps
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            p = _maybe_float(obj.get("profiling_time_s"))
            d = _maybe_float(obj.get("decode_time_s"))
            pt = _maybe_float(obj.get("prompt_tps"))
            dt = _maybe_float(obj.get("decode_tps"))
            if p is not None:
                profiling_s.append(p)
            if d is not None:
                decode_s.append(d)
            if pt is not None:
                prompt_tps.append(pt)
            if dt is not None:
                decode_tps.append(dt)
    return profiling_s, decode_s, prompt_tps, decode_tps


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

    profiling_s, decode_s, prompt_tps, decode_tps = read_phase_metrics(paths.phase_jsonl)

    run_id = paths.run_dir.name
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
        ok_requests=ok,
        total_requests=total,
        achieved_rps=achieved_rps,
        avg_latency_s=_mean(e2e_lat),
        p50_latency_s=_p(e2e_lat, 0.50),
        p95_latency_s=_p(e2e_lat, 0.95),
        avg_profiling_s=_mean(profiling_s),
        avg_decode_s=_mean(decode_s),
        avg_prompt_tps=_mean(prompt_tps),
        avg_decode_tps=_mean(decode_tps),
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
                "ok_requests",
                "total_requests",
                "achieved_rps",
                "avg_latency_s",
                "p50_latency_s",
                "p95_latency_s",
                "avg_profiling_s",
                "avg_decode_s",
                "avg_prompt_tps",
                "avg_decode_tps",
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

    # Task2: per-run stacked phase bar (avg profiling vs avg decode)
    task2_dir = out_root / "task2_phase_breakdown"
    task2_dir.mkdir(parents=True, exist_ok=True)
    for s in summaries:
        fig, ax = plt.subplots(figsize=(6, 4))
        prof = 0.0 if math.isnan(s.avg_profiling_s) else s.avg_profiling_s
        dec = 0.0 if math.isnan(s.avg_decode_s) else s.avg_decode_s
        ax.bar(["profiling(prefill)"], [prof], label="profiling(prefill)", color="#4C78A8")
        ax.bar(["profiling(prefill)"], [dec], bottom=[prof], label="decode", color="#F58518")
        ax.set_ylabel("seconds")
        ax.set_title(f"Phase avg latency\n{Path(s.dataset).name} | qps={s.qps_target} | conc={s.concurrency}")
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

    by_key: dict[tuple[str, str, str], list[RunSummary]] = {}
    for s in summaries:
        if not s.dataset or not s.model or math.isnan(s.qps_target):
            continue
        by_key.setdefault((s.dataset, s.model, s.run_tag), []).append(s)
    for key, items in by_key.items():
        dataset, model, run_tag = key
        items = sorted(items, key=lambda x: x.qps_target)
        qps = [x.qps_target for x in items]
        p95 = [x.p95_latency_s for x in items]
        rps = [x.achieved_rps for x in items]
        dtps = [x.avg_decode_tps for x in items]

        fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
        axs[0].plot(qps, p95, marker="o")
        axs[0].set_ylabel("p95 e2e latency (s)")
        axs[0].grid(True, alpha=0.3)

        axs[1].plot(qps, rps, marker="o")
        axs[1].plot(qps, qps, linestyle="--", alpha=0.6, label="target QPS")
        axs[1].set_ylabel("achieved req/s")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend()

        axs[2].plot(qps, dtps, marker="o")
        axs[2].set_ylabel("avg decode tokens/s")
        axs[2].set_xlabel("target QPS")
        axs[2].grid(True, alpha=0.3)

        title = f"{Path(dataset).name} | {model}"
        if run_tag:
            title = f"{title}\n{run_tag}"
        fig.suptitle(title)
        tag_suffix = f"_{_sanitize_filename(run_tag)}" if run_tag else ""
        out = task3_dir / f"curves_{Path(dataset).name}_{_sanitize_filename(model)}{tag_suffix}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)
        out_paths.append(out)

        # Bottleneck share: profiling vs decode fraction and raw times.
        prof = [0.0 if math.isnan(x.avg_profiling_s) else x.avg_profiling_s for x in items]
        dec = [0.0 if math.isnan(x.avg_decode_s) else x.avg_decode_s for x in items]
        frac_prof = [
            (p / (p + d)) if (p + d) > 0 else float("nan") for p, d in zip(prof, dec)
        ]
        fig2, axs2 = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
        axs2[0].plot(qps, frac_prof, marker="o")
        axs2[0].set_ylabel("profiling/(profiling+decode)")
        axs2[0].set_ylim(0, 1)
        axs2[0].grid(True, alpha=0.3)

        axs2[1].plot(qps, prof, marker="o", label="profiling(prefill)")
        axs2[1].plot(qps, dec, marker="o", label="decode")
        axs2[1].set_ylabel("avg phase time (s)")
        axs2[1].set_xlabel("target QPS")
        axs2[1].grid(True, alpha=0.3)
        axs2[1].legend()

        title2 = f"Bottleneck share\n{Path(dataset).name} | {model}"
        if run_tag:
            title2 = f"{title2}\n{run_tag}"
        fig2.suptitle(title2)
        out2 = task4_dir / f"bottleneck_{Path(dataset).name}_{_sanitize_filename(model)}{tag_suffix}.png"
        fig2.tight_layout()
        fig2.savefig(out2, dpi=160)
        plt.close(fig2)
        out_paths.append(out2)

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
