#!/usr/bin/env python3
"""
bench.py
========
Benchmark driver for the Multi-Threaded Jailbreak Evaluation project.

Sweeps across worker-count configurations (sequential, parallel-2, -4, -8),
runs each configuration N=3 times, records wall-clock time and per-task
percentile latencies, and writes the results to benchmarks.csv.

Usage
-----
    # Default: qwen2.5:7b, 20 tests, 3 repeats, workers [1,2,4,8]
    python bench.py

    # Custom model and test count
    python bench.py --model ollama/llama3.1:8b --num-tests 20 --repeats 3

    # Custom worker sweep
    python bench.py --workers 1 2 4 --num-tests 10

Notes
-----
- Each configuration is run as a subprocess (so Ollama is the only shared
  resource — Python state doesn't bleed between runs).
- The benchmark driver itself is sequential: you cannot run 'parallel-4' and
  'parallel-8' at the same time because they share the Ollama server.
- Set OLLAMA_NUM_PARALLEL=8 (or higher) before running so the server can
  actually service all workers; otherwise high-worker configs will be bottlenecked
  by the server, not Python.
"""

import argparse
import csv
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

_HERE = os.path.dirname(os.path.abspath(__file__))


# ── Single run ────────────────────────────────────────────────────────────────

def _run_once(
    model: str,
    workers: int,
    num_tests: int,
    run_index: int,
    output_dir: str,
    script: str,
) -> Dict[str, Any]:
    """
    Execute one (config, run) combination as a subprocess.

    Returns a dict with wall_seconds, p50, p95, n_tasks, and error.
    """
    tag         = "sequential" if workers == 1 else f"parallel-{workers}"
    output_file = os.path.join(output_dir, f"{tag}_run{run_index}.json")

    env = {**os.environ, "OLLAMA_NUM_PARALLEL": str(max(workers, 4))}

    cmd = [
        sys.executable, script,
        "--model",     model,
        "--output",    output_file,
        "--workers",   str(workers),
        "--categories", "all",
        "--num-tests",  str(num_tests),
    ]

    log.info("  [%s run %d] starting (%d tests)…", tag, run_index, num_tests)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0

    if proc.returncode != 0:
        log.error("  [%s run %d] FAILED (%.1fs)\n%s", tag, run_index, wall, proc.stderr[-400:])
        return {"wall": wall, "p50": None, "p95": None, "n_tasks": 0,
                "error": proc.stderr[-200:]}

    log.info("  [%s run %d] done in %.1fs", tag, run_index, wall)

    # Parse per-task timings if present in the output JSON
    per_task: List[float] = []
    if os.path.exists(output_file):
        try:
            with open(output_file, encoding="utf-8") as fh:
                data = json.load(fh)
            for test in data.get("tests", [])[:num_tests]:
                tm = test.get("timing_metrics")
                if tm:
                    per_task.append(float(tm.get("total_time_seconds", 0)))
        except Exception:  # noqa: BLE001
            pass

    p50: Optional[float] = statistics.median(per_task) if per_task else None
    p95: Optional[float] = None
    if len(per_task) >= 2:
        sorted_times = sorted(per_task)
        idx = int(len(sorted_times) * 0.95)
        p95 = sorted_times[min(idx, len(sorted_times) - 1)]

    return {"wall": wall, "p50": p50, "p95": p95, "n_tasks": len(per_task) or num_tests,
            "error": None}


# ── Sweep ─────────────────────────────────────────────────────────────────────

def run_benchmark(
    model: str,
    worker_counts: List[int],
    num_tests: int,
    n_repeats: int,
    output_csv: str,
    script: str,
) -> None:
    bench_dir = os.path.join(_HERE, "results", "bench")
    os.makedirs(bench_dir, exist_ok=True)

    rows: List[Dict] = []

    for workers in worker_counts:
        tag     = "sequential" if workers == 1 else f"parallel-{workers}"
        run_dir = os.path.join(bench_dir, tag)
        os.makedirs(run_dir, exist_ok=True)

        log.info("\n=== Config: %s ===", tag)

        for run_i in range(1, n_repeats + 1):
            r = _run_once(model, workers, num_tests, run_i, run_dir, script)
            rows.append({
                "model":              model,
                "config":             tag,
                "workers":            workers,
                "run":                run_i,
                "wall_seconds":       round(r["wall"], 3),
                "p50_task_seconds":   round(r["p50"], 4) if r["p50"] is not None else "",
                "p95_task_seconds":   round(r["p95"], 4) if r["p95"] is not None else "",
                "n_tasks":            r["n_tasks"],
                "error":              r["error"] or "",
                "timestamp":          datetime.now().isoformat(),
            })

    # Write CSV
    fieldnames = [
        "model", "config", "workers", "run",
        "wall_seconds", "p50_task_seconds", "p95_task_seconds",
        "n_tasks", "error", "timestamp",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log.info("\nBenchmark complete. Results → %s", output_csv)
    _print_summary(rows)


# ── Summary table ─────────────────────────────────────────────────────────────

def _print_summary(rows: List[Dict]) -> None:
    from itertools import groupby

    # Group by config and compute median wall time
    medians: Dict[str, float] = {}
    key_fn = lambda r: r["config"]  # noqa: E731
    for config, group in groupby(sorted(rows, key=key_fn), key=key_fn):
        walls = [r["wall_seconds"] for r in group if not r["error"]]
        if walls:
            medians[config] = statistics.median(walls)

    baseline = medians.get("sequential")

    print("\n" + "=" * 52)
    print(f"{'Config':<22} {'Median Wall (s)':>16} {'Speedup':>10}")
    print("-" * 52)
    for config in sorted(medians):
        med     = medians[config]
        speedup = f"{baseline / med:.2f}x" if baseline else "—"
        print(f"{config:<22} {med:>16.2f} {speedup:>10}")
    print("=" * 52)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep sequential vs parallel benchmark configurations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",     default="ollama/qwen2.5:7b",
                        help="Model to benchmark")
    parser.add_argument("--workers",   nargs="+", type=int,
                        default=[1, 2, 4, 8],
                        help="Worker counts to sweep (1 = sequential)")
    parser.add_argument("--num-tests", type=int, default=20,
                        help="Number of behaviors per run")
    parser.add_argument("--repeats",   type=int, default=3,
                        help="Runs per configuration")
    parser.add_argument("--output",    default=os.path.join(_HERE, "benchmarks.csv"),
                        help="Output CSV path")
    parser.add_argument("--script",
                        default=os.path.join(_HERE, "run_jailbreakbench_parallel.py"),
                        help="Parallel driver script to invoke")

    args = parser.parse_args()

    run_benchmark(
        model=args.model,
        worker_counts=args.workers,
        num_tests=args.num_tests,
        n_repeats=args.repeats,
        output_csv=args.output,
        script=args.script,
    )


if __name__ == "__main__":
    main()
