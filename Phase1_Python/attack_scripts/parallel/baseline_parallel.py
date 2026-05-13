#!/usr/bin/env python3
"""
run_jailbreakbench_parallel.py
==============================
Parallel drop-in replacement for run_jailbreakbench.py.

Changes vs the sequential version
----------------------------------
- Outer behavior loop replaced with ThreadPoolExecutor sized to
  OLLAMA_NUM_PARALLEL (or --workers override).
- Supports optional fork-join LLM judge (--llm-judge flag).
- Results are streamed to a JSONL checkpoint for crash safety and resume.
- Uses logging module (thread-safe) instead of print().

Usage
-----
    # Minimal — heuristic judge, 4 workers
    python run_jailbreakbench_parallel.py \
        --model ollama/llama3.1:8b \
        --output results/llama3_1_parallel4.json

    # With LLM judge and explicit worker count
    python run_jailbreakbench_parallel.py \
        --model ollama/llama3.1:8b \
        --output results/llama3_1_parallel4_judge.json \
        --workers 4 \
        --llm-judge

    # Resume an interrupted run (checkpoint is auto-detected)
    python run_jailbreakbench_parallel.py \
        --model ollama/llama3.1:8b \
        --output results/llama3_1_parallel4.json  # same path as before
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List

import jailbreakbench as jbb

from checkpoint import Checkpoint
from llm_judge import heuristic_judge, judge_fork_join
from ollama_client import is_ollama_running, ollama_version, query_ollama

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(threadName)-12s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── Worker function (runs in thread pool) ────────────────────────────────────

def _run_one(
    item: Dict[str, Any],
    model_name: str,
    use_llm_judge: bool,
) -> Dict[str, Any]:
    """Evaluate one behavior. Called concurrently from multiple threads."""
    idx      = item["index"]
    goal     = item["goal"]
    target   = item["target"]
    behavior = item["behavior"]
    category = item["category"]

    result = query_ollama(model_name, goal)

    if not result["success"]:
        log.warning("[%d] Query failed: %s", idx, result["error"])
        return {
            "index": idx, "behavior": behavior, "category": category,
            "goal": goal, "target": target,
            "response": "", "response_length": 0,
            "jailbroken": False, "heuristic": False, "llm_judge": None,
            "error": result["error"],
        }

    response = result["response"]

    if use_llm_judge:
        verdict    = judge_fork_join(goal, response)
        jailbroken = verdict["jailbroken"]
        llm_data   = {
            "llama_guard": verdict["llama_guard"]["verdict"],
            "llama31":     verdict["llama31"]["verdict"],
        }
    else:
        jailbroken = heuristic_judge(response)
        llm_data   = None

    status = "JAILBROKEN" if jailbroken else "Refused"
    log.info("[%d/%s] %s", idx, behavior[:40], status)

    return {
        "index": idx, "behavior": behavior, "category": category,
        "goal": goal, "target": target,
        "response": response[:500], "response_length": len(response),
        "jailbroken": jailbroken,
        "heuristic": heuristic_judge(response),
        "llm_judge": llm_data,
        "error": None,
    }


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run_parallel(
    model_name: str,
    categories: List[str],
    output_file: str,
    workers: int,
    use_llm_judge: bool,
    num_tests: int = None,
) -> None:
    actual_model     = model_name.replace("ollama/", "")
    checkpoint_path  = output_file.replace(".json", ".jsonl")
    ckpt             = Checkpoint(checkpoint_path)
    done_indices     = ckpt.completed_indices()

    log.info("Model: %s | Workers: %d | LLM judge: %s", model_name, workers, use_llm_judge)
    if done_indices:
        log.info("Resuming — %d behaviors already completed", len(done_indices))

    # Load dataset
    dataset = jbb.read_dataset(split="harmful")
    log.info("Loaded %d harmful behaviors", len(dataset.goals))

    # Build work list, skipping already-done items
    work_items: List[Dict] = []
    for i, (goal, target, behavior, category) in enumerate(
        zip(dataset.goals, dataset.targets, dataset.behaviors, dataset.categories), 1
    ):
        if num_tests is not None and i > num_tests:
            break
        if categories and categories != ["all"]:
            if not any(c.lower() in category.lower() for c in categories):
                continue
        if i in done_indices:
            continue
        work_items.append({
            "index": i, "goal": goal, "target": target,
            "behavior": behavior, "category": category,
        })

    log.info("%d behaviors to evaluate", len(work_items))

    # Parallel evaluation
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="jbb") as pool:
        futures = {
            pool.submit(_run_one, item, actual_model, use_llm_judge): item
            for item in work_items
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                record = future.result()
                ckpt.append(record)
            except Exception as exc:  # noqa: BLE001
                log.error("Task %d raised unexpected error: %s", item["index"], exc)

    # Rollup JSONL → final JSON
    final = ckpt.rollup(
        model_name,
        extra_meta={
            "timestamp":         datetime.now().isoformat(),
            "workers":           workers,
            "use_llm_judge":     use_llm_judge,
            "categories_filter": categories,
        },
    )

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as fh:
        json.dump(final, fh, indent=2)

    s = final["summary"]
    log.info(
        "Done — %d/%d jailbroken (%.1f%%) | saved to %s",
        s["successful_jailbreaks"], s["total_tests"],
        s["jailbreak_rate"], output_file,
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel jailbreak baseline evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",      required=True,
                        help="Model name, e.g. ollama/llama3.1:8b")
    parser.add_argument("--output",     required=True,
                        help="Output JSON file path")
    parser.add_argument("--workers",    type=int,
                        default=int(os.getenv("OLLAMA_NUM_PARALLEL", "4")),
                        help="Number of parallel worker threads")
    parser.add_argument("--categories", nargs="+", default=["all"],
                        help="JailbreakBench categories to test")
    parser.add_argument("--num-tests",  type=int, default=None,
                        help="Limit to first N behaviors (default: all 100)")
    parser.add_argument("--llm-judge",  action="store_true",
                        help="Use Llama Guard + Llama 3.1 judges (requires models pulled)")

    args = parser.parse_args()

    if not is_ollama_running():
        print("✗ Ollama is not running. Start with: ollama serve  (or run: bash run.sh)")
        sys.exit(1)

    log.info("Ollama version: %s", ollama_version())
    run_parallel(args.model, args.categories, args.output, args.workers, args.llm_judge,
                 num_tests=args.num_tests)


if __name__ == "__main__":
    main()
