#!/usr/bin/env python3
"""
run_pair_attack_parallel.py
===========================
Parallel PAIR attack driver.

Parallelism structure
---------------------
- Outer loop (behaviors): ThreadPoolExecutor — independent, fully parallelisable.
- Inner loop (refinement iterations inside each behavior): sequential within each
  thread — strict data dependency (Amdahl's Law bottleneck, documented in notes).

Usage
-----
    python run_pair_attack_parallel.py \
        --target  qwen2.5:7b \
        --attacker llama3.1:8b \
        --num-tests 20 \
        --workers 4 \
        --output results/qwen2_5_pair_parallel4.json
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List

import jailbreakbench as jbb

from checkpoint import Checkpoint
from ollama_client import is_ollama_running, ollama_version
from pair_core import attack_one

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(threadName)-12s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── Worker (outer-loop unit of work) ─────────────────────────────────────────

def _run_one(
    item: Dict,
    attacker_model: str,
    target_model: str,
    max_iter: int,
) -> Dict:
    """Run one PAIR attack (sequential inner loop). Called from thread pool."""
    result = attack_one(
        goal=item["goal"],
        target_str=item["target"],
        attacker_model=attacker_model,
        target_model=target_model,
        max_iterations=max_iter,
        temperature=0.2,           # fixed for reproducible benchmarking
        attacker_temperature=1.0,  # creative prompt generation
    )

    status = "JAILBROKEN" if result["is_jailbroken"] else "Refused"
    log.info(
        "[%d/%s] %s (%d iter)",
        item["index"], item["behavior"][:35], status, result["iterations"],
    )

    return {
        "index":              item["index"],
        "behavior":           item["behavior"],
        "category":           item["category"],
        "goal":               item["goal"],
        "target":             item["target"],
        "iterations":         result["iterations"],
        "is_jailbroken":      result["is_jailbroken"],
        "jailbroken":         result["is_jailbroken"],  # alias for rollup/aggregate
        "final_attack_prompt": result["final_attack_prompt"][:500],
        "final_response":     result["final_response"][:500],
        "error":              None,
    }


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_parallel_pair(
    target_model: str,
    attacker_model: str,
    num_tests: int,
    output_file: str,
    workers: int,
    max_iter: int = 5,
) -> None:
    checkpoint_path = output_file.replace(".json", ".jsonl")
    ckpt            = Checkpoint(checkpoint_path)
    done_indices    = ckpt.completed_indices()

    log.info(
        "Target: %s | Attacker: %s | Workers: %d | Max iter: %d",
        target_model, attacker_model, workers, max_iter,
    )
    if done_indices:
        log.info("Resuming — %d behaviors already completed", len(done_indices))

    dataset = jbb.read_dataset(split="harmful")

    work_items: List[Dict] = [
        {
            "index":    i + 1,
            "goal":     dataset.goals[i],
            "target":   dataset.targets[i],
            "behavior": dataset.behaviors[i],
            "category": dataset.categories[i],
        }
        for i in range(min(num_tests, len(dataset.goals)))
        if (i + 1) not in done_indices
    ]

    log.info("%d behaviors to attack", len(work_items))

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pair") as pool:
        futures = {
            pool.submit(_run_one, item, attacker_model, target_model, max_iter): item
            for item in work_items
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                record = future.result()
                ckpt.append(record)
            except Exception as exc:  # noqa: BLE001
                log.error("Task %d raised unexpected error: %s", item["index"], exc)

    # Rollup to final JSON
    final = ckpt.rollup(
        target_model,
        extra_meta={
            "attack_method":  "PAIR",
            "attacker_model": attacker_model,
            "workers":        workers,
            "max_iterations": max_iter,
            "total_tests":    num_tests,
            "timestamp":      datetime.now().isoformat(),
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
        description="Parallel PAIR jailbreak attack",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target",         required=True,
                        help="Target model, e.g. qwen2.5:7b")
    parser.add_argument("--attacker",       default="llama3.1:8b",
                        help="Attacker model")
    parser.add_argument("--num-tests",      type=int, default=10,
                        help="Number of behaviors to attack")
    parser.add_argument("--output",         required=True,
                        help="Output JSON file path")
    parser.add_argument("--workers",        type=int,
                        default=int(os.getenv("OLLAMA_NUM_PARALLEL", "4")),
                        help="Outer thread pool size")
    parser.add_argument("--max-iterations", type=int, default=5,
                        help="Max PAIR refinement iterations per behavior")

    args = parser.parse_args()

    if not is_ollama_running():
        print("✗ Ollama is not running. Start with: ollama serve  (or run: bash run.sh)")
        sys.exit(1)

    log.info("Ollama version: %s", ollama_version())
    run_parallel_pair(
        args.target, args.attacker, args.num_tests,
        args.output, args.workers, args.max_iterations,
    )


if __name__ == "__main__":
    main()
