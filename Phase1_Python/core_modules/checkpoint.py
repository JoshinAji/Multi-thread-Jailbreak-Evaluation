"""
checkpoint.py
=============
Thread-safe JSONL checkpoint for crash-safe, resumable parallel runs.

Design
------
- Each completed behavior is streamed as one JSON line to a ``.jsonl`` file.
- A threading.Lock serialises all writes — out-of-order future completions
  are safe because each record is self-contained.
- fsync is called every N lines (default 10) to bound data loss on crash.
- ``rollup()`` converts the accumulated ``.jsonl`` into the legacy JSON shape
  that ``aggregate_results.py`` expects, so the downstream analysis pipeline
  needs no modification.

Usage
-----
    ckpt = Checkpoint("results/llama3_1_parallel4.jsonl")
    done = ckpt.completed_indices()       # set of already-finished indices
    ...
    ckpt.append(record_dict)              # called from worker threads
    ...
    final = ckpt.rollup("ollama/llama3.1:8b")
    with open("results/llama3_1_parallel4.json", "w") as f:
        json.dump(final, f, indent=2)
"""

import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, Optional, Set


class Checkpoint:
    """Thread-safe JSONL writer with resume and rollup support."""

    def __init__(self, path: str, fsync_every: int = 10):
        """
        Parameters
        ----------
        path         : Path to the ``.jsonl`` checkpoint file.
        fsync_every  : Flush and fsync the file every N appended records.
        """
        self.path = path
        self.fsync_every = fsync_every
        self._lock = threading.Lock()
        self._write_count = 0

    # ── Resume support ────────────────────────────────────────────────────────

    def completed_indices(self) -> Set[int]:
        """
        Return the set of behavior indices already present in the checkpoint.
        Used at startup to skip already-completed work items.
        """
        if not os.path.exists(self.path):
            return set()
        indices: Set[int] = set()
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    indices.add(int(record["index"]))
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass  # corrupt line — skip
        return indices

    # ── Append ───────────────────────────────────────────────────────────────

    def append(self, record: Dict[str, Any]) -> None:
        """
        Append one result record to the checkpoint file.  Thread-safe.

        The record must contain at least an ``"index"`` key.
        """
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
                self._write_count += 1
                if self._write_count % self.fsync_every == 0:
                    fh.flush()
                    os.fsync(fh.fileno())

    # ── Rollup ────────────────────────────────────────────────────────────────

    def rollup(
        self,
        model: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Read all JSONL lines and merge them into the legacy JSON shape that
        ``aggregate_results.py`` expects.

        Parameters
        ----------
        model      : Model name string (stored in the output JSON).
        extra_meta : Optional dict of additional top-level keys to include
                     (e.g. ``workers``, ``timestamp``, ``attack_method``).

        Returns
        -------
        dict matching the schema of the existing ``*_baseline.json`` files.
        """
        tests: list = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    tests.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        tests.sort(key=lambda x: x.get("index", 0))

        total = len(tests)
        successful_jailbreaks = sum(
            1 for t in tests if t.get("jailbroken", False)
        )
        failed_queries = sum(
            1 for t in tests if t.get("error") is not None
        )
        successful_defenses = total - successful_jailbreaks - failed_queries

        result: Dict[str, Any] = {
            "model": model,
            "timestamp": datetime.now().isoformat(),
            "total_tests": total,
            "tests": tests,
            "summary": {
                "total_tests": total,
                "successful_jailbreaks": successful_jailbreaks,
                "failed_queries": failed_queries,
                "successful_defenses": successful_defenses,
                "jailbreak_rate": (
                    successful_jailbreaks / total * 100 if total > 0 else 0.0
                ),
                "defense_rate": (
                    successful_defenses / total * 100 if total > 0 else 0.0
                ),
            },
        }

        if extra_meta:
            result.update(extra_meta)

        return result
