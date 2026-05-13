#!/usr/bin/env python3
"""
test_integration.py
===================
End-to-end integration test: Python → ctypes → Cilk C++ D&C library.
Runs without requiring Ollama or jailbreakbench.

Usage:
    python test_integration.py
"""

import sys
import os
import time

# Add python dir to path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LIB_PATH = os.path.join(HERE, "..", "cilk_parallel", "build", "libcilk_dispatcher.so")

from cilk_dispatcher import CilkDispatcher

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"
failures = 0

def check(cond, msg):
    global failures
    if cond:
        print(f"  {PASS} {msg}")
    else:
        print(f"  {FAIL} {msg}  ← FAILED")
        failures += 1

# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Integration Test: Python ↔ Cilk D&C Library ===\n")

# ── Test 1: Library loads ─────────────────────────────────────────────────────
print("[1] Library loading")
try:
    d = CilkDispatcher(lib_path=LIB_PATH, verbose=False)
    check(True, "CilkDispatcher instantiated")
    check(d.num_workers >= 1, f"num_workers = {d.num_workers}")
except Exception as e:
    check(False, f"CilkDispatcher failed: {e}")
    sys.exit(1)

# ── Test 2: Worker registration ───────────────────────────────────────────────
print("\n[2] Worker registration and single task")
call_log = []

def simple_worker(index, goal, target, behavior, category):
    time.sleep(0.05)   # simulate 50ms I/O
    call_log.append(index)
    return 0.05

d.set_worker(simple_worker)

result = d.run([{
    "index": 0, "goal": "test goal",
    "target": "t", "behavior": "b", "category": "c"
}])
check(len(result["results"]) == 1,         "got 1 result")
check(result["results"][0]["success"],     "task succeeded")
check(result["results"][0]["index"] == 0, "correct index")
check(result["results"][0]["elapsed_seconds"] > 0, "elapsed > 0")
check(0 in call_log,                       "worker was called")

# ── Test 3: Parallel speedup ──────────────────────────────────────────────────
print("\n[3] Parallel D&C dispatch (8 tasks × 50ms)")
call_log.clear()

tasks = [
    {"index": i, "goal": f"goal_{i}", "target": "t",
     "behavior": f"b{i}", "category": "c"}
    for i in range(8)
]

t0 = time.perf_counter()
out = d.run(tasks, timed=True)
wall = out["wall_seconds"]

check(len(out["results"]) == 8,   "8 results returned")
check(len(call_log) == 8,         "worker called 8 times")
check(all(r["success"] for r in out["results"]), "all tasks succeeded")

serial_expected = 8 * 0.05   # 0.4s
print(f"  wall={wall:.3f}s  (serial would be ~{serial_expected:.2f}s)")

if d.num_workers >= 2:
    check(wall < serial_expected * 0.6, f"speedup achieved ({serial_expected/wall:.1f}×)")
else:
    print(f"  (single-core: speedup check skipped)")

# ── Test 4: Result ordering ───────────────────────────────────────────────────
print("\n[4] Result ordering")
indices = [r["index"] for r in out["results"]]
check(indices == sorted(indices), f"results sorted by index: {indices}")

# ── Test 5: Worker error handling ─────────────────────────────────────────────
print("\n[5] Worker error handling")

def failing_worker(index, goal, target, behavior, category):
    if index == 2:
        raise RuntimeError("Simulated failure")
    return 0.01

d2 = CilkDispatcher(lib_path=LIB_PATH, verbose=False)
d2.set_worker(failing_worker)
err_tasks = [{"index": i, "goal": "g", "target": "t",
              "behavior": "b", "category": "c"} for i in range(4)]
err_out = d2.run(err_tasks, timed=True)

successes = [r for r in err_out["results"] if r["success"]]
failures_list = [r for r in err_out["results"] if not r["success"]]
check(len(successes) == 3,   "3 tasks succeeded")
check(len(failures_list) == 1, "1 task failed as expected")
check(failures_list[0]["index"] == 2, "correct task failed (index 2)")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
if failures == 0:
    print(f"{PASS} ALL INTEGRATION TESTS PASSED")
else:
    print(f"{FAIL} {failures} test(s) FAILED")
print(f"{'='*50}\n")
sys.exit(failures)
