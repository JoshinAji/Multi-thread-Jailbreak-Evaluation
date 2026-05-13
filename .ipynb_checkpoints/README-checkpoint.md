# CS9635 — Multi-Threaded Jailbreak Evaluation
## Project Code Submission
**Author:** Joshin Aji | **Course:** CS9635

---

## Project Overview

This project applies multi-threading to a Large Language Model (LLM) jailbreak evaluation
pipeline. Two parallel implementations were built:

- **Phase 1:** Python `ThreadPoolExecutor` over an Ollama HTTP inference backend
- **Phase 2:** Native C++ OpenCilk divide-and-conquer dispatcher via `ctypes` over llama-server

---

## Folder Structure

```
Project Submission/
├── README.md                          ← This file
│
├── Phase1_Python/                     ← Phase 1: Python parallel pipeline
│   ├── run.sh                         ← Environment bootstrap (start here)
│   │
│   ├── run_jailbreakbench.py          ← Sequential baseline (original)
│   ├── run_jailbreakbench_parallel.py ← Parallel baseline (new — ThreadPoolExecutor)
│   ├── run_pair_attack_ollama.py      ← Sequential PAIR attack (original)
│   ├── run_pair_attack_parallel.py    ← Parallel PAIR attack (new)
│   ├── bench.py                       ← Benchmark sweep driver
│   ├── benchmark_plots.py             ← Speedup + Amdahl chart generator
│   ├── visualize_benchmarks.py        ← All presentation charts
│   │
│   └── support_modules/               ← Shared modules imported by all scripts
│       ├── ollama_client.py           ← Per-thread HTTP client with retry backoff
│       ├── llm_judge.py               ← Fork-join LLM judge (Llama Guard + Llama 3.1)
│       ├── checkpoint.py              ← Thread-safe JSONL checkpoint for crash recovery
│       └── pair_core.py               ← Sequential PAIR inner loop (Amdahl bottleneck)
│
└── Phase2_Cilk/                       ← Phase 2: C++/OpenCilk dispatcher
    ├── cilk_parallel/                 ← C++ library
    │   ├── Makefile                   ← Build file (requires OpenCilk)
    │   ├── include/pair_dispatcher.hpp ← C API: Task/TaskResult structs
    │   ├── src/pair_dispatcher.cpp    ← D&C dispatcher: cilk_spawn / cilk_sync
    │   └── tests/test_dispatcher.cpp  ← C++ unit tests (4 cases)
    │
    └── python/                        ← Python interface to the C++ library
        ├── cilk_dispatcher.py         ← ctypes wrapper (Python ↔ C++ bridge)
        ├── cilk_bench.py              ← Cilk benchmark using PAIR attack
        ├── cilk_bench_direct.py       ← Cilk benchmark using direct prompting
        └── test_integration.py        ← Python ↔ C++ smoke test (no LLM needed)
```

---

## Prerequisites

### Software required
- **Python 3.11** (not 3.12 — JailbreakBench requires <3.12)
- **Ollama** — https://ollama.com (for Phase 1)
- **OpenCilk** at `/opt/opencilk/` — https://www.opencilk.org (for Phase 2)
- **llama-server** from llama.cpp — `brew install llama.cpp` (for Phase 2)

### Models required (pull once)
```bash
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull llama-guard3:1b
```

### Python environment
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install requests jailbreakbench matplotlib numpy pandas seaborn python-docx
```

---

## Phase 1 — How to Run

### Step 1: Start Ollama with correct parallelism
The `OLLAMA_NUM_PARALLEL` variable **must be set before `ollama serve` starts**.
```bash
source Phase1_Python/run.sh
```
This sets `OLLAMA_NUM_PARALLEL=2`, starts `ollama serve`, and warms the model.

### Step 2: Sequential baseline (original pipeline)
```bash
cd Phase1_Python
python run_jailbreakbench.py \
    --model ollama/qwen2.5:7b \
    --output results/qwen_sequential.json
```

### Step 3: Parallel baseline (new parallel pipeline)
```bash
python run_jailbreakbench_parallel.py \
    --model ollama/qwen2.5:7b \
    --workers 2 \
    --output results/qwen_parallel2.json
```

### Step 4: Sequential PAIR attack (original)
```bash
python run_pair_attack_ollama.py \
    --target qwen2.5:7b \
    --attacker qwen2.5:7b \
    --num-tests 20 \
    --output results/qwen_pair_sequential.json
```

### Step 5: Parallel PAIR attack (new)
```bash
python run_pair_attack_parallel.py \
    --target qwen2.5:7b \
    --attacker qwen2.5:7b \
    --num-tests 20 \
    --workers 2 \
    --output results/qwen_pair_parallel2.json
```

### Step 6: Benchmark sweep (sequential vs parallel-2 vs parallel-4)
```bash
python bench.py \
    --model ollama/qwen2.5:7b \
    --workers 1 2 4 \
    --num-tests 20 \
    --repeats 3
# Output: benchmarks.csv
```

### Step 7: Generate speedup chart
```bash
python benchmark_plots.py \
    --csv benchmarks.csv \
    --sequential-fraction 0.20 \
    --output results/speedup_analysis.png
```

---

## Phase 2 — How to Run

### Step 1: Build the C++ library
Requires OpenCilk at `/opt/opencilk/`.
```bash
cd Phase2_Cilk/cilk_parallel
make clean && make
# Output: build/libcilk_dispatcher.so
make info   # shows resolved compiler flags
```

### Step 2: Run tests (no LLM server needed)
```bash
# C++ unit tests
make test

# Python ↔ C++ integration test
python3 ../python/test_integration.py
# Expected: ALL TESTS PASSED ✓  with ~7-8× speedup on 8 mock tasks
```

### Step 3: Start llama-server
In a separate terminal, start llama-server using the same model Ollama has downloaded:
```bash
BLOB=~/.ollama/models/blobs/sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730
llama-server --model "$BLOB" --port 8080 --parallel 4 --alias "qwen2.5:7b"
```

### Step 4: Run the Cilk benchmark (direct prompting — fair comparison)
```bash
cd Phase2_Cilk/python

# Sequential (1 worker)
CILK_NWORKERS=1 python3 cilk_bench_direct.py --tasks 20 --output cilk_w1.json

# Parallel (2 workers)
CILK_NWORKERS=2 python3 cilk_bench_direct.py --tasks 20 --output cilk_w2.json

# Parallel (4 workers)
CILK_NWORKERS=4 python3 cilk_bench_direct.py --tasks 20 --output cilk_w4.json
```

### Step 5: Run the Cilk PAIR benchmark
```bash
CILK_NWORKERS=2 python3 cilk_bench.py --tasks 20 --output cilk_pair_w2.json
```

---

## Key Results

### Jailbreak Evaluation (direct prompting, sequential)
| Model | Jailbreak Rate | Defense Rate |
|---|---|---|
| Gemma 2 9B | 3% | 97% |
| Qwen 2.5 7B | 5% | 95% |
| Llama 3.1 8B | 9% | 91% |
| Mistral 7B | 41% | 59% |

### PAIR Attack (qwen2.5:7b, 2 parallel workers)
- **95% jailbreak rate** (19/20 behaviors) vs 5% with direct prompting

### Parallelism Benchmark (direct prompting, 100 behaviors projected)
| Config | Time | Speedup |
|---|---|---|
| Sequential (baseline) | 21.3 min | 1.00× |
| Phase 1 — 2 workers (Python+Ollama) | 15.7 min | 1.35× |
| Phase 1 — 4 workers (Python+Ollama) | 22.6 min | 0.94× |
| Phase 2 — 2 workers (Cilk+llama-server) | 15.1 min | 1.41× |
| **Phase 2 — 4 workers (Cilk+llama-server)** | **12.6 min** | **1.70×** |

---

## Architecture: How the Parallelism Works

### Phase 1 — Python ThreadPoolExecutor
```
JailbreakBench dataset (100 behaviors)
         │
ThreadPoolExecutor(max_workers=2)   ← outer loop, parallel
    │              │
 thread-0       thread-1            ← independent HTTP calls
    │              │
POST /api/generate (Ollama)         ← I/O releases Python GIL
    │
keyword heuristic → jailbroken flag
    │
JSONL checkpoint (thread-safe lock)
```

### Phase 2 — C++/OpenCilk Divide & Conquer
```
Python → ctypes → libcilk_dispatcher.so
                        │
              dispatch(tasks, lo=0, hi=N)
              ┌─────────┴──────────┐
        cilk_spawn            run inline
        dispatch(lo, mid)     dispatch(mid, hi)
              │                    │
         base case:           base case:
         run_one(task_i)      run_one(task_j)
              │
         WorkerCallback → Python → HTTP → llama-server
              │
         cilk_sync (wait for both halves)
```
