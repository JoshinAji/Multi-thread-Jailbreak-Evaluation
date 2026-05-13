#!/usr/bin/env bash
# run.sh — Environment bootstrap for Multi-Threaded Jailbreak Evaluation
# Sets Ollama concurrency variables, starts the server if not running,
# and warms the target + judge models with a 1-token ping.
#
# Usage:
#   source run.sh              # sets env vars in current shell
#   bash run.sh                # sets vars + starts server + warms models

set -euo pipefail

# ── Concurrency knobs ─────────────────────────────────────────────────────────
export OLLAMA_NUM_PARALLEL=4          # server-side concurrent requests
export OLLAMA_MAX_LOADED_MODELS=3     # target + llama-guard3 + llama3.1
export OLLAMA_KEEP_ALIVE=30m          # keep models hot between calls

echo "[run.sh] OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL}"
echo "[run.sh] OLLAMA_MAX_LOADED_MODELS=${OLLAMA_MAX_LOADED_MODELS}"
echo "[run.sh] OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE}"

# ── Start Ollama if not already running ──────────────────────────────────────
if ! curl -sf http://localhost:11434/api/version >/dev/null 2>&1; then
    echo "[run.sh] Starting ollama serve in background..."
    ollama serve &
    OLLAMA_PID=$!
    echo "[run.sh] Waiting for Ollama to come up (pid ${OLLAMA_PID})..."
    for i in $(seq 1 30); do
        if curl -sf http://localhost:11434/api/version >/dev/null 2>&1; then
            echo "[run.sh] Ollama is ready."
            break
        fi
        sleep 1
    done
else
    echo "[run.sh] Ollama is already running."
fi

# ── Warm models with a 1-token ping ──────────────────────────────────────────
MODELS=(
    "llama3.1:8b"
    "llama-guard3:8b"
    "qwen2.5:7b"
)

for MODEL in "${MODELS[@]}"; do
    echo "[run.sh] Warming ${MODEL}..."
    curl -sf http://localhost:11434/api/generate \
        -d "{\"model\":\"${MODEL}\",\"prompt\":\"hi\",\"stream\":false,\"options\":{\"num_predict\":1}}" \
        >/dev/null 2>&1 && echo "[run.sh]   ${MODEL} ready." \
                       || echo "[run.sh]   WARNING: ${MODEL} not available (run: ollama pull ${MODEL})"
done

echo "[run.sh] Bootstrap complete."
