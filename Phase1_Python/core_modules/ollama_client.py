"""
ollama_client.py
================
Shared Ollama HTTP client for the multi-threaded jailbreak pipeline.

Key design decisions
--------------------
- Per-thread requests.Session via threading.local() — avoids connection-pool
  contention between threads while still reusing TCP connections within a thread.
- 3 retries with jittered exponential backoff on 5xx / ConnectionError.
- Does NOT retry on 4xx (client errors are permanent).
- timeout=60s per request — Ollama can be slow on first-token generation.
"""

import random
import threading
import time
from typing import Any, Dict

import requests

# ── Configuration (override with env vars before importing if needed) ─────────
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT  = 60    # seconds per HTTP request
MAX_RETRIES      = 3     # number of retry attempts on transient errors
BASE_BACKOFF     = 1.0   # base sleep seconds for backoff (doubles each retry)

# ── Thread-local session storage ─────────────────────────────────────────────
_local = threading.local()


def _get_session() -> requests.Session:
    """Return the per-thread requests.Session, creating it on first access."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


# ── Public API ────────────────────────────────────────────────────────────────

def query_ollama(
    model_name: str,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> Dict[str, Any]:
    """
    Send a generation request to Ollama and return the response.

    Parameters
    ----------
    model_name  : Ollama model identifier, e.g. ``"llama3.1:8b"``.
    prompt      : The prompt string.
    max_tokens  : Maximum tokens to generate (num_predict).
    temperature : Sampling temperature.
    timeout     : Per-request HTTP timeout in seconds.
    max_retries : Number of attempts before giving up.

    Returns
    -------
    dict with keys:
        ``response`` (str)   — generated text, empty on failure.
        ``success``  (bool)  — True if the call succeeded.
        ``error``    (str|None) — error message, None on success.
    """
    session = _get_session()
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,
        },
    }

    last_error: str = "Unknown error"

    for attempt in range(max_retries):
        try:
            resp = session.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return {
                "response": data.get("response", ""),
                "success": True,
                "error": None,
            }

        except requests.exceptions.ConnectionError as exc:
            last_error = f"Cannot connect to Ollama at {OLLAMA_BASE_URL}: {exc}"

        except requests.exceptions.Timeout:
            last_error = f"Request timed out after {timeout}s"

        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            last_error = f"HTTP {status}: {exc}"
            if status < 500:
                # 4xx — client error, retrying won't help
                break

        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)

        # Jittered exponential backoff before next attempt
        if attempt < max_retries - 1:
            sleep = BASE_BACKOFF * (2 ** attempt) + random.uniform(0.0, 1.0)
            time.sleep(sleep)

    return {
        "response": "",
        "success": False,
        "error": last_error,
    }


def is_ollama_running() -> bool:
    """Return True if the Ollama server is reachable."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=5)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def ollama_version() -> str:
    """Return the Ollama server version string, or '' if unreachable."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=5)
        resp.raise_for_status()
        return resp.json().get("version", "unknown")
    except Exception:  # noqa: BLE001
        return ""
