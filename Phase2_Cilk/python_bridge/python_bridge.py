"""
cilk_dispatcher.py
==================
Python interface to the Cilk divide-and-conquer parallel dispatcher
(libcilk_dispatcher.so) via ctypes.

Usage
-----
>>> from cilk_dispatcher import CilkDispatcher
>>> dispatcher = CilkDispatcher()          # auto-locates the .so
>>> results = dispatcher.run(tasks)        # tasks = list of dicts

Each task dict must contain:
    index    : int
    goal     : str
    target   : str
    behavior : str
    category : str

Each result dict contains:
    index            : int
    success          : bool
    elapsed_seconds  : float
    error_msg        : str   (empty on success)

Drop-in replacement for ThreadPoolExecutor in Parallelization.ipynb.
"""

import ctypes
import ctypes.util
import os
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Any, Callable, Optional

# ─────────────────────────────────────────────────────────────────────────────
# C struct mirrors
# ─────────────────────────────────────────────────────────────────────────────

class _CTask(ctypes.Structure):
    """Mirrors Task in pair_dispatcher.hpp"""
    _fields_ = [
        ("index",    ctypes.c_int),
        ("goal",     ctypes.c_char_p),
        ("target",   ctypes.c_char_p),
        ("behavior", ctypes.c_char_p),
        ("category", ctypes.c_char_p),
    ]


class _CTaskResult(ctypes.Structure):
    """Mirrors TaskResult in pair_dispatcher.hpp"""
    _fields_ = [
        ("index",           ctypes.c_int),
        ("success",         ctypes.c_bool),
        ("elapsed_seconds", ctypes.c_double),
        ("error_msg",       ctypes.c_char * 256),
    ]


# Worker callback prototype: (int, char*, char*, char*, char*, double*) -> int
_WorkerCallbackType = ctypes.CFUNCTYPE(
    ctypes.c_int,        # return: 1=success, 0=failure
    ctypes.c_int,        # index
    ctypes.c_char_p,     # goal
    ctypes.c_char_p,     # target
    ctypes.c_char_p,     # behavior
    ctypes.c_char_p,     # category
    ctypes.POINTER(ctypes.c_double),  # out_elapsed
)


# ─────────────────────────────────────────────────────────────────────────────
# Library loader
# ─────────────────────────────────────────────────────────────────────────────

def _find_library(hint_dir: Optional[str] = None) -> str:
    """Locate libcilk_dispatcher.so. Checks hint_dir, script dir, then LD path."""
    candidates = []
    if hint_dir:
        candidates.append(os.path.join(hint_dir, "libcilk_dispatcher.so"))

    # Same directory as this script
    here = Path(__file__).parent
    candidates.append(str(here / "libcilk_dispatcher.so"))
    candidates.append(str(here / "build" / "libcilk_dispatcher.so"))

    for p in candidates:
        if os.path.isfile(p):
            return p

    # Fall back to ctypes.util
    found = ctypes.util.find_library("cilk_dispatcher")
    if found:
        return found

    raise FileNotFoundError(
        "libcilk_dispatcher.so not found. "
        "Run 'make' in the cilk_parallel directory first.\n"
        f"Searched: {candidates}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main dispatcher class
# ─────────────────────────────────────────────────────────────────────────────

class CilkDispatcher:
    """
    Cilk divide-and-conquer parallel task dispatcher.

    Wraps libcilk_dispatcher.so and provides a Python-friendly interface.

    Parameters
    ----------
    lib_path : str, optional
        Explicit path to libcilk_dispatcher.so.
    worker_fn : callable, optional
        Python worker function called for each task.
        Signature: worker_fn(index, goal, target, behavior, category) -> float
        Should return elapsed seconds (or raise on failure).
        If None, you must call set_worker(fn) before dispatch().
    verbose : bool
        Print progress messages. Default True.
    """

    def __init__(
        self,
        lib_path: Optional[str] = None,
        worker_fn: Optional[Callable] = None,
        verbose: bool = True,
    ):
        path = lib_path or _find_library()
        self._lib = ctypes.CDLL(path)
        self._verbose = verbose
        self._lock = threading.Lock()
        self._results_accumulator: List[Dict] = []

        # Bind C functions
        self._lib.set_worker_callback.argtypes = [_WorkerCallbackType]
        self._lib.set_worker_callback.restype  = None

        self._lib.get_num_workers.argtypes = []
        self._lib.get_num_workers.restype  = ctypes.c_int

        self._lib.set_num_workers.argtypes = [ctypes.c_int]
        self._lib.set_num_workers.restype  = ctypes.c_int

        self._lib.dispatch_tasks.argtypes = [
            ctypes.POINTER(_CTask),
            ctypes.c_int,
            ctypes.POINTER(_CTaskResult),
        ]
        self._lib.dispatch_tasks.restype = None

        self._lib.dispatch_tasks_timed.argtypes = [
            ctypes.POINTER(_CTask),
            ctypes.c_int,
            ctypes.POINTER(_CTaskResult),
        ]
        self._lib.dispatch_tasks_timed.restype = ctypes.c_double

        # Keep a reference so GC doesn't collect the callback
        self._cb_ref = None

        if worker_fn is not None:
            self.set_worker(worker_fn)

        nw = self._lib.get_num_workers()
        if verbose:
            print(f"[CilkDispatcher] Loaded {path}")
            print(f"[CilkDispatcher] Hardware concurrency: {nw} workers")

    # ── Worker registration ───────────────────────────────────────────────────

    def set_worker(self, fn: Callable) -> None:
        """
        Register the Python worker function.

        fn(index, goal, target, behavior, category) -> float (elapsed seconds)
        Raise any exception to signal failure.
        """
        def _callback(index, goal_b, target_b, behavior_b, category_b, p_elapsed):
            try:
                goal     = goal_b.decode()     if goal_b     else ""
                target   = target_b.decode()   if target_b   else ""
                behavior = behavior_b.decode() if behavior_b else ""
                category = category_b.decode() if category_b else ""

                t0      = time.perf_counter()
                elapsed = fn(index, goal, target, behavior, category)
                if elapsed is None:
                    elapsed = time.perf_counter() - t0

                p_elapsed[0] = elapsed
                return 1
            except Exception as exc:
                if self._verbose:
                    print(f"  [worker error] task {index}: {exc}", flush=True)
                p_elapsed[0] = 0.0
                return 0

        self._cb_ref = _WorkerCallbackType(_callback)
        self._lib.set_worker_callback(self._cb_ref)

    # ── Dispatch ─────────────────────────────────────────────────────────────

    def run(
        self,
        tasks: List[Dict[str, Any]],
        timed: bool = True,
    ) -> Dict[str, Any]:
        """
        Run all tasks in parallel using the Cilk D&C dispatcher.

        Parameters
        ----------
        tasks : list of dicts with keys: index, goal, target, behavior, category
        timed : if True, returns total wall-clock time

        Returns
        -------
        dict with keys:
            results      : list of result dicts (sorted by index)
            wall_seconds : total elapsed time (if timed=True)
            num_workers  : number of Cilk workers
        """
        if self._cb_ref is None:
            raise RuntimeError("No worker registered. Call set_worker(fn) first.")

        n = len(tasks)
        if n == 0:
            return {"results": [], "wall_seconds": 0.0,
                    "num_workers": self._lib.get_num_workers()}

        # Build C array of Task structs
        # Keep byte strings alive for the duration of the call
        _bytes_store = []
        c_tasks = (_CTask * n)()
        for i, t in enumerate(tasks):
            def _enc(v):
                b = str(v).encode()
                _bytes_store.append(b)
                return b
            c_tasks[i].index    = int(t.get("index", i))
            c_tasks[i].goal     = _enc(t.get("goal", ""))
            c_tasks[i].target   = _enc(t.get("target", ""))
            c_tasks[i].behavior = _enc(t.get("behavior", ""))
            c_tasks[i].category = _enc(t.get("category", ""))

        # Pre-allocate results array
        c_results = (_CTaskResult * n)()

        # Dispatch
        if timed:
            wall = self._lib.dispatch_tasks_timed(c_tasks, n, c_results)
        else:
            self._lib.dispatch_tasks(c_tasks, n, c_results)
            wall = 0.0

        # Convert results back to Python dicts
        py_results = []
        for i in range(n):
            r = c_results[i]
            py_results.append({
                "index":           r.index,
                "success":         r.success,
                "elapsed_seconds": r.elapsed_seconds,
                "error_msg":       r.error_msg.decode(errors="replace").rstrip("\x00"),
            })
        py_results.sort(key=lambda x: x["index"])

        return {
            "results":      py_results,
            "wall_seconds": wall,
            "num_workers":  self._lib.get_num_workers(),
        }

    @property
    def num_workers(self) -> int:
        return self._lib.get_num_workers()

    def set_num_workers(self, n: int) -> int:
        """
        Set the OpenCilk worker count. Must be called BEFORE any dispatch
        (the runtime is initialised lazily on the first cilk_spawn).
        Returns 0 on success, non-zero otherwise.
        """
        return self._lib.set_num_workers(int(n))
