/**
 * pair_dispatcher.hpp — Public interface for the OpenCilk D&C dispatcher.
 *
 * Implementation lives in src/pair_dispatcher.cpp and is built with
 * `clang -fopencilk` into libcilk_dispatcher.so.
 *
 * Python drives this via ctypes (see python/cilk_dispatcher.py).
 */

#pragma once

// ──────────────────────────────────────────────────────────────────────────────
// Task descriptor — passed from Python via the C API
// ──────────────────────────────────────────────────────────────────────────────
struct Task {
    int         index;          // original 0-based index
    const char* goal;           // prompt / goal string (caller-owned)
    const char* target;         // target string
    const char* behavior;       // behavior label
    const char* category;       // category label
};

// ──────────────────────────────────────────────────────────────────────────────
// Result descriptor — written by the dispatcher and read back by Python
// ──────────────────────────────────────────────────────────────────────────────
struct TaskResult {
    int    index;
    bool   success;
    double elapsed_seconds;
    char   error_msg[256];      // always null-terminated
};

// ──────────────────────────────────────────────────────────────────────────────
// Worker callback — Python sets this via set_worker_callback().
// Returns 1 on success, 0 on error. *out_elapsed should be set to seconds.
// ──────────────────────────────────────────────────────────────────────────────
using WorkerCallback = int(*)(int index, const char* goal,
                              const char* target, const char* behavior,
                              const char* category, double* out_elapsed);

// ──────────────────────────────────────────────────────────────────────────────
// C API — callable from Python via ctypes
// ──────────────────────────────────────────────────────────────────────────────
extern "C" {

/** Register the worker callback. Must be called before dispatch_tasks(). */
void set_worker_callback(WorkerCallback cb);

/** Number of OpenCilk workers in the pool. */
int  get_num_workers();

/**
 * Set the number of Cilk workers.
 *
 * Must be called BEFORE the runtime is initialised (i.e. before the first
 * dispatch_tasks call). Returns 0 on success, non-zero otherwise.
 */
int  set_num_workers(int n);

/**
 * Divide-and-conquer parallel dispatch over `n` tasks.
 *
 * Caller owns `tasks` and `results`. The string fields in each Task must
 * remain valid until the call returns.
 */
void dispatch_tasks(const Task* tasks, int n, TaskResult* results);

/** Same as dispatch_tasks but also returns total wall-clock seconds. */
double dispatch_tasks_timed(const Task* tasks, int n, TaskResult* results);

} // extern "C"
