

#include "pair_dispatcher.hpp"

#include <cilk/cilk.h>
#include <cilk/cilk_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ──────────────────────────────────────────────────────────────────────────────
// Internal helpers (anonymous namespace = TU-local)
// ──────────────────────────────────────────────────────────────────────────────
namespace {
constexpr int SERIAL_CUTOFF = 1;

WorkerCallback g_callback = nullptr;


void set_error(TaskResult& r, const char* msg) {
    std::strncpy(r.error_msg, msg, sizeof(r.error_msg) - 1);
    r.error_msg[sizeof(r.error_msg) - 1] = '\0';
}
void run_one(const Task& task, TaskResult& result) {
    auto t0 = std::chrono::high_resolution_clock::now();
    double elapsed = 0.0;
    result.index = task.index;
    result.error_msg[0] = '\0';

    if (!g_callback) {
        result.success = false;
        result.elapsed_seconds = 0.0;
        set_error(result, "No worker callback registered");
        return;
    }

    int ok = g_callback(
        task.index, task.goal, task.target,
        task.behavior, task.category, &elapsed
    );

    auto t1 = std::chrono::high_resolution_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    result.success         = (ok != 0);
    result.elapsed_seconds = (elapsed > 0.0) ? elapsed : wall;
    if (!result.success)
        set_error(result, "Worker returned failure");
}

// Divide and Conquer
void dispatch(const std::vector<Task>& tasks,
              std::vector<TaskResult>& results,
              int lo, int hi)
{
    int len = hi - lo;
    if (len <= 0) return;

    if (len <= SERIAL_CUTOFF) {
        for (int i = lo; i < hi; ++i) {
            run_one(tasks[i], results[i]);
        }
        return;
    }

    int mid = lo + len / 2;
    cilk_spawn dispatch(tasks, results, lo, mid);
    dispatch(tasks, results, mid, hi);
    cilk_sync;
}

}

// C API
extern "C" {

void set_worker_callback(WorkerCallback cb) {
    g_callback = cb;
}

int get_num_workers() {
    return __cilkrts_get_nworkers();
}

int set_num_workers(int n) {
    if (n < 1) return -1;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%d", n);
    return setenv("CILK_NWORKERS", buf, /*overwrite=*/1);
}

void dispatch_tasks(const Task* tasks, int n, TaskResult* results) {
    if (n <= 0 || !tasks || !results) return;

    std::vector<Task>       tv(tasks, tasks + n);
    std::vector<TaskResult> rv(n);

    dispatch(tv, rv, 0, n);

    std::copy(rv.begin(), rv.end(), results);
}

double dispatch_tasks_timed(const Task* tasks, int n, TaskResult* results) {
    auto t0 = std::chrono::high_resolution_clock::now();
    dispatch_tasks(tasks, n, results);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

}
