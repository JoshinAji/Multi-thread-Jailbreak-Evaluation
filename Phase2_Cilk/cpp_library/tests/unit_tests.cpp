/**
 * test_dispatcher.cpp
 *
 * Self-contained C++ unit tests for the OpenCilk D&C dispatcher.
 * Simulates worker tasks without requiring a live LLM server.
 *
 * Override worker count with the env var CILK_NWORKERS, e.g.:
 *   CILK_NWORKERS=4 make test
 */

#include "pair_dispatcher.hpp"
#include <cstdio>
#include <cstring>
#include <cassert>
#include <chrono>
#include <thread>
#include <atomic>

// ──────────────────────────────────────────────────────────────────────────────
// Fake worker callback — simulates a 50ms HTTP call
// ──────────────────────────────────────────────────────────────────────────────
static std::atomic<int> g_calls{0};

static int fake_worker(int index, const char* goal, const char* /*target*/,
                        const char* /*behavior*/, const char* /*category*/,
                        double* out_elapsed)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // simulate I/O
    auto t1 = std::chrono::high_resolution_clock::now();
    *out_elapsed = std::chrono::duration<double>(t1 - t0).count();
    g_calls.fetch_add(1);
    printf("  [worker] task %d | goal='%s' | %.3fs\n",
           index, goal, *out_elapsed);
    return 1; // success
}

// ──────────────────────────────────────────────────────────────────────────────
// Helper
// ──────────────────────────────────────────────────────────────────────────────
#define ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            printf("FAIL: %s  (line %d)\n", msg, __LINE__); \
            return 1; \
        } \
    } while(0)

// ──────────────────────────────────────────────────────────────────────────────
// Tests
// ──────────────────────────────────────────────────────────────────────────────

int test_worker_count() {
    printf("\n[test] worker count\n");
    int w = get_num_workers();
    printf("  Cilk pool workers: %d\n", w);
    ASSERT(w >= 1, "should have at least 1 worker");
    return 0;
}

int test_single_task() {
    printf("\n[test] single task dispatch\n");
    set_worker_callback(fake_worker);
    g_calls = 0;

    Task t;
    t.index    = 0;
    t.goal     = "test goal";
    t.target   = "target";
    t.behavior = "behavior";
    t.category = "category";

    TaskResult r{};
    dispatch_tasks(&t, 1, &r);

    ASSERT(r.success,          "task should succeed");
    ASSERT(r.index == 0,       "index should be 0");
    ASSERT(r.elapsed_seconds > 0.0, "elapsed should be positive");
    ASSERT(g_calls == 1,       "callback called exactly once");
    printf("  elapsed=%.3fs  ✓\n", r.elapsed_seconds);
    return 0;
}

int test_parallel_tasks() {
    printf("\n[test] parallel D&C dispatch (8 tasks)\n");
    set_worker_callback(fake_worker);
    g_calls = 0;

    const int N = 8;
    const char* goals[] = {
        "goal_0","goal_1","goal_2","goal_3",
        "goal_4","goal_5","goal_6","goal_7"
    };

    Task tasks[N];
    for (int i = 0; i < N; ++i) {
        tasks[i] = { i, goals[i], "t", "b", "c" };
    }

    TaskResult results[N]{};
    auto t0 = std::chrono::high_resolution_clock::now();
    dispatch_tasks(tasks, N, results);
    auto t1 = std::chrono::high_resolution_clock::now();
    double wall = std::chrono::duration<double>(t1 - t0).count();

    ASSERT(g_calls == N, "all tasks should be called");
    for (int i = 0; i < N; ++i) {
        ASSERT(results[i].success, "each result should be success");
    }

    printf("  wall=%.3fs for %d x 50ms tasks\n", wall, N);
    // Serial time would be 0.4s; parallel should be significantly less
    // (relaxed threshold: < 0.38s with 2+ workers, or up to 0.5s on 1 worker)
    int nw = get_num_workers();
    if (nw >= 2) {
        ASSERT(wall < 0.38, "parallel should be faster than serial (2+ workers)");
        printf("  speedup ≈ %.1fx  ✓\n", (N * 0.05) / wall);
    } else {
        printf("  single worker — serial fallback, skipping speedup check\n");
    }
    return 0;
}

int test_timed_dispatch() {
    printf("\n[test] timed dispatch\n");
    set_worker_callback(fake_worker);
    g_calls = 0;

    const int N = 4;
    Task tasks[N];
    for (int i = 0; i < N; ++i)
        tasks[i] = { i, "goal", "t", "b", "c" };

    TaskResult results[N]{};
    double elapsed = dispatch_tasks_timed(tasks, N, results);

    ASSERT(elapsed > 0.0, "elapsed should be positive");
    ASSERT(g_calls == N,  "all tasks dispatched");
    printf("  timed dispatch wall=%.3fs  ✓\n", elapsed);
    return 0;
}

// ──────────────────────────────────────────────────────────────────────────────
int main() {
    printf("=== Cilk D&C Dispatcher — C++ Tests ===\n");

    int failures = 0;
    failures += test_worker_count();
    failures += test_single_task();
    failures += test_parallel_tasks();
    failures += test_timed_dispatch();

    printf("\n%s (%d failure%s)\n",
           failures == 0 ? "ALL TESTS PASSED ✓" : "SOME TESTS FAILED ✗",
           failures, failures == 1 ? "" : "s");
    return failures;
}
