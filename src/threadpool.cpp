#include "threadpool.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace {
constexpr int kSpins = 20000;  // roughly 100 microseconds

inline void pause() { __asm__ __volatile__("isb"); }

// macOS picks between performance and efficiency cores by priority class.
void prefer_performance_cores() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}
}  // namespace

ThreadPool::ThreadPool(int threads) {
    prefer_performance_cores();
    for (int i = 1; i < threads; i++) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true);
    generation_.fetch_add(1);
    generation_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::drain() {
    for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;) task_(ctx_, i);
}

void ThreadPool::run(int n, Task task, void* ctx) {
    task_ = task, ctx_ = ctx, count_ = n;
    next_.store(0, std::memory_order_relaxed);
    running_.store(int(workers_.size()), std::memory_order_relaxed);
    // Publishes everything above to the workers, which acquire generation_.
    generation_.fetch_add(1, std::memory_order_release);
    generation_.notify_all();
    drain();
    // Every worker must check out before the next job may overwrite these fields.
    while (running_.load(std::memory_order_acquire)) pause();
}

void ThreadPool::worker() {
    prefer_performance_cores();
    uint32_t seen = 0;
    for (;;) {
        for (int i = 0; i < kSpins && generation_.load(std::memory_order_acquire) == seen; i++) pause();
        generation_.wait(seen, std::memory_order_acquire);
        // Exactly one step: run() cannot publish a new job until this one checks out.
        seen++;
        if (stop_.load()) return;
        drain();
        running_.fetch_sub(1, std::memory_order_release);
    }
}
