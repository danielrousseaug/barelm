// Fork-join thread pool for very short parallel regions.
//
// Generating one token runs a few hundred parallel regions of a few microseconds
// each, so waking threads through the kernel every time would cost more than the
// work. Workers spin briefly for the next job and only then go to sleep.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

class ThreadPool {
  public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return int(workers_.size()) + 1; }

    // Runs fn(i) for every i in [0, n). The caller takes part, and items are handed
    // out dynamically so a thread that gets descheduled does not stall the others.
    template <class F>
    void parallel_for(int n, F&& fn) {
        if (n <= 1 || workers_.empty()) {
            for (int i = 0; i < n; i++) fn(i);
            return;
        }
        run(n, [](void* ctx, int i) { (*static_cast<std::remove_reference_t<F>*>(ctx))(i); }, &fn);
    }

  private:
    using Task = void (*)(void*, int);
    void run(int n, Task task, void* ctx);
    void drain();
    void worker();

    Task task_ = nullptr;
    void* ctx_ = nullptr;
    int count_ = 0;
    // Separate cache lines: these are written by different threads.
    alignas(128) std::atomic<uint32_t> generation_{0};
    alignas(128) std::atomic<int> next_{0};
    alignas(128) std::atomic<int> running_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;
};
