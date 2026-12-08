// Measures how fast the CPU can read memory, which caps generation speed: every
// new token has to read all of the weights once.
#include <arm_neon.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "threadpool.h"

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 4;
    const size_t bytes = size_t(1) << 30, chunk = 1 << 20;
    std::vector<uint8_t> data(bytes, 1);
    ThreadPool pool(threads);
    double best = 0;
    for (int run = 0; run < 10; run++) {
        const auto start = std::chrono::steady_clock::now();
        pool.parallel_for(int(bytes / chunk), [&](int i) {
            const uint8_t* p = data.data() + i * chunk;
            uint8x16_t acc[4] = {};
            for (size_t j = 0; j < chunk; j += 64)
                for (int k = 0; k < 4; k++) acc[k] = veorq_u8(acc[k], vld1q_u8(p + j + 16 * k));
            const uint8x16_t all = veorq_u8(veorq_u8(acc[0], acc[1]), veorq_u8(acc[2], acc[3]));
            __asm__ volatile("" : : "w"(all));  // keep the reads
        });
        const std::chrono::duration<double> t = std::chrono::steady_clock::now() - start;
        best = std::max(best, bytes / t.count() / 1e9);
    }
    std::printf("%d threads: %.0f GB/s\n", threads, best);
}
