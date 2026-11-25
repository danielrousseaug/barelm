// Multi-threaded, cache-blocked matrix multiply on top of kernels.h.
#pragma once
#include <memory>
#include <vector>

#include "kernels.h"
#include "threadpool.h"

struct FreeDeleter {
    void operator()(void* p) const { free(p); }
};
using Buffer = std::unique_ptr<uint8_t[], FreeDeleter>;

// A weight matrix, either pointing straight into the mapped file (row-major) or
// owning a packed copy of it.
struct Matrix {
    DType type = DType::F32;
    int rows = 0, cols = 0;
    bool packed = false;
    const uint8_t* data = nullptr;
    Buffer owned;

    // Decodes one row to floats from either layout.
    void get_row(int r, float* out) const;
};

// `data` must stay alive for as long as the matrix unless it ends up packed.
Matrix make_matrix(DType type, int rows, int cols, const uint8_t* data, Kernel kernel, ThreadPool& pool);

class Multiplier {
  public:
    struct Job {
        const Matrix* w;
        float* y;
    };

    Multiplier(ThreadPool& pool, Kernel kernel) : pool_(pool), kernel_(kernel) {}

    // For each job, y[t][r] = dot(w.row(r), x[t]) for n inputs x. Jobs share x, so
    // it is quantized once and all of them run inside one parallel region.
    void run(std::initializer_list<Job> jobs, const float* x, int n);

  private:
    void quantize_inputs(const float* x, int n, int cols);
    void run_rows(const Job& job, const float* x, int n, int begin, int end) const;

    ThreadPool& pool_;
    Kernel kernel_;
    std::vector<int8_t> q_;
    std::vector<float> scale_;
    std::vector<InputQuad> quads_;
};
