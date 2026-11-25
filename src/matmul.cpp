#include "matmul.h"

#include <algorithm>
#include <new>
#include <stdexcept>

namespace {

bool is_quantized(DType t) { return t == DType::Q8_0 || t == DType::Q4_0; }

// Working-set targets, sized for the 128 KB L1 data cache on Apple performance cores.
constexpr int kL1Bytes = 64 * 1024;  // weights kept in L1 while inputs stream past
constexpr int kF32Cols = 1024;       // F32 column block: 8 rows of it are 32 KB
constexpr int kF32Rows = 32;         // the four panels gemv_packed runs side by side

Buffer allocate(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes)) throw std::bad_alloc();
    return Buffer(static_cast<uint8_t*>(p));
}

template <class Block>
float dot(Kernel k, const Block* w, const int8_t* x, const float* xs, int n) {
    return k == Kernel::Scalar ? dot_scalar(w, x, xs, n) : dot_neon(w, x, xs, n);
}

template <class Panel>
void run_packed(const Matrix& w, const int8_t* q, const float* scale, const InputQuad* quads, int n, int begin,
                int end, float* y) {
    const int blocks = w.cols / kBlock;
    const auto* panels = reinterpret_cast<const Panel*>(w.data) + size_t(begin / kPanelQ) * blocks;
    int t = 0;
    if (kHasI8mm)
        for (; t + 4 <= n; t += 4)
            for (int r = begin; r < end; r += kPanelQ)
                gemm_packed(panels + size_t((r - begin) / kPanelQ) * blocks, quads + size_t(t / 4) * blocks, w.cols,
                            y + size_t(t) * w.rows + r, w.rows);
    for (; t < n; t++)
        gemv_packed(panels, q + size_t(t) * w.cols, scale + size_t(t) * blocks, (end - begin) / kPanelQ, w.cols,
                    y + size_t(t) * w.rows + begin);
}

void run_packed_f32(const Matrix& w, const float* x, int n, int begin, int end, float* y) {
    const auto* data = reinterpret_cast<const float*>(w.data);
    if (n == 1) {
        gemv_packed(data + size_t(begin) * w.cols, x, (end - begin) / kPanelF32, w.cols, y + begin);
        return;
    }
    for (int t = 0; t < n; t++) std::fill(y + size_t(t) * w.rows + begin, y + size_t(t) * w.rows + end, 0.0f);
    // Classic blocked multiply: a slab of one panel stays in L1 while every group of
    // eight inputs is run against it.
    for (int c = 0; c < w.cols; c += kF32Cols) {
        const int nc = std::min(kF32Cols, w.cols - c);
        for (int r = begin; r < end; r += kPanelF32) {
            const float* slab = data + size_t(r) * w.cols + size_t(c) * kPanelF32;
            for (int t = 0; t < n; t += 8)
                gemm_packed(slab, x + size_t(t) * w.cols + c, w.cols, std::min(8, n - t), nc,
                            y + size_t(t) * w.rows + r, w.rows);
        }
    }
}

}  // namespace

void Matrix::get_row(int r, float* out) const {
    if (!packed) {
        dequantize_row(type, data + r * row_bytes(type, cols), out, cols);
    } else if (type == DType::F32) {
        const float* p = reinterpret_cast<const float*>(data) + size_t(r / kPanelF32) * kPanelF32 * cols;
        for (int c = 0; c < cols; c++) out[c] = p[c * kPanelF32 + r % kPanelF32];
    } else {
        const int k = r % kPanelQ;
        const size_t first = size_t(r / kPanelQ) * (cols / kBlock);
        for (int c = 0; c < cols; c++) {
            const int j = c % kBlock;
            if (type == DType::Q8_0) {
                const PanelQ8& p = reinterpret_cast<const PanelQ8*>(data)[first + c / kBlock];
                out[c] = float(p.scale[k]) * p.q[j / 8 * 32 + 8 * k + j % 8];
            } else {
                const PanelQ4& p = reinterpret_cast<const PanelQ4*>(data)[first + c / kBlock];
                const int byte = p.q[j % 16 / 8 * 32 + 8 * k + j % 8] ^ 0x88;
                out[c] = float(p.scale[k]) * ((j < 16 ? byte & 15 : byte >> 4) - 8);
            }
        }
    }
}

Matrix make_matrix(DType type, int rows, int cols, const uint8_t* data, Kernel kernel, ThreadPool& pool) {
    Matrix m;
    m.type = type, m.rows = rows, m.cols = cols, m.data = data;
    const size_t stride = row_bytes(type, cols);

    if (type == DType::F16) {  // no F16 kernels: widen once at load time
        m.type = DType::F32;
        m.owned = allocate(size_t(rows) * cols * 4);
        auto* out = reinterpret_cast<float*>(m.owned.get());
        pool.parallel_for(rows, [&](int r) { dequantize_row(type, data + r * stride, out + size_t(r) * cols, cols); });
        m.data = m.owned.get();
        if (kernel != Kernel::Packed) return m;
        Matrix p = make_matrix(DType::F32, rows, cols, m.data, kernel, pool);
        return p.packed ? std::move(p) : std::move(m);
    }

    const int panel = is_quantized(type) ? kPanelQ : kPanelF32;
    if (kernel != Kernel::Packed || rows % panel) return m;  // odd shapes stay row-major
    m.owned = allocate(rows * stride);
    pool.parallel_for(rows / panel, [&](int p) {
        const uint8_t* src = data + p * panel * stride;
        uint8_t* dst = m.owned.get() + p * panel * stride;
        if (type == DType::F32) pack(reinterpret_cast<const float*>(src), panel, cols, reinterpret_cast<float*>(dst));
        if (type == DType::Q8_0) pack(reinterpret_cast<const BlockQ8*>(src), panel, cols, reinterpret_cast<PanelQ8*>(dst));
        if (type == DType::Q4_0) pack(reinterpret_cast<const BlockQ4*>(src), panel, cols, reinterpret_cast<PanelQ4*>(dst));
    });
    m.data = m.owned.get();
    m.packed = true;
    return m;
}

void Multiplier::quantize_inputs(const float* x, int n, int cols) {
    const int blocks = cols / kBlock;
    q_.resize(std::max(q_.size(), size_t(n) * cols));
    scale_.resize(std::max(scale_.size(), size_t(n) * blocks));
    quads_.resize(std::max(quads_.size(), size_t(n / 4) * blocks));
    pool_.parallel_for((n + 3) / 4, [&](int g) {
        for (int t = 4 * g; t < std::min(n, 4 * g + 4); t++) {
            auto* quantize = kernel_ == Kernel::Scalar ? quantize_input_scalar : quantize_input_neon;
            quantize(x + size_t(t) * cols, cols, &q_[size_t(t) * cols], &scale_[size_t(t) * blocks]);
        }
        if (kernel_ == Kernel::Packed && kHasI8mm && 4 * g + 4 <= n)
            interleave_inputs(&q_[size_t(4 * g) * cols], &scale_[size_t(4 * g) * blocks], cols,
                              &quads_[size_t(g) * blocks]);
    });
}

void Multiplier::run_rows(const Job& job, const float* x, int n, int begin, int end) const {
    const Matrix& w = *job.w;
    if (w.packed) {
        if (w.type == DType::F32) run_packed_f32(w, x, n, begin, end, job.y);
        if (w.type == DType::Q8_0) run_packed<PanelQ8>(w, q_.data(), scale_.data(), quads_.data(), n, begin, end, job.y);
        if (w.type == DType::Q4_0) run_packed<PanelQ4>(w, q_.data(), scale_.data(), quads_.data(), n, begin, end, job.y);
        return;
    }
    const size_t stride = row_bytes(w.type, w.cols);
    for (int t = 0; t < n; t++) {
        const float* xt = x + size_t(t) * w.cols;
        const int8_t* qt = q_.data() + size_t(t) * w.cols;
        const float* st = scale_.data() + size_t(t) * (w.cols / kBlock);
        float* y = job.y + size_t(t) * w.rows;
        for (int r = begin; r < end; r++) {
            const uint8_t* row = w.data + r * stride;
            if (w.type == DType::Q8_0) y[r] = dot(kernel_, reinterpret_cast<const BlockQ8*>(row), qt, st, w.cols);
            else if (w.type == DType::Q4_0) y[r] = dot(kernel_, reinterpret_cast<const BlockQ4*>(row), qt, st, w.cols);
            else if (kernel_ == Kernel::Scalar) y[r] = dot_scalar(reinterpret_cast<const float*>(row), xt, w.cols);
            else y[r] = dot_neon(reinterpret_cast<const float*>(row), xt, w.cols);
        }
    }
}

void Multiplier::run(std::initializer_list<Job> jobs, const float* x, int n) {
    // Row block per task. Packed kernels get L1-sized blocks; the simple kernels just
    // split the rows evenly, so their timings include no cache blocking.
    auto block_rows = [&](const Matrix& w) {
        if (!w.packed) return std::max(1, (w.rows + pool_.size() - 1) / pool_.size());
        if (w.type == DType::F32) return kF32Rows;
        const int rows = kL1Bytes / int(row_bytes(w.type, w.cols));
        return std::max(2 * kPanelQ, rows / (2 * kPanelQ) * (2 * kPanelQ));
    };

    int tasks = 0;
    bool quantized = false;
    for (const Job& j : jobs) {
        tasks += (j.w->rows + block_rows(*j.w) - 1) / block_rows(*j.w);
        quantized |= is_quantized(j.w->type);
    }
    if (quantized) quantize_inputs(x, n, jobs.begin()->w->cols);

    pool_.parallel_for(tasks, [&](int i) {
        for (const Job& j : jobs) {
            const int block = block_rows(*j.w), count = (j.w->rows + block - 1) / block;
            if (i < count) return run_rows(j, x, n, i * block, std::min(j.w->rows, (i + 1) * block));
            i -= count;
        }
    });
}
