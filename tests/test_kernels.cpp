// Checks every kernel against a straightforward reference on random data.
// Needs no model file.
#include <unistd.h>

#include <cmath>
#include <fstream>
#include <random>
#include <vector>

#include "check.h"
#include "gguf.h"
#include "matmul.h"
#include "ops.h"

static std::mt19937 rng(1);

static std::vector<float> randn(size_t n, float scale = 1) {
    std::normal_distribution<float> d(0, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

static std::vector<uint8_t> encode(DType type, const std::vector<float>& w, int rows, int cols) {
    std::vector<uint8_t> out(rows * row_bytes(type, cols));
    for (int r = 0; r < rows; r++) {
        uint8_t* dst = &out[r * row_bytes(type, cols)];
        const float* src = &w[size_t(r) * cols];
        if (type == DType::Q8_0) quantize_row(src, reinterpret_cast<BlockQ8*>(dst), cols);
        else if (type == DType::Q4_0) quantize_row(src, reinterpret_cast<BlockQ4*>(dst), cols);
        else if (type == DType::F16) for (int c = 0; c < cols; c++) reinterpret_cast<__fp16*>(dst)[c] = src[c];
        else std::copy(src, src + cols, reinterpret_cast<float*>(dst));
    }
    return out;
}

// Rounding moves a value by half a step at most. Storing the scale in half precision
// adds up to 127 * 2^-11 = 0.06 of a step for 8-bit.
static void test_quantization_error() {
    const auto x = randn(3200);
    std::vector<float> back(x.size());
    for (const auto& [type, steps] : {std::pair{DType::Q8_0, 127.0f}, {DType::Q4_0, 8.0f}}) {
        const auto data = encode(type, x, 1, int(x.size()));
        dequantize_row(type, data.data(), back.data(), x.size());
        for (size_t b = 0; b < x.size(); b += kBlock) {
            float amax = 0;
            for (int j = 0; j < kBlock; j++) amax = std::max(amax, std::fabs(x[b + j]));
            // 4-bit has no +8, so values near the opposite extreme can be off by a full step.
            const float limit = amax / steps * (type == DType::Q4_0 ? 1.01f : 0.57f);
            for (int j = 0; j < kBlock; j++)
                CHECK(std::fabs(back[b + j] - x[b + j]) <= limit, "%s error too large", dtype_name(type));
        }
    }
    const std::vector<float> zeros(kBlock);
    const auto z = encode(DType::Q8_0, zeros, 1, kBlock);
    dequantize_row(DType::Q8_0, z.data(), back.data(), kBlock);
    for (int j = 0; j < kBlock; j++) CHECK(back[j] == 0, "a zero block must stay zero");
}

// The first of two values tied for the largest magnitude decides the scale's sign.
static void test_q4_ties() {
    for (int i = 0; i < kBlock; i++)
        for (int j = i + 1; j < kBlock; j++) {
            float x[kBlock] = {};
            x[i] = -1, x[j] = 1;
            BlockQ4 b;
            quantize_row(x, &b, kBlock);
            CHECK(b.scale > 0, "tie between %d and %d went to the later value", i, j);
        }
}

static void test_matmul() {
    // Sizes hit whole and partial panels, every leftover input count, one and
    // several F32 column blocks, and a row count that cannot be packed.
    const std::pair<int, int> shapes[] = {{8, 32}, {40, 64}, {72, 960}, {200, 2560}, {13, 96}};
    for (const DType type : {DType::F32, DType::F16, DType::Q8_0, DType::Q4_0})
        for (const auto& [rows, cols] : shapes) {
            const auto w = randn(size_t(rows) * cols);
            const auto data = encode(type, w, rows, cols);
            const bool quantized = type == DType::Q8_0 || type == DType::Q4_0;
            for (const int n : {1, 2, 3, 4, 5, 7, 8, 9, 16, 31}) {
                const auto x = randn(size_t(n) * cols, 3);
                std::vector<float> want;
                for (const Kernel kernel : {Kernel::Scalar, Kernel::Neon, Kernel::Packed})
                    for (const int threads : {1, 3}) {
                        ThreadPool pool(threads);
                        const Matrix m = make_matrix(type, rows, cols, data.data(), kernel, pool);
                        Multiplier mul(pool, kernel);
                        std::vector<float> y(size_t(n) * rows, NAN), y2 = y;
                        mul.run({{&m, y.data()}, {&m, y2.data()}}, x.data(), n);
                        if (want.empty()) want = y;
                        for (size_t i = 0; i < y.size(); i++) {
                            const float tol = quantized ? 0 : 5e-5f * std::sqrt(float(cols));
                            CHECK(std::fabs(y[i] - want[i]) <= tol && y[i] == y2[i],
                                  "%s %dx%d kernel %d threads %d inputs %d: %g, want %g", dtype_name(type), rows, cols,
                                  int(kernel), threads, n, y[i], want[i]);
                        }
                    }
                // The reference itself, against exact arithmetic on the decoded weights.
                std::vector<float> row(cols);
                for (int r = 0; r < rows; r += 7) {
                    dequantize_row(type, &data[r * row_bytes(type, cols)], row.data(), cols);
                    for (int t = 0; t < n; t++) {
                        double sum = 0, size = 0;
                        for (int c = 0; c < cols; c++) {
                            const double p = double(row[c]) * x[size_t(t) * cols + c];
                            sum += p, size += p * p;
                        }
                        // Rounding inputs to 8 bits adds about 1% random error per term.
                        const double tol = quantized ? 0.1 * std::sqrt(size) : 5e-5 * std::sqrt(cols);
                        CHECK(std::fabs(want[size_t(t) * rows + r] - sum) <= tol, "%s product is wrong", dtype_name(type));
                    }
                }
            }
        }
}

static void test_packed_rows() {
    const int rows = 16, cols = 96;
    const auto w = randn(size_t(rows) * cols);
    ThreadPool pool(2);
    for (const DType type : {DType::F32, DType::Q8_0, DType::Q4_0}) {
        const auto data = encode(type, w, rows, cols);
        const Matrix plain = make_matrix(type, rows, cols, data.data(), Kernel::Neon, pool);
        const Matrix packed = make_matrix(type, rows, cols, data.data(), Kernel::Packed, pool);
        CHECK(packed.packed && !plain.packed, "unexpected layout");
        std::vector<float> a(cols), b(cols);
        for (int r = 0; r < rows; r++) {
            plain.get_row(r, a.data()), packed.get_row(r, b.data());
            CHECK(a == b, "packing changed %s row %d", dtype_name(type), r);
        }
    }
}

static void test_ops() {
    auto close = [](const std::vector<float>& a, const std::vector<float>& b, float rel, const char* name) {
        for (size_t i = 0; i < a.size(); i++)
            CHECK(std::fabs(a[i] - b[i]) <= rel * (1 + std::fabs(b[i])), "%s[%zu]: %g, want %g", name, i, a[i], b[i]);
    };
    for (const int d : {2, 6, 8, 64, 70})
        for (const int n : {1, 3, 4, 9, 130}) {
            const auto rows = randn(size_t(n) * d), v = randn(d);
            std::vector<float> c(d), e(d);
            for (const int m : {1, 3, 4, 6}) {
                const int ldv = d + 3, ldo = n + 5;
                const auto vs = randn(size_t(m) * ldv), ws = randn(size_t(m) * ldo);
                std::vector<float> a(size_t(m) * ldo), b = a, f(size_t(m) * ldv), g = f;
                scalar_ops.rows_dot(rows.data(), n, d, vs.data(), ldv, m, b.data(), ldo);
                neon_ops.rows_dot(rows.data(), n, d, vs.data(), ldv, m, a.data(), ldo);
                close(a, b, 1e-5f, "rows_dot");
                scalar_ops.rows_sum(rows.data(), n, d, ws.data(), ldo, m, g.data(), ldv);
                neon_ops.rows_sum(rows.data(), n, d, ws.data(), ldo, m, f.data(), ldv);
                close(f, g, 1e-5f, "rows_sum");
            }

            auto s = randn(n, 40), t = s;
            scalar_ops.softmax(t.data(), n), neon_ops.softmax(s.data(), n);
            close(s, t, 1e-6f, "softmax");

            auto g = randn(d, 30), h = g;
            scalar_ops.silu_mul(h.data(), v.data(), d), neon_ops.silu_mul(g.data(), v.data(), d);
            close(g, h, 1e-6f, "silu_mul");

            scalar_ops.rms_norm(v.data(), h.data(), d, 1e-5f, e.data()), neon_ops.rms_norm(v.data(), h.data(), d, 1e-5f, c.data());
            close(c, e, 1e-6f, "rms_norm");

            auto x = randn(d), y = x;
            scalar_ops.rotate(y.data(), v.data(), d), neon_ops.rotate(x.data(), v.data(), d);
            close(x, y, 1e-6f, "rotate");
        }
    float extreme[8] = {-1e9f, -200, -88, 0, 88, 200, 1e9f, 1};
    const float ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    neon_ops.silu_mul(extreme, ones, 8);
    for (const float f : extreme) CHECK(std::isfinite(f), "silu overflowed");
}

static void test_threadpool() {
    ThreadPool pool(4);
    for (int round = 0; round < 20000; round++) {
        const int n = 1 + round % 9;
        std::atomic<int> sum{0};
        pool.parallel_for(n, [&](int i) { sum += i + 1; });
        CHECK(sum == n * (n + 1) / 2, "round %d ran the wrong set of tasks", round);
    }
}

// Corrupt files must be rejected cleanly, whatever byte they end on.
static void test_bad_files() {
    std::string file;
    auto put = [&](auto v) { file.append(reinterpret_cast<const char*>(&v), sizeof v); };
    auto str = [&](const std::string& s) { put(uint64_t(s.size())), file += s; };
    put(uint32_t(0x46554747)), put(uint32_t(3)), put(uint64_t(1)), put(uint64_t(2));
    str("name"), put(uint32_t(8)), str("test");
    str("list"), put(uint32_t(9)), put(uint32_t(4)), put(uint64_t(2)), put(uint32_t(7)), put(uint32_t(9));
    str("w"), put(uint32_t(1)), put(uint64_t(4)), put(uint32_t(0)), put(uint64_t(0));
    file.resize((file.size() + 31) / 32 * 32);
    for (int i = 0; i < 4; i++) put(float(i));

    char path[] = "/tmp/barelm_test_XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0, "cannot create a temporary file");
    close(fd);
    auto write = [&](const std::string& s) { std::ofstream(path, std::ios::binary) << s; };

    write(file);
    {
        const Gguf g(path);
        CHECK(g.get_string("name") == "test" && g.get_ints("list")[1] == 9, "metadata is wrong");
        CHECK(reinterpret_cast<const float*>(g.tensor("w").data)[3] == 3, "tensor data is wrong");
    }
    for (size_t n = 0; n < file.size(); n++) {
        write(file.substr(0, n));
        bool threw = false;
        try {
            const Gguf g(path);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "accepted a file cut to %zu bytes", n);
    }
    unlink(path);
}

int main() {
    test_quantization_error();
    test_q4_ties();
    test_matmul();
    test_packed_rows();
    test_ops();
    test_threadpool();
    test_bad_files();
    std::printf("kernels  all passed\n");
}
