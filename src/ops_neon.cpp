#include <arm_neon.h>

#include <algorithm>
#include <cmath>

#include "ops.h"

// exp(x) to within 2 ulp. Write x = n*ln2 + r with |r| <= ln2/2, evaluate a
// polynomial for exp(r), then multiply by 2^n by adding n to the float's exponent
// bits. Coefficients are from Arm's optimized-routines. Inputs are clamped to the
// range where 2^n is a normal float.
static inline float32x4_t vexp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 0x1.715476p+0f));  // x / ln2
    // ln2 is split in two so that n * ln2 stays exact enough for large n.
    float32x4_t r = vfmsq_n_f32(x, n, 0x1.62e4p-1f);
    r = vfmsq_n_f32(r, n, 0x1.7f7d1cp-20f);
    const float32x4_t r2 = vmulq_f32(r, r);
    const float32x4_t hi = vfmaq_n_f32(vdupq_n_f32(0x1.573e2ep-5f), r, 0x1.0e4020p-7f);
    const float32x4_t mid = vfmaq_n_f32(vdupq_n_f32(0x1.fffdb6p-2f), r, 0x1.555e66p-3f);
    const float32x4_t p = vfmaq_f32(vmulq_n_f32(r, 0x1.ffffecp-1f), vfmaq_f32(mid, hi, r2), r2);
    const int32x4_t bits = vaddq_s32(vshlq_n_s32(vcvtq_s32_f32(n), 23), vdupq_n_s32(0x3f800000));
    const float32x4_t scale = vreinterpretq_f32_s32(bits);
    return vfmaq_f32(scale, scale, p);
}

// Four rows by M vectors. With M = 4, every load feeds four multiplies instead of
// one, which matters because loads, not multiplies, limit a plain dot product.
template <int M>
static inline void dot_tile(const float* rows, int d, const float* v, int ldv, float* out, int ldo) {
    float32x4_t acc[M][4] = {};
    int j = 0;
    for (; j + 4 <= d; j += 4) {
        float32x4_t r[4];
        for (int i = 0; i < 4; i++) r[i] = vld1q_f32(rows + i * d + j);
        for (int k = 0; k < M; k++) {
            const float32x4_t in = vld1q_f32(v + k * ldv + j);
            for (int i = 0; i < 4; i++) acc[k][i] = vfmaq_f32(acc[k][i], r[i], in);
        }
    }
    for (int k = 0; k < M; k++) {
        // Pairwise adds turn four vectors into one vector of four row sums.
        float32x4_t sums = vpaddq_f32(vpaddq_f32(acc[k][0], acc[k][1]), vpaddq_f32(acc[k][2], acc[k][3]));
        for (int c = j; c < d; c++) {
            const float32x4_t col = {rows[c], rows[d + c], rows[2 * d + c], rows[3 * d + c]};
            sums = vfmaq_n_f32(sums, col, v[k * ldv + c]);
        }
        vst1q_f32(out + k * ldo, sums);
    }
}

static void rows_dot(const float* rows, int n, int d, const float* v, int ldv, int m, float* out, int ldo) {
    int k = 0;
    auto run = [&]<int M>() {
        int i = 0;
        for (; i + 4 <= n; i += 4) dot_tile<M>(rows + i * d, d, v + k * ldv, ldv, out + k * ldo + i, ldo);
        for (; i < n; i++)
            for (int q = k; q < k + M; q++) {
                float sum = 0;
                for (int j = 0; j < d; j++) sum += rows[i * d + j] * v[q * ldv + j];
                out[q * ldo + i] = sum;
            }
        k += M;
    };
    while (k + 4 <= m) run.template operator()<4>();
    while (k < m) run.template operator()<1>();
}

// Sums a strip of 4 * W columns over all rows, holding the totals in registers.
template <int M, int W>
static inline void sum_strip(const float* rows, int n, int d, const float* w, int ldw, float* out, int ldo) {
    float32x4_t acc[M][W] = {};
    for (int i = 0; i < n; i++) {
        float32x4_t r[W];
        for (int c = 0; c < W; c++) r[c] = vld1q_f32(rows + i * d + 4 * c);
        for (int k = 0; k < M; k++)
            for (int c = 0; c < W; c++) acc[k][c] = vfmaq_n_f32(acc[k][c], r[c], w[k * ldw + i]);
    }
    for (int k = 0; k < M; k++)
        for (int c = 0; c < W; c++) vst1q_f32(out + k * ldo + 4 * c, acc[k][c]);
}

static void rows_sum(const float* rows, int n, int d, const float* w, int ldw, int m, float* out, int ldo) {
    int k = 0;
    // M * W = 16 running totals either way.
    auto run = [&]<int M, int W>() {
        const float* wk = w + k * ldw;
        float* o = out + k * ldo;
        int j = 0;
        for (; j + 4 * W <= d; j += 4 * W) sum_strip<M, W>(rows + j, n, d, wk, ldw, o + j, ldo);
        for (; j < d; j++)
            for (int q = 0; q < M; q++) {
                float sum = 0;
                for (int i = 0; i < n; i++) sum += wk[q * ldw + i] * rows[i * d + j];
                o[q * ldo + j] = sum;
            }
        k += M;
    };
    while (k + 4 <= m) run.template operator()<4, 4>();
    while (k < m) run.template operator()<1, 16>();
}

static void softmax(float* x, int n) {
    float32x4_t vmax = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
    float max = vmaxvq_f32(vmax);
    for (; i < n; i++) max = std::max(max, x[i]);

    float32x4_t vsum = vdupq_n_f32(0);
    for (i = 0; i + 4 <= n; i += 4) {
        const float32x4_t e = vexp(vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(max)));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; i < n; i++) sum += x[i] = std::exp(x[i] - max);

    const float inv = 1 / sum;
    for (i = 0; i < n; i++) x[i] *= inv;
}

static void silu_mul(float* gate, const float* up, int n) {
    const float32x4_t one = vdupq_n_f32(1);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t g = vld1q_f32(gate + i);
        const float32x4_t s = vdivq_f32(g, vaddq_f32(one, vexp(vnegq_f32(g))));
        vst1q_f32(gate + i, vmulq_f32(s, vld1q_f32(up + i)));
    }
    for (; i < n; i++) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
}

static void rms_norm(const float* x, const float* weight, int n, float eps, float* out) {
    float32x4_t a = vdupq_n_f32(0), b = a;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t u = vld1q_f32(x + i), v = vld1q_f32(x + i + 4);
        a = vfmaq_f32(a, u, u);
        b = vfmaq_f32(b, v, v);
    }
    float sum = vaddvq_f32(vaddq_f32(a, b));
    for (; i < n; i++) sum += x[i] * x[i];
    const float inv = 1 / std::sqrt(sum / n + eps);
    for (i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
}

static void rotate(float* x, const float* cs, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4x2_t v = vld2q_f32(x + i), r = vld2q_f32(cs + i);  // de-interleaves the pairs
        float32x4x2_t o;
        o.val[0] = vfmsq_f32(vmulq_f32(v.val[0], r.val[0]), v.val[1], r.val[1]);
        o.val[1] = vfmaq_f32(vmulq_f32(v.val[0], r.val[1]), v.val[1], r.val[0]);
        vst2q_f32(x + i, o);
    }
    for (; i < n; i += 2) {
        const float a = x[i], b = x[i + 1], c = cs[i], s = cs[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

static void add(float* x, const float* y, int n) {
    for (int i = 0; i < n; i++) x[i] += y[i];  // the compiler vectorizes this one well
}

const Ops neon_ops = {rows_dot, rows_sum, softmax, silu_mul, rms_norm, rotate, add};
