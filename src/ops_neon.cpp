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

static void rows_dot(const float* rows, int n, int d, const float* v, float* out) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float* r[4] = {rows + i * d, rows + (i + 1) * d, rows + (i + 2) * d, rows + (i + 3) * d};
        float32x4_t lo[4] = {}, hi[4] = {};
        int j = 0;
        for (; j + 8 <= d; j += 8) {
            const float32x4_t v0 = vld1q_f32(v + j), v1 = vld1q_f32(v + j + 4);
            for (int k = 0; k < 4; k++) {
                lo[k] = vfmaq_f32(lo[k], vld1q_f32(r[k] + j), v0);
                hi[k] = vfmaq_f32(hi[k], vld1q_f32(r[k] + j + 4), v1);
            }
        }
        for (int k = 0; k < 4; k++) lo[k] = vaddq_f32(lo[k], hi[k]);
        // Pairwise adds turn four vectors into one vector of four row sums.
        float32x4_t sums = vpaddq_f32(vpaddq_f32(lo[0], lo[1]), vpaddq_f32(lo[2], lo[3]));
        for (; j < d; j++) {
            const float32x4_t col = {r[0][j], r[1][j], r[2][j], r[3][j]};
            sums = vfmaq_n_f32(sums, col, v[j]);
        }
        vst1q_f32(out + i, sums);
    }
    for (; i < n; i++) {
        float32x4_t acc = vdupq_n_f32(0);
        int j = 0;
        for (; j + 4 <= d; j += 4) acc = vfmaq_f32(acc, vld1q_f32(rows + i * d + j), vld1q_f32(v + j));
        float sum = vaddvq_f32(acc);
        for (; j < d; j++) sum += rows[i * d + j] * v[j];
        out[i] = sum;
    }
}

static void rows_sum(const float* rows, int n, int d, const float* w, float* out) {
    std::fill(out, out + d, 0.0f);
    int i = 0;
    // Four rows per pass, so out is loaded and stored a quarter as often.
    for (; i + 4 <= n; i += 4) {
        const float* r = rows + i * d;
        const float32x4_t w4 = vld1q_f32(w + i);
        int j = 0;
        for (; j + 4 <= d; j += 4) {
            float32x4_t o = vld1q_f32(out + j);
            o = vfmaq_laneq_f32(o, vld1q_f32(r + j), w4, 0);
            o = vfmaq_laneq_f32(o, vld1q_f32(r + d + j), w4, 1);
            o = vfmaq_laneq_f32(o, vld1q_f32(r + 2 * d + j), w4, 2);
            o = vfmaq_laneq_f32(o, vld1q_f32(r + 3 * d + j), w4, 3);
            vst1q_f32(out + j, o);
        }
        for (; j < d; j++)
            for (int k = 0; k < 4; k++) out[j] += w[i + k] * r[k * d + j];
    }
    for (; i < n; i++)
        for (int j = 0; j < d; j++) out[j] += w[i] * rows[i * d + j];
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
