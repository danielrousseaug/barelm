#include <arm_neon.h>

#include <algorithm>
#include <cstring>

#include "kernels.h"

// ---------------------------------------------------------------- dot products

float dot_neon(const float* w, const float* x, int n) {
    // An fma takes about 3 cycles but several can start every cycle, so a single
    // accumulator would mostly wait on itself. Eight keep the units busy.
    float32x4_t acc[8] = {};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 8; k++)
            acc[k] = vfmaq_f32(acc[k], vld1q_f32(w + i + 4 * k), vld1q_f32(x + i + 4 * k));
    for (int k = 0; k < 4; k++) acc[k] = vaddq_f32(acc[k], acc[k + 4]);
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
}

// sdot multiplies 16 pairs of int8 and adds each group of four into an int32 lane.
float dot_neon(const BlockQ8* w, const int8_t* x, const float* xs, int n) {
    float sum = 0;
    for (int b = 0; b < n / kBlock; b++, x += kBlock) {
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b].q), vld1q_s8(x));
        s = vdotq_s32(s, vld1q_s8(w[b].q + 16), vld1q_s8(x + 16));
        sum = __builtin_fmaf(float(vaddvq_s32(s)), float(w[b].scale) * xs[b], sum);
    }
    return sum;
}

float dot_neon(const BlockQ4* w, const int8_t* x, const float* xs, int n) {
    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t bias = vdupq_n_s8(8);
    float sum = 0;
    for (int b = 0; b < n / kBlock; b++, x += kBlock) {
        const uint8x16_t v = vld1q_u8(w[b].q);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask)), bias);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), bias);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x));
        s = vdotq_s32(s, hi, vld1q_s8(x + 16));
        sum = __builtin_fmaf(float(vaddvq_s32(s)), float(w[b].scale) * xs[b], sum);
    }
    return sum;
}

// -------------------------------------------------------------- quantize inputs

void quantize_input_neon(const float* x, int n, int8_t* q, float* scale) {
    for (int b = 0; b < n / kBlock; b++, x += kBlock, q += kBlock) {
        float32x4_t v[8], m = vdupq_n_f32(0);
        for (int k = 0; k < 8; k++) {
            v[k] = vld1q_f32(x + 4 * k);
            m = vmaxq_f32(m, vabsq_f32(v[k]));
        }
        const float amax = vmaxvq_f32(m);
        scale[b] = amax / 127;
        const float inv = amax ? 127 / amax : 0;
        int32x4_t i[8];
        for (int k = 0; k < 8; k++) i[k] = vcvtaq_s32_f32(vmulq_n_f32(v[k], inv));
        for (int k = 0; k < 2; k++) {
            const int16x8_t a = vcombine_s16(vmovn_s32(i[4 * k]), vmovn_s32(i[4 * k + 1]));
            const int16x8_t c = vcombine_s16(vmovn_s32(i[4 * k + 2]), vmovn_s32(i[4 * k + 3]));
            vst1q_s8(q + 16 * k, vcombine_s8(vmovn_s16(a), vmovn_s16(c)));
        }
    }
}

void interleave_inputs(const int8_t* q, const float* scale, int n, InputQuad* out) {
    const int blocks = n / kBlock;
    for (int b = 0; b < blocks; b++)
        for (int t = 0; t < 4; t++) {
            out[b].scale[t] = scale[t * blocks + b];
            for (int c = 0; c < 4; c++)
                std::memcpy(out[b].q + 32 * c + 8 * t, q + t * n + b * kBlock + 8 * c, 8);
        }
}

// ---------------------------------------------------------------------- packing

void pack(const float* src, int rows, int cols, float* dst) {
    for (int r = 0; r < rows; r += kPanelF32)
        for (int c = 0; c < cols; c++)
            for (int k = 0; k < kPanelF32; k++) *dst++ = src[size_t(r + k) * cols + c];
}

void pack(const BlockQ8* src, int rows, int cols, PanelQ8* dst) {
    const int blocks = cols / kBlock;
    for (int r = 0; r < rows; r += kPanelQ)
        for (int b = 0; b < blocks; b++, dst++)
            for (int k = 0; k < kPanelQ; k++) {
                const BlockQ8& in = src[size_t(r + k) * blocks + b];
                dst->scale[k] = in.scale;
                for (int c = 0; c < 4; c++) std::memcpy(dst->q + 32 * c + 8 * k, in.q + 8 * c, 8);
            }
}

void pack(const BlockQ4* src, int rows, int cols, PanelQ4* dst) {
    const int blocks = cols / kBlock;
    for (int r = 0; r < rows; r += kPanelQ)
        for (int b = 0; b < blocks; b++, dst++)
            for (int k = 0; k < kPanelQ; k++) {
                const BlockQ4& in = src[size_t(r + k) * blocks + b];
                dst->scale[k] = in.scale;
                // Flipping the top bit of each nibble turns "value + 8" into a signed
                // 4-bit value, which removes a subtraction from the kernel.
                for (int c = 0; c < 2; c++)
                    for (int j = 0; j < 8; j++) dst->q[32 * c + 8 * k + j] = in.q[8 * c + j] ^ 0x88;
            }
}

// ------------------------------------------------------------------ F32 kernels

// One panel holds column c of its 8 rows in two vectors, so multiplying by the
// scalar x[c] updates all 8 row sums with no horizontal add at the end.
void gemm_packed(const float* w, const float* x, size_t ldx, int tokens, int cols, float* y, size_t ldy) {
    auto kernel = [&]<int T>() {
        float32x4_t lo[T], hi[T];
        for (int t = 0; t < T; t++) lo[t] = vld1q_f32(y + t * ldy), hi[t] = vld1q_f32(y + t * ldy + 4);
        const float* p = w;
        int c = 0;
        for (; c + 4 <= cols; c += 4, p += 4 * kPanelF32) {
            float32x4_t in[T];
            for (int t = 0; t < T; t++) in[t] = vld1q_f32(x + t * ldx + c);
            auto step = [&]<int L>() {
                const float32x4_t w0 = vld1q_f32(p + 8 * L), w1 = vld1q_f32(p + 8 * L + 4);
                for (int t = 0; t < T; t++) {
                    lo[t] = vfmaq_laneq_f32(lo[t], w0, in[t], L);
                    hi[t] = vfmaq_laneq_f32(hi[t], w1, in[t], L);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        for (; c < cols; c++, p += kPanelF32)
            for (int t = 0; t < T; t++) {
                lo[t] = vfmaq_n_f32(lo[t], vld1q_f32(p), x[t * ldx + c]);
                hi[t] = vfmaq_n_f32(hi[t], vld1q_f32(p + 4), x[t * ldx + c]);
            }
        for (int t = 0; t < T; t++) vst1q_f32(y + t * ldy, lo[t]), vst1q_f32(y + t * ldy + 4, hi[t]);
    };
    switch (tokens) {
        case 1: return kernel.operator()<1>();
        case 2: return kernel.operator()<2>();
        case 3: return kernel.operator()<3>();
        case 4: return kernel.operator()<4>();
        case 5: return kernel.operator()<5>();
        case 6: return kernel.operator()<6>();
        case 7: return kernel.operator()<7>();
        case 8: return kernel.operator()<8>();
    }
}

// With a single input, one panel gives only two dependent chains. Running four
// panels side by side gives eight.
void gemv_packed(const float* w, const float* x, int panels, int cols, float* y) {
    const size_t stride = size_t(cols) * kPanelF32;
    int p = 0;
    for (; p + 4 <= panels; p += 4, w += 4 * stride, y += 4 * kPanelF32) {
        float32x4_t acc[8] = {};
        for (int c = 0; c < cols; c++) {
            const float32x4_t in = vdupq_n_f32(x[c]);
            for (int k = 0; k < 4; k++) {
                acc[2 * k] = vfmaq_f32(acc[2 * k], vld1q_f32(w + k * stride + 8 * c), in);
                acc[2 * k + 1] = vfmaq_f32(acc[2 * k + 1], vld1q_f32(w + k * stride + 8 * c + 4), in);
            }
        }
        for (int k = 0; k < 8; k++) vst1q_f32(y + 4 * k, acc[k]);
    }
    for (; p < panels; p++, w += stride, y += kPanelF32) {
        std::fill(y, y + kPanelF32, 0.0f);
        gemm_packed(w, x, 0, 1, cols, y, 0);
    }
}

// ------------------------------------------------------------ quantized kernels

// Integer dot products of one block of four rows with one input: {r0, r1, r2, r3}.
// Each weight vector holds 8 values from two rows, so the input's 8 values are
// repeated in both halves.
static inline int32x4_t block_dot(const PanelQ8& w, const int8_t* x) {
    int32x4_t r01 = vdupq_n_s32(0), r23 = r01;
    for (int c = 0; c < 4; c++) {
        const int8x16_t in = vcombine_s8(vld1_s8(x + 8 * c), vld1_s8(x + 8 * c));
        r01 = vdotq_s32(r01, vld1q_s8(w.q + 32 * c), in);
        r23 = vdotq_s32(r23, vld1q_s8(w.q + 32 * c + 16), in);
    }
    return vpaddq_s32(r01, r23);
}

// Moving each nibble to the top of its byte sign-extends it for free but makes the
// sum 16 times too large; kScale below divides that back out, exactly.
static inline int32x4_t block_dot(const PanelQ4& w, const int8_t* x) {
    const uint8x16_t top = vdupq_n_u8(0xf0);
    int32x4_t r01 = vdupq_n_s32(0), r23 = r01;
    for (int c = 0; c < 2; c++) {
        const int8x16_t lo = vcombine_s8(vld1_s8(x + 8 * c), vld1_s8(x + 8 * c));
        const int8x16_t hi = vcombine_s8(vld1_s8(x + 16 + 8 * c), vld1_s8(x + 16 + 8 * c));
        const uint8x16_t a = vld1q_u8(w.q + 32 * c), b = vld1q_u8(w.q + 32 * c + 16);
        r01 = vdotq_s32(r01, vreinterpretq_s8_u8(vshlq_n_u8(a, 4)), lo);
        r01 = vdotq_s32(r01, vreinterpretq_s8_u8(vandq_u8(a, top)), hi);
        r23 = vdotq_s32(r23, vreinterpretq_s8_u8(vshlq_n_u8(b, 4)), lo);
        r23 = vdotq_s32(r23, vreinterpretq_s8_u8(vandq_u8(b, top)), hi);
    }
    return vpaddq_s32(r01, r23);
}

template <class Panel>
constexpr float kScale = 1.0f;
template <>
constexpr float kScale<PanelQ4> = 1.0f / 16;

template <class Panel>
static inline float32x4_t panel_scale(const Panel& w) {
    return vmulq_n_f32(vcvt_f32_f16(vld1_f16(w.scale)), kScale<Panel>);
}

template <class Panel>
static void gemv_q(const Panel* w, const int8_t* x, const float* xs, int panels, int cols, float* y) {
    const int blocks = cols / kBlock;
    int p = 0;
    // Two panels at a time, so the float accumulation is not one long chain.
    for (; p + 2 <= panels; p += 2, w += 2 * blocks, y += 2 * kPanelQ) {
        float32x4_t a = vdupq_n_f32(0), b = a;
        for (int i = 0; i < blocks; i++) {
            const Panel &wa = w[i], &wb = w[blocks + i];
            a = vfmaq_f32(a, vcvtq_f32_s32(block_dot(wa, x + i * kBlock)), vmulq_n_f32(panel_scale(wa), xs[i]));
            b = vfmaq_f32(b, vcvtq_f32_s32(block_dot(wb, x + i * kBlock)), vmulq_n_f32(panel_scale(wb), xs[i]));
        }
        vst1q_f32(y, a);
        vst1q_f32(y + 4, b);
    }
    if (p < panels) {
        float32x4_t a = vdupq_n_f32(0);
        for (int i = 0; i < blocks; i++)
            a = vfmaq_f32(a, vcvtq_f32_s32(block_dot(w[i], x + i * kBlock)), vmulq_n_f32(panel_scale(w[i]), xs[i]));
        vst1q_f32(y, a);
    }
}

void gemv_packed(const PanelQ8* w, const int8_t* x, const float* xs, int panels, int cols, float* y) {
    gemv_q(w, x, xs, panels, cols, y);
}
void gemv_packed(const PanelQ4* w, const int8_t* x, const float* xs, int panels, int cols, float* y) {
    gemv_q(w, x, xs, panels, cols, y);
}

#ifdef __ARM_FEATURE_MATMUL_INT8

// smmla multiplies a 2x8 matrix by an 8x2 matrix: 32 multiply-adds, twice sdot.
// Four accumulators cover the 4x4 result as 2x2 tiles, named rows_inputs.
struct Tiles {
    int32x4_t r01_t01, r01_t23, r23_t01, r23_t23;
    inline void add(int8x16_t w01, int8x16_t w23, const int8_t* x) {
        const int8x16_t t01 = vld1q_s8(x), t23 = vld1q_s8(x + 16);
        r01_t01 = vmmlaq_s32(r01_t01, w01, t01);
        r01_t23 = vmmlaq_s32(r01_t23, w01, t23);
        r23_t01 = vmmlaq_s32(r23_t01, w23, t01);
        r23_t23 = vmmlaq_s32(r23_t23, w23, t23);
    }
};

static inline void block_mul(const PanelQ8& w, const InputQuad& x, Tiles& t) {
    for (int c = 0; c < 4; c++) t.add(vld1q_s8(w.q + 32 * c), vld1q_s8(w.q + 32 * c + 16), x.q + 32 * c);
}

static inline void block_mul(const PanelQ4& w, const InputQuad& x, Tiles& t) {
    const uint8x16_t top = vdupq_n_u8(0xf0);
    for (int c = 0; c < 2; c++) {
        const uint8x16_t a = vld1q_u8(w.q + 32 * c), b = vld1q_u8(w.q + 32 * c + 16);
        t.add(vreinterpretq_s8_u8(vshlq_n_u8(a, 4)), vreinterpretq_s8_u8(vshlq_n_u8(b, 4)), x.q + 32 * c);
        t.add(vreinterpretq_s8_u8(vandq_u8(a, top)), vreinterpretq_s8_u8(vandq_u8(b, top)), x.q + 64 + 32 * c);
    }
}

template <class Panel>
static void gemm_q(const Panel* w, const InputQuad* x, int cols, float* y, size_t ldy) {
    float32x4_t acc[4] = {};
    for (int i = 0; i < cols / kBlock; i++) {
        Tiles t{};
        block_mul(w[i], x[i], t);
        // Regroup the 2x2 tiles into one vector of four rows per input.
        const int32x4_t sums[4] = {
            vuzp1q_s32(t.r01_t01, t.r23_t01), vuzp2q_s32(t.r01_t01, t.r23_t01),
            vuzp1q_s32(t.r01_t23, t.r23_t23), vuzp2q_s32(t.r01_t23, t.r23_t23)};
        const float32x4_t ws = panel_scale(w[i]);
        for (int k = 0; k < 4; k++)
            acc[k] = vfmaq_f32(acc[k], vcvtq_f32_s32(sums[k]), vmulq_n_f32(ws, x[i].scale[k]));
    }
    for (int k = 0; k < 4; k++) vst1q_f32(y + k * ldy, acc[k]);
}

void gemm_packed(const PanelQ8* w, const InputQuad* x, int cols, float* y, size_t ldy) { gemm_q(w, x, cols, y, ldy); }
void gemm_packed(const PanelQ4* w, const InputQuad* x, int cols, float* y, size_t ldy) { gemm_q(w, x, cols, y, ldy); }

#else
void gemm_packed(const PanelQ8*, const InputQuad*, int, float*, size_t) { __builtin_trap(); }
void gemm_packed(const PanelQ4*, const InputQuad*, int, float*, size_t) { __builtin_trap(); }
#endif
