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
                for (int c = 0; c < 8; c++) std::memcpy(dst->q + 16 * c + 4 * k, in.q + 4 * c, 4);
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
                for (int c = 0; c < 4; c++)
                    for (int j = 0; j < 4; j++) dst->q[16 * c + 4 * k + j] = in.q[4 * c + j] ^ 0x88;
            }
}

// ------------------------------------------------------------------ F32 kernels

// Calls f.operator()<N>() for N == n, so the compiler unrolls the loop over inputs.
template <class F>
static inline void with_count(int n, F&& f) {
    static_assert(kMaxInputs == 8);
    switch (n) {
        case 1: return f.template operator()<1>();
        case 2: return f.template operator()<2>();
        case 3: return f.template operator()<3>();
        case 4: return f.template operator()<4>();
        case 5: return f.template operator()<5>();
        case 6: return f.template operator()<6>();
        case 7: return f.template operator()<7>();
        case 8: return f.template operator()<8>();
    }
}

// One panel holds column c of its 8 rows in two vectors, so multiplying by the
// scalar x[c] updates all 8 row sums with no horizontal add at the end.
void gemm_packed(const float* w, const float* x, size_t ldx, int inputs, int cols, float* y, size_t ldy) {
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
    with_count(inputs, kernel);
}

// With a single input the kernel above has only two dependent chains and would mostly
// wait on itself. Four consecutive columns go to separate totals here instead, which
// keeps the reads strictly sequential: this case is limited by memory, and walking
// several panels at once measured slower.
void gemv_packed(const float* w, const float* x, int cols, float* y) {
    float32x4_t lo[4] = {}, hi[4] = {};
    int c = 0;
    for (; c + 4 <= cols; c += 4)
        for (int k = 0; k < 4; k++) {
            lo[k] = vfmaq_n_f32(lo[k], vld1q_f32(w + 8 * (c + k)), x[c + k]);
            hi[k] = vfmaq_n_f32(hi[k], vld1q_f32(w + 8 * (c + k) + 4), x[c + k]);
        }
    for (; c < cols; c++) {
        lo[0] = vfmaq_n_f32(lo[0], vld1q_f32(w + 8 * c), x[c]);
        hi[0] = vfmaq_n_f32(hi[0], vld1q_f32(w + 8 * c + 4), x[c]);
    }
    vst1q_f32(y, vaddq_f32(vaddq_f32(lo[0], lo[1]), vaddq_f32(lo[2], lo[3])));
    vst1q_f32(y + 4, vaddq_f32(vaddq_f32(hi[0], hi[1]), vaddq_f32(hi[2], hi[3])));
}

// ------------------------------------------------------------ quantized kernels

// Adds the integer dot products of one 32-column block: sums[t] is {r0, r1, r2, r3}
// for input t. sdot "by lane" repeats four input bytes against all four rows, so the
// row sums come out in order with no shuffling afterwards.
//
// smmla does twice the work per instruction, but the M4 starts half as many of them
// per cycle and its 2x2 results need regrouping. This version measured the same or
// faster, and also runs on CPUs without smmla.
template <int T>
static inline void block_dot(const PanelQ8& w, const int8_t* x, size_t ldx, int32x4_t* sums) {
    for (int half = 0; half < 2; half++) {
        int8x16_t in[T];
        for (int t = 0; t < T; t++) in[t] = vld1q_s8(x + t * ldx + 16 * half);
        auto step = [&]<int L>() {
            const int8x16_t v = vld1q_s8(w.q + 64 * half + 16 * L);
            for (int t = 0; t < T; t++) sums[t] = vdotq_laneq_s32(sums[t], v, in[t], L);
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
}

// Moving each nibble to the top of its byte sign-extends it for free but makes the
// sum 16 times too large; kScale below divides that back out, exactly.
template <int T>
static inline void block_dot(const PanelQ4& w, const int8_t* x, size_t ldx, int32x4_t* sums) {
    const uint8x16_t top = vdupq_n_u8(0xf0);
    int8x16_t lo[T], hi[T];
    for (int t = 0; t < T; t++) lo[t] = vld1q_s8(x + t * ldx), hi[t] = vld1q_s8(x + t * ldx + 16);
    auto step = [&]<int L>() {
        const uint8x16_t v = vld1q_u8(w.q + 16 * L);
        const int8x16_t a = vreinterpretq_s8_u8(vshlq_n_u8(v, 4)), b = vreinterpretq_s8_u8(vandq_u8(v, top));
        for (int t = 0; t < T; t++) sums[t] = vdotq_laneq_s32(vdotq_laneq_s32(sums[t], a, lo[t], L), b, hi[t], L);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
}

template <class Panel>
constexpr float kScale = 1.0f;
template <>
constexpr float kScale<PanelQ4> = 1.0f / 16;

template <class Panel>
static void gemm_q(const Panel* w, const int8_t* x, const float* xs, int inputs, int cols, float* y, size_t ldy) {
    const int blocks = cols / kBlock;
    with_count(inputs, [&]<int T>() {
        float32x4_t acc[T] = {};
        for (int b = 0; b < blocks; b++) {
            int32x4_t sums[T] = {};
            block_dot<T>(w[b], x + b * kBlock, cols, sums);
            const float32x4_t ws = vmulq_n_f32(vcvt_f32_f16(vld1_f16(w[b].scale)), kScale<Panel>);
            for (int t = 0; t < T; t++)
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sums[t]), vmulq_n_f32(ws, xs[t * blocks + b]));
        }
        for (int t = 0; t < T; t++) vst1q_f32(y + t * ldy, acc[t]);
    });
}

void gemm_packed(const PanelQ8* w, const int8_t* x, const float* xs, int inputs, int cols, float* y, size_t ldy) {
    gemm_q(w, x, xs, inputs, cols, y, ldy);
}
void gemm_packed(const PanelQ4* w, const int8_t* x, const float* xs, int inputs, int cols, float* y, size_t ldy) {
    gemm_q(w, x, xs, inputs, cols, y, ldy);
}
