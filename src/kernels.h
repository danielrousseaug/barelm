// Matrix kernels: the inner loops that take nearly all of the run time.
//
// Three levels, selectable at run time so each step can be measured:
//   Scalar  one multiply at a time
//   Neon    vectorized dot product, one matrix row and one input at a time
//   Packed  weights rearranged so one kernel call works on several rows and
//           several inputs at once
//
// Quantized products use 8-bit inputs: each input row is quantized to blocks of
// 32 int8 values with one float scale. All three levels compute the same integer
// sums and add the blocks in the same order, so their results are bit-identical.
#pragma once
#include <cstddef>
#include <cstdint>

#include "quant.h"

enum class Kernel { Scalar, Neon, Packed };

// Packed layouts. A panel is a group of rows stored together:
//   F32    8 rows, interleaved one value at a time (column by column)
//   Q8/Q4  4 rows, interleaved 8 bytes at a time, which is the shape the smmla
//          instruction (2x8 times 8x2) takes
constexpr int kPanelF32 = 8;
constexpr int kPanelQ = 4;

struct PanelQ8 {
    __fp16 scale[4];
    int8_t q[4 * kBlock];  // row0[0:8] row1[0:8] row2[0:8] row3[0:8] row0[8:16] ...
};
struct PanelQ4 {
    __fp16 scale[4];
    uint8_t q[2 * kBlock];  // same order; nibbles are stored signed instead of biased
};
static_assert(sizeof(PanelQ8) == 4 * sizeof(BlockQ8) && sizeof(PanelQ4) == 4 * sizeof(BlockQ4));

// Four quantized input rows interleaved the same way.
struct InputQuad {
    float scale[4];
    int8_t q[4 * kBlock];
};

// --- dot products over one row of n values ---
float dot_scalar(const float* w, const float* x, int n);
float dot_scalar(const BlockQ8* w, const int8_t* x, const float* xs, int n);
float dot_scalar(const BlockQ4* w, const int8_t* x, const float* xs, int n);
float dot_neon(const float* w, const float* x, int n);
float dot_neon(const BlockQ8* w, const int8_t* x, const float* xs, int n);
float dot_neon(const BlockQ4* w, const int8_t* x, const float* xs, int n);

// Quantizes inputs to int8. x: n values; q: n values; scale: n / 32 values.
void quantize_input_scalar(const float* x, int n, int8_t* q, float* scale);
void quantize_input_neon(const float* x, int n, int8_t* q, float* scale);
void interleave_inputs(const int8_t* q, const float* scale, int n, InputQuad* out);

// --- packing: `rows` is a whole number of panels ---
void pack(const float* src, int rows, int cols, float* dst);
void pack(const BlockQ8* src, int rows, int cols, PanelQ8* dst);
void pack(const BlockQ4* src, int rows, int cols, PanelQ4* dst);

// --- packed kernels ---
// y[r] for `panels` consecutive panels and one input.
void gemv_packed(const float* w, const float* x, int panels, int cols, float* y);
void gemv_packed(const PanelQ8* w, const int8_t* x, const float* xs, int panels, int cols, float* y);
void gemv_packed(const PanelQ4* w, const int8_t* x, const float* xs, int panels, int cols, float* y);

// F32: adds panel columns [0, cols) times `tokens` <= 8 inputs into y[t * ldy + r].
void gemm_packed(const float* w, const float* x, size_t ldx, int tokens, int cols, float* y, size_t ldy);
// Quantized: one panel times four inputs. Requires kHasI8mm.
void gemm_packed(const PanelQ8* w, const InputQuad* x, int cols, float* y, size_t ldy);
void gemm_packed(const PanelQ4* w, const InputQuad* x, int cols, float* y, size_t ldy);

#ifdef __ARM_FEATURE_MATMUL_INT8
constexpr bool kHasI8mm = true;
#else
constexpr bool kHasI8mm = false;  // M1: falls back to one input at a time
#endif
