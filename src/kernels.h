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
//   Q8/Q4  4 rows, interleaved 4 bytes at a time, so one 16-byte vector holds four
//          columns of all four rows and one sdot instruction updates all four sums
constexpr int kPanelF32 = 8;
constexpr int kPanelQ = 4;
constexpr int kMaxInputs = 8;  // most inputs one gemm_packed call takes

struct PanelQ8 {
    __fp16 scale[4];
    int8_t q[4 * kBlock];  // row0[0:4] row1[0:4] row2[0:4] row3[0:4] row0[4:8] ...
};
struct PanelQ4 {
    __fp16 scale[4];
    uint8_t q[2 * kBlock];  // same order; nibbles are stored signed instead of biased
};
static_assert(sizeof(PanelQ8) == 4 * sizeof(BlockQ8) && sizeof(PanelQ4) == 4 * sizeof(BlockQ4));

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

// --- packing: `rows` is a whole number of panels ---
void pack(const float* src, int rows, int cols, float* dst);
void pack(const BlockQ8* src, int rows, int cols, PanelQ8* dst);
void pack(const BlockQ4* src, int rows, int cols, PanelQ4* dst);

// --- packed kernels ---
// One F32 slab of 8 rows and `cols` columns times up to kMaxInputs inputs, added to
// y[t * ldy + r]. Inputs are ldx floats apart.
void gemm_packed(const float* w, const float* x, size_t ldx, int inputs, int cols, float* y, size_t ldy);
// Same for one quantized panel of 4 rows, overwriting y. Input t starts at x + t * cols
// and its block scales at xs + t * cols / 32.
void gemm_packed(const PanelQ8* w, const int8_t* x, const float* xs, int inputs, int cols, float* y, size_t ldy);
void gemm_packed(const PanelQ4* w, const int8_t* x, const float* xs, int inputs, int cols, float* y, size_t ldy);
// F32 with a single input and any number of panels: y[r] = dot(row r, x).
void gemv_packed(const float* w, const float* x, int panels, int cols, float* y);
