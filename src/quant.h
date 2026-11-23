// Weight formats and their reference (scalar) conversions.
//
// Q8_0 and Q4_0 are ggml's formats, reproduced bit for bit so files written
// here load in llama.cpp and vice versa. Both split a row into blocks of 32
// values that share one half-precision scale.
#pragma once
#include <cstddef>
#include <cstdint>

enum class DType : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8 };

constexpr int kBlock = 32;

struct BlockQ8 {
    __fp16 scale;
    int8_t q[kBlock];
};
struct BlockQ4 {
    __fp16 scale;
    uint8_t q[kBlock / 2];  // q[j] holds value j (low nibble) and j+16 (high), biased by 8
};
static_assert(sizeof(BlockQ8) == 34 && sizeof(BlockQ4) == 18);

const char* dtype_name(DType t);
size_t row_bytes(DType t, size_t cols);

void quantize_row(const float* x, BlockQ8* out, size_t n);
void quantize_row(const float* x, BlockQ4* out, size_t n);
void dequantize_row(DType t, const void* row, float* out, size_t n);
