#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::Q4_0: return "q4_0";
        case DType::Q8_0: return "q8_0";
    }
    return "unsupported";
}

size_t row_bytes(DType t, size_t cols) {
    if ((t == DType::Q4_0 || t == DType::Q8_0) && cols % kBlock)
        throw std::runtime_error("quantized row length must be a multiple of 32");
    switch (t) {
        case DType::F32: return cols * 4;
        case DType::F16: return cols * 2;
        case DType::Q4_0: return cols / kBlock * sizeof(BlockQ4);
        case DType::Q8_0: return cols / kBlock * sizeof(BlockQ8);
    }
    throw std::runtime_error("unsupported tensor type " + std::to_string(uint32_t(t)));
}

// Symmetric: the largest magnitude maps to +/-127.
void quantize_row(const float* x, BlockQ8* out, size_t n) {
    for (size_t b = 0; b < n / kBlock; b++, x += kBlock) {
        float amax = 0;
        for (int j = 0; j < kBlock; j++) amax = std::max(amax, std::fabs(x[j]));
        const float scale = amax / 127;
        const float inv = scale ? 1.0f / scale : 0.0f;
        out[b].scale = scale;
        for (int j = 0; j < kBlock; j++) {
            const float v = x[j] * inv;
            out[b].q[j] = int8_t(std::round(v));
        }
    }
}

// The value with the largest magnitude maps to -8, so its sign picks the sign of
// the scale and the full [-8, 7] range gets used.
void quantize_row(const float* x, BlockQ4* out, size_t n) {
    for (size_t b = 0; b < n / kBlock; b++, x += kBlock) {
        // The first of two equal magnitudes wins. Comparing against fabs(extreme) instead
        // of keeping amax separately is miscompiled by Apple clang 17 at -O3, which then
        // lets a later tie win when the first element is the extreme.
        float amax = 0, extreme = 0;
        for (int j = 0; j < kBlock; j++)
            if (std::fabs(x[j]) > amax) amax = std::fabs(x[j]), extreme = x[j];
        const float scale = extreme / -8;
        const float inv = scale ? 1.0f / scale : 0.0f;
        out[b].scale = scale;
        for (int j = 0; j < kBlock / 2; j++) {
            // Separate statements: fusing the multiply and add would change rounding
            // and break bit-compatibility with llama.cpp.
            const float lo = x[j] * inv;
            const float hi = x[j + kBlock / 2] * inv;
            const int qlo = std::min(15, int(lo + 8.5f));
            const int qhi = std::min(15, int(hi + 8.5f));
            out[b].q[j] = uint8_t(qlo | qhi << 4);
        }
    }
}

void dequantize_row(DType t, const void* row, float* out, size_t n) {
    switch (t) {
        case DType::F32: std::memcpy(out, row, n * 4); return;
        case DType::F16: {
            auto* p = static_cast<const __fp16*>(row);
            for (size_t i = 0; i < n; i++) out[i] = p[i];
            return;
        }
        case DType::Q8_0: {
            auto* b = static_cast<const BlockQ8*>(row);
            for (size_t i = 0; i < n; i++) {
                const BlockQ8& k = b[i / kBlock];
                out[i] = float(k.scale) * k.q[i % kBlock];
            }
            return;
        }
        case DType::Q4_0: {
            auto* b = static_cast<const BlockQ4*>(row);
            for (size_t i = 0; i < n; i++) {
                const BlockQ4& k = b[i / kBlock];
                const int j = i % kBlock;
                const int nib = j < 16 ? k.q[j] & 15 : k.q[j - 16] >> 4;
                out[i] = float(k.scale) * (nib - 8);
            }
            return;
        }
    }
    throw std::runtime_error("unsupported tensor type");
}
