// Reference kernels, compiled with auto-vectorization off (see Makefile).
#include <algorithm>
#include <cmath>

#include "kernels.h"

float dot_scalar(const float* w, const float* x, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

float dot_scalar(const BlockQ8* w, const int8_t* x, const float* xs, int n) {
    float sum = 0;
    for (int b = 0; b < n / kBlock; b++, x += kBlock) {
        int32_t s = 0;
        for (int j = 0; j < kBlock; j++) s += w[b].q[j] * x[j];
        sum = std::fma(float(s), float(w[b].scale) * xs[b], sum);
    }
    return sum;
}

float dot_scalar(const BlockQ4* w, const int8_t* x, const float* xs, int n) {
    constexpr int half = kBlock / 2;
    float sum = 0;
    for (int b = 0; b < n / kBlock; b++, x += kBlock) {
        int32_t s = 0;
        for (int j = 0; j < half; j++) {
            s += ((w[b].q[j] & 15) - 8) * x[j];
            s += ((w[b].q[j] >> 4) - 8) * x[j + half];
        }
        sum = std::fma(float(s), float(w[b].scale) * xs[b], sum);
    }
    return sum;
}

void quantize_input_scalar(const float* x, int n, int8_t* q, float* scale) {
    for (int b = 0; b < n / kBlock; b++, x += kBlock, q += kBlock) {
        float amax = 0;
        for (int j = 0; j < kBlock; j++) amax = std::max(amax, std::fabs(x[j]));
        scale[b] = amax / 127;
        const float inv = amax ? 127 / amax : 0;
        for (int j = 0; j < kBlock; j++) q[j] = int8_t(std::round(x[j] * inv));
    }
}
