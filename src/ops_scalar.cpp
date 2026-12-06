// Reference versions. This file is compiled with auto-vectorization off so that
// "scalar" in the benchmarks means one value at a time.
#include <algorithm>
#include <cmath>

#include "ops.h"

static void rows_dot(const float* rows, int n, int d, const float* v, int ldv, int m, float* out, int ldo) {
    for (int k = 0; k < m; k++, v += ldv, out += ldo)
        for (int i = 0; i < n; i++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += rows[i * d + j] * v[j];
            out[i] = sum;
        }
}

static void rows_sum(const float* rows, int n, int d, const float* w, int ldw, int m, float* out, int ldo) {
    for (int k = 0; k < m; k++, w += ldw, out += ldo) {
        std::fill(out, out + d, 0.0f);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++) out[j] += w[i] * rows[i * d + j];
    }
}

static void softmax(float* x, int n) {
    const float max = *std::max_element(x, x + n);
    float sum = 0;
    for (int i = 0; i < n; i++) sum += x[i] = std::exp(x[i] - max);
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void silu_mul(float* gate, const float* up, int n) {
    for (int i = 0; i < n; i++) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
}

static void rms_norm(const float* x, const float* weight, int n, float eps, float* out) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    const float inv = 1 / std::sqrt(sum / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
}

static void rotate(float* x, const float* cs, int n) {
    for (int i = 0; i < n; i += 2) {
        const float a = x[i], b = x[i + 1], c = cs[i], s = cs[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

static void add(float* x, const float* y, int n) {
    for (int i = 0; i < n; i++) x[i] += y[i];
}

const Ops scalar_ops = {rows_dot, rows_sum, softmax, silu_mul, rms_norm, rotate, add};
