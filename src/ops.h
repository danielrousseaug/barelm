// Vector operations used outside the big matrix multiplies: attention scores,
// softmax, SiLU, RMS norm, rotary embeddings. Each exists twice, as plain C++ and
// as NEON, so the fast version can always be checked against the simple one.
#pragma once

struct Ops {
    // out[i] = dot(rows[i], v) for n contiguous rows of length d
    void (*rows_dot)(const float* rows, int n, int d, const float* v, float* out);
    // out = sum over i of w[i] * rows[i]
    void (*rows_sum)(const float* rows, int n, int d, const float* w, float* out);
    void (*softmax)(float* x, int n);
    // gate = silu(gate) * up, where silu(x) = x / (1 + exp(-x))
    void (*silu_mul)(float* gate, const float* up, int n);
    // out = x / rms(x) * weight
    void (*rms_norm)(const float* x, const float* weight, int n, float eps, float* out);
    // Rotates each pair (x[2i], x[2i+1]) by the angle with cosine cs[2i], sine cs[2i+1]
    void (*rotate)(float* x, const float* cs, int n);
    void (*add)(float* x, const float* y, int n);
};

extern const Ops scalar_ops;
extern const Ops neon_ops;
